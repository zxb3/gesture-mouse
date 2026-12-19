"""Integrated gesture-mouse demo: camera skeleton preview + interaction panel in one window."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[0] / "client"))

import argparse
from collections import Counter, deque
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
import tkinter as tk

import cv2
import joblib
import numpy as np
from PIL import Image, ImageTk
import torch

from demo import release_buttons, send_action
from finger_control import FingerMouse, FingerPose
from finger_ml_features import CLASSES, FingerStateTCN, TemporalFeatureBuffer, frame_features
from hand_landmarks import pose_from_landmarks
from preview_camera import LatestCamera
from preview_hand_keypoints import load_model, predict_refined

WIDTH, HEIGHT = 1340, 800
BG = "#10141b"
CARD = "#1b2430"
CARD_FLASH = "#2c4a63"
TEXT = "#e8edf4"
MUTED = "#9fb0c3"
ACCENT = "#42d392"
LEFT_COLOR = "#3fa9ff"
RIGHT_COLOR = "#ffb84d"
PEN_LEFT = "#42d392"
PEN_RIGHT = "#ff9f43"
PEN_COLORS = {"left": PEN_LEFT, "right": PEN_RIGHT}
EDGES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17))
DISPLAY = {"neutral": "中立(两指伸直)", "left_click": "左键(食指弯)", "right_click": "右键(握拳)",
           "other": "双指弯", "no_hand": "未检测到手部"}
SKELETON_COLORS = {"neutral": (50, 230, 50), "left_click": (0, 140, 255),
                   "right_click": (255, 120, 0), "other": (0, 0, 255)}
STATE_ANGLES = {"neutral": (175.0, 175.0), "left_click": (100.0, 175.0),
                "right_click": (175.0, 100.0), "other": (100.0, 100.0)}

LEFT_CARD = (32, 100, 390, 300)
RIGHT_CARD = (406, 100, 760, 300)
DRAW_AREA = (32, 318, 760, 660)
SLIDER_AREA = (32, 676, 760, 768)
SLIDER_X0, SLIDER_X1 = 56, 744
CAM_PANEL = (784, 100, 1308, 768)
CAM_IMG_BOX = (800, 164, 1292, 533)  # 492 x 369


def inside(rect, x, y):
    x0, y0, x1, y1 = rect
    return x0 <= x <= x1 and y0 <= y <= y1


class CameraWorker(threading.Thread):
    """Runs the self-trained keypoint model + sequence classifier + FingerMouse."""

    def __init__(self, weights, classifier_path, camera_index, output):
        super().__init__(name="camera-worker", daemon=True)
        torch.set_num_threads(8)
        self.model = load_model(weights)
        self.model.presence_threshold = 0.999
        bundle = joblib.load(classifier_path)
        self.sequence_mode = bundle.get("kind") == "tcn_sequence"
        self.classes = bundle["classes"]
        if self.sequence_mode:
            self.classifier = FingerStateTCN.build(bundle["feature_dim"], bundle["hidden"], len(self.classes))
            self.classifier.load_state_dict(bundle["state_dict"])
            self.classifier.eval()
            self.seq_window = int(bundle["window"])
            self.seq_mean, self.seq_std = bundle["mean"], bundle["std"]
            self.seq_buffer = deque(maxlen=self.seq_window)
        else:
            self.classifier = bundle["classifier"]
            if hasattr(self.classifier, "n_jobs"):
                self.classifier.n_jobs = 1
            self.buffer = TemporalFeatureBuffer()
        self.prob_history = deque(maxlen=3)
        self.controller = FingerMouse(
            bend_angle=120, release_angle=150, press_seconds=.12, release_seconds=.15,
            neutral_seconds=.20, mode_seconds=.18, smoothing_seconds=.075, scroll_step=.055,
            button_source="angles", index_bend_angle=120, index_release_angle=150,
            middle_bend_angle=120, middle_release_angle=150)
        self.camera = LatestCamera(camera_index, cv2.CAP_DSHOW)
        import pyautogui
        self.mouse = pyautogui
        self.screen = pyautogui.size()
        pyautogui.FAILSAFE = True
        self.enabled = False
        self.held = set()
        self.stop_event = threading.Event()
        self.frame = None
        self.info = {"state": "no_hand", "confidence": 0.0, "presence": 0.0, "fps": 0.0,
                     "controller": "loading", "hand": False, "error": ""}
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.events_file = (self.output / "camera_events.jsonl").open("w", encoding="utf-8", buffering=1)
        self.frames = 0
        self.started = time.perf_counter()
        self.actions_count = Counter()
        self.smoothed_xy = None
        self.sticky_state = None

    def set_enabled(self, value):
        if value == self.enabled:
            return
        self.enabled = value
        if not value:
            self.release_held()
        self.controller.reset()

    def release_held(self):
        if self.held:
            try:
                release_buttons(self.mouse, self.held)
            except Exception:
                pass
            self.held.clear()

    def close(self):
        self.stop_event.set()
        try:
            self.camera.close()
        except Exception:
            pass

    def run(self):
        try:
            while not self.stop_event.is_set():
                sample = self.camera.read()
                raw = sample.image
                height, width = raw.shape[:2]
                now = sample.captured_at - self.started
                xy_px, presence = predict_refined(self.model, raw, 2.2)
                label, confidence, hand_points = None, 0.0, None
                pose_for_controller = None
                raw_label = "no_hand"
                if xy_px is not None:
                    if self.smoothed_xy is None or self.smoothed_xy.shape != xy_px.shape:
                        self.smoothed_xy = xy_px.copy()
                    else:
                        speed = float(np.linalg.norm(xy_px - self.smoothed_xy, axis=-1).mean())
                        alpha = min(0.9, 0.4 + 0.5 * min(1.0, speed / 30.0))
                        self.smoothed_xy = alpha * xy_px + (1 - alpha) * self.smoothed_xy
                    hand = np.concatenate([self.smoothed_xy / np.array([width, height], np.float32),
                                           np.zeros((21, 1), np.float32)], axis=1).astype(np.float32)
                    if self.sequence_mode:
                        self.seq_buffer.append(frame_features(hand, width, height))
                        sequence = list(self.seq_buffer)
                        if len(sequence) < self.seq_window:
                            sequence = [sequence[0]] * (self.seq_window - len(sequence)) + sequence
                        batch = (np.stack(sequence) - self.seq_mean) / self.seq_std
                        with torch.inference_mode():
                            logits = self.classifier(torch.from_numpy(batch[None].astype(np.float32)))
                            self.prob_history.append(torch.softmax(logits, dim=-1)[0].numpy().astype(np.float32))
                    else:
                        vector = self.buffer.push(hand, width, height)
                        self.prob_history.append(self.classifier.predict_proba(vector[None])[0])
                    smooth_probs = np.mean(self.prob_history, axis=0)
                    state_index = int(np.argmax(smooth_probs))
                    if self.sticky_state is not None:
                        sticky_index = CLASSES.index(self.sticky_state)
                        if (smooth_probs[sticky_index] >= 0.30
                                and smooth_probs[sticky_index] >= smooth_probs[state_index] - 0.15):
                            state_index = sticky_index
                    confidence = float(smooth_probs[state_index])
                    raw_label = self.classes[int(np.argmax(smooth_probs))]
                    label = self.classes[state_index] if confidence >= 0.45 else "neutral"
                    if label != "neutral":
                        self.sticky_state = label
                    elif self.sticky_state is not None and smooth_probs[CLASSES.index(self.sticky_state)] < 0.30:
                        self.sticky_state = None
                    try:
                        real = pose_from_landmarks(hand.tolist(), width, height)
                        index_angle, middle_angle = STATE_ANGLES[label]
                        thumb = real.thumb_spread
                        if not (label == "neutral" and thumb <= 0.45):
                            thumb = max(thumb, 0.80)
                        center = (1.0 - float(real.center[0]), float(real.center[1]))
                        pose_for_controller = FingerPose(center, index_angle, middle_angle, thumb)
                        hand_points = self.smoothed_xy
                    except ValueError:
                        label, pose_for_controller, hand_points = None, None, None
                else:
                    self.smoothed_xy = None
                    if self.sequence_mode:
                        self.seq_buffer.clear()
                    else:
                        self.buffer.push(None, width, height)
                        self.prob_history.clear()
                        self.sticky_state = None
                    if self.sequence_mode:
                        self.prob_history.clear()
                        self.sticky_state = None
                actions = self.controller.update(pose_for_controller, now)
                frame_executed = []
                for action in actions:
                    self.actions_count[action.kind] += 1
                    if not self.enabled or self.mouse is None:
                        continue
                    try:
                        if action.kind == "button_down":
                            self.held.add(action.button)
                        send_action(self.mouse, action, self.screen)
                        if action.kind == "button_up":
                            self.held.discard(action.button)
                        frame_executed.append({"kind": action.kind, "button": action.button})
                    except self.mouse.FailSafeException:
                        self.enabled = False
                        self.release_held()
                        self.controller.reset()
                annotated = cv2.flip(raw, 1)
                if hand_points is not None and label in SKELETON_COLORS:
                    points = [(int(round(float(width - x))), int(round(float(y)))) for x, y in hand_points]
                    color = SKELETON_COLORS[label]
                    for a, b in EDGES:
                        cv2.line(annotated, points[a], points[b], color, 2, cv2.LINE_AA)
                    for point in points:
                        cv2.circle(annotated, point, 3, (255, 255, 255), -1, cv2.LINE_AA)
                self.frames += 1
                fps = self.frames / max(time.perf_counter() - self.started, 1e-6)
                self.info = {"state": label or "no_hand", "raw_state": raw_label,
                             "confidence": confidence, "presence": float(presence), "fps": fps,
                             "controller": self.controller.status,
                             "hand": hand_points is not None, "enabled": bool(self.enabled), "error": ""}
                self.frame = annotated
                self.events_file.write(json.dumps({
                    "frame": self.frames, "seconds": round(float(now), 4),
                    "hand_found": bool(hand_points is not None), "presence": round(float(presence), 3),
                    "state": label or "no_hand", "raw_state": raw_label or "no_hand",
                    "confidence": round(float(confidence), 4),
                    "controller_status": self.controller.status, "mouse_enabled": bool(self.enabled),
                    "executed_actions": frame_executed}) + "\n")
        except Exception as error:
            self.info = dict(self.info, error=f"{type(error).__name__}: {error}")
        finally:
            self.release_held()
            try:
                self.camera.close()
            except Exception:
                pass
            self.events_file.close()
            summary = {"frames": self.frames, "elapsed_seconds": round(time.perf_counter() - self.started, 2),
                       "actions": dict(self.actions_count), "camera": True}
            (self.output / "camera_metrics.json").write_text(json.dumps(summary, indent=2) + "\n",
                                                              encoding="utf-8")


class GesturePanel:
    def __init__(self, root, output, args, selftest=False):
        self.root = root
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.args = args
        self.worker = None
        root.title("手势鼠标演示面板 · 自训练骨架模型 → 序列小模型 → 鼠标")
        root.configure(bg=BG)
        root.resizable(False, False)
        screen_w, screen_h = root.winfo_screenwidth(), root.winfo_screenheight()
        x = max(0, (screen_w - WIDTH) // 2)
        y = max(0, (screen_h - HEIGHT) // 2)
        root.geometry(f"{WIDTH}x{HEIGHT}+{x}+{y}")
        self.canvas = tk.Canvas(root, width=WIDTH, height=HEIGHT, bg=BG, highlightthickness=0)
        self.canvas.pack()
        x0, y0, x1, y1 = CAM_IMG_BOX
        self.video_label = tk.Label(root, bd=0, highlightthickness=0, bg="#080b10")
        self.video_label.place(x=x0, y=y0, width=x1 - x0, height=y1 - y0)
        status_specs = [
            (y1 + 22, TEXT, ("Microsoft YaHei UI", 17, "bold"), 30),
            (y1 + 56, MUTED, ("Microsoft YaHei UI", 12), 26),
            (y1 + 84, MUTED, ("Microsoft YaHei UI", 12), 46),
            (y1 + 134, ACCENT, ("Microsoft YaHei UI", 14, "bold"), 30),
            (y1 + 174, MUTED, ("Microsoft YaHei UI", 11), 24),
        ]
        self.status_labels = []
        for yy, color, font, height in status_specs:
            label = tk.Label(root, text="", fg=color, bg=CARD, anchor="nw", justify="left",
                             font=font, wraplength=x1 - x0)
            label.place(x=x0, y=yy, width=x1 - x0, height=height)
            label.lift()
            self.status_labels.append(label)
        self.video_label.lift()
        self.start = time.perf_counter()
        self.events_file = (self.output / "events.jsonl").open("w", encoding="utf-8", buffering=1)
        self.counts = {"left": 0, "right": 0, "strokes": 0, "stroke_points": 0, "slider_changes": 0}
        self.last_events = []
        self.events = []
        self.strokes = []
        self.current_stroke = None
        self.press = None
        self.slider_value = 0.5
        self.slider_start_value = 0.5
        self.slider_drag = False
        self.flash_until = {"left": 0.0, "right": 0.0}
        self.closed = False
        self.photo = None
        self._cam_items_created = False
        self.cam_image_id = None
        self.cam_status_ids = []
        c = self.canvas
        c.bind("<Button-1>", self.on_press)
        c.bind("<B1-Motion>", self.on_motion)
        c.bind("<ButtonRelease-1>", self.on_release)
        c.bind("<Button-3>", self.on_right_press)
        c.bind("<B3-Motion>", self.on_right_motion)
        c.bind("<ButtonRelease-3>", self.on_right_release)
        root.bind("<Escape>", lambda _e: self.close())
        root.bind("<r>", lambda _e: self.reset_counts())
        root.bind("<space>", self.toggle_mouse)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.redraw()
        if selftest:
            root.after(250, self.run_selftest)
        else:
            root.after(120, self.start_worker)
            root.after(60, self.update_camera)

    # ---------- logging ----------
    def log(self, kind, detail=""):
        now = time.perf_counter() - self.start
        row = {"t": round(now, 3), "event": kind, "detail": detail}
        self.events.append(row)
        self.events_file.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.last_events.append(f"{now:5.1f}s  {kind}  {detail}")
        self.last_events = self.last_events[-7:]

    def reset_counts(self):
        for k in ("left", "right", "strokes", "stroke_points", "slider_changes"):
            self.counts[k] = 0
        self.strokes.clear()
        self.slider_value = 0.5
        self.log("reset", "counts cleared")
        self.redraw()

    # ---------- camera worker ----------
    def start_worker(self):
        if self.worker is not None or self.closed:
            return
        try:
            self.worker = CameraWorker(self.args.weights, self.args.classifier,
                                       self.args.camera, self.output)
            self.worker.start()
        except Exception as error:
            self.worker = None
            self.camera_error = f"{type(error).__name__}: {error}"
            self.redraw()

    def toggle_mouse(self, _event=None):
        if self.worker is not None:
            self.worker.set_enabled(not self.worker.enabled)
            self.log("mouse_" + ("enable" if self.worker.enabled else "pause"),
                     "Space" if self.worker.enabled else "")

    def update_camera(self):
        if self.closed:
            return
        if self.worker is not None:
            if self.worker.frame is not None:
                frame = self.worker.frame
                x0, y0, x1, y1 = CAM_IMG_BOX
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(rgb).resize((x1 - x0, y1 - y0), Image.BILINEAR)
                self.photo = ImageTk.PhotoImage(image=image)
                self.video_label.configure(image=self.photo)
            info = self.worker.info
            if info.get("error"):
                texts = [f"摄像头出错: {info['error']}", "", "", "", ""]
            else:
                state = info.get("state", "no_hand")
                texts = [
                    f"{DISPLAY.get(state, state)}  {info.get('confidence', 0.0):.2f}",
                    f"presence {info.get('presence', 0.0):.2f} · 推理 {info.get('fps', 0.0):.1f} 帧/秒",
                    f"状态机: {info.get('controller', '')}",
                    ("鼠标: 已启用（Space 暂停）" if info.get("enabled")
                     else "鼠标: 已暂停（Space 启用）"),
                    "自训练 288px 模型 · 自裁剪×2.2 · 序列小模型",
                ]
            for label, text in zip(self.status_labels, texts):
                label.configure(text=text)
        elif getattr(self, "camera_error", None):
            self.status_labels[0].configure(text=f"摄像头初始化失败: {self.camera_error}")
        self.root.after(33, self.update_camera)

    # ---------- drawing ----------
    def _round_rect(self, x0, y0, x1, y1, fill, r=16):
        c = self.canvas
        c.create_rectangle(x0 + r, y0, x1 - r, y1, fill=fill, outline="")
        c.create_rectangle(x0, y0 + r, x1, y1 - r, fill=fill, outline="")
        c.create_arc(x0, y0, x0 + 2 * r, y0 + 2 * r, start=90, extent=90, fill=fill, outline="")
        c.create_arc(x1 - 2 * r, y0, x1, y0 + 2 * r, start=0, extent=90, fill=fill, outline="")
        c.create_arc(x0, y1 - 2 * r, x0 + 2 * r, y1, start=180, extent=90, fill=fill, outline="")
        c.create_arc(x1 - 2 * r, y1 - 2 * r, x1, y1, start=270, extent=90, fill=fill, outline="")

    def redraw(self):
        c = self.canvas
        c.delete("all")
        now = time.perf_counter()
        c.create_text(32, 32, anchor="w", text="手势鼠标演示面板", fill=TEXT,
                      font=("Microsoft YaHei UI", 26, "bold"))
        c.create_text(32, 68, anchor="w", fill=MUTED,
                      text="自训练 21 点骨架模型 → 指尖动作序列小模型 → 鼠标控制（推理不调用 MediaPipe）",
                      font=("Microsoft YaHei UI", 13))
        for key, rect, title, hint, color in (
            ("left", LEFT_CARD, "左键目标", "食指单独弯 → 左键点击（点在卡片内）", LEFT_COLOR),
            ("right", RIGHT_CARD, "右键目标", "握拳 → 右键点击（Button-3）", RIGHT_COLOR),
        ):
            fill = CARD_FLASH if now < self.flash_until[key] else CARD
            self._round_rect(*rect, fill=fill)
            x0, y0, x1, y1 = rect
            c.create_text(x0 + 22, y0 + 34, anchor="w", text=title, fill=color,
                          font=("Microsoft YaHei UI", 21, "bold"))
            c.create_text(x0 + 22, y0 + 64, anchor="w", text=hint, fill=MUTED,
                          font=("Microsoft YaHei UI", 12))
            c.create_text((x0 + x1) // 2, y0 + 126, text=str(self.counts[key]), fill=TEXT,
                          font=("Microsoft YaHei UI", 56, "bold"))
            c.create_text((x0 + x1) // 2, y1 - 24, text=f"点击次数 {self.counts[key]}", fill=MUTED,
                          font=("Microsoft YaHei UI", 12))
        x0, y0, x1, y1 = DRAW_AREA
        self._round_rect(x0, y0, x1, y1, fill=CARD)
        c.create_text(x0 + 22, y0 + 28, anchor="w", fill=TEXT,
                      text="画板：食指弯=左键画绿色线，握拳=右键画橙色线；保持弯曲拖动画线",
                      font=("Microsoft YaHei UI", 14, "bold"))
        for stroke in self.strokes:
            points = stroke["points"]
            color = PEN_COLORS[stroke["button"]]
            if len(points) == 1:
                px, py = points[0]
                c.create_oval(px - 3, py - 3, px + 3, py + 3, fill=color, outline="")
            elif len(points) >= 2:
                flat = [coord for point in points for coord in point]
                c.create_line(*flat, fill=color, width=4, capstyle=tk.ROUND, joinstyle=tk.ROUND, smooth=True)
        c.create_text(x1 - 20, y1 - 18, anchor="e", fill=MUTED,
                      text=f"笔划 {self.counts['strokes']} 条 / 点 {self.counts['stroke_points']}",
                      font=("Microsoft YaHei UI", 11))
        sx0, sy0, sx1, sy1 = SLIDER_AREA
        self._round_rect(sx0, sy0, sx1, sy1, fill=CARD)
        c.create_text(sx0 + 20, sy0 + 24, anchor="w", fill=TEXT,
                      text="拖拽滑块：按住左键拖动（展示拖拽与连续定位）",
                      font=("Microsoft YaHei UI", 13, "bold"))
        track_y = sy0 + 56
        c.create_line(SLIDER_X0, track_y, SLIDER_X1, track_y, fill="#33465c", width=8, capstyle=tk.ROUND)
        knob_x = SLIDER_X0 + (SLIDER_X1 - SLIDER_X0) * self.slider_value
        c.create_line(SLIDER_X0, track_y, knob_x, track_y, fill=ACCENT, width=8, capstyle=tk.ROUND)
        c.create_oval(knob_x - 11, track_y - 11, knob_x + 11, track_y + 11, fill=TEXT, outline="")
        c.create_text(sx1 - 20, sy0 + 24, anchor="e", fill=ACCENT,
                      text=f"{int(round(self.slider_value * 100))}%", font=("Microsoft YaHei UI", 15, "bold"))
        cx0, cy0, cx1, cy1 = CAM_PANEL
        self._round_rect(cx0, cy0, cx1, cy1, fill=CARD)
        c.create_text(cx0 + 16, cy0 + 32, anchor="w", text="自训练骨架实时画面", fill=TEXT,
                      font=("Microsoft YaHei UI", 18, "bold"))

    def flash(self, key):
        self.flash_until[key] = time.perf_counter() + 0.22
        self.root.after(230, self.redraw)

    # ---------- interaction handlers ----------
    def region(self, x, y):
        for name, rect in (("left", LEFT_CARD), ("right", RIGHT_CARD),
                           ("draw", DRAW_AREA), ("slider", SLIDER_AREA)):
            if inside(rect, x, y):
                return name
        return None

    def on_press(self, event):
        r = self.region(event.x, event.y)
        if r == "left":
            self.press = ["left", event.x, event.y]
        elif r == "draw":
            self.current_stroke = [(event.x, event.y)]
            self.strokes.append({"button": "left", "points": self.current_stroke})
            self.counts["strokes"] += 1
            self.counts["stroke_points"] += 1
            self.press = ["draw", event.x, event.y, "left"]
            self.log("drag_start", f"left ({event.x},{event.y})")
            self.redraw()
        elif r == "slider":
            self.press = ["slider", event.x, event.y]
            self.slider_drag = True
            self.slider_start_value = self.slider_value
            self.update_slider(event.x)
            self.log("slider_start", f"{self.slider_value:.2f}")
            self.redraw()

    def on_motion(self, event):
        if self.press is None:
            return
        kind = self.press[0]
        if kind in ("draw", "rdraw") and self.current_stroke is not None:
            button = self.press[3]
            x0, y0, x1, y1 = DRAW_AREA
            x, y = min(max(event.x, x0 + 6), x1 - 6), min(max(event.y, y0 + 40), y1 - 30)
            lx, ly = self.current_stroke[-1]
            if abs(x - lx) + abs(y - ly) >= 2:
                self.current_stroke.append((x, y))
                self.counts["stroke_points"] += 1
                self.canvas.create_line(lx, ly, x, y, fill=PEN_COLORS[button], width=4,
                                        capstyle=tk.ROUND, joinstyle=tk.ROUND, smooth=True)
        elif kind == "slider" and self.slider_drag:
            self.update_slider(event.x)
            self.redraw()

    def on_release(self, event):
        if self.press is None:
            return
        kind, px, py = self.press[0], self.press[1], self.press[2]
        self.press = None
        if kind == "left":
            if inside(LEFT_CARD, event.x, event.y) and abs(event.x - px) < 30 and abs(event.y - py) < 30:
                self.counts["left"] += 1
                self.log("left_click", f"total={self.counts['left']}")
                self.flash("left")
        elif kind in ("draw", "rdraw"):
            button = "left" if kind == "draw" else "right"
            points = len(self.current_stroke) if self.current_stroke else 0
            self.current_stroke = None
            self.log("drag_end", f"{button} points={points}")
        elif kind == "slider":
            self.slider_drag = False
            if abs(self.slider_value - self.slider_start_value) > 0.01:
                self.counts["slider_changes"] += 1
            self.log("slider_end", f"{self.slider_value:.2f}")
        self.redraw()

    def on_right_press(self, event):
        if inside(RIGHT_CARD, event.x, event.y):
            self.counts["right"] += 1
            self.log("right_click", f"total={self.counts['right']}")
            self.flash("right")
            self.slider_drag = False
            self.press = None
            self.root.after(230, self.redraw)
        elif inside(DRAW_AREA, event.x, event.y):
            self.current_stroke = [(event.x, event.y)]
            self.strokes.append({"button": "right", "points": self.current_stroke})
            self.counts["strokes"] += 1
            self.counts["stroke_points"] += 1
            self.press = ["rdraw", event.x, event.y, "right"]
            self.log("drag_start", f"right ({event.x},{event.y})")
            self.redraw()

    def on_right_motion(self, event):
        self.on_motion(event)

    def on_right_release(self, event):
        self.on_release(event)

    def update_slider(self, x):
        track_x = min(max(x, SLIDER_X0), SLIDER_X1)
        self.slider_value = (track_x - SLIDER_X0) / float(SLIDER_X1 - SLIDER_X0)

    # ---------- selftest / shutdown ----------
    def run_selftest(self):
        class Ev:
            def __init__(self, x, y):
                self.x, self.y = x, y
        lx, ly = (LEFT_CARD[0] + LEFT_CARD[2]) // 2, (LEFT_CARD[1] + LEFT_CARD[3]) // 2
        rx, ry = (RIGHT_CARD[0] + RIGHT_CARD[2]) // 2, (RIGHT_CARD[1] + RIGHT_CARD[3]) // 2
        for _ in range(2):
            self.on_press(Ev(lx, ly))
            self.on_release(Ev(lx, ly))
        for _ in range(2):
            self.on_right_press(Ev(rx, ry))
        self.on_press(Ev(90, 400))
        for x in range(100, 300, 10):
            self.on_motion(Ev(x, 410 + (x % 30)))
        self.on_release(Ev(300, 410))
        self.on_right_press(Ev(90, 470))
        for x in range(100, 300, 10):
            self.on_right_motion(Ev(x, 480 + (x % 30)))
        self.on_right_release(Ev(300, 480))
        self.on_press(Ev(90, 720))
        self.on_motion(Ev(460, 720))
        self.on_release(Ev(460, 720))
        self.root.after(300, self.close)

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.worker is not None:
            self.worker.close()
            self.worker.join(timeout=2.0)
            self.worker.release_held()
        duration = round(time.perf_counter() - self.start, 2)
        summary = {"duration_seconds": duration, "counts": self.counts,
                   "slider_value": round(self.slider_value, 3), "events": len(self.events),
                   "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        (self.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        self.events_file.close()
        print(json.dumps(summary, ensure_ascii=False))
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/gesture_demo/session"))
    parser.add_argument("--weights", type=Path, default=Path("models/hand_keypoint_gesture/presence_xl.pt"))
    parser.add_argument("--classifier", type=Path, default=Path("models/hand_keypoint_gesture/seq_model.joblib"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    root = tk.Tk()
    panel = GesturePanel(root, args.output, args, selftest=args.selftest)
    root.mainloop()


if __name__ == "__main__":
    main()
