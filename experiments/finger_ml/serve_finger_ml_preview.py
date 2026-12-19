"""Serve a local webcam preview of the classical ML finger-state classifier."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "."))

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Condition, Event, Thread
from time import perf_counter

import cv2
import joblib
import numpy as np

from finger_ml_features import CLASSES, TemporalFeatureBuffer, finger_angles_deg
from preview_camera import LatestCamera

EDGES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17))
DISPLAY = {"neutral": "中立(两指伸直)", "left_click": "左键(食指弯)", "right_click": "右键(中指弯)", "other": "双指弯"}
COLORS = {"neutral": (0, 220, 0), "left_click": (0, 140, 255), "right_click": (255, 120, 0), "other": (0, 0, 255)}

PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>传统机器学习手指状态实时预览</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#10141b;color:#e8edf4;font:16px system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1100px;margin:32px auto;padding:0 20px}h1{font-size:22px;font-weight:600;margin:0 0 10px}
p{color:#a9b5c5;margin:0 0 18px}.panel{background:#1b222d;border:1px solid #303b4a;border-radius:14px;overflow:hidden}
img{display:block;width:100%;min-height:300px;object-fit:contain;background:#080b10}.status{padding:12px 16px;color:#b8c4d3;font-size:14px}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;background:#e7b64b;margin-right:8px}.good{background:#42d392}
</style><main><h1>手指状态实时识别（关键点几何特征 + 传统分类器）</h1><p>MediaPipe 21 点 → 手工几何特征（指节角/弯曲比/指间差/时序统计）→ 随机森林四分类。画面仅在本机显示。</p>
<section class="panel"><img src="/stream.mjpg" alt="实时预览"><div class="status"><span id="dot" class="dot"></span><span id="state">正在连接摄像头画面…</span></div></section></main>
<script>async function poll(){try{let r=await fetch('/status.json',{cache:'no-store'}),s=await r.json();document.getElementById('state').textContent=s.message;document.getElementById('dot').className='dot'+(s.ready?' good':'')}catch(e){document.getElementById('state').textContent='等待本机推理服务…'}setTimeout(poll,800)}poll()</script></html>""".encode("utf-8")


class PreviewState:
    def __init__(self):
        self.condition = Condition()
        self.jpeg = None
        self.sequence = 0
        self.message = "正在载入模型…"
        self.ready = False
        self.closed = Event()

    def publish(self, frame, message, ready):
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            return
        with self.condition:
            self.jpeg = encoded.tobytes()
            self.sequence += 1
            self.message = message
            self.ready = ready
            self.condition.notify_all()


def make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(PAGE)))
                self.end_headers()
                self.wfile.write(PAGE)
            elif self.path == "/status.json":
                with state.condition:
                    payload = json.dumps({"message": state.message, "ready": state.ready}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            elif self.path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                seen = -1
                try:
                    while not state.closed.is_set():
                        with state.condition:
                            state.condition.wait_for(lambda: state.sequence != seen or state.closed.is_set(), timeout=2)
                            if state.closed.is_set():
                                return
                            jpeg, seen = state.jpeg, state.sequence
                        if jpeg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
            else:
                self.send_error(404)

        def log_message(self, format, *args):
            return
    return Handler


def main(args):
    bundle = joblib.load(args.model)
    classifier, classes = bundle["classifier"], bundle["classes"]
    import mediapipe as mp
    landmarker = mp.tasks.vision.HandLandmarker.create_from_options(mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.task)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=1,
        min_hand_detection_confidence=.5, min_hand_presence_confidence=.5, min_tracking_confidence=.5))
    state = PreviewState()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
    Thread(target=server.serve_forever, name="local-preview-http", daemon=True).start()
    camera = LatestCamera(args.camera, cv2.CAP_DSHOW)
    buffer = TemporalFeatureBuffer()
    prob_history = deque(maxlen=5)
    started = perf_counter()
    frames = 0
    last_timestamp = 0
    try:
        while True:
            sample = camera.read()
            raw = sample.image
            height, width = raw.shape[:2]
            rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
            timestamp = max(last_timestamp + 1, int((perf_counter() - started) * 1000))
            last_timestamp = timestamp
            result = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp)
            hand = None
            if result.hand_landmarks:
                hand = np.asarray([(p.x, p.y, p.z) for p in result.hand_landmarks[0]], np.float32)
                vector = buffer.push(hand, width, height)
                prob_history.append(classifier.predict_proba(vector[None])[0])
                smooth = np.mean(prob_history, axis=0)
                index = int(np.argmax(smooth))
                label, confidence = classes[index], float(smooth[index])
                index_angle, middle_angle = finger_angles_deg(hand, width, height)
            else:
                buffer.push(None, width, height)
                prob_history.clear()
                label, confidence, index_angle, middle_angle = None, 0.0, 0.0, 0.0
            image = cv2.flip(raw, 1)
            if hand is not None:
                points = [(int(round((1.0 - float(p[0])) * width)), int(round(float(p[1]) * height))) for p in hand]
                color = COLORS[label]
                for a, b in EDGES:
                    cv2.line(image, points[a], points[b], color, 2, cv2.LINE_AA)
                for point in points:
                    cv2.circle(image, point, 4, (255, 255, 255), -1, cv2.LINE_AA)
            frames += 1
            fps = frames / max(perf_counter() - started, 1e-6)
            if hand is not None:
                text = f"ML: {label} {confidence:.2f} | idx {index_angle:.0f} mid {middle_angle:.0f} | {fps:.1f} FPS"
                message = (f"预测 {DISPLAY[label]} · 置信度 {confidence:.2f} · "
                           f"食指 {index_angle:.0f}° 中指 {middle_angle:.0f}° · 推理 {fps:.1f} 帧/秒")
            else:
                text = f"ML: no hand | {fps:.1f} FPS"
                message = f"未检测到手部 · 推理 {fps:.1f} 帧/秒"
            cv2.putText(image, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 245, 245), 2, cv2.LINE_AA)
            state.publish(image, message, hand is not None)
    except KeyboardInterrupt:
        pass
    finally:
        state.closed.set()
        with state.condition:
            state.condition.notify_all()
        server.shutdown()
        server.server_close()
        camera.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str, default="models/finger_ml_mediapipe/model.joblib")
    parser.add_argument("--task", type=str, default="models/hand_landmarker.task")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--port", type=int, default=8765)
    main(parser.parse_args())
