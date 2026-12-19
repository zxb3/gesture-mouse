"""Serve a local webcam skeleton preview in a visible browser tab."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Condition, Event, Thread
from time import perf_counter

import cv2
import torch

from hand_keypoint_model import draw_skeleton
from preview_hand_keypoints import load_model, predict_refined, predict_with_presence
from preview_camera import LatestCamera


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>手部关键点实时预览</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#10141b;color:#e8edf4;font:16px system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1100px;margin:32px auto;padding:0 20px}h1{font-size:22px;font-weight:600;margin:0 0 10px}
p{color:#a9b5c5;margin:0 0 18px}.panel{background:#1b222d;border:1px solid #303b4a;border-radius:14px;overflow:hidden}
img{display:block;width:100%;min-height:300px;object-fit:contain;background:#080b10}.status{padding:12px 16px;color:#b8c4d3;font-size:14px}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;background:#e7b64b;margin-right:8px}.good{background:#42d392}
</style><main><h1>手部关键点实时预览</h1><p>摄像头画面只在本机显示，叠加当前模型预测的手部骨架。</p>
<section class="panel"><img src="/stream.mjpg" alt="摄像头骨架预览"><div class="status"><span id="dot" class="dot"></span><span id="state">正在连接摄像头画面…</span></div></section></main>
<script>async function poll(){try{let r=await fetch('/status.json',{cache:'no-store'}),s=await r.json();document.getElementById('state').textContent=s.message;document.getElementById('dot').className='dot'+(s.ready?' good':'')}catch(e){document.getElementById('state').textContent='等待本机推理服务…'}setTimeout(poll,900)}poll()</script></html>""".encode("utf-8")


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
                payload = PAGE
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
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
                except (BrokenPipeError, ConnectionResetError):
                    return
            else:
                self.send_error(404)

        def log_message(self, format, *args):
            return

    return Handler


def main(args):
    torch.set_num_threads(args.threads)
    model = load_model(args.weights)
    if args.presence_threshold is not None:
        model.presence_threshold = args.presence_threshold
    state = PreviewState()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
    thread = Thread(target=server.serve_forever, name="local-preview-http", daemon=True)
    thread.start()
    camera = LatestCamera(args.camera, cv2.CAP_DSHOW)
    started = perf_counter()
    frames = 0
    mode = f"自裁剪×{args.refine_factor:g}" if args.refine_factor > 0 else "整帧"
    mode_ascii = f"SELF-CROP x{args.refine_factor:g}" if args.refine_factor > 0 else "FULL-FRAME"
    smoothed = None
    try:
        while True:
            sample = camera.read()
            image = cv2.flip(sample.image, 1)
            if args.refine_factor > 0:
                points, presence = predict_refined(model, image, args.refine_factor)
            else:
                points, presence = predict_with_presence(model, image)
            if points is None:
                smoothed = None
            elif smoothed is None or smoothed.shape != points.shape:
                smoothed = points.copy()
            else:
                smoothed = args.smooth_alpha * points + (1.0 - args.smooth_alpha) * smoothed
            rendered = draw_skeleton(image, smoothed) if smoothed is not None else image
            frames += 1
            elapsed = max(perf_counter() - started, 1e-6)
            fps = frames / elapsed
            message = (f"检测到手部 · {mode} · presence {presence:.3f} · 推理 {fps:.1f} 帧/秒" if points is not None
                       else f"暂未检测到手部 · {mode} · presence {presence:.3f} · 推理 {fps:.1f} 帧/秒")
            cv2.putText(rendered, f"HAND KEYPOINT | {mode_ascii} | {fps:.1f} FPS", (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 245, 245), 2, cv2.LINE_AA)
            state.publish(rendered, message, points is not None)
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
    parser.add_argument("--weights", type=str,
        default="models/hand_keypoint_gesture/presence_xl.pt")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--refine-factor", type=float, default=2.2,
        help="Enable two-pass self-crop refinement with this span multiplier (0 disables)")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--smooth-alpha", type=float, default=0.4,
        help="Exponential smoothing weight for new keypoints (1.0 disables smoothing)")
    parser.add_argument("--presence-threshold", type=float, default=0.999,
        help="Override the checkpoint presence threshold (0 disables the gate)")
    main(parser.parse_args())
