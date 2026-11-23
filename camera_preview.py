"""Test a phone camera without loading a detector or controlling the mouse."""
import argparse
import json
from time import perf_counter

import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0)
    source.add_argument("--stream", help="Phone app's HTTP MJPEG or RTSP URL")
    parser.add_argument("--camera-backend", choices=("auto", "dshow", "msmf"), default="auto")
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--probe", action="store_true", help="Read one frame, report dimensions, then exit")
    args = parser.parse_args()
    backends = dict(auto=cv2.CAP_ANY, dshow=cv2.CAP_DSHOW, msmf=cv2.CAP_MSMF)
    if args.stream:
        capture = cv2.VideoCapture(args.stream, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000])
    else:
        capture = cv2.VideoCapture(args.camera, backends[args.camera_backend])
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    frames = 0
    started = perf_counter()
    window = "Phone Camera Preview"
    try:
        if not capture.isOpened():
            parser.exit(1, "Cannot open camera. Close other camera apps; try index 1 or another backend.\n")
        while True:
            ok, frame = capture.read()
            if not ok:
                parser.exit(1, "Camera opened but no frame arrived. Check the phone connection.\n")
            frames += 1
            if args.probe:
                print(json.dumps({"ok": True, "width": frame.shape[1], "height": frame.shape[0],
                                  "backend": capture.getBackendName()}))
                break
            if not args.no_mirror:
                frame = cv2.flip(frame, 1)
            fps = frames / max(perf_counter() - started, 1e-6)
            cv2.putText(frame, f"Camera OK | {fps:.1f} FPS | Esc: quit", (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 240, 120), 2, cv2.LINE_AA)
            cv2.imshow(window, frame)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        capture.release()
        if not args.probe:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
