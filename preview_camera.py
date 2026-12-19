"""Keep only the newest webcam frame while inference is busy."""
from dataclasses import dataclass
from threading import Condition, Event, Thread
from time import perf_counter

import cv2


@dataclass(frozen=True)
class CameraFrame:
    image: object
    index: int
    captured_at: float


class LatestCamera:
    def __init__(self, camera=0, backend=cv2.CAP_ANY, factory=None):
        self.camera, self.backend = camera, backend
        self.factory = factory or cv2.VideoCapture
        self._condition, self._stop = Condition(), Event()
        self._latest, self._error, self._seen = None, None, 0
        self._thread = Thread(target=self._capture, name="preview-camera", daemon=True)
        self._thread.start()

    def _capture(self):
        capture = None
        try:
            capture = self.factory(self.camera, self.backend)
            if not capture.isOpened():
                raise OSError("Could not open webcam")
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            index = 0
            while not self._stop.is_set():
                ok, image = capture.read()
                captured_at = perf_counter()
                if not ok:
                    raise OSError("Could not read webcam frame")
                index += 1
                with self._condition:
                    self._latest = CameraFrame(image, index, captured_at)
                    self._condition.notify_all()
        except Exception as error:
            with self._condition:
                self._error = error
                self._condition.notify_all()
        finally:
            if capture is not None:
                capture.release()

    def read(self, timeout=5.):
        with self._condition:
            ready = self._condition.wait_for(
                lambda: (self._latest is not None and self._latest.index > self._seen)
                or self._error is not None or self._stop.is_set(), timeout=timeout)
            if self._latest is not None and self._latest.index > self._seen:
                self._seen = self._latest.index
                return CameraFrame(self._latest.image.copy(), self._seen, self._latest.captured_at)
            if self._error is not None:
                raise OSError(str(self._error)) from self._error
            raise OSError("Timed out waiting for a fresh webcam frame" if not ready else "Webcam closed")

    def close(self):
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        self._thread.join(timeout=2.)
