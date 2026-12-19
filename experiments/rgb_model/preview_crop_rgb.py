"""Current-frame crop preprocessing shared with the frozen training cache."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

from pathlib import Path

import cv2

from crop_rgb import CropTracker, cache_metadata, crop_image
from ipn_data import sha256
from train_rgb import encode_box_geometry


class PreviewCropper:
    def __init__(self, config, metadata_path, weights, device="cpu", detector=None):
        metadata_path, weights = Path(metadata_path), Path(weights)
        if metadata_path.name != "crop_manifest.json":
            raise ValueError("Expected the crop cache's crop_manifest.json")
        self.metadata = cache_metadata(metadata_path.parent, config["manifest_sha256"],
                                       config["input_pipeline_sha256"])
        self.pipeline = self.metadata["pipeline"]
        if sha256(weights) != self.pipeline["detector_sha256"]:
            raise ValueError("Detector weights differ from the trained crop pipeline")
        if sha256(Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline/crop_rgb.py") != self.pipeline["crop_code_sha256"]:
            raise ValueError("Crop implementation differs from the trained crop pipeline")
        if self.pipeline["hold_frames"] != 0:
            raise ValueError("Preview supports only the audited no-hold crop pipeline")
        if detector is None:
            from ultralytics import YOLO
            detector = YOLO(str(weights), task="detect")
        self.detector, self.device = detector, device
        self.reset()

    def reset(self):
        self.tracker = CropTracker(self.pipeline["scale"], self.pipeline["hold_frames"])
        self.frame = 0

    def prepare(self, image):
        self.frame += 1
        result = self.detector.predict(image, imgsz=self.pipeline["detector_imgsz"],
                                       conf=self.pipeline["conf"], device=self.device,
                                       batch=1, agnostic_nms=True, verbose=False)[0]
        height, width = image.shape[:2]
        boxes = result.boxes.xyxy.cpu().tolist()
        box, mode = self.tracker.update(boxes, width, height, self.frame)
        record = {"mode": mode, "crop_box": box, "source_size": [width, height]}
        cropped = crop_image(image, box)
        # Training reads JPEG-95 crop cache files, including full-image fallbacks.
        success, encoded = cv2.imencode(".jpg", cropped, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not success:
            raise OSError("Could not encode preview crop")
        cropped = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        return cropped, encode_box_geometry(record), record
