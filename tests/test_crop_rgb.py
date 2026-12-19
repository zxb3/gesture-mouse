import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "experiments/legacy_pipeline"))

from pathlib import Path
import hashlib
import json
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crop_rgb import CropTracker, crop_image, cache_metadata


class CropTests(unittest.TestCase):
    def test_union_preserves_two_hands(self):
        tracker = CropTracker(scale=1.)
        box, mode = tracker.update([(10, 20, 30, 60), (80, 10, 100, 50)], 120, 80, 1)
        self.assertEqual(mode, "detected")
        self.assertLessEqual(box[0], 10)
        self.assertGreaterEqual(box[2], 100)
        self.assertLessEqual(box[1], 10)
        self.assertGreaterEqual(box[3], 60)
        self.assertEqual(box[2] - box[0], box[3] - box[1])

    def test_missing_detection_uses_only_recent_past_then_falls_back(self):
        tracker = CropTracker(hold_frames=15)
        box, _ = tracker.update([(10, 10, 30, 30)], 100, 100, 1)
        self.assertEqual(tracker.update([], 100, 100, 10), (box, "held"))
        self.assertEqual(tracker.update([], 100, 100, 17), (None, "full_frame"))
        first = CropTracker()
        self.assertEqual(first.update([], 100, 100, 1), (None, "full_frame"))
        first.update([(10, 10, 30, 30)], 100, 100, 2)
        self.assertEqual(first.update([], 100, 100, 3), (None, "full_frame"))

    def test_outside_edge_is_padded_without_stretching(self):
        image = np.full((10, 10, 3), 240, dtype=np.uint8)
        cropped = crop_image(image, (-5, -5, 15, 15))
        self.assertEqual(cropped.shape, (20, 20, 3))
        np.testing.assert_array_equal(cropped[5:15, 5:15], image)
        self.assertTrue((cropped[0, 0] == 127).all())
        np.testing.assert_array_equal(crop_image(image, None), image)

    def test_degenerate_and_nonfinite_boxes_do_not_create_a_crop(self):
        tracker = CropTracker()
        result = tracker.update([(float("nan"), 0, 10, 10), (10, 10, 5, 5), (200, 0, 250, 10)], 100, 100, 1)
        self.assertEqual(result, (None, "full_frame"))

    def test_cache_metadata_requires_same_manifest_and_frozen_pipeline(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            pipeline = {"manifest_sha256": "source", "detector_sha256": "weights", "scale": 1.5}
            fingerprint = hashlib.sha256(json.dumps(pipeline, sort_keys=True).encode()).hexdigest()
            meta = {"status": "complete", "audit_limit": None, "pipeline": pipeline, "pipeline_sha256": fingerprint}
            p = root / "crop_manifest.json"
            p.write_text(json.dumps(meta))
            self.assertEqual(cache_metadata(root, "source", fingerprint)["pipeline_sha256"], fingerprint)
            for manifest, expected in (("other", fingerprint), ("source", "different")):
                with self.assertRaises(ValueError):
                    cache_metadata(root, manifest, expected)
            meta["status"] = "building"
            p.write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                cache_metadata(root, "source")


if __name__ == "__main__":
    unittest.main()
