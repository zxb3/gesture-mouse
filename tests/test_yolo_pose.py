import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "experiments/legacy_pipeline"))

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "experiments/pose"))
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import unittest
import zipfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/pose"))
from build_2d_landmark_cache import build
from ipn_data import sha256
from landmark_features import encode_hand, fingerprint, load_cache
from prepare_hand_pose import prepare, unpack, validate_label
from yolo_pose_features import encode_predictions


class YOLOPoseTests(unittest.TestCase):
    def label(self):return " ".join(map(str, [0, .5, .5, .8, .8] + [.5, .5, 2] * 21))

    def test_pose_schema_requires_21_xy_visibility_points(self):
        self.assertEqual(len(validate_label(self.label())[0]), 68)
        with self.assertRaises(ValueError):validate_label(" ".join(self.label().split()[:-1]))
        bad = self.label().split();bad[-1] = ".7"
        with self.assertRaises(ValueError):validate_label(" ".join(bad))

    def test_unsafe_zip_member_is_rejected(self):
        with TemporaryDirectory() as folder:
            root = Path(folder);archive = root / "bad.zip"
            with zipfile.ZipFile(archive, "w") as package:package.writestr("../escape.txt", "invalid")
            with self.assertRaises(ValueError):unpack(archive, root / "destination")
            self.assertFalse((root / "escape.txt").exists())

    def test_duplicate_images_cannot_cross_train_validation(self):
        with TemporaryDirectory() as folder:
            root = Path(folder);raw = root / "fixture"
            for split, colors in (("train", ("red", "blue")), ("val", ("red", "green"))):
                (raw / "images" / split).mkdir(parents=True);(raw / "labels" / split).mkdir(parents=True)
                for index, color in enumerate(colors):
                    Image.new("RGB", (24, 24), color).save(raw / "images" / split / f"{index}.jpg")
                    (raw / "labels" / split / f"{index}.txt").write_text(self.label())
            archive = root / "fixture.zip"
            with zipfile.ZipFile(archive, "w") as package:
                for path in raw.rglob("*"):
                    if path.is_file():package.write(path, path.relative_to(raw))
            audit = prepare(archive, root / "prepared")
            self.assertEqual(audit["clean_counts"], {"train": 1, "val": 2})
            self.assertEqual(audit["duplicate_groups"][0]["chosen_split"], "val")

    def test_pose_confidence_is_not_used_as_depth(self):
        xy = np.random.default_rng(4).uniform(30, 180, (1, 21, 2)).astype(np.float32)
        a, points = encode_predictions(xy, np.ones((1, 21)) * .5, 320, 240)
        b, _ = encode_predictions(xy, np.ones((1, 21)) * .9, 320, 240)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a[:, -1].sum(), 1)
        np.testing.assert_array_equal(points[..., 2], np.zeros((2, 21)))
        np.testing.assert_array_equal(a[..., 2:63:3], np.zeros((2, 21)))

    def test_palm_failure_and_wrong_joint_count_are_rejected(self):
        xy = np.random.default_rng(5).uniform(30, 180, (1, 21, 2))
        scores = np.ones((1, 21));scores[0, 9] = .1
        features, _ = encode_predictions(xy, scores, 320, 240)
        self.assertEqual(features[:, -1].sum(), 0)
        with self.assertRaises(ValueError):encode_predictions(xy[:, :17], scores[:, :17], 320, 240)

    def test_matched_2d_cache_drops_depth_and_preserves_source(self):
        with TemporaryDirectory() as folder:
            root = Path(folder);source = root / "source";source.mkdir()
            manifest = root / "clips.jsonl";manifest.write_text("fixture manifest")
            points = np.random.default_rng(6).uniform(.1, .8, (1, 2, 21, 3)).astype(np.float32)
            features = np.stack([[encode_hand(p, 320, 240) for p in points[0]]])
            np.savez_compressed(source / "landmarks.npz", features=features, points=points,
                                sizes=np.array([[320, 240]]), videos=np.array(["1CM1_1_R_#1"]), frames=np.array([1]))
            pipeline = {"manifest_sha256": sha256(manifest)}
            metadata = {"status": "complete", "audit_only": False, "frames": 1, "pipeline": pipeline,
                        "pipeline_sha256": fingerprint(pipeline), "data_sha256": sha256(source / "landmarks.npz")}
            (source / "landmark_manifest.json").write_text(json.dumps(metadata))
            build(Namespace(source=source, manifest=manifest, output=root / "output"))
            _, data, _ = load_cache(root / "output", sha256(manifest))
            np.testing.assert_array_equal(data["points"][..., 2], np.zeros((1, 2, 21)))
            self.assertEqual(sha256(source / "landmarks.npz"), metadata["data_sha256"])
            data.close()


if __name__ == "__main__":unittest.main()
