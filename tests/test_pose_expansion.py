import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "experiments/legacy_pipeline"))

import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from expand_ipn_pose import plan, sample_rows
from export_expanded_pose import export, gallery, hand_annotation
from ipn_data import LABELS, MEANINGS, sha256
from landmark_features import fingerprint


class PoseExpansionTests(unittest.TestCase):
    def test_sampling_excludes_outer_heldout_keeps_original_frames_and_click_density(self):
        rows = [{"split": split, "label": label, "frame_indices": [1, 33, 100], "start": 1, "end": 100}
                for split, label in (("train", "G01"), ("train", "G03"), ("val", "G01"), ("test", "G02"))]
        result = sample_rows(rows)
        self.assertEqual(len(result), 2)
        self.assertGreater(len(result[0]["frame_indices"]), len(result[1]["frame_indices"]))
        for row in result:
            self.assertTrue({1, 33, 100} <= set(row["frame_indices"]))
            self.assertEqual(row["frame_indices"], sorted(set(row["frame_indices"])))
            self.assertTrue(all(1 <= value <= 100 for value in row["frame_indices"]))

    @staticmethod
    def points():
        points = np.random.default_rng(42).uniform(.3, .7, (21, 3)).astype(np.float32)
        points[:, 2] = -.1
        return points

    def test_yolo_labels_use_visibility_instead_of_depth_and_reject_invalid_geometry(self):
        points = self.points();points[8, 0] = 1.1
        annotation, reason = hand_annotation(points, 1, 320, 240)
        self.assertIsNone(reason)
        values = np.asarray([float(value) for value in annotation["line"].split()])
        self.assertEqual(len(values), 68)
        joints = values[5:].reshape(21, 3)
        self.assertTrue(set(joints[:, 2]) <= {0, 2})
        self.assertEqual(joints[8, 2], 0)
        self.assertTrue(np.all((joints[:, :2] >= 0) & (joints[:, :2] <= 1)))
        points[:5, 0] = 2
        self.assertEqual(hand_annotation(points, 1, 320, 240)[1], "fewer_than_17_in_bounds")
        self.assertEqual(hand_annotation(self.points(), 0, 320, 240)[1], "not_observed")

    def test_plan_retains_inner_group_split_without_reading_heldout_images(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for group, split in ((1, "train"), (2, "train"), (3, "val"), (4, "test")):
                rows.append({"video": f"1CM1_{group}_R_#{group}", "group": f"1CM1_{group}", "split": split,
                             "label": "G01", "label_id": 3, "start": 1, "end": 9,
                             "frame_indices": [1, 9], "segment_id": group})
            manifest = root / "clips.jsonl"
            manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
            cache = root / "cache";cache.mkdir()
            np.savez_compressed(cache / "landmarks.npz", videos=np.array([r["video"] for r in rows[:2]]),
                frames=np.array([1, 1]), features=np.zeros((2, 2, 72)), points=np.zeros((2, 2, 21, 3)), sizes=np.array([[320, 240]] * 2))
            pipeline = {"manifest_sha256": sha256(manifest)}
            metadata = {"status": "complete", "audit_only": False, "frames": 2, "pipeline": pipeline,
                        "pipeline_sha256": fingerprint(pipeline), "data_sha256": sha256(cache / "landmarks.npz")}
            (cache / "landmark_manifest.json").write_text(json.dumps(metadata))
            audit = root / "audit.json"
            audit.write_text(json.dumps({"pose_train_groups": ["1CM1_1"], "pose_val_groups": ["1CM1_2"]}))
            result = plan(SimpleNamespace(output=root / "expanded", manifest=manifest, cache=cache, baseline_audit=audit))
            self.assertFalse(result["test_images_opened"])
            self.assertFalse(result["outer_action_val_images_opened"])
            requested = [json.loads(line) for line in (root / "expanded/requested_frames.jsonl").read_text().splitlines()]
            self.assertEqual({r["group"] for r in requested}, {"1CM1_1", "1CM1_2"})
            self.assertEqual({r["pose_split"] for r in requested if r["group"] == "1CM1_2"}, {"val"})

    def test_offline_gallery_has_valid_javascript_and_escaped_hash_filenames(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            sample = {"sample_id": "video_#1", "pose_split": "train", "action_label": "G01",
                      "action_meaning": "left_click", "group": "p1", "frame": 1, "prediction_origin": "new",
                      "review_flags": [], "image": "images/train/video_#1.jpg", "label_file": "labels/train/video_#1.txt", "hands": []}
            gallery(root, [sample])
            html = (root / "index.html").read_text(encoding="utf-8")
            self.assertIn("video_%231.jpg", html)
            self.assertNotIn("fetch(", html)
            if shutil.which("node"):
                script = root / "gallery.js";script.write_text(html.split("<script>")[1].split("</script>")[0], encoding="utf-8")
                result = subprocess.run(["node", "--check", str(script)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_export_checks_cache_and_creates_complete_browsable_yolo_pairs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory);dataset = root / "expanded";dataset.mkdir()
            frames = root / "frames";rows, point_values = [], []
            for split, person, count in (("train", 1, 3), ("val", 2, 1)):
                video = f"1CM1_{person}_R_#{person}";(frames / video).mkdir(parents=True)
                for label_index, label in enumerate(LABELS):
                    for offset in range(count):
                        frame = label_index * 10 + offset + 1
                        image = np.full((240, 320, 3), (label_index * 4 + offset + person) * 3, np.uint8)
                        image[:, :, 0] = 20 * person
                        cv2.imwrite(str(frames / video / f"{video}_{frame:06d}.jpg"), image)
                        rows.append({"video": video, "frame": frame, "group": f"1CM1_{person}", "pose_split": split,
                                     "outer_action_split": "train", "action_label": label, "action_meaning": MEANINGS[label_index],
                                     "segment_id": label_index * 2 + person, "prediction_origin": "new"})
                        point_values.append(np.stack([self.points(), np.zeros((21, 3))]))
            (dataset / "requested_frames.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            plan_data = {"requested_frames_sha256": sha256(dataset / "requested_frames.jsonl"),
                         "pose_train_groups": ["1CM1_1"], "pose_val_groups": ["1CM1_2"]}
            (dataset / "plan.json").write_text(json.dumps(plan_data))
            cache = dataset / "teacher_cache";cache.mkdir()
            features = np.zeros((len(rows), 2, 72));features[:, 0, -1] = 1
            np.savez_compressed(cache / "landmarks.npz", points=np.stack(point_values), features=features,
                sizes=np.array([[320, 240]] * len(rows)), videos=np.array([r["video"] for r in rows]), frames=np.array([r["frame"] for r in rows]))
            (cache / "metadata.json").write_text(json.dumps({"data_sha256": sha256(cache / "landmarks.npz"),
                                                            "new_frames": len(rows), "reused_frames": 0}))
            audit = root / "baseline.json";audit.write_text(json.dumps({"selected_frames": {"train": [], "val": []}}))
            with patch("builtins.print"):
                export(SimpleNamespace(dataset=dataset, frames=frames, baseline_audit=audit))
            result = json.loads((dataset / "dataset_audit.json").read_text())
            self.assertEqual(result["exported_images"], len(rows))
            self.assertFalse(result["model_training_started"])
            self.assertTrue((dataset / "preview/index.html").is_file())
            for split in ("train", "val"):
                images = {p.stem for p in (dataset / "images" / split).glob("*.jpg")}
                labels = {p.stem for p in (dataset / "labels" / split).glob("*.txt")}
                self.assertEqual(images, labels)


if __name__ == "__main__":unittest.main()
