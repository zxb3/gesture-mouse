import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "experiments/legacy_pipeline"))

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "experiments/mouse_data"))
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/mouse_data"))
from annotate_mouse import proposals
from ipn_data import sha256
from landmark_features import fingerprint
from mouse_pseudo import ClickRules, ClickTeacher, LABELS, causal_indices
from prepare_mouse_dataset import plan_sessions, prepare
from review_mouse import decisions, save_decision, review
from record_mouse import record
from train_mouse import load_dataset, make_model, train
from types import SimpleNamespace


class MouseDataTests(unittest.TestCase):
    @staticmethod
    def pose(index=170, middle=170):
        return {"index": index, "middle": middle, "wrist": [100, 100, 0], "scale": 40}

    def cycle(self, poses):
        teacher = ClickTeacher();events, phases = [], []
        values = [self.pose()] * 5 + poses
        for i, pose in enumerate(values):
            phase, event = teacher.update(i * .04, pose)
            phases.append(phase)
            if event:events.append(event)
        return teacher, events, phases

    def test_index_cycle_proposed_once_only_after_release(self):
        _, events, phases = self.cycle([self.pose(90)] * 4 + [self.pose()] * 3)
        self.assertEqual([row["suggested_label"] for row in events], ["left_click"])
        self.assertIn("index_down", phases)
        self.assertGreater(events[0]["end_seconds"], events[0]["start_seconds"])

    def test_two_finger_cycle_does_not_emit_spurious_left_prefix(self):
        _, events, _ = self.cycle([self.pose(90)] + [self.pose(90, 90)] * 4 + [self.pose(170, 90)] + [self.pose()] * 3)
        self.assertEqual([row["suggested_label"] for row in events], ["right_click"])

    def test_middle_first_is_allowed_only_within_sync_window(self):
        _, events, _ = self.cycle([self.pose(170, 90)] + [self.pose(90, 90)] * 4 + [self.pose()])
        self.assertEqual(events[0]["suggested_label"], "right_click")
        _, events, _ = self.cycle([self.pose(170, 90)] * 6 + [self.pose(90, 90)] * 4 + [self.pose()])
        self.assertEqual(events[0]["suggested_label"], "unlabeled")

    def test_middle_only_and_one_frame_twitch_are_not_click_labels(self):
        for values in ([self.pose(170, 90)] * 4, [self.pose(90)]):
            _, events, _ = self.cycle(values + [self.pose()])
            self.assertEqual(events[0]["suggested_label"], "unlabeled")

    def test_loss_gap_jump_and_video_end_abort_incomplete_cycles(self):
        teacher, events, _ = self.cycle([self.pose(90)] * 4 + [None])
        self.assertEqual(events[0]["reason"], "missing_or_ambiguous_hand")
        teacher, _, _ = self.cycle([self.pose(90)] * 4)
        _, event = teacher.update(1., self.pose())
        self.assertEqual(event["reason"], "timestamp_gap")
        teacher, _, _ = self.cycle([self.pose(90)] * 4)
        pose = self.pose();pose["wrist"] = [1000, 100, 0]
        _, event = teacher.update(.36, pose)
        self.assertEqual(event["reason"], "wrist_jump")
        teacher, _, _ = self.cycle([self.pose(90)] * 4)
        self.assertEqual(teacher.finish()["reason"], "incomplete_at_end")

    def test_hysteresis_does_not_split_a_cycle(self):
        _, events, _ = self.cycle([self.pose(90)] * 3 + [self.pose(130)] * 2 + [self.pose(90)] * 2 + [self.pose()])
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["suggested_label"], "left_click")

    def test_invalid_times_and_rules_are_rejected(self):
        teacher = ClickTeacher();teacher.update(0., self.pose())
        for value in (0., -.1, float("nan")):
            with self.assertRaises(ValueError):teacher.update(value, self.pose())
        with self.assertRaises(ValueError):ClickRules(bend=160, release=150)

    def test_recorder_preserves_raw_frames_and_actual_timing(self):
        with TemporaryDirectory() as directory:
            args = SimpleNamespace(person="me", session="s1", output=Path(directory), camera=0, split="train",
                                   width=64, height=48, fps=30., seconds=120.)
            with patch("record_mouse.cv2.VideoCapture") as capture, patch("record_mouse.cv2.imshow"), \
                 patch("record_mouse.cv2.destroyAllWindows"), patch("record_mouse.cv2.getWindowProperty", return_value=1), \
                 patch("record_mouse.cv2.waitKey", side_effect=[32, ord("2"), ord("q")]), \
                 patch("record_mouse.perf_counter", side_effect=[0., .001, .035, .071]), patch("builtins.print"):
                capture.return_value.isOpened.return_value = True
                capture.return_value.read.side_effect = lambda: (True, np.full((48, 64, 3), 128, np.uint8))
                record(args)
            folder = Path(directory) / "me/s1"
            metadata = json.loads((folder / "session.json").read_text())
            times = [json.loads(line) for line in (folder / "timestamps.jsonl").read_text().splitlines()]
            self.assertEqual(metadata["status"], "complete")
            self.assertEqual(len(times), 2)
            self.assertAlmostEqual(times[1]["seconds"] - times[0]["seconds"], .036)
            self.assertFalse(metadata["prompt_is_ground_truth"])
            capture = cv2.VideoCapture(str(folder / "video.avi"))
            ok, image = capture.read();capture.release()
            self.assertTrue(ok)
            self.assertTrue(np.all(image == 128), "Preview overlays must not be burned into raw training video")

    def test_unavailable_camera_does_not_create_a_fake_recording(self):
        with TemporaryDirectory() as directory:
            args = SimpleNamespace(person="me", session="s1", output=Path(directory), camera=0)
            with patch("record_mouse.cv2.VideoCapture") as capture, patch("record_mouse.cv2.destroyAllWindows"):
                capture.return_value.isOpened.return_value = False
                with self.assertRaisesRegex(OSError, "Camera unavailable"):record(args)
            self.assertFalse((Path(directory) / "me/s1").exists())

    def test_sampling_uses_fixed_time_no_future_and_left_padding(self):
        times = np.array([0., .07, .13, .21, .29, .44])
        indices = causal_indices(times, .4, count=5)
        self.assertEqual(indices.tolist(), [0, 1, 2, 4, 4])
        self.assertTrue(np.all(times[indices] <= np.arange(5) * .1 + 1e-8))
        self.assertEqual(causal_indices(times, .07, count=3).tolist(), [0, 0, 1])

    def test_ambiguous_windows_are_not_automatically_negative(self):
        times = np.arange(0, 3.3, .1)
        frames = [{"phase": "unknown"} for _ in times]
        candidates = proposals(times, frames, [], "video")
        self.assertTrue(candidates)
        self.assertTrue(all(row["suggested_label"] == "unlabeled" and row["review_status"] == "pending" for row in candidates))

    def session_fixture(self, root, name, split="train", person="p1", pixel_offset=0):
        folder = root / name;folder.mkdir()
        video = folder / "video.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
        for i in range(20):writer.write(np.full((48, 64, 3), i * 5 + pixel_offset, np.uint8))
        writer.release()
        times = [{"frame": i, "seconds": i / 10} for i in range(20)]
        (folder / "timestamps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in times))
        metadata = {"schema": "mouse-session-v1", "status": "complete", "person": person,
                    "session": name, "split": split, "video": "video.avi", "frames": 20,
                    "video_sha256": sha256(video), "timestamps_sha256": sha256(folder / "timestamps.jsonl")}
        (folder / "session.json").write_text(json.dumps(metadata))
        np.savez_compressed(folder / "teacher_points.npz", points=np.zeros((20, 2, 21, 3)), timestamps=np.arange(20) / 10)
        (folder / "teacher_frames.jsonl").write_text("{}\n" * 20)
        candidate = {"candidate_id": "c1", "start_seconds": 0., "end_seconds": 1.5, "suggested_label": "neutral",
                     "review_status": "pending", "reason": "stable_neutral"}
        (folder / "candidates.jsonl").write_text(json.dumps(candidate) + "\n")
        document = {"status": "complete", "session_sha256": sha256(folder / "session.json"), "pipeline": {},
                    "pipeline_sha256": fingerprint({}), "candidates": 1,
                    "points_sha256": sha256(folder / "teacher_points.npz"), "frames_sha256": sha256(folder / "teacher_frames.jsonl"),
                    "candidates_sha256": sha256(folder / "candidates.jsonl")}
        (folder / "annotation.json").write_text(json.dumps(document))
        return folder, candidate

    def test_unreviewed_data_is_refused_and_stale_reviews_are_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory);folder, candidate = self.session_fixture(root, "s1")
            with self.assertRaisesRegex(ValueError, "No manually accepted"):plan_sessions(root)
            save_decision(folder, candidate, "test-fixture-reviewer", "neutral")
            self.assertEqual(len(plan_sessions(root)), 1)
            changed = dict(candidate, end_seconds=1.6)
            with self.assertRaisesRegex(ValueError, "changed candidate"):decisions(folder, [changed])

    def test_review_key_correction_is_saved_with_reviewer_and_checksums(self):
        with TemporaryDirectory() as directory:
            folder, candidate = self.session_fixture(Path(directory), "s1")
            with patch("review_mouse.cv2.imshow"), patch("review_mouse.cv2.destroyAllWindows"), \
                 patch("review_mouse.cv2.waitKey", return_value=ord("2")), \
                 patch("review_mouse.cv2.getWindowProperty", return_value=1):
                review(SimpleNamespace(session=folder, redo=False, summary=False, reviewer="test-fixture-reviewer"))
            saved = decisions(folder, [candidate])["c1"]
            self.assertEqual(saved["label"], "left_click")
            self.assertTrue(saved["human_reviewed"])
            self.assertEqual(saved["annotation_sha256"], sha256(folder / "annotation.json"))

    def test_preparation_uses_student_features_and_pose_export_excludes_outer_val(self):
        with TemporaryDirectory() as directory:
            root = Path(directory);sessions = root / "sessions";sessions.mkdir()
            for number, split in enumerate(("train", "train", "val")):
                folder, original = self.session_fixture(sessions, f"s{number}", split, f"p{number}", number * 31)
                points = np.full((20, 2, 21, 3), .5, np.float32)
                points[:, :, :, 2] = 0
                points[:, 0, 0, :2] = [.5, .85]
                for a, x in ((5, .35), (9, .5), (17, .75)):
                    points[:, 0, a, :2] = [x, .55]
                    if a < 17:
                        points[:, 0, a + 1, :2] = [x, .35];points[:, 0, a + 2, :2] = [x, .15]
                np.savez_compressed(folder / "teacher_points.npz", points=points, timestamps=np.arange(20) / 10)
                (folder / "teacher_frames.jsonl").write_text('{"valid_single_hand": true}\n' * 20)
                candidates = [dict(original, candidate_id=f"c{i}") for i in range(4)]
                (folder / "candidates.jsonl").write_text("".join(json.dumps(row) + "\n" for row in candidates))
                doc = json.loads((folder / "annotation.json").read_text())
                doc.update(candidates=4, points_sha256=sha256(folder / "teacher_points.npz"),
                           frames_sha256=sha256(folder / "teacher_frames.jsonl"), candidates_sha256=sha256(folder / "candidates.jsonl"))
                (folder / "annotation.json").write_text(json.dumps(doc))
                for candidate, label in zip(candidates, LABELS):save_decision(folder, candidate, "synthetic-fixture-only", label)
            model_dir = Path(__file__).resolve().parents[1] / "models/yolo_pose_domain"
            with patch("demo_yolo_pose.YOLOPoseExtractor") as extractor:
                # A deliberately different feature tensor proves teacher coordinates are not action inputs.
                student = np.full((2, 72), 7, np.float32)
                extractor.return_value.process.return_value = (student, np.zeros((2, 21, 3)))
                with patch("builtins.print"):
                    prepare(SimpleNamespace(sessions=sessions, output=root / "dataset", split_unit="person", export_pose=True,
                                            model_dir=model_dir, pose_weights=None, device="cpu"))
            metadata, values, _, _ = load_dataset(root / "dataset")
            np.testing.assert_array_equal(values, np.full((12, 16, 2, 72), 7, np.float32))
            pose_rows = [json.loads(line) for line in (root / "dataset/pose/samples.jsonl").read_text().splitlines()]
            self.assertEqual({row["group"] for row in pose_rows}, {"p0", "p1"})
            self.assertEqual({row["inner_split"] for row in pose_rows}, {"train", "val"})
            self.assertFalse(metadata["pose_export"]["outer_action_val_used_for_pose"])

    def test_person_and_duplicate_video_leakage_are_rejected_test_is_not_opened(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name, split in (("s1", "train"), ("s2", "val")):
                folder, candidate = self.session_fixture(root, name, split)
                save_decision(folder, candidate, "test-fixture-reviewer", "neutral")
            with self.assertRaisesRegex(ValueError, "same person"):plan_sessions(root)
            with self.assertRaisesRegex(ValueError, "identical videos"):plan_sessions(root, "session")
            # TEST session intentionally has no video/annotations and must still be skipped.
            test_folder = root / "heldout";test_folder.mkdir()
            (test_folder / "session.json").write_text(json.dumps({"split": "test"}))
            (root / "s2/session.json").unlink()
            self.assertEqual(len(plan_sessions(root)), 1)

    def test_four_class_training_checkpoint_and_integrity(self):
        with TemporaryDirectory() as directory:
            root = Path(directory);rng = np.random.default_rng(42)
            values = rng.normal(size=(8, 16, 2, 72)).astype(np.float32);values[..., -1] = 1
            labels = np.tile(np.arange(4), 2);splits = np.array(["train"] * 4 + ["val"] * 4)
            np.savez_compressed(root / "clips.npz", features=values, targets=labels, splits=splits)
            rows = [{"label": LABELS[int(label)], "split": str(split), "group": str(split)} for label, split in zip(labels, splits)]
            (root / "clips.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
            metadata = {"schema": "reviewed-mouse-clips-v1", "status": "complete", "labels": list(LABELS),
                        "clips_sha256": sha256(root / "clips.npz"), "rows_sha256": sha256(root / "clips.jsonl"),
                        "pose_pipeline": {}, "pose_pipeline_sha256": fingerprint({}), "split_scope": "synthetic software test"}
            (root / "dataset.json").write_text(json.dumps(metadata))
            train(SimpleNamespace(data=root, output=root / "run", seed=42, dropout=.3, device="cpu", batch=4,
                                  lr=.0003, weight_decay=.002, epochs=1))
            saved = torch.load(root / "run/best.pt", weights_only=True)
            model = make_model(saved["config"]["dropout"]);model.load_state_dict(saved["model"])
            self.assertEqual(model(torch.from_numpy(values)).shape, (8, 4))
            self.assertFalse(saved["config"]["test_opened"])
            with (root / "clips.npz").open("ab") as stream:stream.write(b"tampered")
            with self.assertRaisesRegex(ValueError, "checksum"):load_dataset(root)


if __name__ == "__main__":unittest.main()
