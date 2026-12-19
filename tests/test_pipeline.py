import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "client"))
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "experiments/server"))

import base64
from collections import defaultdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from control import CLASSES, Detection, GestureMouse, HandTracker
from prepare import prepare, subject_split, yolo_box


def hand(gesture, x=0.5, y=0.5):
    return Detection(gesture, 0.95, (x - 0.05, y - 0.05, x + 0.05, y + 0.05))


class ControlTests(unittest.TestCase):
    def test_click_requires_move_and_cannot_repeat(self):
        controller = GestureMouse()
        self.assertTrue(all(controller.update(hand("ok")) is None for _ in range(10)))
        for _ in range(3):
            action = controller.update(hand("one"))
        self.assertEqual(action.kind, "move")
        actions = [controller.update(hand("ok")) for _ in range(20)]
        self.assertEqual([a.kind for a in actions if a], ["click"])
        for _ in range(3):
            controller.update(hand("one"))
        self.assertEqual(controller.update(hand("ok")), None)
        for _ in range(4):
            action = controller.update(hand("ok"))
        self.assertEqual(action.kind, "click")

    def test_pause_loss_and_idle_cancel_pending_click(self):
        for interrupt in (None, hand("palm"), hand("no_gesture"), hand("peace")):
            with self.subTest(interrupt=interrupt):
                controller = GestureMouse()
                for _ in range(3):
                    controller.update(hand("one"))
                self.assertIsNone(controller.update(interrupt))
                self.assertTrue(all(controller.update(hand("ok")) is None for _ in range(10)))

    def test_movement_confirmation_smoothing_and_scroll_direction(self):
        controller = GestureMouse(smoothing=0.5)
        self.assertIsNone(controller.update(hand("one")))
        self.assertIsNone(controller.update(hand("one")))
        self.assertEqual(controller.update(hand("one")).position, (0.5, 0.5))
        moved = controller.update(hand("one", x=1.0))
        self.assertEqual(moved.position, (0.75, 0.5))
        for _ in range(3):
            controller.update(hand("peace"))
        action = controller.update(hand("peace", y=0.2))
        self.assertEqual(action.kind, "scroll")
        self.assertGreater(action.steps, 0)
        self.assertLessEqual(action.steps, 3)

    def test_tracker_rejects_distant_hand_then_reacquires(self):
        tracker = HandTracker(missing_limit=2)
        self.assertIsNotNone(tracker.update([hand("one", x=0.2)]))
        self.assertIsNone(tracker.update([hand("one", x=0.9)]))
        self.assertIsNone(tracker.update([hand("one", x=0.9)]))
        self.assertIsNotNone(tracker.update([hand("one", x=0.9)]))


class PreparationTests(unittest.TestCase):
    def fixture(self, root):
        subjects = {}
        for number in range(1000):
            subject = f"person-{number}"
            subjects.setdefault(subject_split(subject, 42), subject)
        self.assertEqual(set(subjects), {"train", "val", "test"})
        images = root / "images"
        images.mkdir()
        records = {}
        png = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jG3sAAAAASUVORK5CYII=")
        for split, subject in subjects.items():
            for label in CLASSES:
                image_id = f"{split}-{label}"
                (images / f"{image_id}.png").write_bytes(png)
                records[image_id] = {"user_id": subject, "labels": ["fist" if label == "no_gesture" else label],
                                     "bboxes": [[0.1, 0.2, 0.4, 0.6]]}
        annotations = root / "annotations.json"
        annotations.write_text(json.dumps(records), encoding="utf-8")
        return images, annotations

    def check_output(self, output):
        summary = json.loads((output / "dataset_summary.json").read_text())
        self.assertTrue(summary["subject_disjoint"])
        manifest = [json.loads(line) for line in (output / "manifest.jsonl").read_text().splitlines()]
        self.assertEqual(len(manifest), 15)
        subjects = defaultdict(set)
        for row in manifest:
            subjects[row["split"]].add(row["subject"])
            label = output / "labels" / row["split"] / (Path(row["image"]).stem + ".txt")
            values = label.read_text().split()
            self.assertEqual(int(values[0]), CLASSES.index(row["primary_gesture"]))
            self.assertTrue(all(0 <= float(value) <= 1 for value in values[1:]))
        self.assertFalse(subjects["train"] & subjects["val"])
        self.assertFalse(subjects["train"] & subjects["test"])
        self.assertFalse(subjects["val"] & subjects["test"])
        return manifest

    def test_directory_and_zip_produce_identical_reproducible_splits(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            images, annotations = self.fixture(root)
            limits = dict(train=2, val=2, test=2)
            out_a = root / "from_directory"
            prepare([(images, annotations)], out_a, limits, 42)
            archive = root / "sample.zip"
            with ZipFile(archive, "w") as zipped:
                zipped.write(annotations, "sample/ann_train_val/gestures.json")
                for image in sorted(images.iterdir()):
                    zipped.write(image, f"sample/hagrid/{image.name}")
            out_b = root / "from_archive"
            prepare([], out_b, limits, 42, [archive])
            self.assertEqual(self.check_output(out_a), self.check_output(out_b))
            with self.assertRaises(FileExistsError):
                prepare([], out_b, limits, 42, [archive])

    def test_invalid_boxes_fail_and_partial_dataset_is_not_published(self):
        for box in ([0.2, 0.2, -0.1, 0.1], [0, 0, float("nan"), 0.5], [2, 0, 0.1, 0.2]):
            with self.assertRaises(ValueError):
                yolo_box(box)
        for actual, expected in zip(yolo_box([-0.1, 0, 0.3, 0.4]), (0.1, 0.2, 0.2, 0.4)):
            self.assertAlmostEqual(actual, expected)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            images, annotations = self.fixture(root)
            records = json.loads(annotations.read_text())
            next(iter(records.values()))["user_id"] = ""
            annotations.write_text(json.dumps(records))
            output = root / "invalid"
            with self.assertRaisesRegex(ValueError, "Missing user_id"):
                prepare([(images, annotations)], output, dict(train=1, val=1, test=1), 42)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
