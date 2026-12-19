import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "experiments/legacy_pipeline"))

import csv
import io
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch_ipn import extract_sampled
from ipn_data import LABELS, assign_splits, build, frame_indices, participant_group, read_segments


class IPNTests(unittest.TestCase):
    def fixture(self, root):
        metadata, annotations = root / "metadata.csv", root / "annotations.csv"
        videos = []
        for group in range(1, 5):
            for session in range(1, 3):
                videos.append((f"1CM1_{group}_R_#{group * 10 + session}", group))
        with metadata.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("Video Name", "Frames", "Set"))
            for video, group in videos:
                writer.writerow((video, 11, "test" if group == 4 else "train"))
        with annotations.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("video", "label", "id", "t_start", "t_end", "frames"))
            for video, _ in videos:
                writer.writerow((video, "G01", 4, 1, 5, 5))
                writer.writerow((video, "G02", 5, 6, 10, 5))
        return metadata, annotations

    def test_group_split_and_unlabelled_tail_are_preserved(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            metadata, annotations = self.fixture(root)
            report = build(annotations, metadata, root / "out", length=4)
            self.assertEqual(report["segments"], 16)
            self.assertEqual(report["unannotated_frames"], 8)
            self.assertFalse(report["rgb_frames_verified"])
            rows = [json.loads(x) for x in (root / "out/clips.jsonl").read_text().splitlines()]
            groups = {}
            for row in rows:
                groups.setdefault(row["group"], set()).add(row["split"])
                self.assertLessEqual(max(row["frame_indices"]), 10)
            self.assertTrue(all(len(splits) == 1 for splits in groups.values()))
            self.assertEqual(groups["1CM1_4"], {"test"})
            with self.assertRaises(FileExistsError):
                build(annotations, metadata, root / "out")

    def test_official_group_overlap_and_unsafe_ids_are_rejected(self):
        info = {"a": {"group": "same", "official_split": "train"},
                "b": {"group": "same", "official_split": "test"}}
        with self.assertRaises(ValueError):
            assign_splits(info)
        for name in ("../../escape", "1_R", "../1CM1_1_R_#1"):
            with self.assertRaises(ValueError):
                participant_group(name)
        self.assertNotEqual(participant_group("1CM1_1_R_#1"), participant_group("1CM42_1_R_#2"))

    def test_sampling_is_inclusive_and_double_clicks_remain_distinct(self):
        self.assertEqual(frame_indices(1, 4, 4), [1, 2, 3, 4])
        self.assertEqual(frame_indices(1, 1, 4), [1] * 4)
        self.assertEqual(len(set(LABELS)), 14)
        self.assertNotEqual(LABELS.index("G01"), LABELS.index("G08"))
        self.assertNotEqual(LABELS.index("G02"), LABELS.index("G09"))

    def test_frame_check_cannot_mark_missing_rgb_ready(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            metadata, annotations = self.fixture(root)
            with self.assertRaises(FileNotFoundError):
                build(annotations, metadata, root / "out", frames=root / "absent")
            self.assertFalse((root / "out").exists())

    def test_overlapping_intervals_are_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.csv"
            path.write_text("video,label,id,t_start,t_end,frames\n1CM1_1_R_#1,G01,4,1,5,5\n"
                            "1CM1_1_R_#1,G02,5,5,9,5\n")
            with self.assertRaises(ValueError):
                read_segments(path, {"1CM1_1_R_#1": {"frames": 10, "group": "1CM1_1"}})

    def test_sample_extraction_rejects_archive_path_traversal(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "clips.jsonl"
            manifest.write_text(json.dumps({"video": "1CM1_1_R_#1", "frame_indices": [1]}) + "\n")
            archive = root / "bad.tgz"
            with tarfile.open(archive, "w:gz") as tar:
                entry = tarfile.TarInfo("../outside.jpg")
                entry.size = 1
                tar.addfile(entry, io.BytesIO(b"x"))
            with self.assertRaises(ValueError):
                extract_sampled(archive, manifest, root / "frames")
            self.assertFalse((root / "outside.jpg").exists())

    def test_inventory_excludes_non_images_and_exposes_missing_tail(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = "1CM1_1_R_#1"
            manifest = root / "clips.jsonl"
            manifest.write_text(json.dumps({"video": video, "frame_indices": [1, 3]}) + "\n")
            archive = root / "frames01.tgz"
            with tarfile.open(archive, "w:gz") as tar:
                for name in (f"{video}_000001.jpg", f"{video}_000002.jpg", "desktop.ini"):
                    entry = tarfile.TarInfo(f"frames/{video}/{name}")
                    entry.size = 1
                    tar.addfile(entry, io.BytesIO(b"x"))
            self.assertEqual(extract_sampled(archive, manifest, root / "frames"), 1)
            info = json.loads((root / "frames01.inventory.json").read_text())["videos"][video]
            self.assertEqual(info["jpeg_frames"], 2)
            self.assertTrue(info["contiguous"])
            self.assertFalse((root / "frames" / video / "desktop.ini").exists())

    def test_inventory_reconciliation_does_not_invent_unlabelled_images(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            metadata, annotations = self.fixture(root)
            inventory = root / "inventory"
            inventory.mkdir()
            with metadata.open() as stream:
                videos = {row["Video Name"]: {"jpeg_frames": 10, "first_index": 1, "last_index": 10,
                                              "contiguous": True}
                          for row in csv.DictReader(stream)}
            (inventory / "frames01.inventory.json").write_text(json.dumps({"videos": videos}))
            report = build(annotations, metadata, root / "out", inventory=inventory)
            self.assertEqual(report["source_unannotated_frames"], 8)
            self.assertEqual(report["unannotated_frames"], 0)
            self.assertEqual(report["actual_jpeg_frames"], 80)


if __name__ == "__main__":
    unittest.main()
