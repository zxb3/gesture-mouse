import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "experiments/legacy_pipeline"))

_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[1] / "experiments/pose"))
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/pose"))
from ipn_data import LABELS, sha256
from landmark_features import fingerprint
from prepare_hand_pose import validate_label
from prepare_pose_domain import hand_label, prepare


class DomainPoseTests(unittest.TestCase):
    def test_pseudo_label_visibility_does_not_use_estimated_depth(self):
        points = np.random.default_rng(1).uniform(.2, .7, (21, 3))
        points[-1, 0] = 1.2
        line = hand_label(points, True)
        self.assertIsNotNone(line)
        parsed = validate_label(line)[0]
        self.assertEqual(parsed[-1], 0.)
        changed = points.copy();changed[:, 2] += 50
        self.assertEqual(line, hand_label(changed, True))
        self.assertIsNone(hand_label(points, False))

    def test_outer_validation_people_never_enter_pose_adaptation(self):
        with TemporaryDirectory() as folder:
            root = Path(folder);frames_root = root / "frames";cache = root / "cache";cache.mkdir()
            rows, videos, indices = [], [], []
            for group in range(1, 6):
                video = f"1CM1_{group}_R_#{group}"
                (frames_root / video).mkdir(parents=True)
                for label_id, label in enumerate(LABELS):
                    for clip in range(3):
                        start = label_id * 9 + clip * 3 + 1
                        sequence = [start] * 5 + [start + 1] * 5 + [start + 2] * 6
                        rows.append({"video": video, "group": f"1CM1_{group}", "split": "val" if group == 5 else "train",
                                     "label": label, "label_id": label_id, "frame_indices": sequence})
                        for index in range(start, start + 3):
                            videos.append(video);indices.append(index)
                            Image.new("RGB", (24, 24), "red").save(frames_root / video / f"{video}_{index:06d}.jpg")
            manifest = root / "clips.jsonl";manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
            points = np.zeros((len(indices), 2, 21, 3), np.float32)
            points[:, 0] = np.random.default_rng(2).uniform(.2, .7, (21, 3))
            features = np.zeros((len(indices), 2, 72), np.float32);features[:, 0, -1] = 1
            np.savez_compressed(cache / "landmarks.npz", points=points, features=features,
                                videos=np.asarray(videos), frames=np.asarray(indices))
            pipeline = {"manifest_sha256": sha256(manifest)}
            metadata = {"status": "complete", "audit_only": False, "frames": len(indices), "pipeline": pipeline,
                        "pipeline_sha256": fingerprint(pipeline), "data_sha256": sha256(cache / "landmarks.npz")}
            (cache / "landmark_manifest.json").write_text(json.dumps(metadata))
            public = root / "public.txt";public.write_text(str(frames_root / videos[0] / f"{videos[0]}_000001.jpg") + "\n")
            output = root / "domain"
            prepare(Namespace(manifest=manifest, cache=cache, frames=frames_root, public_list=public, output=output))
            audit = json.loads((output / "domain_audit.json").read_text())
            self.assertFalse(audit["outer_action_validation_used_for_pose_training_or_selection"])
            self.assertFalse(set(audit["pose_train_groups"]) & set(audit["pose_val_groups"]))
            self.assertNotIn("1CM1_5", audit["pose_train_groups"] + audit["pose_val_groups"])
            self.assertTrue(all(not row["video"].startswith("1CM1_5_") for rows in audit["selected_frames"].values() for row in rows))


if __name__ == "__main__":unittest.main()
