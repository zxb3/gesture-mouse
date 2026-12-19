"""Label-independent, mirrorable features for up to two observed hands."""
import hashlib
import json
from pathlib import Path

import numpy as np

from ipn_data import LABELS, participant_group, sha256

FEATURES = 72  # 63 wrist-relative coordinates, 5 joint cosines, cx/cy/log-scale/mask.


def encode_hand(points, width, height):
    points = np.asarray(points, dtype=np.float32)
    if points.shape != (21, 3) or not np.isfinite(points).all() or min(width, height) <= 0:
        raise ValueError("Expected 21 finite normalized xyz landmarks and positive image size")
    metric = points * np.asarray([width, height, width], dtype=np.float32)
    scale = max(np.linalg.norm(metric[9] - metric[0]), np.linalg.norm(metric[17] - metric[5]))
    if scale < 4:
        return np.zeros(FEATURES, dtype=np.float32)
    local = (metric - metric[0]) / scale
    angles = []
    for a, b, c in ((1, 2, 3), (5, 6, 7), (9, 10, 11), (13, 14, 15), (17, 18, 19)):
        u, v = metric[a] - metric[b], metric[c] - metric[b]
        denominator = np.linalg.norm(u) * np.linalg.norm(v)
        if denominator < 1e-6:
            return np.zeros(FEATURES, dtype=np.float32)
        angles.append(float(np.clip(np.dot(u, v) / denominator, -1, 1)))
    center = points[[0, 5, 9, 13, 17], :2].mean(axis=0)
    global_features = [2 * center[0] - 1, 2 * center[1] - 1,
                       np.log(scale / max(width, height)), 1.]
    return np.concatenate((local.reshape(-1), angles, global_features)).astype(np.float32)


def mirror_features(features):
    result = np.array(features, copy=True)
    result[..., :63:3] *= -1  # Relative x of each joint.
    result[..., 68] *= -1  # Global center x; angles and depth stay unchanged.
    return result


def read_manifest(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    groups = {}
    for row in rows:
        if row["group"] != participant_group(row["video"]):
            raise ValueError("Participant group mismatch")
        if groups.setdefault(row["group"], row["split"]) != row["split"]:
            raise ValueError("Participant group crosses dataset partitions")
        if LABELS[row["label_id"]] != row["label"]:
            raise ValueError("Label order mismatch")
    return rows


def fingerprint(pipeline):
    return hashlib.sha256(json.dumps(pipeline, sort_keys=True).encode()).hexdigest()


def load_cache(folder, manifest_sha, expected_pipeline=None, allow_audit=False):
    folder = Path(folder)
    metadata = json.loads((folder / "landmark_manifest.json").read_text())
    pipeline = metadata["pipeline"]
    if metadata["status"] != "complete" or (metadata["audit_only"] and not allow_audit):
        raise ValueError("Require completed, non-audit landmark cache")
    if pipeline["manifest_sha256"] != manifest_sha or fingerprint(pipeline) != metadata["pipeline_sha256"]:
        raise ValueError("Landmark cache manifest or pipeline fingerprint mismatch")
    if expected_pipeline and expected_pipeline != metadata["pipeline_sha256"]:
        raise ValueError("Landmark preprocessing differs from checkpoint")
    if sha256(folder / "landmarks.npz") != metadata["data_sha256"]:
        raise ValueError("Landmark cache checksum mismatch")
    data = np.load(folder / "landmarks.npz", allow_pickle=False)
    features = data["features"]
    if features.shape != (metadata["frames"], 2, FEATURES) or not np.isfinite(features).all():
        raise ValueError("Invalid landmark feature tensor")
    keys = list(zip(data["videos"].tolist(), data["frames"].tolist()))
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate frame keys in landmark cache")
    return metadata, data, {key: index for index, key in enumerate(keys)}
