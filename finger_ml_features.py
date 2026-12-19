"""Hand-engineered finger geometry features shared by training and live preview."""
from collections import deque

import numpy as np

CLASSES = ["neutral", "left_click", "right_click", "other"]
CHAINS = {"thumb": (1, 2, 3, 4), "index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
          "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}
FRAME_FEATURES = 32
TEMPORAL_FEATURES = FRAME_FEATURES * 3 + 6
DELTA_INDEX = [4, 8, 7, 11, 20, 21]  # index/middle PIP angle, curl, and their differences
WINDOW = 10


def _angle_cos(a, b, c):
    u, v = a - b, c - b
    den = np.linalg.norm(u) * np.linalg.norm(v)
    if den < 1e-6:
        return np.nan
    return float(np.clip(np.dot(u, v) / den, -1, 1))


def frame_features(hand, width, height):
    """Engineered per-frame geometry from normalized MediaPipe landmarks (21, 3)."""
    m = np.asarray(hand, np.float64) * np.array([width, height, width], np.float64)
    scale = max(np.linalg.norm(m[9] - m[0]), np.linalg.norm(m[17] - m[5]), 1e-3)
    feats = []
    curls, pips = {}, {}
    for name, (mcp, pip, dip, tip) in CHAINS.items():
        a_pip = np.degrees(np.arccos(np.clip(_angle_cos(m[mcp], m[pip], m[dip]), -1, 1)))
        a_dip = np.degrees(np.arccos(np.clip(_angle_cos(m[pip], m[dip], m[tip]), -1, 1)))
        seg = sum(np.linalg.norm(m[b] - m[a]) for a, b in ((mcp, pip), (pip, dip), (dip, tip)))
        curl = np.linalg.norm(m[tip] - m[mcp]) / max(seg, 1e-6)
        feats += [a_pip, a_dip, curl, np.linalg.norm(m[tip] - m[mcp]) / scale]
        curls[name] = curl
        pips[name] = a_pip
    feats += [pips["index"] - pips["middle"], curls["index"] - curls["middle"],
              pips["middle"] - pips["ring"], curls["middle"] - curls["ring"],
              pips["ring"] - pips["pinky"], curls["ring"] - curls["pinky"]]
    axis = m[9, :2] - m[0, :2]
    feats += [float(np.degrees(np.arctan2(axis[1], axis[0]))),
              float(m[0, 0] / width), float(m[0, 1] / height), float(scale / max(width, height)),
              float(m[9, 0] / width), float(m[9, 1] / height)]
    return np.nan_to_num(np.asarray(feats, np.float32), nan=0.0)


def finger_angles_deg(hand, width, height):
    """Index and middle PIP angles in degrees, matching demo_angle_rules.finger_angles."""
    metric = np.asarray(hand, np.float32) * np.asarray([width, height, width], np.float32)
    out = []
    for a, b, c in ((5, 6, 7), (9, 10, 11)):
        u, v = metric[a] - metric[b], metric[c] - metric[b]
        d = np.linalg.norm(u) * np.linalg.norm(v)
        out.append(float(np.degrees(np.arccos(np.clip(np.dot(u, v) / d, -1, 1)))) if d > 1e-6 else 0.0)
    return out


def temporal_features(base):
    """Offline causal temporal summary exactly matching TemporalFeatureBuffer."""
    base = np.asarray(base, np.float32)
    n, d = base.shape
    out = np.zeros((n, d * 3 + len(DELTA_INDEX)), np.float32)
    for i in range(n):
        lo = max(0, i - WINDOW + 1)
        window = base[lo:i + 1]
        out[i, :d] = base[i]
        out[i, d:2 * d] = window.mean(axis=0)
        out[i, 2 * d:3 * d] = window.std(axis=0)
        out[i, 3 * d:] = base[i, DELTA_INDEX] - base[lo, DELTA_INDEX]
    return out


class TemporalFeatureBuffer:
    """Live equivalent of temporal_features over a rolling causal window."""

    def __init__(self, window=WINDOW):
        self.frames = deque(maxlen=window)

    def reset(self):
        self.frames.clear()

    def push(self, hand, width, height):
        base = (np.zeros(FRAME_FEATURES, np.float32) if hand is None or np.abs(hand).sum() == 0
                else frame_features(hand, width, height))
        self.frames.append(base)
        window = np.stack(self.frames)
        out = np.zeros(TEMPORAL_FEATURES, np.float32)
        out[:FRAME_FEATURES] = base
        out[FRAME_FEATURES:2 * FRAME_FEATURES] = window.mean(axis=0)
        out[2 * FRAME_FEATURES:3 * FRAME_FEATURES] = window.std(axis=0)
        out[3 * FRAME_FEATURES:] = base[DELTA_INDEX] - window[0, DELTA_INDEX]
        return out


class FingerStateTCN:
    """Tiny causal TCN over per-frame finger geometry features -> action logits."""

    @staticmethod
    def build(in_features=FRAME_FEATURES, hidden=48, classes=4):
        import torch
        from torch import nn
        from torch.nn import functional as F

        class CausalConv(nn.Module):
            def __init__(self, c_in, c_out, kernel=3, dilation=1, dropout=0.1):
                super().__init__()
                self.pad = (kernel - 1) * dilation
                self.conv = nn.Conv1d(c_in, c_out, kernel, dilation=dilation)
                self.drop = nn.Dropout(dropout)

            def forward(self, x):
                x = F.pad(x, (self.pad, 0))
                return self.drop(torch.relu(self.conv(x)))

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = nn.Sequential(
                    CausalConv(in_features, hidden, 3, 1),
                    CausalConv(hidden, hidden, 3, 2),
                    CausalConv(hidden, hidden, 3, 4),
                )
                self.head = nn.Linear(hidden, classes)

            def forward(self, x):
                # x: (B, T, F) -> causal conv expects (B, C, T)
                y = self.blocks(x.transpose(1, 2))
                return self.head(y[:, :, -1])

        return Model()
