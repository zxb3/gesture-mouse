"""YOLO hand-pose adapter: third output is confidence, never geometric depth."""
import numpy as np

from landmark_features import encode_hand


def encode_predictions(xy, confidence, width, height, palm_confidence=.25):
    xy, confidence = np.asarray(xy), np.asarray(confidence)
    if min(width, height) <= 0:raise ValueError("Positive source image size required")
    if xy.shape != (len(xy), 21, 2) or confidence.shape != (len(xy), 21):
        raise ValueError("Expected N,21,2 coordinates and N,21 confidence")
    features = np.zeros((2, 72), np.float32)
    points = np.zeros((2, 21, 3), np.float32)
    valid = []
    for hand, score in zip(xy, confidence):
        if not np.isfinite(hand).all() or not np.isfinite(score).all():continue
        if min(score[[0, 5, 9, 17]]) < palm_confidence:continue
        predicted = np.zeros((21, 3), np.float32)
        predicted[:, :2] = hand / np.asarray([width, height])
        encoded = encode_hand(predicted, width, height)
        if encoded[-1]:valid.append((predicted, encoded))
    # Input comes from score-sorted detections; retain up to two before canonical ordering.
    valid = sorted(valid[:2], key=lambda item: item[0][0, 0])
    for slot, (predicted, encoded) in enumerate(valid):points[slot], features[slot] = predicted, encoded
    return features, points
