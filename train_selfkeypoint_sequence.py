"""Train a small causal TCN mapping self-keypoint finger geometry sequences to mouse actions."""
import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import cv2
import joblib
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from finger_ml_features import CLASSES, FRAME_FEATURES, FingerStateTCN, frame_features
from preview_hand_keypoints import load_model, predict_refined




def finger_action_labels(points, rows, width, height):
    """New gesture rule: right_click=fist (all four fingers bent), other=index+middle bent."""
    bent = [False, False, False, False]
    labels = np.full(len(points), -1, np.int64)
    for index in range(len(points)):
        hand = points[index, 0]
        if (np.abs(hand).sum() == 0 or not rows[index].get("valid_single_hand", False)):
            bent = [False, False, False, False]
            continue
        metric = np.asarray(hand, np.float64) * np.array([width, height, width], np.float64)
        angles = []
        for a, b, c in ((5, 6, 7), (9, 10, 11), (13, 14, 15), (17, 18, 19)):
            u, v = metric[a] - metric[b], metric[c] - metric[b]
            den = np.linalg.norm(u) * np.linalg.norm(v)
            if den < 1e-6:
                angles = None
                break
            angles.append(float(np.degrees(np.arccos(np.clip(np.dot(u, v) / den, -1, 1)))))
        if angles is None:
            bent = [False, False, False, False]
            continue
        for finger in range(4):
            if angles[finger] <= 110.0:
                bent[finger] = True
            elif angles[finger] >= 150.0:
                bent[finger] = False
        ib, mb, rb, pb = bent
        if ib and mb and rb and pb:
            labels[index] = CLASSES.index("right_click")  # fist
        elif ib and mb:
            labels[index] = CLASSES.index("other")  # two-finger bend
        elif ib and not mb:
            labels[index] = CLASSES.index("left_click")
        elif not ib and not mb:
            labels[index] = CLASSES.index("neutral")
    return labels


def round_sequence(folder, model, stride, refine_factor, alpha0, gain, fast_px):
    meta = json.loads((folder / "session.json").read_text())
    width, height = meta["width"], meta["height"]
    rows = [json.loads(l) for l in (folder / "teacher_frames.jsonl").read_text().splitlines()]
    with np.load(folder / "teacher_points.npz") as archive:
        points, times = archive["points"], archive["timestamps"]
    all_labels = finger_action_labels(points, rows, width, height)
    wanted = [i for i in range(len(points)) if i % stride == 0 and rows[i]["valid_single_hand"]
              and np.abs(points[i, 0]).sum() > 0]
    labels = np.asarray([all_labels[i] for i in wanted])
    want = set(wanted)
    base = []
    smoothed = None
    cap = cv2.VideoCapture(str(folder / "video.avi"))
    index = 0
    while len(base) < len(wanted):
        ok, frame = cap.read()
        if not ok:
            break
        if index in want:
            xy, _ = predict_refined(model, frame, refine_factor)
            if xy is None:
                smoothed = None
                base.append(np.zeros(FRAME_FEATURES, np.float32))
            else:
                if smoothed is None or smoothed.shape != xy.shape:
                    smoothed = xy.copy()
                else:
                    speed = float(np.linalg.norm(xy - smoothed, axis=-1).mean())
                    alpha = min(0.9, alpha0 + gain * min(1.0, speed / fast_px))
                    smoothed = alpha * xy + (1 - alpha) * smoothed
                hand = np.concatenate([smoothed / np.array([width, height], np.float32),
                                       np.zeros((21, 1), np.float32)], axis=1).astype(np.float32)
                base.append(frame_features(hand, width, height))
        index += 1
    cap.release()
    return np.stack(base), labels


def windows(base, labels, length):
    padded = np.concatenate([np.repeat(base[:1], length - 1, axis=0), base], axis=0)
    n = len(base)
    x = np.stack([padded[i:i + length] for i in range(n)])
    return x.astype(np.float32), labels


def metrics(pred, truth):
    return {
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_f1": float(f1_score(truth, pred, average="macro", labels=[0, 1, 2, 3], zero_division=0)),
        "per_class_f1": dict(zip(CLASSES, map(float, f1_score(truth, pred, average=None,
                                                               labels=[0, 1, 2, 3], zero_division=0)))),
        "confusion_matrix": confusion_matrix(truth, pred, labels=[0, 1, 2, 3]).tolist(),
    }


def main(args):
    torch.set_num_threads(args.threads)
    model = load_model(args.weights)
    model.presence_threshold = args.presence_threshold
    folders = sorted(folder for folder in args.recordings.glob("round_*")
                     if (folder / "teacher_points.npz").exists() and (folder / "teacher_frames.jsonl").exists())
    X, y, splits = [], [], []
    started = perf_counter()
    for folder in folders:
        is_val = folder == folders[-1]
        stride = args.stride_val if is_val else args.stride_train
        base, labels = round_sequence(folder, model, stride, args.refine_factor,
                                      args.smooth_alpha, args.smooth_speed_gain, args.fast_pixels)
        x, labels = windows(base, labels, args.window)
        X.append(x)
        y.append(labels)
        splits += ["val" if is_val else "train"] * len(labels)
        print(f"{folder.name}: frames {len(labels)} states {Counter(CLASSES[v] for v in labels if v >= 0)}",
              flush=True)
    X = np.concatenate(X)
    y = np.concatenate(y)
    splits = np.asarray(splits)
    train_mask = (splits == "train") & (y >= 0)
    val_mask = (splits == "val") & (y >= 0)
    flat_train = X[train_mask].reshape(-1, FRAME_FEATURES)
    mean = flat_train.mean(axis=0).astype(np.float32)
    std = (flat_train.std(axis=0) + 1e-6).astype(np.float32)
    Xn = (X - mean) / std
    xtr, ytr = torch.from_numpy(Xn[train_mask]), torch.from_numpy(y[train_mask]).long()
    xva, yva = torch.from_numpy(Xn[val_mask]), torch.from_numpy(y[val_mask]).long()
    counts = np.bincount(y[train_mask], minlength=4).astype(np.float32)
    weights = torch.from_numpy(counts.sum() / np.maximum(counts, 1) / 4.0).float()
    net = FingerStateTCN.build(FRAME_FEATURES, args.hidden, len(CLASSES))
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = torch.Generator().manual_seed(args.seed)
    torch.manual_seed(args.seed)
    best_f1, best_state, best_epoch = -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        net.train()
        order = torch.randperm(len(ytr), generator=rng)
        total = 0.0
        for start in range(0, len(ytr), args.batch):
            idx = order[start:start + args.batch]
            xb = xtr[idx] + torch.randn(xtr[idx].shape, generator=rng) * args.noise
            logits = net(xb)
            loss = F.cross_entropy(logits, ytr[idx], weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        net.eval()
        with torch.inference_mode():
            prediction = net(xva).argmax(1).numpy()
        result = metrics(prediction, yva.numpy())
        if result["macro_f1"] > best_f1:
            best_f1 = result["macro_f1"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if epoch % 20 == 0 or epoch == 1:
            print(f"epoch {epoch}: loss {total / len(ytr):.4f} val acc {result['accuracy']:.4f} "
                  f"mF1 {result['macro_f1']:.4f}", flush=True)
    net.load_state_dict(best_state)
    net.eval()
    with torch.inference_mode():
        prediction = net(xva).argmax(1).numpy()
    result = metrics(prediction, yva.numpy())
    t = perf_counter()
    with torch.inference_mode():
        for _ in range(100):
            net(xtr[:1])
    latency_ms = (perf_counter() - t) / 100 * 1000
    print(f"best epoch {best_epoch} acc {result['accuracy']:.4f} mF1 {result['macro_f1']:.4f} "
          f"latency {latency_ms:.2f} ms/frame")
    print("per-class", result["per_class_f1"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"kind": "tcn_sequence", "state_dict": best_state, "hidden": args.hidden,
                 "window": args.window, "classes": CLASSES, "mean": mean, "std": std,
                 "feature_dim": FRAME_FEATURES}, args.output)
    report = {"model": str(args.output), "weights": str(args.weights), "kind": "tcn_sequence",
              "window": args.window, "hidden": args.hidden, "train_frames": int(train_mask.sum()),
              "val_frames": int(val_mask.sum()), "best_epoch": best_epoch,
              "latency_ms": round(latency_ms, 2), "holdout_metrics": result,
              "sessions": [f.name for f in folders],
              "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "seconds": round(perf_counter() - started, 1)}
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, default=Path("runs/finger_calibration_20261205-182650/recordings"))
    parser.add_argument("--weights", type=Path, default=Path("models/hand_keypoint_gesture/presence_xl.pt"))
    parser.add_argument("--output", type=Path, default=Path("models/hand_keypoint_gesture/seq_model.joblib"))
    parser.add_argument("--refine-factor", type=float, default=2.2)
    parser.add_argument("--smooth-alpha", type=float, default=0.4)
    parser.add_argument("--smooth-speed-gain", type=float, default=0.5)
    parser.add_argument("--fast-pixels", type=float, default=30.0)
    parser.add_argument("--presence-threshold", type=float, default=0.999)
    parser.add_argument("--stride-train", type=int, default=3)
    parser.add_argument("--stride-val", type=int, default=2)
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--noise", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--threads", type=int, default=8)
    main(parser.parse_args())
