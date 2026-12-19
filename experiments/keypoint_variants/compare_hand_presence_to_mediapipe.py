"""Pair the frozen hand models against independent FreiHAND 2D projections."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))


_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "."))
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import subprocess
import sys
import zipfile

import cv2
import numpy as np

from extract_landmarks import TASK_SHA
from ipn_data import sha256
from prepare_freihand_trial import convert, find_member


LANDMARKER = None
MP = None
FINGERTIPS = (4, 8, 12, 16, 20)


def load_evaluation(archive_path, output):
    frames = output / "freihand_rgb"
    frames.mkdir(exist_ok=True)
    records = []
    with zipfile.ZipFile(archive_path) as archive:
        xyz = json.loads(archive.read(find_member(archive, "evaluation_xyz.json")))
        cameras = json.loads(archive.read(find_member(archive, "evaluation_K.json")))
        if len(xyz) != 3960 or len(cameras) != 3960:
            raise ValueError("Unexpected FreiHAND v2 evaluation set size")
        images = {name.rsplit("/", 1)[-1]: name for name in archive.namelist()
                  if "evaluation/rgb/" in name and name.endswith(".jpg")}
        for index, (joints, camera) in enumerate(zip(xyz, cameras, strict=True)):
            name = f"{index:08d}.jpg"
            content = archive.read(images[name])
            image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Cannot decode the official sample {name}")
            height, width = image.shape[:2]
            annotation = convert(joints, camera, width, height)
            if annotation is None:
                continue
            label = np.fromstring(annotation, sep=" ")
            target = label[5:].reshape(21, 3)
            path = frames / name
            path.write_bytes(content)
            records.append({"image": str(path.resolve()), "id": index,
                            "xy": (target[:, :2] * (width, height)).tolist(),
                            "visible": (target[:, 2] > 0).tolist(),
                            "box_side": float(max(label[3:5] * (width, height)))})
    return records


def init_mediapipe(weights):
    global LANDMARKER, MP
    cv2.setNumThreads(1)
    import mediapipe as mp
    MP = mp
    LANDMARKER = mp.tasks.vision.HandLandmarker.create_from_options(mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=weights),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_hands=1,
        min_hand_detection_confidence=.5, min_hand_presence_confidence=.5,
    ))


def load_frame(path):
    frame = cv2.imread(path)
    if frame is None:
        raise ValueError(f"Cannot read {path}")
    return frame


def mediapipe_one(path):
    bgr = load_frame(path)
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    result = LANDMARKER.detect(MP.Image(image_format=MP.ImageFormat.SRGB, data=rgb))
    if not result.hand_landmarks:
        return np.full((21, 2), np.nan)
    return np.asarray([(p.x * w, p.y * h) for p in result.hand_landmarks[0]])


def mediapipe_predictions(args):
    import importlib.metadata
    if importlib.metadata.version("mediapipe") != "0.10.35" or sha256(args.teacher_weights) != TASK_SHA:
        raise ValueError("Unexpected MediaPipe model or runtime")
    paths = json.loads(args.frames.read_bytes())
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=init_mediapipe, initargs=(str(args.teacher_weights.resolve()),)) as pool:
        predictions = np.stack(list(pool.map(mediapipe_one, paths, chunksize=24)))
    np.save(args.output / "mediapipe_predictions.npy", predictions, allow_pickle=False)


def cnn_predictions(model_path, paths):
    from time import perf_counter
    import torch
    from hand_keypoint_model import decode_heatmaps, letterbox, model_input
    from preview_hand_keypoints import load_model

    torch.set_num_threads(4)
    model = load_model(model_path)
    predicted, keep = [], []
    start = perf_counter()
    with torch.inference_mode():
        for offset in range(0, len(paths), 64):
            images, scale, padding = zip(*(letterbox(load_frame(path), model.image_size)
                                          for path in paths[offset:offset + 64]))
            logits, presence = model(model_input(torch.from_numpy(np.stack(images))), return_presence=True)
            predicted.extend((decode_heatmaps(logits).numpy() - np.asarray(padding)[:, None]) / np.asarray(scale)[:, None])
            keep.extend((presence.sigmoid() >= model.presence_threshold).tolist())
    print(f"CNN scored {len(paths)} frames in {perf_counter() - start:.1f} s", flush=True)
    raw = np.stack(predicted)
    return np.where(np.asarray(keep)[:, None, None], raw, np.nan), raw, model.presence_threshold


def score(predictions, labeled):
    points = np.asarray([row["xy"] for row in labeled])
    visible = np.asarray([row["visible"] for row in labeled])
    box = np.asarray([row["box_side"] for row in labeled])
    errors = np.linalg.norm(predictions - points, axis=2) / box[:, None]
    found = np.isfinite(predictions).all(axis=(1, 2))
    scores = {"frames": len(labeled), "frames_with_landmarks": int(found.sum()),
              "visible_joints": int(visible.sum()), "visible_fingertips": int(visible[:, FINGERTIPS].sum()),
              "joint_pck_0_1": float(((errors <= .1) & visible).sum() / visible.sum()),
              "joint_pck_0_2": float(((errors <= .2) & visible).sum() / visible.sum()),
              "fingertip_pck_0_2": float(((errors[:, FINGERTIPS] <= .2) & visible[:, FINGERTIPS]).sum()
                                        / visible[:, FINGERTIPS].sum())}
    return scores


def comparison_image(path, labeled, mediapipe, cnn):
    from hand_keypoint_model import draw_skeleton
    selected = sorted(range(len(labeled)), key=lambda i: hashlib.sha256(f"compare:{labeled[i]['id']}".encode()).digest())[:8]
    tiles = []
    for index in selected:
        row = labeled[index]
        frame = load_frame(row["image"])
        columns = []
        for title, xy in ((f"Annotation / {row['id']}", np.asarray(row["xy"])),
                          ("MediaPipe", mediapipe[index]), ("Self-trained CNN", cnn[index])):
            if np.isfinite(xy).all():
                tile = draw_skeleton(frame, xy)
            else:
                tile = frame.copy()
                title += " / missed"
            header = np.full((24, tile.shape[1], 3), 25, np.uint8)
            cv2.putText(header, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
            columns.append(np.vstack((header, tile)))
        tiles.append(np.hstack(columns))
    if not cv2.imwrite(str(path), np.vstack(tiles)):
        raise OSError(f"Could not write {path}")


def compare(args):
    args.output.mkdir(parents=True, exist_ok=True)
    positives = load_evaluation(args.archive, args.output)
    negatives = json.loads(args.negatives.read_bytes())
    for row in negatives:
        if sha256(row["image"]) != row["image_sha256"]:
            raise ValueError("No-hand evaluation frame changed")
    paths = [row["image"] for row in positives + negatives]
    frame_manifest = args.output / "frames.json"
    frame_manifest.write_text(json.dumps(paths), encoding="utf-8")
    command = [str(args.teacher_python.absolute()), str(Path(__file__).resolve()), "--teacher-only",
               "--frames", str(frame_manifest), "--output", str(args.output),
               "--teacher-weights", str(args.teacher_weights), "--workers", str(args.workers)]
    with subprocess.Popen(command) as teacher:
        cnn, raw, threshold = cnn_predictions(args.cnn_weights, paths)
        if teacher.wait():
            raise OSError("MediaPipe evaluation failed")
    mediapipe = np.load(args.output / "mediapipe_predictions.npy", allow_pickle=False)
    if mediapipe.shape != cnn.shape or len(cnn) != len(paths):
        raise ValueError("Prediction count or shape mismatch")
    n = len(positives)
    result = {
        "freihand_evaluation_samples": 3960, "freihand_scored_samples": n,
        "archive_sha256": sha256(args.archive), "cnn_weights_sha256": sha256(args.cnn_weights),
        "mediapipe_weights_sha256": sha256(args.teacher_weights), "cnn_presence_threshold": threshold,
        "reference": "Projected official FreiHAND v2 joints, normalized by longer visible hand box side with 5% padding",
        "mediapipe": score(mediapipe[:n], positives), "cnn": score(cnn[:n], positives),
        "cnn_without_presence_gate": score(raw[:n], positives),
        "ipn_no_hand": {"frames": len(negatives), "subjects": len({row["group"] for row in negatives}),
                        "mediapipe_false_alarms": int(np.isfinite(mediapipe[n:]).all(axis=(1, 2)).sum()),
                        "cnn_false_alarms": int(np.isfinite(cnn[n:]).all(axis=(1, 2)).sum())},
    }
    comparison_image(args.output / "freihand_comparison.jpg", positives, mediapipe, cnn)
    (args.output / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-only", action="store_true")
    parser.add_argument("--frames", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--negatives", type=Path)
    parser.add_argument("--cnn-weights", type=Path)
    parser.add_argument("--teacher-python", type=Path, default=Path(".capture-venv/Scripts/python.exe"))
    parser.add_argument("--teacher-weights", type=Path, default=Path("models/hand_landmarker.task"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.teacher_only:
        mediapipe_predictions(args)
    else:
        compare(args)
