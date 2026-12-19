"""Draw the self-trained single-hand skeleton on a photo or webcam feed."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from hand_keypoint_model import (
    HandKeypointModel, HandKeypointPresenceModel, HandKeypointPresenceWideModel,
    HandKeypointPresenceXLModel,
    decode_heatmaps, draw_skeleton, letterbox, model_input,
)


def load_model(weights):
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    architecture = checkpoint.get("architecture", "baseline")
    models = {"baseline": HandKeypointModel, "presence": HandKeypointPresenceModel,
              "presence_wide": HandKeypointPresenceWideModel, "presence_xl": HandKeypointPresenceXLModel}
    model = models[architecture]()
    if checkpoint["image_size"] != model.image_size:
        raise ValueError("Checkpoint input resolution differs from the model")
    model.presence_threshold = (
        float(checkpoint["presence_threshold"])
        if architecture in {"presence", "presence_wide", "presence_xl"}
        else None
    )
    model.load_state_dict(checkpoint["model"])
    return model.eval()


@torch.inference_mode()
def predict(model, bgr):
    return predict_with_presence(model, bgr)[0]


@torch.inference_mode()
def predict_with_presence(model, bgr):
    rgb, scale, offset = letterbox(bgr, model.image_size)
    inputs = model_input(torch.from_numpy(rgb[None]))
    score = None
    if model.presence_threshold is None:
        logits = model(inputs)
    else:
        logits, presence = model(inputs, return_presence=True)
        score = float(presence.sigmoid()[0])
        if score < model.presence_threshold:
            return None, score
    pixels = decode_heatmaps(logits)[0].numpy()
    return (pixels - offset) / scale, score


@torch.inference_mode()
def predict_refined(model, bgr, span_factor):
    """Coarse whole-frame pass, then refine on a square crop around predicted keypoints."""
    xy, score = predict_with_presence(model, bgr)
    if xy is None:
        return None, score
    height, width = bgr.shape[:2]
    low, high = xy.min(axis=0), xy.max(axis=0)
    center = (low + high) / 2
    length = int(round(min(max(float((high - low).max()) * span_factor, 16.0), float(min(height, width)))))
    x0 = int(round(min(max(center[0] - length / 2, 0.0), width - length)))
    y0 = int(round(min(max(center[1] - length / 2, 0.0), height - length)))
    crop = bgr[y0:y0 + length, x0:x0 + length]
    rgb, scale, offset = letterbox(crop, model.image_size)
    inputs = model_input(torch.from_numpy(rgb[None]))
    if model.presence_threshold is None:
        logits = model(inputs)
    else:
        logits, _ = model(inputs, return_presence=True)
    pixels = decode_heatmaps(logits)[0].numpy()
    refined = (pixels - offset) / scale + np.array((x0, y0), np.float32)
    return refined, score


def show_camera(model, source):
    camera = cv2.VideoCapture(source)
    try:
        if not camera.isOpened():
            raise OSError(f"Could not open camera {source}")
        while True:
            success, frame = camera.read()
            if not success:
                raise OSError(f"Could not read camera {source}")
            flipped = cv2.flip(frame, 1)
            xy, _ = predict_with_presence(model, flipped)
            image = draw_skeleton(flipped, xy) if xy is not None else flipped
            cv2.imshow("Hand keypoints - Q or Esc to exit", image)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main(args):
    torch.set_num_threads(args.threads)
    model = load_model(args.weights)
    if args.image is None:
        show_camera(model, args.camera)
        return
    frame = cv2.imread(str(args.image))
    if frame is None:
        raise OSError(f"Could not read {args.image}")
    xy, presence = predict_with_presence(model, frame)
    rendered = draw_skeleton(frame, xy) if xy is not None else frame
    if args.output is not None and not cv2.imwrite(str(args.output), rendered):
        raise OSError(f"Could not write {args.output}")
    print(json.dumps({"image": str(args.image), "joint_xy_pixels": None if xy is None else xy.tolist(),
                      "has_hand": None if presence is None else xy is not None, "hand_presence_score": presence}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--camera", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.output is not None and args.image is None:
        parser.error("--output requires --image")
    main(args)
