"""Render held-out same-frame pose comparisons and verify downloaded model inference."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from audit_landmarks import EDGES


def main(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from ultralytics import YOLO

    folder = args.audit / "training"
    result = json.loads((folder / "result.json").read_text())
    before = json.loads((folder / "before.json").read_text())
    after = json.loads((folder / "after.json").read_text())
    samples = json.loads((folder / "source/data/samples.json").read_text())
    targets = {r["name"]: r for r in samples if r["split"] == "val"}
    assert set(targets) == {r["name"] for r in before["samples"]} == {r["name"] for r in after["samples"]}
    weights = folder / "pose.pt"
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == result["weights_sha256"] == after["weights_sha256"]
    torch.set_num_threads(2)
    model = YOLO(str(weights), task="pose")
    cpu_differences = []
    fig, axes = plt.subplots(len(targets), 4, figsize=(12, 3 * len(targets)), squeeze=False)
    for row_index, (old, new) in enumerate(zip(before["samples"], after["samples"])):
        assert old["name"] == new["name"]
        sample = targets[old["name"]]
        path = folder / "source/data/images/webcam" / sample["name"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sample["image_sha256"]
        image = cv2.imread(str(path))
        reference = np.asarray(sample["reference"])
        predicted = model.predict(image, imgsz=640, conf=.25, device="cpu", max_det=4,
                                  agnostic_nms=True, verbose=False)[0].keypoints.xy.cpu().numpy()
        assert len(predicted) and new["detected"], "Held-out hand was missed"
        best = predicted[np.argmin(np.linalg.norm(predicted[:, 0] - reference[0], axis=1))]
        cpu_differences.append(float(np.abs(best - np.asarray(new["points"])).max()))
        low, high = reference.min(axis=0), reference.max(axis=0)
        margin = .15 * max(high - low)
        panels = [("Raw", None), ("Offline reference", reference),
                  (f"Before: {old['mean_error_pixels']:.1f} px", np.asarray(old["points"])),
                  (f"After: {new['mean_error_pixels']:.1f} px", np.asarray(new["points"]))]
        for ax, (title, points) in zip(axes[row_index], panels):
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            if points is not None:
                for a, b in EDGES:
                    ax.plot(points[[a, b], 0], points[[a, b], 1], color="lime", linewidth=1)
                ax.scatter(points[:, 0], points[:, 1], s=7, c="red")
            ax.set(xlim=(max(0, low[0]-margin), min(image.shape[1], high[0]+margin)),
                   ylim=(min(image.shape[0], high[1]+margin), max(0, low[1]-margin)), title=title)
            ax.axis("off")
    summary = {"scope": after["scope"], "heldout_images": len(targets),
               "before_mean_pixels": before["mean_reference_error_pixels"],
               "after_mean_pixels": after["mean_reference_error_pixels"],
               "max_reloaded_coordinate_difference_pixels": max(cpu_differences),
               "saved_evaluation_device": after.get("evaluation_device", "cuda:0"), "fingers": {}}
    for name, joints in [("index", range(5, 9)), ("middle", range(9, 13))]:
        summary["fingers"][name] = {
            stage: float(np.mean([np.asarray(r["reference_error_pixels"])[list(joints)].mean()
                                  for r in record["samples"]]))
            for stage, record in [("before", before), ("after", after)]}
    fig.suptitle("Five held-out webcam images | Reference predictions are not manual ground truth", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .98))
    fig.savefig(folder / "heldout_comparison.png", dpi=130)
    plt.close(fig)
    (folder / "local_verification.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    main(parser.parse_args())
