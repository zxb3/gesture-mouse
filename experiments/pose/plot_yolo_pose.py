"""Plot same-split action metrics; pose pseudo-label mAP is a separate task."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ipn_data import sha256


def main(args):
    root = Path(__file__).resolve().parents[2]
    base_file = root / "artifacts/ipn/yolo_pose_trial/runs/yolo_pose_comparison.json"
    base = json.loads(base_file.read_text())
    evidence = base["evidence"][:]
    names = ["MediaPipe\nXYZ", "MediaPipe\nXY", "YOLO-Pose\npublic data"]
    colors = ["#8493a4", "#b2bec9", "#21878a"]
    sources = {str(base_file.relative_to(root)): sha256(base_file)}
    if args.domain:
        domain_file = args.domain.resolve() / "runs/domain_comparison.json"
        domain = json.loads(domain_file.read_text())
        evidence.append(domain["evidence"][2]);names.append("YOLO-Pose\nadapted");colors.append("#bc7134")
        sources[str(domain_file.relative_to(root))] = sha256(domain_file)
    if any(row["validation_clips"] != 725 for row in evidence):raise ValueError("Mismatched validation population")
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle("Replacing MediaPipe at inference: action recognition results", x=.06, ha="left", fontsize=18, weight="bold")
    fig.text(.06, .88, "Same 725 validation clips | 14 actions | same TCN | seed 42 | 50 classifier epochs", color="#526174")
    for ax, key, title in zip(axes, ("macro", "G01", "G02"),
                              ("Overall macro-F1", "Single-finger click F1", "Two-finger click F1")):
        values = [(row["validation_macro_f1"] if key == "macro" else row["click_f1"][key]) * 100 for row in evidence]
        bars = ax.bar(np.arange(len(evidence)), values, color=colors, width=.62)
        ax.bar_label(bars, fmt="%.2f%%", padding=4, fontsize=9)
        ax.set(xticks=np.arange(len(evidence)), xticklabels=names, ylim=(0, 105), title=title, ylabel="Validation score (%)")
        ax.set_axisbelow(True);ax.grid(axis="y", alpha=.16)
    fig.text(.06, .07, "Pose networks learn from pseudo labels. All validation clips, including missed hands, are retained.", fontsize=9, color="#526174")
    fig.text(.06, .03, "Offline action metrics; live mouse accuracy and latency are unmeasured. One seed; development validation.", fontsize=9, color="#526174")
    fig.subplots_adjust(top=.78, bottom=.23, left=.06, right=.98, wspace=.3)
    for extension in ("png", "svg"):fig.savefig(args.output / f"validation_comparison.{extension}", dpi=180, facecolor="white")
    plt.close(fig)
    svg = args.output / "validation_comparison.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n", newline="\n")
    (args.output / "figure_sources.json").write_text(json.dumps({"split": "val", "sources_sha256": sources}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/ipn/yolo_pose_trial"))
    main(parser.parse_args())
