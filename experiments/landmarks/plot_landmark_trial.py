"""Render the validation comparison without reading test metrics."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ipn_data import sha256


def main():
    root = Path(__file__).resolve().parents[2]
    folder = root / "artifacts/ipn/landmark_trial"
    source = folder / "runs/landmark_comparison.json"
    result = json.loads(source.read_text())
    if result["test_opened_in_trial"]:raise ValueError("Expected validation-only comparison")
    evidence = result["evidence"]
    colors = ["#8a99a8", "#52aaa2", "#186a78"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.9))
    fig.suptitle("Can hand landmarks improve click recognition?", x=.06, ha="left", fontsize=18, weight="bold")
    fig.text(.06, .88, "Same 725 validation clips | 14 classes | 16 frames | seed 42 | 50 epochs | no dropped clips", color="#526174")
    names = ["RGB + box", "Landmarks\nmean", "Landmarks\nTCN"]
    for ax, key, title in zip(axes, ("macro_f1", "G01", "G02"),
                              ("Overall macro-F1", "Single-finger click F1", "Two-finger click F1")):
        values = [(row["validation_macro_f1"] if key == "macro_f1" else row["click_f1"][key]) * 100 for row in evidence]
        bars = ax.bar(np.arange(3), values, color=colors, width=.6)
        ax.bar_label(bars, fmt="%.2f%%", padding=4, fontsize=10)
        ax.set(xticks=np.arange(3), xticklabels=names, ylim=(0, 105), ylabel="Validation score (%)", title=title)
        ax.set_axisbelow(True);ax.grid(axis="y", alpha=.18)
    fig.text(.06, .075, "Pretrained landmark estimator; self-trained gesture classifiers. Representation and architecture both change.", fontsize=9, color="#526174")
    fig.text(.06, .035, "Single-seed offline validation results; live mouse performance is unmeasured.", fontsize=9, color="#526174")
    fig.subplots_adjust(top=.78, bottom=.22, left=.06, right=.98, wspace=.3)
    for extension in ("png", "svg"):fig.savefig(folder / f"validation_comparison.{extension}", dpi=180, facecolor="white")
    plt.close(fig)
    svg = folder / "validation_comparison.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n", newline="\n")
    (folder / "figure_source.json").write_text(json.dumps({"source": str(source.relative_to(root)),
        "sha256": sha256(source), "split": "val", "test_used": False}, indent=2) + "\n")
    print(folder / "validation_comparison.png")


if __name__ == "__main__":main()
