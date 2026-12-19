"""Plot measured development-validation scores from the frozen FreiHAND trial."""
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


def plot(args):
    path = args.results / "runs/freihand_comparison.json"
    data = json.loads(path.read_text())
    rows = [data["evidence"][0], data["evidence"][1], data["extra_evidence"][0], data["evidence"][2]]
    names = ["MediaPipe XY + TCN", "Prior YOLO + IPN adaptation", "FreiHAND pose + TCN", "FreiHAND + IPN adaptation"]
    colors = ["#8b96a5", "#3878b7", "#d79532", "#398871"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7), sharey=True)
    values = [[r["validation_macro_f1"] * 100 for r in rows],
              [r["click_f1"]["G01"] * 100 for r in rows], [r["click_f1"]["G02"] * 100 for r in rows]]
    for ax, numbers, title in zip(axes, values, ("Macro-F1", "Single-finger click F1", "Two-finger click F1")):
        ax.barh(np.arange(4), numbers, color=colors, height=.6)
        ax.set_xlim(0, 100);ax.set_title(title, fontsize=12)
        ax.set_xlabel("Validation score (%)");ax.set_yticks(np.arange(4), names)
        ax.invert_yaxis();ax.xaxis.grid(True, alpha=.18);ax.set_axisbelow(True)
        for y, value in enumerate(numbers):ax.text(value + 1, y, f"{value:.2f}", va="center", fontsize=10)
        for spine in ("top", "right"):ax.spines[spine].set_visible(False)
    # Shared axes need only one inversion.
    axes[0].set_ylim(3.6, -.6)
    fig.suptitle("Independent FreiHAND supervision: unchanged IPN action validation", fontsize=14)
    fig.text(.01, .025, "725 validation clips; same 176,910-parameter TCN, 50 epochs, seed 42. One pilot; no live mouse evaluation.", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, .07, 1, .91))
    args.results.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        output = args.results / ("validation_comparison." + extension)
        fig.savefig(output, dpi=160)
        if extension == "svg":
            output.write_text("\n".join(line.rstrip() for line in output.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
    (args.results / "figure_sources.json").write_text(json.dumps({"comparison_sha256": sha256(path),
        "row_names": names, "row_metrics": rows, "plot_source_sha256": sha256(Path(__file__))}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("artifacts/ipn/freihand_trial"))
    plot(parser.parse_args())
