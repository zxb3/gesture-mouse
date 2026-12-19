"""Render validation-only RGB ablations with inspectable local evidence."""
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


def render(output, geometry=None):
    root = Path(__file__).resolve().parents[2]
    geometry = geometry.resolve() if geometry else None
    full = root / "artifacts/ipn/gpu_20261129/runs/rgb/temporal_seed42"
    crop = root / "artifacts/ipn/crop_trial/v2/runs/crop_temporal_seed42"
    specs = [("Full image", full, root / "artifacts/ipn/crop_trial/v2/runs/full_temporal_fit.json"),
             ("Hand crop", crop, root / "artifacts/ipn/crop_trial/v2/runs/crop_temporal_fit.json")]
    if geometry:
        specs.append(("Crop + box motion", geometry / "runs/geometry_temporal_seed42", geometry / "runs/geometry_fit.json"))
    evidence = []
    for name, run, fit_path in specs:
        config = json.loads((run / "config.json").read_text())
        val_path = run / "best_validation.json"
        val = json.loads(val_path.read_text())
        history_path = run / "history.jsonl"
        history = [json.loads(line) for line in history_path.read_text().splitlines()]
        fit = json.loads(fit_path.read_text())
        if val.get("split") != "val" or len(history) != 50 or fit["test_opened"]:
            raise ValueError("Require complete validation runs and train/val fit diagnostics")
        evidence.append({"name": name, "config": config, "validation": val, "history": history,
                         "fit": fit, "sources": {str(p.relative_to(root)): sha256(p)
                         for p in (run / "config.json", val_path, history_path, fit_path)}})
    for key in ("manifest_sha256", "imgsz", "epochs", "batch", "seed"):
        if len({row["config"][key] for row in evidence}) != 1:
            raise ValueError(f"Unmatched {key}")
    colors = ["#73869b", "#148f87", "#d4792c"][:len(evidence)]
    names = [row["name"] for row in evidence]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("What helps RGB gesture recognition?", x=.06, ha="left", fontsize=19, weight="bold")
    fig.text(.06, .925, "IPN Hand | 725 validation clips, 7 participant groups | seed 42 | 50 epochs | CNN + causal TCN",
             color="#526174", fontsize=10)
    x = np.arange(len(evidence))
    ax = axes[0, 0]
    values = [row["validation"]["macro_f1"] * 100 for row in evidence]
    bars = ax.bar(x, values, color=colors, width=.58)
    ax.bar_label(bars, fmt="%.2f%%", padding=4)
    ax.set(xticks=x, xticklabels=names, ylim=(0, 100), ylabel="Macro-F1 (%)", title="A  Overall recognition (validation)")
    ax = axes[0, 1]
    width = .75 / len(evidence)
    for i, row in enumerate(evidence):
        values = [row["validation"]["per_class"][label]["f1"] * 100 for label in ("G01", "G02")]
        bars = ax.bar(np.arange(2) + (i - (len(evidence) - 1) / 2) * width, values, width,
                      color=colors[i], label=row["name"])
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    ax.set(xticks=[0, 1], xticklabels=["Single-finger click", "Two-finger click"], ylim=(0, 100),
           ylabel="Per-class F1 (%)", title="B  Click recognition (validation)")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax = axes[1, 0]
    for row, color in zip(evidence, colors):
        ax.plot([r["epoch"] for r in row["history"]], [r["val_macro_f1"] * 100 for r in row["history"]],
                color=color, lw=1.8, label=row["name"])
    ax.set(xlim=(1, 50), ylim=(0, 100), xlabel="Epoch", ylabel="Validation macro-F1 (%)",
           title="C  Validation curves")
    ax.legend(frameon=False, fontsize=9)
    ax = axes[1, 1]
    for offset, split, color in ((-.18, "train", "#34536f"), (.18, "val", "#b7c9d6")):
        values = [row["fit"]["scores"][split]["accuracy"] * 100 for row in evidence]
        bars = ax.bar(x + offset, values, .34, color=color, label="Train (no augmentation)" if split == "train" else "Validation")
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    ax.set(xticks=x, xticklabels=names, ylim=(0, 110), ylabel="Accuracy (%)",
           title="D  Fit gap at validation-selected checkpoints")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.16)
    fig.text(.06, .025, "Validation comparisons only; repeated validation use and one seed limit conclusions. Live mouse performance is unmeasured.",
             fontsize=9, color="#526174")
    fig.subplots_adjust(top=.86, bottom=.11, left=.07, right=.97, hspace=.42, wspace=.28)
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(output / f"rgb_validation_ablation.{extension}", dpi=180, facecolor="white")
    svg = output / "rgb_validation_ablation.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n", newline="\n")
    plt.close(fig)
    (output / "evidence.json").write_text(json.dumps({"split": "val", "test_used": False,
                                                    "live_mouse_measured": False, "experiments": evidence}, indent=2) + "\n")
    print(output / "rgb_validation_ablation.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/ipn/figures"))
    parser.add_argument("--geometry", type=Path, help="Completed geometry result archive directory")
    args = parser.parse_args()
    render(args.output, args.geometry)
