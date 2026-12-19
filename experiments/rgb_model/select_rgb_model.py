"""Freeze the RGB variant using validation macro-F1, before opening test results."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path

from ipn_data import sha256


def select(runs, output):
    if Path(output).exists():
        raise FileExistsError(output)
    candidates = []
    for variant in ("frame", "mean", "temporal"):
        run = Path(runs) / f"{variant}_seed42"
        config = json.loads((run / "config.json").read_text())
        validation = json.loads((run / "best_validation.json").read_text())
        if (config["variant"] != variant or config["seed"] != 42 or
                validation.get("split") != "val" or not 0 <= validation["macro_f1"] <= 1):
            raise ValueError(f"Invalid validation evidence: {run}")
        candidates.append({"variant": variant, "validation_macro_f1": validation["macro_f1"],
                           "parameters": config["parameters"], "checkpoint": str(run / "best.pt"),
                           "checkpoint_sha256": sha256(run / "best.pt"),
                           "manifest_sha256": config["manifest_sha256"]})
    if len({row["manifest_sha256"] for row in candidates}) != 1:
        raise ValueError("Experiments used different clip manifests")
    winner = max(candidates, key=lambda row: (row["validation_macro_f1"], -row["parameters"]))
    result = {"criterion": "validation macro-F1; fewer parameters break exact ties",
              "test_used_for_selection": False, "selected": winner, "candidates": candidates}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/rgb"))
    parser.add_argument("--output", type=Path, default=Path("runs/rgb/selection.json"))
    args = parser.parse_args()
    print(json.dumps(select(args.runs, args.output)))
