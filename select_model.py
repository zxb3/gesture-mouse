"""Freeze the deployment choice from validation mAP before reading test scores."""
import argparse
import json
from pathlib import Path


def select(project):
    destination = project / "selection.json"
    if destination.exists():
        raise FileExistsError(f"Selection already frozen: {destination}")
    candidates = []
    for size in (416, 320):
        metrics_file = project / f"yolo11n_{size}_val" / "metrics.json"
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        if metrics["split"] != "val":
            raise ValueError(f"Expected validation results: {metrics_file}")
        candidates.append({"name": f"yolo11n_{size}", "imgsz": size,
                           "map50_95": metrics["map50_95"], "map50": metrics["map50"],
                           "checkpoint": metrics["checkpoint"]})
    winner = max(candidates, key=lambda row: (row["map50_95"], -row["imgsz"]))
    result = {"criterion": "Highest validation mAP50-95; smaller input on an exact tie",
              "selected": winner, "candidates": candidates}
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path("runs/gesture_mouse"))
    print(json.dumps(select(parser.parse_args().project), indent=2))
