"""Pack only sampled RGB frames and verified manifests for transfer to the GPU server."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2] / "experiments/legacy_pipeline"))

import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path
import tarfile

from ipn_data import participant_group, sha256


def package(root, output):
    root, output = Path(root), Path(output)
    summary = json.loads((root / "data/ipn_rgb_ready/summary.json").read_text())
    if not summary["rgb_frames_verified"] or not summary["jpeg_inventory_verified"]:
        raise ValueError("Prepare and verify the complete RGB dataset before packaging")
    if output.exists():
        raise FileExistsError(output)
    names = set()
    for line in (root / "data/ipn_rgb_ready/clips.jsonl").read_text().splitlines():
        row = json.loads(line)
        participant_group(row["video"])
        names.update(f"data/ipn_frames/{row['video']}/{row['video']}_{i:06d}.jpg" for i in row["frame_indices"])
    names.update(("data/ipn_rgb_ready/clips.jsonl", "data/ipn_rgb_ready/summary.json"))
    for filename in ("original_Annot_List.txt", "original_metadata.csv",
                     "original_Video_TrainList.txt", "original_Video_TestList.txt"):
        names.add(f"data/ipn_audit/{filename}")
    for name in names:
        if not (root / name).is_file():
            raise FileNotFoundError(name)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:gz", compresslevel=1) as archive:
        for name in sorted(names):
            archive.add(root / name, arcname=name, recursive=False)
    info = {"files": len(names), "bytes": output.stat().st_size, "sha256": sha256(output),
            "sampled_rgb_frames": summary["sampled_unique_frames"],
            "license": "IPN Hand CC-BY-4.0; see docs/THIRD_PARTY_NOTICES.md"}
    output.with_suffix(output.suffix + ".json").write_text(json.dumps(info, indent=2) + "\n")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/ipn_rgb_training_data.tar.gz"))
    args = parser.parse_args()
    print(json.dumps(package(Path(__file__).resolve().parents[2], args.output)))
