"""Download a revision-pinned HaGRID sample; optionally prepare the selected subset."""
import argparse
import json
import hashlib
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=("30k", "120k", "250k"), default="30k")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--offline", action="store_true", help="Use a downloaded ZIP and its source metadata")
    parser.add_argument("--download-dir", type=Path, default=Path("data/downloads"))
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("data/gesture_yolo"))
    parser.add_argument("--train-per-class", type=int, default=600)
    parser.add_argument("--val-per-class", type=int, default=120)
    parser.add_argument("--test-per-class", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    limits = dict(train=args.train_per_class, val=args.val_per_class, test=args.test_per_class)
    if min(limits.values()) < 1:
        parser.error("Sample limits must be positive")
    if args.prepare and args.output.exists():
        parser.error(f"Output exists; choose an unused --output: {args.output}")

    repo = f"cj-mills/hagrid-sample-{args.size}-384p"
    filename = f"hagrid-sample-{args.size}-384p.zip"
    archive = args.download_dir / filename
    source_file = archive.with_suffix(".source.json")
    provenance = json.loads(source_file.read_text(encoding="utf-8")) if source_file.is_file() else None
    cached = (archive.is_file() and provenance and provenance["repo_id"] == repo
              and args.revision in ("main", provenance["revision"]))
    if not cached:
        if args.offline:
            parser.error("Offline mode requires the ZIP and matching .source.json metadata")
        from huggingface_hub import HfApi, hf_hub_download

        revision = HfApi().dataset_info(repo, revision=args.revision).sha
        print(f"Dataset: {repo}@{revision}", flush=True)
        archive = Path(hf_hub_download(repo_id=repo, repo_type="dataset", filename=filename,
                                      revision=revision, local_dir=str(args.download_dir)))
        provenance = {"repo_id": repo, "revision": revision, "filename": filename,
                      "url": f"https://huggingface.co/datasets/{repo}/tree/{revision}",
                      "license": "CC-BY-SA-4.0", "original": "https://github.com/hukenovs/hagrid"}
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    actual_hash = digest.hexdigest()
    if cached and provenance.get("sha256") not in (None, actual_hash):
        parser.error("Downloaded archive checksum differs from saved provenance")
    provenance.update(sha256=actual_hash, bytes=archive.stat().st_size)
    archive.with_suffix(".source.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Archive: {archive.resolve()}", flush=True)
    if args.prepare:
        from prepare import prepare

        summary = prepare([], args.output, limits, args.seed, archives=[archive])
        (args.output / "source.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))
        print(f"Dataset: {args.output.resolve() / 'dataset.yaml'}")


if __name__ == "__main__":
    main()
