"""Resumable, range-checked downloads of the two official FreiHAND v2 ZIP files."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

from ipn_data import sha256

FILES = {"FreiHAND_pub_v2.zip": 3881833583, "FreiHAND_pub_v2_eval.zip": 758382230}
BASE = "https://lmb.informatik.uni-freiburg.de/data/freihand/"


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n");temporary.replace(path)


def download(root, name, workers):
    target = root / name
    source = target.with_suffix(".zip.source.json")
    if target.exists():
        if not source.exists() or sha256(target) != json.loads(source.read_text())["sha256"]:
            raise ValueError("Existing ZIP has no matching source checksum")
        return json.loads(source.read_text())
    url = BASE + name
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=45) as response:
        size = int(response.headers["Content-Length"])
        validator = response.headers.get("ETag") or response.headers.get("Last-Modified")
    if size != FILES[name]:raise ValueError("Official archive size changed; inspect the new version")
    parts = root / (name + ".parts");parts.mkdir(exist_ok=True)
    identity = {"url": url, "bytes": size, "validator": validator}
    marker = parts / "identity.json"
    if marker.exists() and json.loads(marker.read_text()) != identity:raise ValueError("Remote source changed during resume")
    atomic_json(marker, identity)
    chunk = 32 * 1024**2
    ranges = [(i, start, min(size, start + chunk)) for i, start in enumerate(range(0, size, chunk))]

    def fetch(item):
        index, start, end = item
        path = parts / f"{index:04d}.bin"
        if path.exists() and path.stat().st_size == end - start:return path
        headers = {"Range": f"bytes={start}-{end - 1}", "User-Agent": "gesture-mouse-research/1.0"}
        if validator:headers["If-Range"] = validator
        for attempt in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end - 1}/{size}":
                        raise ValueError("Server ignored range or archive changed")
                    temporary = path.with_suffix(".partial")
                    received = 0
                    with temporary.open("wb") as output:
                        while block := response.read(1024**2):
                            output.write(block);received += len(block)
                    if received != end - start:raise OSError("Truncated range")
                temporary.replace(path);return path
            except Exception:
                if attempt == 3:raise
                time.sleep(2 * (attempt + 1))

    completed, started = 0, time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(fetch, item) for item in ranges]):
            future.result();completed += 1
            status = {"stage": "downloading", "archive": name, "parts_done": completed, "parts_total": len(ranges),
                      "seconds_this_run": time.monotonic() - started}
            atomic_json(root / "status.json", status);print(json.dumps(status), flush=True)
    temporary = target.with_suffix(".zip.partial")
    digest = hashlib.sha256()
    with temporary.open("wb") as output:
        for index, start, end in ranges:
            path = parts / f"{index:04d}.bin"
            if path.stat().st_size != end - start:raise ValueError("Part size mismatch")
            with path.open("rb") as part:
                while block := part.read(1024**2):digest.update(block);output.write(block)
        output.flush();os.fsync(output.fileno())
    if temporary.stat().st_size != size:raise ValueError("Archive assembly size mismatch")
    temporary.replace(target)
    record = dict(identity, sha256=digest.hexdigest(), upstream_checksum_available=False,
                  download_seconds_this_run=time.monotonic() - started,
                  source="https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html")
    atomic_json(source, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/freihand_archives"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:parser.error("Use 1..8 download workers")
    args.output.mkdir(parents=True, exist_ok=True)
    records = [download(args.output, name, args.workers) for name in FILES]
    atomic_json(args.output / "completed.json", {"status": "complete", "files": records})
    print(json.dumps({"stage": "downloads_complete", "files": len(records)}), flush=True)


if __name__ == "__main__":main()
