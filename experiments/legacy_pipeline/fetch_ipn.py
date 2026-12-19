"""Fetch original IPN metadata or selected public RGB archives, with provenance.

No model, MediaPipe predictions, account cookies or private credentials are used.
"""
import argparse
from collections import defaultdict
from contextlib import closing
from html.parser import HTMLParser
import http.cookiejar
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import time
import urllib.parse
import urllib.request

from ipn_data import participant_group, sha256


METADATA = {
    "original_Annot_List.txt": ("1zFRngxukYnVPWqAm2isrOrSUfSe-Sfp3", "40298deb8151fe6d4223cb31ffde040d73a729b6ed5c63f12e71fd9d3f753bb5"),
    "original_metadata.csv": ("17d2lsFOJZ-R74PrkS83iO7xSV8ZDiwwT", "aa32627e9066e6345e27969d605338be6bc45b0a2bb12b9f45e021d5416c8885"),
    "original_Video_TrainList.txt": ("1hj8ERCfjzStMzNxfWnS1ywl0ExKvjT00", "ce104d51fee138f1aefe9fade7245d874e2dcfa007a6057be37f077c002f5d01"),
    "original_Video_TestList.txt": ("1CK_wnCZz-O2nZ3IcXYo3uifxEQCtwYbU", "1dcdca30132070776e5cd68ed5e300f4abf65cfec02d80894606f25827a60ffb"),
}
FRAME_IDS = ("17yn_1n3LrMHLVSCT4zAbN6sbGXKy1GlA", "1OBlvjl-Z0Wr6xXnLaCGGwFUEXJQLCkDw",
             "1YCDW763mlXQlfuydFHX_EHG_hyBWC48F", "1I90cK_4gyyQQRkLjFn2p90CCIPV4q41Y",
             "1SY_TEQX80MtjygS8RqASqRMDDPyiENlZ")


class ConfirmationForm(HTMLParser):
    def __init__(self):
        super().__init__()
        self.action, self.fields = None, {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "form" and attrs.get("id") == "download-form":
            self.action = attrs.get("action")
        if tag == "input" and attrs.get("name"):
            self.fields[attrs["name"]] = attrs.get("value", "")


def public_download(file_id):
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    url = f"https://drive.google.com/uc?export=download&id={file_id}"
    response = opener.open(url, timeout=60)
    if "text/html" not in response.headers.get("Content-Type", ""):
        return response
    with closing(response):
        html = response.read(2_000_000).decode("utf-8", errors="replace")
    form = ConfirmationForm()
    form.feed(html)
    allowed = {"drive.google.com", "drive.usercontent.google.com"}
    if not form.action or urllib.parse.urlparse(form.action).hostname not in allowed:
        raise RuntimeError("Public download unavailable (quota, sign-in or unsupported page); no data downloaded")
    if form.fields.get("id", file_id) != file_id:
        raise ValueError("Download confirmation refers to another file")
    response = opener.open(form.action + "?" + urllib.parse.urlencode(form.fields), timeout=60)
    if "text/html" in response.headers.get("Content-Type", ""):
        response.close()
        raise RuntimeError("Download returned HTML instead of the public data file")
    return response


def download(file_id, target, expected=None, offline=False):
    target = Path(target)
    sidecar = target.with_suffix(target.suffix + ".source.json")
    if target.exists():
        digest = sha256(target)
        recorded = json.loads(sidecar.read_text())["sha256"] if sidecar.exists() else None
        if digest != (expected or recorded):
            raise ValueError(f"Unverified or changed file: {target}")
        print(f"Verified existing {target.name}", flush=True)
        return
    if offline:
        raise FileNotFoundError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".partial")
    started, received, progress = time.monotonic(), 0, 0
    with closing(public_download(file_id)) as response:
        size = int(response.headers.get("Content-Length", 0))
        if size and size > shutil.disk_usage(target.parent).free - 512 * 1024**2:
            raise OSError("Insufficient free disk space")
        print(f"Downloading {target.name}: {size or 'unknown'} bytes", flush=True)
        with temporary.open("wb") as stream:
            while block := response.read(1024 * 1024):
                stream.write(block)
                received += len(block)
                if received - progress >= 64 * 1024**2:
                    print(f"{target.name}: {received / 1024**2:.0f} MiB", flush=True)
                    progress = received
    if size and received != size:
        raise OSError(f"Truncated download: {received} != {size}")
    digest = sha256(temporary)
    if expected and digest != expected:
        raise ValueError(f"Upstream checksum changed for {target.name}; partial file retained for inspection")
    if target.suffix == ".tgz":
        with temporary.open("rb") as stream:
            if stream.read(2) != b"\x1f\x8b":
                raise ValueError("RGB archive does not have a gzip header")
    temporary.replace(target)
    sidecar.write_text(json.dumps({"url": f"https://drive.google.com/file/d/{file_id}/view",
                                   "sha256": digest, "bytes": received,
                                   "seconds": time.monotonic() - started,
                                   "upstream_checksum_available": expected is not None}, indent=2) + "\n")
    print(f"Saved {target.name}: SHA256 {digest}", flush=True)


def extract_sampled(archive, manifest, output):
    needed = set()
    for line in Path(manifest).read_text().splitlines():
        row = json.loads(line)
        participant_group(row["video"])
        needed.update(f"{row['video']}_{i:06d}.jpg" for i in row["frame_indices"])
    output, found, written = Path(output), 0, 0
    inventory = defaultdict(set)
    with tarfile.open(archive, "r:gz") as tar:
        for item in tar:
            path = PurePosixPath(item.name)
            if path.is_absolute() or ".." in path.parts or item.issym() or item.islnk():
                raise ValueError(f"Unsafe archive entry: {item.name}")
            if item.isfile() and path.suffix.lower() == ".jpg":
                video, frame = path.stem.rsplit("_", 1)
                participant_group(video)
                if not frame.isdigit() or int(frame) < 1:
                    raise ValueError(f"Invalid JPEG index: {path.name}")
                if int(frame) in inventory[video]:
                    raise ValueError(f"Duplicate JPEG entry in archive: {path.name}")
                inventory[video].add(int(frame))
            if not item.isfile() or path.name not in needed:
                continue
            found += 1
            video = path.name.rsplit("_", 1)[0]
            target = output / video / path.name
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(item) as source, target.open("wb") as destination:
                shutil.copyfileobj(source, destination)
            written += 1
    counts = {video: {"jpeg_frames": len(indices), "first_index": min(indices),
                      "last_index": max(indices), "contiguous": len(indices) == max(indices)
                       and min(indices) == 1} for video, indices in inventory.items()}
    Path(archive).with_suffix(".inventory.json").write_text(
        json.dumps({"archive_sha256": sha256(archive), "videos": counts}, indent=2) + "\n", encoding="utf-8")
    print(f"Extracted {written} / matched {found} sampled frames from {Path(archive).name}", flush=True)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/ipn_audit"))
    parser.add_argument("--frames-part", type=int, nargs="*", default=[], choices=range(1, 6))
    parser.add_argument("--archives", type=Path, default=Path("data/ipn_archives"))
    parser.add_argument("--manifest", type=Path, default=Path("data/ipn_rgb/clips.jsonl"))
    parser.add_argument("--extract-to", type=Path, help="Extract only manifest-selected RGB frames")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.extract_to and not args.manifest.is_file():
        parser.error("Build the clip manifest with ipn_data.py before extracting sampled frames")
    for filename, (identifier, expected) in METADATA.items():
        download(identifier, args.root / filename, expected, args.offline)
    for part in args.frames_part:
        target = args.archives / f"frames{part:02d}.tgz"
        download(FRAME_IDS[part - 1], target, offline=args.offline)
        if args.extract_to:
            extract_sampled(target, args.manifest, args.extract_to)


if __name__ == "__main__":
    main()
