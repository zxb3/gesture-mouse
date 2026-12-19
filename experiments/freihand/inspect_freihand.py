"""Inspect a small official FreiHAND sample via HTTP ranges, without downloading 3.9 GB."""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parents[2]))

import argparse
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile

import cv2
import numpy as np

URL = "https://lmb.informatik.uni-freiburg.de/data/freihand/FreiHAND_pub_v2.zip"
SOURCE = "https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html"


class RemoteZip(io.RawIOBase):
    def __init__(self, url, maximum_bytes=80 * 1024**2):
        self.url, self.position, self.received, self.maximum = url, 0, 0, maximum_bytes
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as response:
            self.size = int(response.headers["Content-Length"])
            self.validator = response.headers.get("ETag") or response.headers.get("Last-Modified")

    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.position

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        if not 0 <= self.position <= self.size:raise ValueError("Invalid archive seek")
        return self.position

    def read(self, size=-1):
        size = min(self.size - self.position, self.size if size < 0 else size)
        if not size:return b""
        if self.received + size > self.maximum:raise ValueError("Small preview download budget exceeded")
        headers = {"Range": f"bytes={self.position}-{self.position + size - 1}"}
        if self.validator:headers["If-Range"] = self.validator
        with urllib.request.urlopen(urllib.request.Request(self.url, headers=headers), timeout=45) as response:
            if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {self.position}-"):
                raise ValueError("Server did not honor Range; refused full archive download")
            data = response.read(size + 1)
        if len(data) != size:raise ValueError("Truncated ZIP range")
        self.position += size;self.received += size
        return data


def inspect(output):
    if output.exists():raise FileExistsError("Choose a new inspection directory")
    output.mkdir(parents=True)
    remote = RemoteZip(URL)
    cells, rows = [], []
    with zipfile.ZipFile(remote) as archive:
        names = archive.namelist()
        def member(suffix):
            found = [name for name in names if name == suffix or name.endswith("/" + suffix)]
            if len(found) != 1:raise ValueError("Ambiguous official archive member: " + suffix)
            info = archive.getinfo(found[0])
            if info.file_size > 100 * 1024**2:raise ValueError("Unexpectedly large annotation member")
            return found[0]
        xyz_bytes, k_bytes = archive.read(member("training_xyz.json")), archive.read(member("training_K.json"))
        xyz, intrinsics = json.loads(xyz_bytes), json.loads(k_bytes)
        if len(xyz) != 32560 or len(intrinsics) != 32560:raise ValueError("Unexpected unique-sample count")
        ids = (0, 127, 1000, 3048, 6089, 10000, 15000, 20000, 24000, 27000, 30000, 32559)
        for number, identity in enumerate(ids):
            version = number % 4;image_id = identity + version * 32560
            name = member(f"training/rgb/{image_id:08d}.jpg")
            raw = archive.read(name)
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is None:raise ValueError("Official sample JPEG decode failed")
            point = np.asarray(xyz[identity], np.float64)
            camera = np.asarray(intrinsics[identity], np.float64)
            projected = point @ camera.T
            if point.shape != (21, 3) or camera.shape != (3, 3) or np.any(projected[:, 2] <= 0):
                raise ValueError("Invalid camera-space joints")
            uv = projected[:, :2] / projected[:, 2:]
            target = output / "rgb" / f"{image_id:08d}.jpg";target.parent.mkdir(exist_ok=True)
            target.write_bytes(raw)
            display = image.copy()
            for start in (1, 5, 9, 13, 17):
                for a, b in ((0, start), (start, start + 1), (start + 1, start + 2), (start + 2, start + 3)):
                    cv2.line(display, tuple(np.rint(uv[a]).astype(int)), tuple(np.rint(uv[b]).astype(int)), (30, 220, 30), 1, cv2.LINE_AA)
            for x, y in uv:cv2.circle(display, (round(x), round(y)), 2, (0, 20, 255), -1)
            display = cv2.resize(display, (224, 224))
            title = np.full((28, 224, 3), 25, np.uint8)
            cv2.putText(title, f"pose {identity} / version {version + 1}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1)
            cells.append(np.concatenate((title, display)))
            rows.append({"unique_sample_id": identity, "version": version, "image_id": image_id,
                         "archive_member": name, "image_sha256": hashlib.sha256(raw).hexdigest(),
                         "xyz": point.tolist(), "K": camera.tolist(), "uv": uv.tolist()})
    cv2.imwrite(str(output / "official_samples.jpg"), np.concatenate([np.concatenate(cells[i:i + 4], axis=1) for i in range(0, 12, 4)]))
    (output / "sample_annotations.json").write_text(json.dumps(rows, indent=2) + "\n")
    report = {"status": "complete", "source": SOURCE, "archive_url": URL, "full_archive_bytes": remote.size,
              "actual_bytes_received": remote.received, "samples": 12, "unique_sample_count": len(xyz),
              "full_archive_downloaded": False, "full_archive_checksum_verified": False,
              "member_crc_checked_by_zipfile": True, "annotation_source": "official FreiHAND annotations; not MediaPipe",
              "training_xyz_member_sha256": hashlib.sha256(xyz_bytes).hexdigest(),
              "training_K_member_sha256": hashlib.sha256(k_bytes).hexdigest(),
              "projection": "uv = (K @ xyz)[:2] / (K @ xyz)[2]; image_id = unique_id + version*32560",
              "projection_reference": "https://github.com/lmb-freiburg/freihand/blob/master/utils/fh_utils.py",
              "terms": "Research only, non-commercial; cite Zimmermann et al., ICCV 2019", "model_training_started": False}
    (output / "download_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/dataset_candidates/freihand_preview_20261201"))
    inspect(parser.parse_args().output)
