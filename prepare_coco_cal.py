"""Select disjoint genuine COCO train2017 images for DRCT threshold calibration."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
import zipfile
import zlib
from pathlib import Path

from PIL import Image


ROOT = Path("/root/saysee_pe_v7/drct_v1")
ARCHIVE = ROOT / "archives/coco/train2017.zip"
COUNT = 4096
SEED = "PE-DRCT-COCO-real-threshold-v1"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    partial.write_text(json.dumps(value, indent=2))
    partial.replace(path)


def main() -> None:
    receipt = json.loads(ARCHIVE.with_suffix(".zip.verified.json").read_text())
    if receipt["sha256"] != sha(ARCHIVE) or receipt["size"] != ARCHIVE.stat().st_size:
        raise ValueError("COCO train2017 official archive changed")
    with zipfile.ZipFile(ARCHIVE) as zf:
        members = {}
        for info in zf.infolist():
            match = re.search(r"(?:^|/)train2017/([^/]+\.jpg)$", info.filename.replace("\\", "/"), re.I)
            if match and not info.is_dir():
                basename = match.group(1)
                if basename in members:
                    raise ValueError(f"Duplicate COCO filename: {basename}")
                members[basename] = info
        if len(members) != 118287:
            raise ValueError(f"COCO train2017 must contain 118287 images; got {len(members)}")
        selected = sorted(members, key=lambda basename: hashlib.sha256(
            f"{SEED}/{basename}".encode()).hexdigest())[:COUNT]
        val_ids = {row["group_id"] for row in json.loads((ROOT / "manifests/real_val2017.json").read_text())}
        if {Path(name).stem for name in selected} & val_ids:
            raise ValueError("COCO train calibration overlaps val2017 test")
        output = ROOT / "images/coco_train_cal"
        output.mkdir(parents=True, exist_ok=True)
        rows = []
        for index, basename in enumerate(sorted(selected)):
            info = members[basename]
            destination = output / basename
            if destination.is_file() and destination.stat().st_size == info.file_size:
                with destination.open("rb") as stream:
                    crc = 0
                    for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                        crc = zlib.crc32(block, crc)
                if crc != info.CRC:
                    raise ValueError(f"Existing COCO image has wrong CRC: {destination}")
            else:
                partial = destination.with_suffix(".jpg.part")
                with zf.open(info) as source, partial.open("wb") as sink:
                    shutil.copyfileobj(source, sink, length=4 * 1024 * 1024)
                if partial.stat().st_size != info.file_size:
                    raise ValueError(f"COCO extraction size mismatch: {basename}")
                partial.replace(destination)
            with Image.open(destination) as image:
                width, height = image.size
                fmt = image.format
                image.verify()
            rows.append({
                "path": str(destination), "source_id": f"MSCOCO/train2017/{basename}",
                "source": "MSCOCO_train2017", "subset": "coco_train_cal",
                "label": 0, "group_id": Path(basename).stem,
                "sha256": sha(destination), "width": width, "height": height,
                "format": fmt, "pixel_storage": "original_image",
            })
            if (index + 1) % 1024 == 0:
                print("COCO_CAL_EXTRACTED", index + 1, COUNT, flush=True)
    manifest = ROOT / "manifests/coco_train_cal.json"
    atomic_json(manifest, rows)
    atomic_json(ROOT / "manifests/coco_train_cal.status.json", {
        "complete": True, "count": COUNT, "source_population": 118287,
        "selection_seed": SEED, "archive_sha256": receipt["sha256"],
        "manifest_sha256": sha(manifest),
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    print("COCO_CAL_MANIFEST", COUNT, sha(manifest), flush=True)


if __name__ == "__main__":
    main()
