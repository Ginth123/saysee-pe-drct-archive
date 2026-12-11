"""Verify and import the official COCO train2017 range-fetched calibration subset."""

from __future__ import annotations

import hashlib
import io
import json
import re
import tarfile
import time
import zlib
from pathlib import Path

from PIL import Image


ROOT = Path("/root/saysee_pe_v7/drct_v1")
PACKAGE = ROOT / "incoming/coco_train_cal.tar"
RECEIPT = ROOT / "incoming/coco_train_cal.tar.sha256.json"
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
    receipt = json.loads(RECEIPT.read_text())
    if receipt["size"] != PACKAGE.stat().st_size or receipt["sha256"] != sha(PACKAGE):
        raise ValueError("Transferred COCO calibration package differs")
    with tarfile.open(PACKAGE, "r") as tar:
        member = tar.getmember("selection.json")
        selection_bytes = tar.extractfile(member).read()
        if hashlib.sha256(selection_bytes).hexdigest() != receipt["selection_sha256"]:
            raise ValueError("COCO selection list changed during transfer")
        selection = json.loads(selection_bytes)
        if (not selection["complete"] or selection["count"] != 4096
                or selection["selection_seed"] != SEED
                or selection["source_url"] != "http://images.cocodataset.org/zips/train2017.zip"
                or selection["source_population"] != 118287
                or selection["archive_size"] != 19336861798
                or selection["test_id_overlap"] != 0):
            raise ValueError("COCO official ZIP selection metadata differs")
        records = selection["records"]
        if len(records) != 4096 or len({item["basename"] for item in records}) != 4096:
            raise ValueError("COCO calibration selection count or IDs differ")
        val_ids = {row["group_id"] for row in json.loads((ROOT / "manifests/real_val2017.json").read_text())}
        if {Path(item["basename"]).stem for item in records} & val_ids:
            raise ValueError("COCO calibration overlaps test IDs")
        image_dir = ROOT / "images/coco_train_cal"
        image_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for index, item in enumerate(records):
            basename = item["basename"]
            if not re.fullmatch(r"[0-9]{12}\.jpg", basename):
                raise ValueError(f"Unexpected COCO filename: {basename}")
            entry = tar.getmember(f"images/{basename}")
            if not entry.isfile() or entry.size != item["size"]:
                raise ValueError(f"Transferred COCO entry size differs: {basename}")
            output = image_dir / basename
            if not output.is_file() or sha(output) != item["sha256"]:
                partial = output.with_suffix(".jpg.part")
                with tar.extractfile(entry) as source, partial.open("wb") as sink:
                    while True:
                        block = source.read(4 * 1024 * 1024)
                        if not block:
                            break
                        sink.write(block)
                if partial.stat().st_size != item["size"] or sha(partial) != item["sha256"]:
                    raise ValueError(f"Transferred COCO image SHA differs: {basename}")
                partial.replace(output)
            with output.open("rb") as stream:
                crc = 0
                for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                    crc = zlib.crc32(block, crc)
            if crc != item["crc32"]:
                raise ValueError(f"Transferred COCO image CRC differs: {basename}")
            with Image.open(output) as image:
                width, height = image.size
                fmt = image.format
                image.verify()
            if (width, height, fmt) != (item["width"], item["height"], item["format"]):
                raise ValueError(f"Transferred COCO image metadata differs: {basename}")
            rows.append({
                "path": str(output), "source_id": f"MSCOCO/train2017/{basename}",
                "source": "MSCOCO_train2017", "subset": "coco_train_cal",
                "label": 0, "group_id": Path(basename).stem,
                "sha256": item["sha256"], "width": width, "height": height,
                "format": fmt, "pixel_storage": "original_image",
            })
            if (index + 1) % 1024 == 0:
                print("IMPORTED_COCO_CAL", index + 1, 4096, flush=True)
    manifest = ROOT / "manifests/coco_train_cal.json"
    atomic_json(manifest, rows)
    atomic_json(ROOT / "manifests/coco_train_cal.status.json", {
        "complete": True, "count": 4096, "source_population": 118287,
        "selection_seed": SEED, "source_url": selection["source_url"],
        "source_method": "official COCO ZIP byte ranges; each selected image verified by ZIP CRC32 and SHA256",
        "selection_sha256": receipt["selection_sha256"],
        "package_sha256": receipt["sha256"],
        "manifest_sha256": sha(manifest),
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    print("COCO_CAL_IMPORTED", len(rows), sha(manifest), flush=True)


if __name__ == "__main__":
    main()
