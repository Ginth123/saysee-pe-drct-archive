"""Extract only official DRCT-2M/COCO val2017 images and lock image manifests."""

from __future__ import annotations

import argparse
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
REVISION = "ba2d7a24fa10a4731ffdc0dcea1ed99bcefc5ec9"
VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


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


def archive_for(group: str) -> Path:
    if group == "real":
        return ROOT / "archives/coco/val2017.zip"
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", group):
        raise ValueError(f"Invalid generator name: {group}")
    return ROOT / "archives/images" / f"{group}.zip"


def extract_group(group: str) -> None:
    archive = archive_for(group)
    receipt_path = archive.with_suffix(archive.suffix + ".verified.json")
    if not receipt_path.is_file():
        raise FileNotFoundError(f"Official archive has not passed SHA verification: {archive}")
    receipt = json.loads(receipt_path.read_text())
    if receipt["sha256"] != sha(archive) or receipt["size"] != archive.stat().st_size:
        raise ValueError(f"Official archive changed: {archive}")
    output = ROOT / "images" / group / "val2017"
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / "manifests" / f"{group}_val2017.json"
    status_path = ROOT / "manifests" / f"{group}_val2017.status.json"
    with zipfile.ZipFile(archive) as zf:
        members: dict[str, zipfile.ZipInfo] = {}
        for info in zf.infolist():
            name = info.filename.replace("\\", "/")
            match = re.search(r"(?:^|/)val2017/([^/]+)$", name)
            if not match or info.is_dir():
                continue
            basename = match.group(1)
            if Path(basename).suffix.lower() not in VALID_SUFFIXES:
                continue
            if basename in members:
                raise ValueError(f"Duplicate val2017 basename: {basename}")
            members[basename] = info
        if len(members) != 5000:
            raise ValueError(f"Expected 5000 official val2017 images for {group}, got {len(members)}")
        rows = []
        for index, (basename, info) in enumerate(sorted(members.items())):
            destination = output / basename
            if destination.is_file() and destination.stat().st_size == info.file_size:
                with destination.open("rb") as stream:
                    crc = 0
                    for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                        crc = zlib.crc32(block, crc)
                if crc != info.CRC:
                    raise ValueError(f"Existing extracted image has wrong CRC: {destination}")
            else:
                partial = destination.with_suffix(destination.suffix + ".part")
                with zf.open(info) as source, partial.open("wb") as sink:
                    shutil.copyfileobj(source, sink, length=4 * 1024 * 1024)
                if partial.stat().st_size != info.file_size:
                    raise ValueError(f"Extraction size mismatch: {basename}")
                partial.replace(destination)
            with Image.open(destination) as image:
                width, height = image.size
                fmt = image.format
                image.verify()
            if min(width, height) < 1 or fmt is None:
                raise ValueError(f"Invalid image: {destination}")
            rows.append({
                "path": str(destination),
                "source_id": f"{'MSCOCO' if group == 'real' else 'DRCT-2M'}/{group}/val2017/{basename}",
                "source": "MSCOCO_val2017" if group == "real" else f"DRCT-2M_{group}_val2017",
                "subset": group,
                "label": 0 if group == "real" else 1,
                "group_id": Path(basename).stem,
                "sha256": sha(destination),
                "width": width,
                "height": height,
                "format": fmt,
                "pixel_storage": "original_image",
                "source_commit": None if group == "real" else REVISION,
            })
            if (index + 1) % 1000 == 0:
                print("EXTRACTED", group, index + 1, 5000, flush=True)
        atomic_json(manifest_path, rows)
        atomic_json(status_path, {
            "complete": True, "group": group, "count": len(rows),
            "archive_sha256": receipt["sha256"],
            "archive_source": receipt["source"],
            "manifest_sha256": sha(manifest_path),
            "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        print("MANIFEST", group, len(rows), sha(manifest_path), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", nargs="+")
    args = parser.parse_args()
    for group in args.groups:
        extract_group(group)


if __name__ == "__main__":
    main()
