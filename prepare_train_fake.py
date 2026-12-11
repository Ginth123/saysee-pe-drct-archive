"""Select original-format DRCT train2017 fakes for label-safe score tuning."""

from __future__ import annotations

import contextlib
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
GROUPS = (
    "ldm-text2im-large-256", "stable-diffusion-v1-4",
    "stable-diffusion-2-1", "stable-diffusion-xl-base-1.0",
)
SEED = "PE-DRCT-train2017-four-generator-development-v1"
COUNT = 512
REVISION = "ba2d7a24fa10a4731ffdc0dcea1ed99bcefc5ec9"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    partial.write_text(json.dumps(value, indent=2))
    partial.replace(path)


def main():
    val_ids = {row["group_id"] for row in json.loads(
        (ROOT / "manifests/real_val2017.json").read_text())}
    cal_ids = {row["group_id"] for row in json.loads(
        (ROOT / "manifests/coco_train_cal.json").read_text())}
    with contextlib.ExitStack() as stack:
        archives = {}
        members = {}
        receipts = {}
        for group in GROUPS:
            archive = ROOT / "archives/images" / f"{group}.zip"
            receipt = json.loads(archive.with_suffix(".zip.verified.json").read_text())
            if (receipt["size"] != archive.stat().st_size or receipt["sha256"] != sha(archive)
                    or receipt["dataset_revision"] != REVISION):
                raise ValueError(f"Official DRCT train archive differs: {group}")
            zf = stack.enter_context(zipfile.ZipFile(archive))
            lookup = {}
            for info in zf.infolist():
                name = info.filename.replace("\\", "/")
                match = re.search(r"(?:^|/)train2017/([0-9]{12}\.(?:jpg|jpeg|png|webp))$", name, re.I)
                if match and not info.is_dir():
                    stem = Path(match.group(1)).stem
                    if stem in lookup:
                        raise ValueError(f"Duplicate train ID in {group}: {stem}")
                    lookup[stem] = info
            if len(lookup) != 118287:
                raise ValueError(f"Unexpected train2017 population: {group} {len(lookup)}")
            archives[group] = zf
            members[group] = lookup
            receipts[group] = receipt["sha256"]
        common = set.intersection(*(set(members[group]) for group in GROUPS))
        eligible = common - val_ids - cal_ids
        if len(eligible) < COUNT:
            raise ValueError("Insufficient disjoint DRCT train2017 IDs")
        chosen = sorted(eligible, key=lambda ident: hashlib.sha256(
            f"{SEED}:{ident}".encode()).digest())[:COUNT]
        selection = {
            "complete": True, "selection_seed": SEED, "count_per_generator": COUNT,
            "groups": GROUPS, "source_population": 118287,
            "excluded_coco_calibration_ids": len(cal_ids),
            "val_id_overlap": 0, "calibration_id_overlap": 0,
            "selected_ids": chosen, "archive_sha256": receipts,
        }
        selection_path = ROOT / "manifests/train_fake_selection.json"
        atomic_json(selection_path, selection)
        for group in GROUPS:
            output_dir = ROOT / "images/train_fake" / group
            output_dir.mkdir(parents=True, exist_ok=True)
            rows = []
            zf = archives[group]
            for index, ident in enumerate(chosen):
                info = members[group][ident]
                basename = Path(info.filename.replace("\\", "/")).name
                output = output_dir / basename
                if output.is_file() and output.stat().st_size == info.file_size:
                    crc = 0
                    with output.open("rb") as source:
                        for block in iter(lambda: source.read(4 * 1024 * 1024), b""):
                            crc = zlib.crc32(block, crc)
                    if crc != info.CRC:
                        raise ValueError(f"Existing train fake image CRC differs: {group} {ident}")
                else:
                    partial = output.with_suffix(output.suffix + ".part")
                    with zf.open(info) as source, partial.open("wb") as target:
                        shutil.copyfileobj(source, target, length=4 * 1024 * 1024)
                    if partial.stat().st_size != info.file_size:
                        raise ValueError(f"Train fake extraction byte count differs: {group} {ident}")
                    partial.replace(output)
                with Image.open(output) as image:
                    width, height = image.size
                    fmt = image.format
                    image.verify()
                if min(width, height) < 1 or fmt is None:
                    raise ValueError(f"Invalid train fake image: {group} {ident}")
                rows.append({
                    "path": str(output), "source_id": f"DRCT-2M/{group}/train2017/{basename}",
                    "source": f"DRCT-2M_{group}_train2017", "subset": group,
                    "label": 1, "group_id": ident, "sha256": sha(output),
                    "width": width, "height": height, "format": fmt,
                    "pixel_storage": "original_image", "source_commit": REVISION,
                })
                if (index + 1) % 128 == 0:
                    print("TRAIN_FAKE_EXTRACTED", group, index + 1, COUNT, flush=True)
            manifest = ROOT / "manifests" / f"train_fake_{group}.json"
            atomic_json(manifest, rows)
            atomic_json(manifest.with_suffix(".status.json"), {
                "complete": True, "group": group, "count": COUNT,
                "manifest_sha256": sha(manifest),
                "selection_sha256": sha(selection_path),
                "source_archive_sha256": receipts[group],
                "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            })
            print("TRAIN_FAKE_MANIFEST", group, COUNT, sha(manifest), flush=True)


if __name__ == "__main__":
    main()
