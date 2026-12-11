"""Fetch only selected COCO train2017 images via official ZIP byte ranges."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import fsspec
from PIL import Image


PROJECT = Path(__file__).resolve().parent
ROOT = Path("E:/cv/data/drct_coco_train_cal")
URL = "http://images.cocodataset.org/zips/train2017.zip"
ARCHIVE_SIZE = 19336861798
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


def open_zip():
    stream = fsspec.open(URL, "rb", block_size=262144).open()
    return stream, zipfile.ZipFile(stream)


def selected_members() -> list[dict]:
    stream, zf = open_zip()
    try:
        if stream.size != ARCHIVE_SIZE:
            raise ValueError(f"COCO official ZIP size differs: {stream.size}")
        members = {}
        for info in zf.infolist():
            if info.is_dir() or not info.filename.startswith("train2017/") or not info.filename.endswith(".jpg"):
                continue
            basename = info.filename.rsplit("/", 1)[-1]
            if basename in members:
                raise ValueError(f"Duplicate COCO member: {basename}")
            members[basename] = info
        if len(members) != 118287:
            raise ValueError(f"Expected 118287 COCO train members, got {len(members)}")
        selected_names = sorted(members, key=lambda basename: hashlib.sha256(
            f"{SEED}/{basename}".encode()).hexdigest())[:COUNT]
        val_ids = {row["group_id"] for row in json.loads((PROJECT / "real_val2017.json").read_text())}
        if {Path(name).stem for name in selected_names} & val_ids:
            raise ValueError("COCO train selection overlaps val2017 test")
        return [{"filename": members[name].filename, "basename": name,
                 "size": members[name].file_size, "crc32": members[name].CRC}
                for name in selected_names]
    finally:
        zf.close()
        stream.close()


def fetch_batch(members: list[dict], worker: int) -> list[dict]:
    stream, zf = open_zip()
    completed = []
    try:
        for index, item in enumerate(members):
            basename = item["basename"]
            target = ROOT / "images" / basename
            receipt_path = ROOT / "receipts" / f"{basename}.json"
            if target.is_file() and receipt_path.is_file():
                old = json.loads(receipt_path.read_text())
                if (old["sha256"] == sha(target) and old["crc32"] == item["crc32"]
                        and old["size"] == item["size"]):
                    completed.append(old)
                    continue
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_suffix(".jpg.part")
            if part.exists():
                part.unlink()
            digest = hashlib.sha256()
            crc = 0
            size = 0
            with zf.open(item["filename"]) as source, part.open("wb") as sink:
                while True:
                    block = source.read(1024 * 1024)
                    if not block:
                        break
                    sink.write(block)
                    digest.update(block)
                    crc = zlib.crc32(block, crc)
                    size += len(block)
            if size != item["size"] or crc != item["crc32"]:
                raise ValueError(f"COCO ZIP image CRC/size differs: {basename}")
            with Image.open(part) as image:
                width, height = image.size
                fmt = image.format
                image.verify()
            if fmt != "JPEG" or min(width, height) < 1:
                raise ValueError(f"Unexpected COCO image format: {basename}")
            part.replace(target)
            receipt = {"filename": item["filename"], "basename": basename,
                       "size": size, "crc32": crc, "sha256": digest.hexdigest(),
                       "width": width, "height": height, "format": fmt}
            atomic_json(receipt_path, receipt)
            completed.append(receipt)
            if (index + 1) % 32 == 0:
                print("FETCHED", worker, index + 1, len(members), flush=True)
    finally:
        zf.close()
        stream.close()
    return completed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=COUNT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.limit <= COUNT or not 1 <= args.workers <= 8:
        parser.error("invalid limit or workers")
    selected = selected_members()
    to_fetch = selected[:args.limit]
    started = time.monotonic()
    partitions = [to_fetch[index::args.workers] for index in range(args.workers)]
    receipts = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch_batch, items, index) for index, items in enumerate(partitions) if items]
        for future in as_completed(futures):
            receipts.extend(future.result())
    if len(receipts) != args.limit:
        raise ValueError(f"Incomplete COCO selection: {len(receipts)}")
    print("COCO_FETCHED", args.limit, "SECONDS", time.monotonic() - started, flush=True)
    if args.limit == COUNT:
        records = sorted(receipts, key=lambda row: row["basename"])
        manifest = {
            "complete": True, "source_url": URL, "archive_size": ARCHIVE_SIZE,
            "selection_seed": SEED, "source_population": 118287,
            "count": len(records), "test_id_overlap": 0, "records": records,
        }
        manifest_path = ROOT / "selection.json"
        atomic_json(manifest_path, manifest)
        package = ROOT / "coco_train_cal.tar"
        partial = package.with_suffix(".tar.part")
        with tarfile.open(partial, "w") as tar:
            tar.add(manifest_path, arcname="selection.json")
            for item in records:
                tar.add(ROOT / "images" / item["basename"], arcname=f"images/{item['basename']}")
        partial.replace(package)
        package_sha = sha(package)
        atomic_json(ROOT / "coco_train_cal.tar.sha256.json", {
            "size": package.stat().st_size, "sha256": package_sha,
            "selection_sha256": sha(manifest_path), "count": COUNT,
        })
        print("COCO_CAL_PACKAGE", package, package.stat().st_size, package_sha, flush=True)


if __name__ == "__main__":
    main()
