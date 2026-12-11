"""Resumable, hash-verified downloads from the DRCT-2M Git LFS repo and COCO."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


ROOT = Path("/root/saysee_pe_v7/drct_v1")
INDEX = ROOT / "official_dataset_index"
REVISION = "ba2d7a24fa10a4731ffdc0dcea1ed99bcefc5ec9"
LFS_BATCH = "https://www.modelscope.cn/datasets/BokingChen/DRCT-2M.git/info/lfs/objects/batch"
COCO_ARCHIVES = {
    "coco/val2017.zip": {
        "url": "https://scidata.sjtu.edu.cn/records/7rp0x-d6e31/files/val2017.zip?download=1",
        "md5": "442b8da7639aecaf257c1dceb8ba8c80",
        "sha256": "4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05",
        "size": 815585330,
    },
    "coco/train2017.zip": {
        "url": "https://scidata.sjtu.edu.cn/records/7rp0x-d6e31/files/train2017.zip?download=1",
        "md5": "cced6f7f71b7629ddf16f17bbcfab6b2",
        "sha256": "69a8bb58ea5f8f99d24875f21416de2e9ded3178e903f1f7603e283b9e06d929",
        "size": 19336861798,
    },
}


def digest(path: Path, algorithm: str = "sha256") -> str:
    h = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def lfs_info(name: str) -> tuple[str, int]:
    assert subprocess.check_output(["git", "-C", str(INDEX), "rev-parse", "HEAD"], text=True).strip() == REVISION
    pointer = subprocess.check_output(["git", "-C", str(INDEX), "show", f"HEAD:{name}"], text=True)
    sha = re.search(r"^oid sha256:([0-9a-f]{64})$", pointer, re.MULTILINE)
    size = re.search(r"^size (\d+)$", pointer, re.MULTILINE)
    if not sha or not size:
        raise ValueError(f"Not a Git LFS pointer: {name}")
    return sha.group(1), int(size.group(1))


def lfs_action(sha: str, size: int) -> tuple[str, dict[str, str]]:
    body = {"operation": "download", "transfers": ["basic"], "objects": [{"oid": sha, "size": size}]}
    headers = {"Accept": "application/vnd.git-lfs+json", "Content-Type": "application/vnd.git-lfs+json"}
    response = requests.post(LFS_BATCH, json=body, headers=headers, timeout=45)
    response.raise_for_status()
    item = response.json()["objects"][0]
    if item.get("error") or item.get("oid") != sha or item.get("size") != size:
        raise ValueError(f"LFS object mismatch for {sha}: {item.get('error')}")
    action = item["actions"]["download"]
    return action["href"], action.get("header", {})


def fetch(name: str) -> dict:
    is_coco = name in COCO_ARCHIVES
    if is_coco:
        expected_sha, expected_size = COCO_ARCHIVES[name]["sha256"], COCO_ARCHIVES[name]["size"]
        target = ROOT / "archives" / name
    else:
        expected_sha, expected_size = lfs_info(name)
        target = ROOT / "archives" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    receipt = target.with_suffix(target.suffix + ".verified.json")
    if target.is_file() and receipt.is_file():
        data = json.loads(receipt.read_text())
        if data.get("sha256") == digest(target) and data.get("source") == name:
            print("CACHED", name, target.stat().st_size, flush=True)
            return data
    part = target.with_suffix(target.suffix + ".part")
    for attempt in range(12):
        offset = part.stat().st_size if part.exists() else 0
        if expected_size is not None and offset > expected_size:
            raise ValueError(f"Partial exceeds expected size: {name}")
        if expected_size is not None and offset == expected_size:
            break
        if is_coco:
            url, base_headers = COCO_ARCHIVES[name]["url"], {}
        else:
            url, base_headers = lfs_action(expected_sha, expected_size)
        headers = dict(base_headers)
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as response:
                response.raise_for_status()
                if offset and response.status_code == 200:
                    # SJTU's public mirror currently ignores Range; restart safely.
                    print("RESTART_FULL_RESPONSE", name, offset, flush=True)
                    offset = 0
                elif offset:
                    start = response.headers.get("Content-Range", "")
                    if response.status_code != 206 or not start.startswith(f"bytes {offset}-"):
                        raise ValueError(f"Range resume rejected for {name}: {response.status_code} {start}")
                elif response.status_code not in (200, 206):
                    raise ValueError(f"Unexpected HTTP status: {response.status_code}")
                mode = "ab" if offset else "wb"
                with part.open(mode) as stream:
                    last_report = offset
                    for chunk in response.iter_content(chunk_size=4 * 1024 * 1024):
                        if chunk:
                            stream.write(chunk)
                            offset += len(chunk)
                            if offset - last_report >= 256 * 1024 * 1024:
                                print("DOWNLOADING", name, offset, expected_size, flush=True)
                                last_report = offset
            break
        except (requests.RequestException, OSError) as exc:
            print("RETRY", name, attempt + 1, type(exc).__name__, str(exc)[:180], flush=True)
            if attempt == 11:
                raise
            time.sleep(min(5 * (attempt + 1), 30))
    if expected_size is not None and part.stat().st_size != expected_size:
        raise ValueError(f"Incomplete LFS object: {name}: {part.stat().st_size} vs {expected_size}")
    actual_sha = digest(part)
    if expected_sha is not None and actual_sha != expected_sha:
        raise ValueError(f"Git LFS SHA256 mismatch: {name}")
    if is_coco and digest(part, "md5") != COCO_ARCHIVES[name]["md5"]:
        raise ValueError(f"COCO archive official MD5 mismatch: {name}")
    part.replace(target)
    data = {"source": name, "dataset_revision": REVISION if not is_coco else None,
            "size": target.stat().st_size, "sha256": actual_sha,
            "md5": COCO_ARCHIVES[name]["md5"] if is_coco else None,
            "verified_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    temporary = receipt.with_suffix(receipt.suffix + ".part")
    temporary.write_text(json.dumps(data, indent=2))
    temporary.replace(receipt)
    print("VERIFIED", name, data["size"], actual_sha, flush=True)
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+", help="Git LFS paths, coco/val2017.zip, or coco/train2017.zip")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error("workers must be 1..4")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch, name): name for name in args.names}
        errors = []
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                print("FAILED", futures[future], repr(exc), flush=True)
                errors.append(futures[future])
    if errors:
        raise SystemExit(f"Failed files: {errors}")


if __name__ == "__main__":
    main()
