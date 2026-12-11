"""Reassemble official DRCT-2M split ZIPs, preserving component provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import time
import zipfile
from pathlib import Path


ROOT = Path("/root/saysee_pe_v7/drct_v1")
REVISION = "ba2d7a24fa10a4731ffdc0dcea1ed99bcefc5ec9"
GROUPS = (
    "stable-diffusion-inpainting",
    "stable-diffusion-2-inpainting",
    "stable-diffusion-xl-1.0-inpainting-0.1",
)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def merge(group: str) -> None:
    if group not in GROUPS:
        raise ValueError(group)
    directory = ROOT / "archives/images"
    parts = [directory / f"{group}_split.z{i:02d}" for i in (1, 2, 3)]
    parts.append(directory / f"{group}_split.zip")
    components = []
    for part in parts:
        receipt_path = part.with_suffix(part.suffix + ".verified.json")
        receipt = json.loads(receipt_path.read_text())
        if receipt["sha256"] != sha(part) or receipt["size"] != part.stat().st_size:
            raise ValueError(f"Split component changed: {part}")
        components.append({"filename": part.name, "sha256": receipt["sha256"], "size": receipt["size"]})
    output = directory / f"{group}.zip"
    output_receipt = output.with_suffix(".zip.verified.json")
    if output.is_file() and output_receipt.is_file():
        cached = json.loads(output_receipt.read_text())
        if cached.get("components") == components and cached.get("sha256") == sha(output):
            print("MERGE_CACHED", group, output.stat().st_size, flush=True)
            return
    temporary = directory / f"{group}.merged.part.zip"
    if temporary.exists():
        temporary.unlink()
    subprocess.run(["zip", "-F", str(parts[-1]), "--out", str(temporary)],
                   check=True, timeout=7200)
    with zipfile.ZipFile(temporary) as zf:
        names = [item.filename.replace("\\", "/") for item in zf.infolist() if not item.is_dir()]
        count = sum(bool(re.search(r"(?:^|/)val2017/[^/]+\.(?:jpg|jpeg|png|webp)$", name, re.I)) for name in names)
    if count != 5000:
        raise ValueError(f"Merged ZIP has {count} val2017 images, expected 5000: {group}")
    merged_sha = sha(temporary)
    temporary.replace(output)
    receipt = {"source": f"official_split:{group}", "dataset_revision": REVISION,
               "size": output.stat().st_size, "sha256": merged_sha,
               "val2017_count": count, "components": components,
               "verified_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    partial_receipt = output_receipt.with_suffix(output_receipt.suffix + ".part")
    partial_receipt.write_text(json.dumps(receipt, indent=2))
    partial_receipt.replace(output_receipt)
    print("MERGED", group, count, output.stat().st_size, merged_sha, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", nargs="+", choices=GROUPS)
    arguments = parser.parse_args()
    for name in arguments.groups:
        merge(name)
