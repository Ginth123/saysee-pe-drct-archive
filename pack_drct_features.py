"""Package one completed DRCT PE feature set for transfer and future replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
from pathlib import Path

import numpy as np


ROOT = Path("/root/saysee_pe_v7/drct_v1")
PE_SHA = "516a20fb30394cc8080344c32d7e49e0e575cf2c6d141977207bf94b3bec192f"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("group")
    args = parser.parse_args()
    group = args.group
    if group != "coco_train_cal" and not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", group):
        parser.error("Invalid group name")
    suffix = "" if group == "coco_train_cal" else "_val2017"
    manifest = ROOT / "manifests" / f"{group}{suffix}.json"
    manifest_status = manifest.with_suffix(".status.json")
    rows = json.loads(manifest.read_text())
    status = json.loads(manifest_status.read_text())
    count = 4096 if group == "coco_train_cal" else 5000
    if len(rows) != count or not status["complete"] or status["manifest_sha256"] != sha(manifest):
        raise ValueError("Group manifest is incomplete")
    feature_dir = ROOT / "features" / group
    config_path = feature_dir / "config.json"
    config = json.loads(config_path.read_text())
    progress = json.loads((feature_dir / "progress.json").read_text())
    if (config["manifest_sha256"] != sha(manifest) or config["checkpoint_sha256"] != PE_SHA
            or not progress["complete"] or progress["completed"] != count):
        raise ValueError("Group features are incomplete")
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    files = [config_path, feature_dir / "progress.json", manifest, manifest_status]
    for start in range(0, count, 64):
        end = min(start + 64, count)
        shard = feature_dir / f"{start:07d}.npz"
        receipt_path = shard.with_suffix(".json")
        receipt = json.loads(receipt_path.read_text())
        if (receipt["fingerprint"] != fingerprint or receipt["count"] != end - start
                or receipt["sha256"] != sha(shard)):
            raise ValueError(f"PE shard differs: {group} {start}")
        with np.load(shard, allow_pickle=False) as data:
            if data["z"].shape != (end - start, 5, 1280) or not np.array_equal(data["indices"], np.arange(start, end)):
                raise ValueError(f"Feature shape/order differs: {group} {start}")
        files.extend((shard, receipt_path))
    output = ROOT / "backup" / f"pe_drct_v1_{group}_features.tar"
    output.parent.mkdir(parents=True, exist_ok=True)
    receipt_path = output.with_suffix(".tar.json")
    if output.is_file() and receipt_path.is_file():
        cached = json.loads(receipt_path.read_text())
        if (cached.get("sha256") == sha(output) and cached.get("images") == count
                and cached.get("manifest_sha256") == sha(manifest)
                and cached.get("feature_config_sha256") == sha(config_path)):
            print("PACKAGE_CACHED", group, cached["sha256"], flush=True)
            return
    partial = output.with_suffix(".tar.part")
    with tarfile.open(partial, "w") as tar:
        for path in files:
            tar.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
    partial.replace(output)
    record = {
        "name": output.name, "sha256": sha(output), "bytes": output.stat().st_size,
        "group": group, "images": count, "feature_shards": (count + 63) // 64,
        "manifest_sha256": sha(manifest), "feature_config_sha256": sha(config_path),
        "pe_checkpoint_sha256": PE_SHA,
    }
    partial_receipt = receipt_path.with_suffix(".json.part")
    partial_receipt.write_text(json.dumps(record, indent=2))
    partial_receipt.replace(receipt_path)
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
