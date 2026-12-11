"""Frozen PE-Core-G14-448, original pixels, four Gaussian blur steps, five crops."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


BASE = Path("/root/saysee_pe_v7")
ROOT = BASE / "drct_v1"
sys.path.insert(0, str(BASE / "code"))
from extract_fresh import gpu_guard, load, sequence  # noqa: E402


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def extract_group(model, group: str, batch: int) -> None:
    manifest_path = ROOT / "manifests" / f"{group}_val2017.json"
    status_path = ROOT / "manifests" / f"{group}_val2017.status.json"
    rows = json.loads(manifest_path.read_text())
    status = json.loads(status_path.read_text())
    if len(rows) != 5000 or not status["complete"] or status["manifest_sha256"] != sha(manifest_path):
        raise ValueError(f"Unverified DRCT manifest: {group}")
    output = ROOT / "features" / group
    output.mkdir(parents=True, exist_ok=True)
    config = {
        "model": "PE-Core-G14-448",
        "checkpoint_sha256": "516a20fb30394cc8080344c32d7e49e0e575cf2c6d141977207bf94b3bec192f",
        "manifest_sha256": sha(manifest_path),
        "extract_sha256": sha(Path(__file__)),
        "extract_core_sha256": sha(BASE / "code/extract_fresh.py"),
        "preprocess_sha256": sha(BASE / "code/preprocess.py"),
        "gaussian_sha256": sha(BASE / "code/trajectory_core.py"),
        "precision": "FP16_encoder_FP32_Gaussian_and_normalization_no_TF32",
        "physical_order": [0, 1, 2, 3, 4],
        "crop_pooling": "mean_5_unit_crops_no_postnorm",
        "batch": batch,
    }
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"Feature configuration changed: {group}")
    atomic_json(config_path, config)
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    for start in range(0, len(rows), 64):
        end = min(start + 64, len(rows))
        shard = output / f"{start:07d}.npz"
        receipt_path = shard.with_suffix(".json")
        if shard.is_file() and receipt_path.is_file():
            receipt = json.loads(receipt_path.read_text())
            if (receipt.get("fingerprint") != fingerprint or receipt.get("count") != end - start
                    or receipt.get("sha256") != sha(shard)):
                raise ValueError(f"Corrupt cached PE shard: {shard}")
        else:
            gpu_guard()
            try:
                values = sequence(model, rows[start:end], amp=True, batch=batch)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                values = sequence(model, rows[start:end], amp=True, batch=8)
            if values.shape != (end - start, 5, 1280) or not np.isfinite(values).all():
                raise ValueError(f"Invalid PE trajectory: {group} {start}")
            partial = shard.with_suffix(".part")
            with partial.open("wb") as stream:
                np.savez(stream, z=values, indices=np.arange(start, end))
            partial.replace(shard)
            atomic_json(receipt_path, {"fingerprint": fingerprint,
                                       "count": end - start, "sha256": sha(shard)})
        atomic_json(output / "progress.json", {"complete": end == len(rows),
                                                "completed": end, "total": len(rows),
                                                "group": group})
        if end % 512 == 0 or end == len(rows):
            print("PE_EXTRACTED", group, end, len(rows), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", nargs="+")
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    if args.batch < 1 or args.batch > 64:
        parser.error("batch must be 1..64")
    gpu_guard()
    model = load()
    model.visual.cuda()
    for group in args.groups:
        extract_group(model, group, args.batch)
    atomic_json(ROOT / "features" / "last_run.json", {
        "groups": args.groups, "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})


if __name__ == "__main__":
    main()
