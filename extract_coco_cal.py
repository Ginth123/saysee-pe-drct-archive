"""Extract the same frozen PE blur trajectory for held-out COCO training photos."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch


BASE = Path("/root/saysee_pe_v7")
ROOT = BASE / "drct_v1"
sys.path.insert(0, str(BASE / "code"))
from extract_fresh import gpu_guard, load, sequence  # noqa: E402
from extract_drct_features import atomic_json, sha  # noqa: E402


def main() -> None:
    manifest = ROOT / "manifests/coco_train_cal.json"
    status = json.loads((ROOT / "manifests/coco_train_cal.status.json").read_text())
    rows = json.loads(manifest.read_text())
    if not status["complete"] or status["manifest_sha256"] != sha(manifest) or len(rows) != 4096:
        raise ValueError("COCO calibration manifest is incomplete")
    output = ROOT / "features/coco_train_cal"
    output.mkdir(parents=True, exist_ok=True)
    batch = 32
    config = {
        "model": "PE-Core-G14-448",
        "checkpoint_sha256": "516a20fb30394cc8080344c32d7e49e0e575cf2c6d141977207bf94b3bec192f",
        "manifest_sha256": sha(manifest),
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
    if config_path.is_file() and json.loads(config_path.read_text()) != config:
        raise ValueError("COCO calibration feature configuration changed")
    atomic_json(config_path, config)
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    gpu_guard()
    model = load()
    model.visual.cuda()
    for start in range(0, len(rows), 64):
        end = min(start + 64, len(rows))
        shard = output / f"{start:07d}.npz"
        receipt_path = shard.with_suffix(".json")
        if shard.is_file() and receipt_path.is_file():
            receipt = json.loads(receipt_path.read_text())
            if receipt["fingerprint"] != fingerprint or receipt["count"] != end - start or receipt["sha256"] != sha(shard):
                raise ValueError(f"Corrupt COCO calibration feature shard: {shard}")
        else:
            gpu_guard()
            try:
                z = sequence(model, rows[start:end], amp=True, batch=batch)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                z = sequence(model, rows[start:end], amp=True, batch=8)
            if z.shape != (end - start, 5, 1280) or not np.isfinite(z).all():
                raise ValueError("Invalid COCO calibration PE trajectories")
            partial = shard.with_suffix(".part")
            with partial.open("wb") as stream:
                np.savez(stream, z=z, indices=np.arange(start, end))
            partial.replace(shard)
            atomic_json(receipt_path, {"fingerprint": fingerprint, "count": end - start, "sha256": sha(shard)})
        atomic_json(output / "progress.json", {"complete": end == len(rows), "completed": end, "total": len(rows)})
        if end % 512 == 0 or end == len(rows):
            print("COCO_CAL_PE_EXTRACTED", end, len(rows), flush=True)


if __name__ == "__main__":
    main()
