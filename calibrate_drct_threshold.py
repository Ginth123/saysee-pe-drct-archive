"""Lock a DRCT-domain threshold using only disjoint COCO train2017 real images."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import joblib
import numpy as np
import torch


ROOT = Path("/root/saysee_pe_v7/drct_v1")
BACKUP = Path("/mnt/pe_full_test_v25")
sys.path.insert(0, str(BACKUP / "replay_bundle"))
from rescore_saved_pe_features import score_batch  # noqa: E402

MODEL_SHA = "04aec9670ac7a5a40a8fcc9440e50b39783454a79d0c56d315d835ca38ac6e21"
PE_SHA = "516a20fb30394cc8080344c32d7e49e0e575cf2c6d141977207bf94b3bec192f"
SELECTION_SHA = "52bf1924b052f173169cbce00d56af2d4b8f84884888c552c48ba571eb5a43f5"
ALPHA = 0.07


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    manifest = ROOT / "manifests/coco_train_cal.json"
    status = json.loads((ROOT / "manifests/coco_train_cal.status.json").read_text())
    rows = json.loads(manifest.read_text())
    if not status["complete"] or status["manifest_sha256"] != sha(manifest) or len(rows) != 4096:
        raise ValueError("COCO calibration manifest differs")
    features = ROOT / "features/coco_train_cal"
    config_path = features / "config.json"
    config = json.loads(config_path.read_text())
    if config["manifest_sha256"] != sha(manifest) or config["checkpoint_sha256"] != PE_SHA:
        raise ValueError("COCO calibration features differ")
    progress = json.loads((features / "progress.json").read_text())
    if not progress["complete"] or progress["completed"] != len(rows):
        raise ValueError("COCO calibration features incomplete")
    model_path = BACKUP / "metadata/models.joblib"
    selection_path = BACKUP / "metadata/weighted_signed_selection.json"
    if sha(model_path) != MODEL_SHA:
        raise ValueError("Archived two-layer predictor differs")
    if sha(selection_path) != SELECTION_SHA:
        raise ValueError("Archived four-stage score selection differs")
    selection = json.loads(selection_path.read_text())
    if not selection["complete"] or selection["stage_weights"] != [1., 1., 2., 1.]:
        raise ValueError("Archived four-stage score differs")
    torch.set_num_threads(4)
    package = joblib.load(model_path)
    weights = np.asarray(selection["stage_weights"], dtype=float)
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    score_parts = []
    for start in range(0, len(rows), 64):
        end = min(start + 64, len(rows))
        shard = features / f"{start:07d}.npz"
        receipt = json.loads(shard.with_suffix(".json").read_text())
        if receipt["fingerprint"] != fingerprint or receipt["count"] != end - start or receipt["sha256"] != sha(shard):
            raise ValueError(f"COCO calibration PE shard differs: {start}")
        with np.load(shard, allow_pickle=False) as data:
            z = data["z"]
            if z.shape != (end - start, 5, 1280) or not np.array_equal(data["indices"], np.arange(start, end)):
                raise ValueError(f"COCO calibration PE order differs: {start}")
        score_parts.append(score_batch(package, z, rows[start:end], weights))
    scores = np.concatenate(score_parts)
    if len(scores) != 4096 or not np.isfinite(scores).all():
        raise ValueError("Invalid COCO calibration scores")
    k = math.ceil((len(scores) + 1) * (1 - ALPHA))
    threshold = float(np.sort(scores)[k - 1])
    output = ROOT / "scores/coco_train_cal.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".part")
    with partial.open("wb") as stream:
        np.savez_compressed(stream, scores=scores, group_ids=np.array([r["group_id"] for r in rows]))
    partial.replace(output)
    result = {
        "complete": True, "population": "MSCOCO train2017 genuine-only, disjoint from val2017",
        "selection": "fixed deterministic SHA256 sample of 4096 from 118287 train images",
        "target_real_fpr": ALPHA, "n_real": len(scores), "order_statistic_k": k,
        "threshold": threshold, "empirical_calibration_fpr": float(np.mean(scores > threshold)),
        "manifest_sha256": sha(manifest), "feature_config_sha256": sha(config_path),
        "predictor_sha256": MODEL_SHA, "genimage_selection_sha256": sha(selection_path),
        "score_code_sha256": sha(Path(__file__)), "scores_sha256": sha(output),
        "test_labels_accessed": False,
    }
    target = ROOT / "results/coco_realonly_threshold.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".part")
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(target)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
