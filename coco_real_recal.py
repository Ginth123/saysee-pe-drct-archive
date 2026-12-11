"""Real-only COCO nuisance refit; frozen PE, predictor, score weights and architecture."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path("/root/saysee_pe_v7/drct_v1")
BACKUP = Path("/mnt/pe_full_test_v25")
sys.path.insert(0, str(BACKUP / "replay_bundle"))
from conditional_calibration import ConditionalCalibration, nuisance  # noqa: E402
from reverse_direction import reverse_sequence  # noqa: E402
from rescore_saved_pe_features import score_batch  # noqa: E402

MODEL_SHA = "04aec9670ac7a5a40a8fcc9440e50b39783454a79d0c56d315d835ca38ac6e21"
SELECTION_SHA = "52bf1924b052f173169cbce00d56af2d4b8f84884888c552c48ba571eb5a43f5"
PE_SHA = "516a20fb30394cc8080344c32d7e49e0e575cf2c6d141977207bf94b3bec192f"
SPLIT_SEED = "PE-DRCT-COCO-recal-fit3072-holdout1024-v1"
ALPHA = 0.07


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    partial.write_text(json.dumps(value, indent=2))
    partial.replace(path)


def load_rows(group: str) -> tuple[list[dict], str]:
    suffix = "" if group == "coco_train_cal" else "_val2017"
    path = ROOT / "manifests" / f"{group}{suffix}.json"
    status = json.loads(path.with_suffix(".status.json").read_text())
    rows = json.loads(path.read_text())
    expected = 4096 if group == "coco_train_cal" else 5000
    digest = sha(path)
    if len(rows) != expected or not status["complete"] or status["manifest_sha256"] != digest:
        raise ValueError(f"Manifest incomplete or changed: {group}")
    return rows, digest


def shards(group: str, rows: list[dict], manifest_sha: str):
    feature_dir = ROOT / "features" / group
    config = json.loads((feature_dir / "config.json").read_text())
    progress = json.loads((feature_dir / "progress.json").read_text())
    if (config["manifest_sha256"] != manifest_sha or config["checkpoint_sha256"] != PE_SHA
            or not progress["complete"] or progress["completed"] != len(rows)):
        raise ValueError(f"PE features differ or incomplete: {group}")
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    for start in range(0, len(rows), 64):
        end = min(start + 64, len(rows))
        shard = feature_dir / f"{start:07d}.npz"
        receipt = json.loads(shard.with_suffix(".json").read_text())
        if (receipt["fingerprint"] != fingerprint or receipt["count"] != end - start
                or receipt["sha256"] != sha(shard)):
            raise ValueError(f"PE shard differs: {group} {start}")
        with np.load(shard, allow_pickle=False) as data:
            z = data["z"]
            if z.shape != (end - start, 5, 1280) or not np.array_equal(data["indices"], np.arange(start, end)):
                raise ValueError(f"PE shard order/shape differs: {group} {start}")
        yield start, end, z


def stage_arrays(package: dict, z: np.ndarray, rows: list[dict]):
    residual = package["model"].residuals(reverse_sequence(z)).astype("float64")
    norm = package["norm"]
    q = np.mean(np.abs((residual - norm["center"]) / np.sqrt(norm["variance"])), axis=2)
    x = nuisance(z, rows)
    if q.shape != (len(rows), 4) or not np.isfinite(q).all() or not np.isfinite(x).all():
        raise ValueError("Invalid blur-to-clear stage errors or nuisance features")
    return q, x


def get_calibration(package: dict, weights: np.ndarray) -> tuple[dict, float, dict]:
    rows, digest = load_rows("coco_train_cal")
    val_rows, _ = load_rows("real")
    if {row["group_id"] for row in rows} & {row["group_id"] for row in val_rows}:
        raise ValueError("COCO real-only calibration overlaps DRCT val2017")
    pairs = [stage_arrays(package, z, rows[start:end])
             for start, end, z in shards("coco_train_cal", rows, digest)]
    q = np.concatenate([pair[0] for pair in pairs])
    x = np.concatenate([pair[1] for pair in pairs])
    order = sorted(range(len(rows)), key=lambda i: hashlib.sha256(
        f"{SPLIT_SEED}:{rows[i]['group_id']}".encode()).digest())
    fit = np.array(order[:3072], dtype=int)
    holdout = np.array(order[3072:], dtype=int)
    if len(set(fit) & set(holdout)) or len(holdout) != 1024:
        raise ValueError("Real-only calibration split differs")
    updated = dict(package)
    updated["calibrator"] = ConditionalCalibration().fit(q[fit], x[fit])
    cal = updated["calibrator"]
    u = (cal.residual(q[holdout], x[holdout]) - cal.center) / cal.scale
    scores = np.average(u, axis=1, weights=weights)
    if not np.isfinite(scores).all():
        raise ValueError("Real-only holdout scores are nonfinite")
    k = math.ceil((len(scores) + 1) * (1 - ALPHA))
    threshold = float(np.sort(scores)[k - 1])
    metadata = {
        "complete": True, "method": "same signed four-stage blur-to-clear score; COCO real-only nuisance Ridge refit",
        "frozen_pe_sha256": PE_SHA, "frozen_predictor_sha256": MODEL_SHA,
        "score_selection_sha256": SELECTION_SHA,
        "fit_real": len(fit), "threshold_real": len(holdout),
        "fit_threshold_id_overlap": 0, "test_id_overlap": 0,
        "split_seed": SPLIT_SEED, "target_real_fpr": ALPHA,
        "threshold": threshold,
        "holdout_real_fpr": float(np.mean(scores > threshold)),
        "coco_manifest_sha256": digest,
        "recalibration_code_sha256": sha(Path(__file__)),
        "test_labels_used_for_training_or_threshold": False,
    }
    return updated, threshold, metadata


def group_scores(group: str, package: dict, weights: np.ndarray) -> np.ndarray:
    rows, digest = load_rows(group)
    parts = [score_batch(package, z, rows[start:end], weights)
             for start, end, z in shards(group, rows, digest)]
    scores = np.concatenate(parts)
    if scores.shape != (5000,) or not np.isfinite(scores).all():
        raise ValueError(f"Recalibrated scores invalid: {group}")
    output = ROOT / "scores" / f"coco_recal_{group}.npz"
    partial = output.with_suffix(".part")
    with partial.open("wb") as stream:
        np.savez_compressed(stream, scores=scores,
                            group_ids=np.array([row["group_id"] for row in rows]))
    partial.replace(output)
    return scores


def metrics(real: np.ndarray, fake: np.ndarray, threshold: float) -> dict:
    y = np.r_[np.zeros(5000, dtype=np.int8), np.ones(5000, dtype=np.int8)]
    values = np.r_[real, fake]
    specificity = np.mean(real <= threshold)
    recall = np.mean(fake > threshold)
    return {
        "auroc": float(roc_auc_score(y, values)),
        "ap": float(average_precision_score(y, values)),
        "acc": float((specificity + recall) / 2),
        "bacc": float((specificity + recall) / 2),
        "real_fpr": float(1 - specificity),
        "fake_recall": float(recall),
        "n_real": 5000, "n_fake": 5000,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", nargs="+", help="DRCT generated-image groups to evaluate")
    args = parser.parse_args()
    model_path = BACKUP / "metadata/models.joblib"
    selection_path = BACKUP / "metadata/weighted_signed_selection.json"
    if sha(model_path) != MODEL_SHA or sha(selection_path) != SELECTION_SHA:
        raise ValueError("Archived predictor or scoring recipe differs")
    torch.set_num_threads(4)
    selection = json.loads(selection_path.read_text())
    weights = np.asarray(selection["stage_weights"], dtype=float)
    if not selection["complete"] or weights.tolist() != [1.0, 1.0, 2.0, 1.0]:
        raise ValueError("Archived four-stage signed weights differ")
    package = joblib.load(model_path)
    updated, threshold, metadata = get_calibration(package, weights)
    model_output = ROOT / "backup/coco_realonly_recalibrated_package.joblib"
    model_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(updated, model_output, compress=3)
    metadata["recalibrated_package_sha256"] = sha(model_output)
    atomic_json(ROOT / "results/coco_realonly_recalibration.json", metadata)
    real = group_scores("real", updated, weights)
    per = {group: metrics(real, group_scores(group, updated, weights), threshold)
           for group in args.groups}
    keys = ("auroc", "ap", "acc", "bacc", "real_fpr", "fake_recall")
    report = {
        "complete": len(per) == 16,
        "evaluation": "DRCT-2M official val2017 original-format transfer; exploratory real-only domain adaptation",
        "calibration": metadata,
        "per_generator": per,
        "macro": {key: float(np.mean([row[key] for row in per.values()])) for key in keys},
        "generator_count": len(per),
        "test_labels_used_for_training_or_threshold": False,
    }
    atomic_json(ROOT / "results/coco_realonly_recalibrated.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
