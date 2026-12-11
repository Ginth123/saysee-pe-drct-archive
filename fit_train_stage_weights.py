"""Fit four blur-to-clear residual weights on disjoint DRCT train2017 only."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from coco_real_recal import BACKUP, MODEL_SHA, ROOT, SELECTION_SHA, sha, stage_arrays
from screen_stage_scores import stages as val_stages


GROUPS = (
    "ldm-text2im-large-256", "stable-diffusion-v1-4",
    "stable-diffusion-2-1", "stable-diffusion-xl-base-1.0",
)
SEED = "PE-DRCT-train2017-four-stage-weight-fit-v1"
ALPHA = 0.07


def split(ids: list[str], n_train: int, n_validation: int, n_threshold: int = 0):
    order = sorted(range(len(ids)), key=lambda i: hashlib.sha256(
        f"{SEED}:{ids[i]}".encode()).digest())
    if len(order) != n_train + n_validation + n_threshold:
        raise ValueError("Unexpected real/fake split population")
    a = np.array(order[:n_train], dtype=int)
    b = np.array(order[n_train:n_train + n_validation], dtype=int)
    c = np.array(order[n_train + n_validation:], dtype=int)
    return a, b, c


def train_fake_stages(group: str, package: dict):
    manifest = ROOT / "manifests" / f"train_fake_{group}.json"
    status = json.loads(manifest.with_suffix(".status.json").read_text())
    rows = json.loads(manifest.read_text())
    if len(rows) != 512 or not status["complete"] or status["manifest_sha256"] != sha(manifest):
        raise ValueError(f"Train fake manifest differs: {group}")
    directory = ROOT / "features" / f"train_fake_{group}"
    progress = json.loads((directory / "progress.json").read_text())
    config = json.loads((directory / "config.json").read_text())
    if not progress["complete"] or progress["completed"] != 512 or config["manifest_sha256"] != sha(manifest):
        raise ValueError(f"Train fake PE features incomplete: {group}")
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    cal = package["calibrator"]
    parts = []
    for start in range(0, 512, 64):
        shard = directory / f"{start:07d}.npz"
        receipt = json.loads(shard.with_suffix(".json").read_text())
        if receipt["fingerprint"] != fingerprint or receipt["count"] != 64 or receipt["sha256"] != sha(shard):
            raise ValueError(f"Train fake PE shard differs: {group} {start}")
        with np.load(shard, allow_pickle=False) as data:
            z = data["z"]
            if z.shape != (64, 5, 1280) or not np.array_equal(data["indices"], np.arange(start, start + 64)):
                raise ValueError(f"Train fake feature order/shape differs: {group} {start}")
        q, x = stage_arrays(package, z, rows[start:start + 64])
        u = (cal.residual(q, x) - cal.center) / cal.scale
        if u.shape != (64, 4) or not np.isfinite(u).all():
            raise ValueError(f"Train fake stage scores invalid: {group} {start}")
        parts.append(u)
    return rows, np.concatenate(parts), sha(manifest)


def main():
    model_path = BACKUP / "metadata/models.joblib"
    selection_path = BACKUP / "metadata/weighted_signed_selection.json"
    if sha(model_path) != MODEL_SHA or sha(selection_path) != SELECTION_SHA:
        raise ValueError("Archived predictor or original stage selection changed")
    torch.set_num_threads(4)
    package = joblib.load(model_path)
    real_manifest = ROOT / "manifests/coco_train_cal.json"
    real_rows = json.loads(real_manifest.read_text())
    if len(real_rows) != 4096:
        raise ValueError("COCO train2017 real-only reference incomplete")
    val_ids = {row["group_id"] for row in json.loads(
        (ROOT / "manifests/real_val2017.json").read_text())}
    real_ids = {row["group_id"] for row in real_rows}
    if real_ids & val_ids:
        raise ValueError("Real train2017 and val2017 IDs overlap")
    real_u = val_stages("coco_train_cal", package)
    real_fit, real_val, real_threshold = split(
        [row["group_id"] for row in real_rows], 2048, 1024, 1024)
    fake = {group: train_fake_stages(group, package) for group in GROUPS}
    if any({row["group_id"] for row in fake[group][0]} & (real_ids | val_ids)
           for group in GROUPS):
        raise ValueError("Fake development IDs overlap real calibration or DRCT test")
    fake_fit = {}
    fake_val = {}
    for group, (rows, values, _) in fake.items():
        train, val, _ = split([row["group_id"] for row in rows], 384, 128)
        fake_fit[group] = values[train]
        fake_val[group] = values[val]
    x_train = np.concatenate([real_u[real_fit], *(fake_fit[group] for group in GROUPS)])
    y_train = np.r_[np.zeros(len(real_fit), dtype=int),
                    np.ones(sum(len(fake_fit[group]) for group in GROUPS), dtype=int)]
    scaler = StandardScaler().fit(x_train)
    x_scaled = scaler.transform(x_train)
    choices = []
    for strength in (0.01, 0.1, 1.0, 10.0):
        classifier = LogisticRegression(C=strength, class_weight="balanced", max_iter=1000,
                                        solver="lbfgs", random_state=0).fit(x_scaled, y_train)
        weights = classifier.coef_[0] / scaler.scale_
        real_values = real_u[real_val] @ weights
        aucs = {group: float(roc_auc_score(
            np.r_[np.zeros(len(real_val), dtype=int), np.ones(len(fake_val[group]), dtype=int)],
            np.r_[real_values, fake_val[group] @ weights])) for group in GROUPS}
        choices.append({"C": strength, "weights": weights.tolist(),
                        "macro_val_auroc": float(np.mean(list(aucs.values()))),
                        "min_val_auroc": float(min(aucs.values())),
                        "per_generator_val_auroc": aucs})
    selected = max(choices, key=lambda row: (row["macro_val_auroc"], row["min_val_auroc"], -row["C"]))
    weights = np.asarray(selected["weights"])
    threshold_real_scores = real_u[real_threshold] @ weights
    k = math.ceil((len(threshold_real_scores) + 1) * (1 - ALPHA))
    threshold = float(np.sort(threshold_real_scores)[k - 1])
    real_val_scores = real_u[real_val] @ weights
    validation = {
        group: {
            "auroc": selected["per_generator_val_auroc"][group],
            "bacc": float((np.mean(real_val_scores <= threshold)
                           + np.mean(fake_val[group] @ weights > threshold)) / 2),
            "fake_recall": float(np.mean(fake_val[group] @ weights > threshold)),
        } for group in GROUPS
    }
    output = {
        "complete": True,
        "method": "same frozen PE and real-only blur-to-clear predictor; train2017-fitted four residual weights",
        "predictor_sha256": MODEL_SHA, "base_score_selection_sha256": SELECTION_SHA,
        "real_train": len(real_fit), "real_validation": len(real_val),
        "real_threshold": len(real_threshold),
        "fake_train_per_generator": 384, "fake_validation_per_generator": 128,
        "generator_groups": list(GROUPS), "selection_seed": SEED,
        "selection_rule": "maximum macro AUROC on train2017 validation groups",
        "hyperparameter_choices": choices,
        "selected": selected, "weights": weights.tolist(),
        "target_real_fpr": ALPHA, "threshold": threshold,
        "real_threshold_empirical_fpr": float(np.mean(threshold_real_scores > threshold)),
        "train2017_validation": validation,
        "coco_real_manifest_sha256": sha(real_manifest),
        "fake_train_manifest_sha256": {group: fake[group][2] for group in GROUPS},
        "test_labels_used_for_fit_or_threshold": False,
        "test_image_ids_used_for_fit_or_threshold": False,
        "code_sha256": sha(Path(__file__)),
    }
    target = ROOT / "results/train2017_fitted_stage_weights.json"
    partial = target.with_suffix(".part")
    partial.write_text(json.dumps(output, indent=2))
    partial.replace(target)
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
