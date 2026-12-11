"""Development-only stage aggregation screen on two pilot generators.

The PE and blur-to-clear predictor remain fixed. Pilot labels select one score
variant; those two generators are thereafter development data, while the other
14 official DRCT generator groups remain untouched holdouts for that variant.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from coco_real_recal import BACKUP, MODEL_SHA, ROOT, SELECTION_SHA, load_rows, sha, shards, stage_arrays


PILOT = ("ldm-text2im-large-256", "stable-diffusion-v1-4")
ALPHA = 0.07


def stages(group: str, package: dict) -> np.ndarray:
    rows, digest = load_rows(group)
    calibration = package["calibrator"]
    parts = []
    for start, end, z in shards(group, rows, digest):
        q, x = stage_arrays(package, z, rows[start:end])
        u = (calibration.residual(q, x) - calibration.center) / calibration.scale
        if u.shape != (end - start, 4) or not np.isfinite(u).all():
            raise ValueError(f"Invalid four-stage score: {group} {start}")
        parts.append(u)
    return np.concatenate(parts)


def variants(u: np.ndarray) -> dict[str, np.ndarray]:
    weights = np.array([1., 1., 2., 1.])
    outputs = {
        "signed_weighted_archived": np.average(u, axis=1, weights=weights),
        "signed_uniform": np.mean(u, axis=1),
        "positive_weighted": np.average(np.maximum(u, 0), axis=1, weights=weights),
        "absolute_weighted": np.average(np.abs(u), axis=1, weights=weights),
        "squared_weighted": np.sqrt(np.average(u ** 2, axis=1, weights=weights)),
        "maximum_stage": np.max(u, axis=1),
        "top_two_stages": np.mean(np.sort(u, axis=1)[:, -2:], axis=1),
        "stage_1": u[:, 0], "stage_2": u[:, 1],
        "stage_3": u[:, 2], "stage_4": u[:, 3],
    }
    if any(not np.isfinite(values).all() for values in outputs.values()):
        raise ValueError("Nonfinite stage score")
    return outputs


def report(real: np.ndarray, fake: np.ndarray, cal: np.ndarray) -> dict:
    k = math.ceil((len(cal) + 1) * (1 - ALPHA))
    threshold = float(np.sort(cal)[k - 1])
    y = np.r_[np.zeros(len(real), dtype=int), np.ones(len(fake), dtype=int)]
    scores = np.r_[real, fake]
    specificity = np.mean(real <= threshold)
    recall = np.mean(fake > threshold)
    return {
        "auroc": float(roc_auc_score(y, scores)),
        "ap": float(average_precision_score(y, scores)),
        "acc": float((specificity + recall) / 2),
        "bacc": float((specificity + recall) / 2),
        "real_fpr": float(1 - specificity),
        "fake_recall": float(recall),
        "real_only_threshold": threshold,
    }


def main():
    model_path = BACKUP / "metadata/models.joblib"
    selection_path = BACKUP / "metadata/weighted_signed_selection.json"
    if sha(model_path) != MODEL_SHA or sha(selection_path) != SELECTION_SHA:
        raise ValueError("Archived PE predictor or score recipe differs")
    torch.set_num_threads(4)
    package = joblib.load(model_path)
    all_stages = {group: stages(group, package) for group in ("real", "coco_train_cal", *PILOT)}
    scored = {group: variants(values) for group, values in all_stages.items()}
    names = tuple(scored["real"])
    per = {variant: {group: report(scored["real"][variant], scored[group][variant],
                                   scored["coco_train_cal"][variant]) for group in PILOT}
           for variant in names}
    ranking = sorted(names, key=lambda name: (
        min(per[name][group]["auroc"] for group in PILOT),
        np.mean([per[name][group]["auroc"] for group in PILOT]),
        name), reverse=True)
    result = {
        "complete": True, "for_development_only": True,
        "uses_pilot_test_labels_for_variant_selection": True,
        "pilot_generators": list(PILOT),
        "untouched_generator_holdouts": 14,
        "model_sha256": MODEL_SHA, "selection_sha256": SELECTION_SHA,
        "target_real_fpr": ALPHA,
        "variant_rank_by_min_pilot_auroc": ranking,
        "selected_for_14_generator_holdout": ranking[0],
        "per_variant": per,
        "code_sha256": sha(Path(__file__)),
    }
    output = ROOT / "results/stage_score_screen_pilot.json"
    partial = output.with_suffix(".part")
    partial.write_text(json.dumps(result, indent=2))
    partial.replace(output)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
