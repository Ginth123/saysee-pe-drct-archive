"""Apply train2017-fitted blur-to-clear residual weights to untouched val2017."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from coco_real_recal import BACKUP, MODEL_SHA, ROOT, SELECTION_SHA, load_rows, sha
from run_full_pipeline import ALL
from screen_stage_scores import stages


METRICS = ("auroc", "ap", "acc", "bacc", "real_fpr", "fake_recall")


def metrics(real: np.ndarray, fake: np.ndarray, threshold: float) -> dict:
    labels = np.r_[np.zeros(5000, dtype=np.int8), np.ones(5000, dtype=np.int8)]
    values = np.r_[real, fake]
    specificity = float(np.mean(real <= threshold))
    recall = float(np.mean(fake > threshold))
    return {
        "auroc": float(roc_auc_score(labels, values)),
        "ap": float(average_precision_score(labels, values)),
        "acc": (specificity + recall) / 2,
        "bacc": (specificity + recall) / 2,
        "real_fpr": 1 - specificity,
        "fake_recall": recall,
        "n_real": 5000, "n_fake": 5000,
    }


def main():
    selected_path = ROOT / "results/train2017_fitted_stage_weights.json"
    selection = json.loads(selected_path.read_text())
    if (not selection["complete"] or selection["test_labels_used_for_fit_or_threshold"]
            or selection["test_image_ids_used_for_fit_or_threshold"]):
        raise ValueError("Train2017 score weights are not independently selected")
    weights = np.asarray(selection["weights"], dtype=float)
    threshold = float(selection["threshold"])
    if weights.shape != (4,) or not np.isfinite(weights).all() or not np.isfinite(threshold):
        raise ValueError("Invalid four-stage weights or real-only threshold")
    if sha(BACKUP / "metadata/models.joblib") != MODEL_SHA or sha(
            BACKUP / "metadata/weighted_signed_selection.json") != SELECTION_SHA:
        raise ValueError("Archived predictor or base score recipe changed")
    reference = json.loads((ROOT / "results/full_independent_verification.json").read_text())
    if not reference["passed"] or reference["n_generators"] != 16:
        raise ValueError("Original DRCT full test has not passed independent audit")
    torch.set_num_threads(4)
    package = joblib.load(BACKUP / "metadata/models.joblib")
    real_rows, _ = load_rows("real")
    real_ids = {row["group_id"] for row in real_rows}
    real = stages("real", package) @ weights
    per = {}
    for group in ALL:
        fake_rows, _ = load_rows(group)
        fake_ids = {row["group_id"] for row in fake_rows}
        if fake_ids != real_ids:
            raise ValueError(f"DRCT val2017 image pairing differs: {group}")
        fake = stages(group, package) @ weights
        per[group] = metrics(real, fake, threshold)
        per[group]["paired_id_overlap"] = 5000
        print("TRAIN_WEIGHT_EVALUATED", group, per[group]["auroc"], per[group]["acc"], flush=True)
    macro = {key: float(np.mean([per[group][key] for group in ALL])) for key in METRICS}
    baseline = json.loads((ROOT / "results/zero_shot.json").read_text())
    report = {
        "complete": True,
        "evaluation": "DRCT-2M official val2017 original-format test; frozen PE/predictor, train2017-fitted stage weights",
        "stage_weight_selection_sha256": sha(selected_path),
        "weights": weights.tolist(), "threshold": threshold,
        "generator_count": len(ALL), "per_generator": per,
        "macro": macro,
        "macro_delta_vs_fixed_archived_weights": {
            key: macro[key] - baseline["macro"][key] for key in METRICS
        },
        "test_labels_used_for_training_or_threshold": False,
        "code_sha256": sha(Path(__file__)),
    }
    target = ROOT / "results/train2017_fitted_stage_weights_val2017.json"
    partial = target.with_suffix(".part")
    partial.write_text(json.dumps(report, indent=2))
    partial.replace(target)
    print("TRAIN_STAGE_WEIGHTS_FULL_DRCT_COMPLETE", macro, flush=True)


if __name__ == "__main__":
    main()
