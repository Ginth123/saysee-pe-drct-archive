"""Evaluate the preselected COCO real-only threshold on untouched DRCT val2017."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path("/root/saysee_pe_v7/drct_v1")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_scores(group: str) -> np.ndarray:
    path = ROOT / "scores" / f"{group}_val2017.npz"
    receipt = json.loads(path.with_suffix(".json").read_text())
    if not receipt["complete"] or receipt["count"] != 5000 or receipt["scores_sha256"] != sha(path):
        raise ValueError(f"Saved DRCT scores differ: {group}")
    with np.load(path, allow_pickle=False) as data:
        values = data["scores"]
    if values.shape != (5000,) or not np.isfinite(values).all():
        raise ValueError(f"Invalid DRCT score shape: {group}")
    return values


def report(real: np.ndarray, fake: np.ndarray, threshold: float) -> dict:
    y = np.r_[np.zeros(len(real), dtype=np.int8), np.ones(len(fake), dtype=np.int8)]
    scores = np.r_[real, fake]
    return {
        "auroc": float(roc_auc_score(y, scores)),
        "ap": float(average_precision_score(y, scores)),
        "acc": float((np.mean(real <= threshold) + np.mean(fake > threshold)) / 2),
        "bacc": float((np.mean(real <= threshold) + np.mean(fake > threshold)) / 2),
        "real_fpr": float(np.mean(real > threshold)),
        "fake_recall": float(np.mean(fake > threshold)),
        "n_real": len(real), "n_fake": len(fake),
    }


def main() -> None:
    threshold_path = ROOT / "results/coco_realonly_threshold.json"
    selection = json.loads(threshold_path.read_text())
    if not selection["complete"] or selection["test_labels_accessed"]:
        raise ValueError("COCO train-only threshold not locked")
    threshold = float(selection["threshold"])
    zero = json.loads((ROOT / "results/zero_shot.json").read_text())
    real = read_scores("real")
    per = {}
    for group, previous in zero["per_generator"].items():
        scores = read_scores(group)
        current = report(real, scores, threshold)
        for key in ("auroc", "ap"):
            if abs(current[key] - previous[key]) > 1e-12:
                raise ValueError(f"Threshold unexpectedly changed ranking metric: {group} {key}")
        current["paired_id_overlap"] = previous["paired_id_overlap"]
        per[group] = current
    keys = ("auroc", "ap", "acc", "bacc", "real_fpr", "fake_recall")
    macro = {key: float(np.mean([row[key] for row in per.values()])) for key in keys}
    output = {
        "complete": zero["complete"], "evaluation": zero["evaluation"],
        "threshold_source": selection["population"],
        "threshold": threshold, "threshold_selection_sha256": sha(threshold_path),
        "generator_count": len(per), "per_generator": per, "macro": macro,
        "macro_delta_vs_zero_shot": {
            key: macro[key] - zero["macro"][key] for key in keys
        },
        "test_labels_used_for_threshold": False,
    }
    target = ROOT / "results/coco_calibrated.json"
    partial = target.with_suffix(".part")
    partial.write_text(json.dumps(output, indent=2))
    partial.replace(target)
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
