"""Post-hoc threshold ceiling on DRCT test, strictly diagnostic and never deployed."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ROOT = Path("/root/saysee_pe_v7/drct_v1")


def read(group: str) -> np.ndarray:
    with np.load(ROOT / "scores" / f"{group}_val2017.npz", allow_pickle=False) as data:
        scores = data["scores"]
    if scores.shape != (5000,) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid saved scores: {group}")
    return scores


def ceiling(real: np.ndarray, fake: np.ndarray) -> dict:
    thresholds = np.r_[np.nextafter(min(real.min(), fake.min()), -np.inf),
                       np.unique(np.r_[real, fake])]
    correct_real = np.searchsorted(np.sort(real), thresholds, side="right") / len(real)
    correct_fake = (len(fake) - np.searchsorted(np.sort(fake), thresholds, side="right")) / len(fake)
    bacc = (correct_real + correct_fake) / 2
    index = int(np.argmax(bacc))
    return {"posthoc_max_bacc": float(bacc[index]),
            "posthoc_best_threshold": float(thresholds[index]),
            "real_fpr_at_posthoc_max": float(1 - correct_real[index]),
            "fake_recall_at_posthoc_max": float(correct_fake[index])}


def main():
    official = json.loads((ROOT / "results/zero_shot.json").read_text())
    real = read("real")
    per = {group: ceiling(real, read(group)) for group in official["per_generator"]}
    report = {"complete": official["complete"], "uses_test_labels": True,
              "for_diagnostic_only": True,
              "warning": "The threshold maximizing test bAcc cannot be used as a valid test-selected threshold.",
              "per_generator": per,
              "generator_count": len(per)}
    output = ROOT / "results/threshold_ceiling_diagnostic.json"
    partial = output.with_suffix(".part")
    partial.write_text(json.dumps(report, indent=2))
    partial.replace(output)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
