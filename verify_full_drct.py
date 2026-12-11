"""Independent full-population audit of DRCT manifests, scores, and metrics."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path("/root/saysee_pe_v7/drct_v1")
GROUPS = (
    "ldm-text2im-large-256", "stable-diffusion-v1-4", "stable-diffusion-v1-5",
    "stable-diffusion-2-1", "stable-diffusion-xl-base-1.0",
    "stable-diffusion-xl-refiner-1.0", "sd-turbo", "sdxl-turbo",
    "lcm-lora-sdv1-5", "lcm-lora-sdxl", "sd-controlnet-canny",
    "sd21-controlnet-canny", "controlnet-canny-sdxl-1.0",
    "stable-diffusion-inpainting", "stable-diffusion-2-inpainting",
    "stable-diffusion-xl-1.0-inpainting-0.1",
)
METRICS = ("auroc", "ap", "acc", "bacc", "real_fpr", "fake_recall")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def assert_close(actual: float, expected: float, name: str) -> None:
    if abs(actual - expected) > 1e-12:
        raise ValueError(f"Metric differs: {name}: {actual} vs {expected}")


def load_group(group: str) -> tuple[list[dict], np.ndarray]:
    manifest = ROOT / "manifests" / f"{group}_val2017.json"
    status = json.loads(manifest.with_suffix(".status.json").read_text())
    rows = json.loads(manifest.read_text())
    if len(rows) != 5000 or status["manifest_sha256"] != sha(manifest):
        raise ValueError(f"Manifest differs: {group}")
    if len({row["group_id"] for row in rows}) != 5000:
        raise ValueError(f"Duplicate image ID: {group}")
    if any(row["label"] != (0 if group == "real" else 1) for row in rows):
        raise ValueError(f"Unexpected label: {group}")
    for row in rows:
        if sha(Path(row["path"])) != row["sha256"]:
            raise ValueError(f"Image changed: {row['path']}")
    features = ROOT / "features" / group
    progress = json.loads((features / "progress.json").read_text())
    config = json.loads((features / "config.json").read_text())
    if not progress["complete"] or progress["completed"] != 5000 or config["manifest_sha256"] != sha(manifest):
        raise ValueError(f"Features incomplete: {group}")
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    count = 0
    for start in range(0, 5000, 64):
        shard = features / f"{start:07d}.npz"
        receipt = json.loads(shard.with_suffix(".json").read_text())
        n = min(64, 5000 - start)
        if receipt["fingerprint"] != fingerprint or receipt["count"] != n or receipt["sha256"] != sha(shard):
            raise ValueError(f"Feature shard differs: {group} {start}")
        with np.load(shard, allow_pickle=False) as data:
            if data["z"].shape != (n, 5, 1280) or not np.array_equal(data["indices"], np.arange(start, start + n)):
                raise ValueError(f"Feature shape/order differs: {group} {start}")
        count += n
    if count != 5000:
        raise ValueError(f"Feature coverage differs: {group}")
    scores_path = ROOT / "scores" / f"{group}_val2017.npz"
    score_receipt = json.loads(scores_path.with_suffix(".json").read_text())
    if score_receipt["scores_sha256"] != sha(scores_path) or score_receipt["manifest_sha256"] != sha(manifest):
        raise ValueError(f"Scores differ: {group}")
    with np.load(scores_path, allow_pickle=False) as data:
        scores = data["scores"]
        ids = data["group_ids"]
    if scores.shape != (5000,) or not np.isfinite(scores).all() or not np.array_equal(ids, [row["group_id"] for row in rows]):
        raise ValueError(f"Score order differs: {group}")
    return rows, scores


def independent_metrics(real: np.ndarray, fake: np.ndarray, threshold: float) -> dict:
    labels = np.concatenate((np.zeros(5000, dtype=int), np.ones(5000, dtype=int)))
    values = np.concatenate((real, fake))
    real_correct = float(np.mean(real <= threshold))
    fake_correct = float(np.mean(fake > threshold))
    return {
        "auroc": float(roc_auc_score(labels, values)),
        "ap": float(average_precision_score(labels, values)),
        "acc": float(np.mean((values > threshold) == labels)),
        "bacc": (real_correct + fake_correct) / 2,
        "real_fpr": 1 - real_correct,
        "fake_recall": fake_correct,
    }


def main() -> None:
    zero = json.loads((ROOT / "results/zero_shot.json").read_text())
    calibrated = json.loads((ROOT / "results/coco_calibrated.json").read_text())
    calibration = json.loads((ROOT / "results/coco_realonly_threshold.json").read_text())
    if not zero["complete"] or not calibrated["complete"] or set(zero["per_generator"]) != set(GROUPS):
        raise ValueError("Full DRCT results missing")
    if set(calibrated["per_generator"]) != set(GROUPS) or calibration["test_labels_accessed"]:
        raise ValueError("Calibration result differs")
    cal_manifest = json.loads((ROOT / "manifests/coco_train_cal.json").read_text())
    real_rows, real = load_group("real")
    real_ids = {row["group_id"] for row in real_rows}
    if len(cal_manifest) != 4096 or {row["group_id"] for row in cal_manifest} & real_ids:
        raise ValueError("COCO calibration overlaps DRCT test")
    formats = {"real": dict(Counter(row["format"] for row in real_rows))}
    for group in GROUPS:
        rows, fake = load_group(group)
        if {row["group_id"] for row in rows} != real_ids:
            raise ValueError(f"DRCT pairing differs: {group}")
        formats[group] = dict(Counter(row["format"] for row in rows))
        for name, result in (("zero_shot", zero), ("coco_calibrated", calibrated)):
            values = independent_metrics(real, fake, result["threshold"])
            for metric in METRICS:
                assert_close(values[metric], result["per_generator"][group][metric], f"{name}/{group}/{metric}")
        for metric in ("auroc", "ap"):
            assert_close(zero["per_generator"][group][metric], calibrated["per_generator"][group][metric], f"ranking/{group}/{metric}")
    for name, result in (("zero_shot", zero), ("coco_calibrated", calibrated)):
        for metric in METRICS:
            average = float(np.mean([result["per_generator"][group][metric] for group in GROUPS]))
            assert_close(average, result["macro"][metric], f"macro/{name}/{metric}")
    audit = {"passed": True, "n_real": 5000, "n_generators": 16, "n_fake_total": 80000,
             "n_coco_train_cal": 4096, "balanced_per_generator": True,
             "pairing_exact_all_generators": True, "formats": formats,
             "zero_shot_macro": zero["macro"], "coco_calibrated_macro": calibrated["macro"]}
    target = ROOT / "results/full_independent_verification.json"
    partial = target.with_suffix(".part")
    partial.write_text(json.dumps(audit, indent=2))
    partial.replace(target)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
