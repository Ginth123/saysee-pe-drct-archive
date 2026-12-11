"""Re-evaluate fixed PE blur-to-clear scores from saved features, without the PE encoder."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from conditional_calibration import nuisance
from reverse_direction import reverse_sequence


EXPECTED_MANIFEST = "4eb9b83125adefdf3cf011fff4ff140efc8e7f5098dd2dd649c33d06662f742a"
EXPECTED_MODEL = "04aec9670ac7a5a40a8fcc9440e50b39783454a79d0c56d315d835ca38ac6e21"
EXPECTED_PE = "516a20fb30394cc8080344c32d7e49e0e575cf2c6d141977207bf94b3bec192f"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def score_batch(package: dict, z: np.ndarray, rows: list[dict], weights: np.ndarray) -> np.ndarray:
    residual = package["model"].residuals(reverse_sequence(z)).astype("float64")
    normalizer = package["norm"]
    q = np.mean(np.abs((residual - normalizer["center"]) /
                       np.sqrt(normalizer["variance"])), axis=2)
    x = nuisance(z, rows)
    calibration = package["calibrator"]
    u = (calibration.residual(q, x) - calibration.center) / calibration.scale
    if u.shape != (len(rows), 4) or not np.isfinite(u).all():
        raise ValueError("Invalid four-stage residual score")
    return np.average(u, axis=1, weights=weights)


def metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    guess = scores > threshold
    real = labels == 0
    fake = labels == 1
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "ap": float(average_precision_score(labels, scores)),
        "acc": float(np.mean(guess == labels)),
        "bacc": float((np.mean(~guess[real]) + np.mean(guess[fake])) / 2),
        "real_fpr": float(np.mean(guess[real])),
        "fake_recall": float(np.mean(guess[fake])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("backup_root", type=Path, help="Directory containing test/ and metadata/")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Smoke test on a prefix; no official metrics")
    args = parser.parse_args()
    root = args.backup_root.resolve()
    feature_dir = root / "test"
    metadata = root / "metadata"
    manifest = metadata / "test_manifest.json"
    model = metadata / "models.joblib"
    selection = metadata / "weighted_signed_selection.json"
    config_path = feature_dir / "config.json"
    if sha256(manifest) != EXPECTED_MANIFEST or sha256(model) != EXPECTED_MODEL:
        raise ValueError("Manifest or predictor identity differs")
    config = json.loads(config_path.read_text())
    if config["manifest_sha256"] != EXPECTED_MANIFEST or config["checkpoint_sha256"] != EXPECTED_PE:
        raise ValueError("PE feature configuration differs")
    selected = json.loads(selection.read_text())
    weights = np.array(selected["stage_weights"], dtype=float)
    if not selected["complete"] or weights.tolist() != [1., 1., 2., 1.]:
        raise ValueError("Fixed score selection differs")
    threshold = float(selected["threshold"])
    rows = json.loads(manifest.read_text())
    if len(rows) != 100000:
        raise ValueError("GenImage TEST manifest is not 100,000 images")
    total = args.limit if args.limit is not None else len(rows)
    if total < 1 or total > len(rows) or (args.limit and total % 64):
        raise ValueError("--limit must be a positive multiple of 64")
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    torch.set_num_threads(4)
    package = joblib.load(model)
    values = []
    for start in range(0, total, 64):
        count = min(64, total - start)
        shard = feature_dir / f"{start:07d}.npz"
        receipt = json.loads(shard.with_suffix(".json").read_text())
        if (receipt["fingerprint"] != fingerprint or receipt["count"] != count
                or receipt["sha256"] != sha256(shard)):
            raise ValueError(f"Feature shard differs: {shard.name}")
        with np.load(shard, allow_pickle=False) as data:
            z = data["z"]
            if z.ndim != 3 or z.shape[:2] != (count, 5):
                raise ValueError(f"Feature shape differs: {shard.name}")
            if not np.array_equal(data["indices"], np.arange(start, start + count)):
                raise ValueError(f"Feature order differs: {shard.name}")
        values.append(score_batch(package, z, rows[start:start + count], weights))
        if (start + count) % 1024 == 0:
            print("RESCORED", start + count, total, flush=True)
    scores = np.concatenate(values)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    labels = np.array([r["label"] for r in rows[:total]], dtype=np.int8)
    groups = np.array([r["subset"] for r in rows[:total]])
    with output.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(stream, scores=scores, labels=labels, groups=groups,
                            threshold=np.array(threshold),
                            manifest_sha256=np.array(EXPECTED_MANIFEST))
    output.with_suffix(".partial").replace(output)
    result = {
        "complete": total == len(rows),
        "count": total,
        "manifest_sha256": EXPECTED_MANIFEST,
        "feature_config_sha256": sha256(config_path),
        "predictor_sha256": EXPECTED_MODEL,
        "threshold_sha256": sha256(selection),
        "threshold": threshold,
        "stage_weights": weights.tolist(),
        "scores_sha256": sha256(output),
    }
    if result["complete"]:
        per = {name: metrics(labels[groups == name], scores[groups == name], threshold)
               for name in sorted(set(groups))}
        keys = next(iter(per.values())).keys()
        result["per_generator"] = per
        result["macro"] = {key: float(np.mean([item[key] for item in per.values()]))
                           for key in keys}
    output.with_suffix(".json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
