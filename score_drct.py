"""Apply the archived blur-to-clear predictor to DRCT-2M val2017 features."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path("/root/saysee_pe_v7/drct_v1")
BACKUP = Path("/mnt/pe_full_test_v25")
sys.path.insert(0, str(BACKUP / "replay_bundle"))
from rescore_saved_pe_features import score_batch  # noqa: E402

MODEL_SHA = "04aec9670ac7a5a40a8fcc9440e50b39783454a79d0c56d315d835ca38ac6e21"
PE_SHA = "516a20fb30394cc8080344c32d7e49e0e575cf2c6d141977207bf94b3bec192f"
SELECTION_SHA = "52bf1924b052f173169cbce00d56af2d4b8f84884888c552c48ba571eb5a43f5"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    partial.write_text(json.dumps(value, indent=2))
    partial.replace(path)


def score_group(group: str, package: dict, weights: np.ndarray,
                model_sha: str, selection_sha: str) -> tuple[list[dict], np.ndarray]:
    manifest = ROOT / "manifests" / f"{group}_val2017.json"
    rows = json.loads(manifest.read_text())
    if len(rows) != 5000:
        raise ValueError(f"Expected 5000 images in {group}")
    status = json.loads(manifest.with_suffix(".status.json").read_text())
    if not status["complete"] or status["manifest_sha256"] != sha(manifest):
        raise ValueError(f"Manifest changed: {group}")
    feature_dir = ROOT / "features" / group
    config_path = feature_dir / "config.json"
    config = json.loads(config_path.read_text())
    if config["checkpoint_sha256"] != PE_SHA or config["manifest_sha256"] != sha(manifest):
        raise ValueError(f"PE features do not match {group} manifest")
    progress = json.loads((feature_dir / "progress.json").read_text())
    if not progress["complete"] or progress["completed"] != len(rows):
        raise ValueError(f"Incomplete PE features: {group}")
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    values = []
    for start in range(0, len(rows), 64):
        end = min(start + 64, len(rows))
        shard = feature_dir / f"{start:07d}.npz"
        receipt = json.loads(shard.with_suffix(".json").read_text())
        if (receipt["fingerprint"] != fingerprint or receipt["count"] != end - start
                or receipt["sha256"] != sha(shard)):
            raise ValueError(f"PE shard changed: {group} {start}")
        with np.load(shard, allow_pickle=False) as data:
            z = data["z"]
            if z.shape != (end - start, 5, 1280) or not np.array_equal(data["indices"], np.arange(start, end)):
                raise ValueError(f"PE shard has wrong shape/order: {group} {start}")
        values.append(score_batch(package, z, rows[start:end], weights))
    scores = np.concatenate(values)
    if scores.shape != (5000,) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid score distribution: {group}")
    output = ROOT / "scores" / f"{group}_val2017.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".part")
    with partial.open("wb") as stream:
        np.savez_compressed(stream, scores=scores,
                            group_ids=np.array([r["group_id"] for r in rows]))
    partial.replace(output)
    atomic_json(output.with_suffix(".json"), {
        "complete": True, "group": group, "count": len(rows),
        "manifest_sha256": sha(manifest), "feature_config_sha256": sha(config_path),
        "predictor_sha256": model_sha, "score_selection_sha256": selection_sha,
        "score_code_sha256": sha(Path(__file__)), "scores_sha256": sha(output),
    })
    print("SCORED", group, len(scores), sha(output), flush=True)
    return rows, scores


def metrics(real: np.ndarray, fake: np.ndarray, threshold: float) -> dict:
    labels = np.r_[np.zeros(len(real), dtype=np.int8), np.ones(len(fake), dtype=np.int8)]
    scores = np.r_[real, fake]
    guesses = scores > threshold
    return {
        "n_real": len(real), "n_fake": len(fake),
        "auroc": float(roc_auc_score(labels, scores)),
        "ap": float(average_precision_score(labels, scores)),
        "acc": float(np.mean(guesses == labels)),
        "bacc": float((np.mean(real <= threshold) + np.mean(fake > threshold)) / 2),
        "real_fpr": float(np.mean(real > threshold)),
        "fake_recall": float(np.mean(fake > threshold)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", nargs="+", help="Fake generator directory names")
    args = parser.parse_args()
    model_path = BACKUP / "metadata/models.joblib"
    selection_path = BACKUP / "metadata/weighted_signed_selection.json"
    if sha(model_path) != MODEL_SHA:
        raise ValueError("Archived two-layer predictor changed")
    if sha(selection_path) != SELECTION_SHA:
        raise ValueError("Archived score weights or threshold changed")
    selected = json.loads(selection_path.read_text())
    if not selected["complete"] or selected["stage_weights"] != [1., 1., 2., 1.]:
        raise ValueError("Archived signed score selection changed")
    weights = np.asarray(selected["stage_weights"], dtype=float)
    threshold = float(selected["threshold"])
    torch.set_num_threads(4)
    package = joblib.load(model_path)
    real_rows, real_scores = score_group("real", package, weights, MODEL_SHA, sha(selection_path))
    per = {}
    for group in args.groups:
        fake_rows, fake_scores = score_group(group, package, weights, MODEL_SHA, sha(selection_path))
        real_ids = {row["group_id"] for row in real_rows}
        fake_ids = {row["group_id"] for row in fake_rows}
        per[group] = metrics(real_scores, fake_scores, threshold)
        per[group]["paired_id_overlap"] = len(real_ids & fake_ids)
    names = sorted(per)
    keys = ("auroc", "ap", "acc", "bacc", "real_fpr", "fake_recall")
    result = {
        "complete": len(names) == 16,
        "evaluation": "DRCT-2M official val2017, original file formats",
        "idea": "frozen PE four-stage blur-to-clear two-layer prediction residual",
        "predictor_source": "GenImage genuine-only training, archived seed0",
        "threshold_source": "GenImage genuine-only training, target real FPR 7%",
        "threshold": threshold, "stage_weights": weights.tolist(),
        "per_generator": per,
        "macro": {key: float(np.mean([per[name][key] for name in names])) for key in keys},
        "generator_count": len(names),
        "predictor_sha256": MODEL_SHA,
        "threshold_selection_sha256": sha(selection_path),
    }
    output = ROOT / "results" / "zero_shot.json"
    atomic_json(output, result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
