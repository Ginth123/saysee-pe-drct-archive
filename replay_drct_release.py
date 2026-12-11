"""Re-score release PE trajectories on any machine, without raw images or GPU."""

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


GROUPS = (
    "ldm-text2im-large-256", "stable-diffusion-v1-4", "stable-diffusion-v1-5",
    "stable-diffusion-2-1", "stable-diffusion-xl-base-1.0",
    "stable-diffusion-xl-refiner-1.0", "sd-turbo", "sdxl-turbo",
    "lcm-lora-sdv1-5", "lcm-lora-sdxl", "sd-controlnet-canny",
    "sd21-controlnet-canny", "controlnet-canny-sdxl-1.0",
    "stable-diffusion-inpainting", "stable-diffusion-2-inpainting",
    "stable-diffusion-xl-1.0-inpainting-0.1",
)
MODEL_SHA = "04aec9670ac7a5a40a8fcc9440e50b39783454a79d0c56d315d835ca38ac6e21"
SELECTION_SHA = "52bf1924b052f173169cbce00d56af2d4b8f84884888c552c48ba571eb5a43f5"
PE_SHA = "516a20fb30394cc8080344c32d7e49e0e575cf2c6d141977207bf94b3bec192f"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def group_scores(root: Path, group: str, package, weights, score_batch) -> tuple[list[dict], np.ndarray]:
    manifest = root / "manifests" / f"{group}_val2017.json"
    rows = json.loads(manifest.read_text())
    status = json.loads(manifest.with_suffix(".status.json").read_text())
    if len(rows) != 5000 or not status["complete"] or status["manifest_sha256"] != sha(manifest):
        raise ValueError(f"Release manifest differs: {group}")
    directory = root / "features" / group
    config = json.loads((directory / "config.json").read_text())
    progress = json.loads((directory / "progress.json").read_text())
    if (config["manifest_sha256"] != sha(manifest) or config["checkpoint_sha256"] != PE_SHA
            or not progress["complete"] or progress["completed"] != 5000):
        raise ValueError(f"Release feature configuration differs: {group}")
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    values = []
    for start in range(0, 5000, 64):
        end = min(start + 64, 5000)
        shard = directory / f"{start:07d}.npz"
        receipt = json.loads(shard.with_suffix(".json").read_text())
        if (receipt["fingerprint"] != fingerprint or receipt["count"] != end - start
                or receipt["sha256"] != sha(shard)):
            raise ValueError(f"Release feature shard differs: {group} {start}")
        with np.load(shard, allow_pickle=False) as data:
            z = data["z"]
            if z.shape != (end - start, 5, 1280) or not np.array_equal(data["indices"], np.arange(start, end)):
                raise ValueError(f"Release feature order/shape differs: {group} {start}")
        values.append(score_batch(package, z, rows[start:end], weights))
    scores = np.concatenate(values)
    if scores.shape != (5000,) or not np.isfinite(scores).all():
        raise ValueError(f"Release scores invalid: {group}")
    return rows, scores


def metrics(real, fake, threshold):
    labels = np.r_[np.zeros(5000, dtype=int), np.ones(5000, dtype=int)]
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True,
                        help="Directory containing unpacked manifests/ and features/")
    parser.add_argument("--metadata", type=Path, required=True,
                        help="Directory containing models.joblib and weighted_signed_selection.json")
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    parser.add_argument("--coco-threshold", type=Path,
                        help="Optional independent real-only threshold JSON from the release")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    metadata = args.metadata.resolve()
    model_path = metadata / "models.joblib"
    selection_path = metadata / "weighted_signed_selection.json"
    if sha(model_path) != MODEL_SHA or sha(selection_path) != SELECTION_SHA:
        raise ValueError("Archived predictor or score selection SHA256 differs")
    sys.path.insert(0, str(Path(__file__).parent / "replay_bundle"))
    from rescore_saved_pe_features import score_batch  # noqa: E402

    selected = json.loads(selection_path.read_text())
    weights = np.asarray(selected["stage_weights"], dtype=float)
    if not selected["complete"] or weights.tolist() != [1., 1., 2., 1.]:
        raise ValueError("Archived four-stage signed weights differ")
    if args.coco_threshold:
        calibration = json.loads(args.coco_threshold.read_text())
        if not calibration["complete"] or calibration["test_labels_accessed"]:
            raise ValueError("Independent real-only threshold is not locked")
        threshold = float(calibration["threshold"])
        threshold_source = calibration["population"]
    else:
        threshold = float(selected["threshold"])
        threshold_source = "GenImage genuine training, pre-DRCT fixed"
    torch.set_num_threads(4)
    package = joblib.load(model_path)
    real_rows, real = group_scores(root, "real", package, weights, score_batch)
    real_ids = {row["group_id"] for row in real_rows}
    per = {}
    for group in args.groups:
        fake_rows, fake = group_scores(root, group, package, weights, score_batch)
        fake_ids = {row["group_id"] for row in fake_rows}
        if fake_ids != real_ids:
            raise ValueError(f"Release paired IDs differ: {group}")
        per[group] = metrics(real, fake, threshold)
        per[group]["paired_id_overlap"] = 5000
        print("REPLAYED", group, per[group]["auroc"], per[group]["acc"], flush=True)
    keys = ("auroc", "ap", "acc", "bacc", "real_fpr", "fake_recall")
    result = {
        "complete": len(per) == 16, "generator_count": len(per),
        "evaluation": "DRCT-2M val2017 from SHA-verified saved PE features",
        "threshold_source": threshold_source, "threshold": threshold,
        "per_generator": per,
        "macro": {key: float(np.mean([row[key] for row in per.values()])) for key in keys},
        "raw_image_files_required": False,
        "test_labels_used_for_threshold": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print("DRCT_FEATURE_REPLAY_COMPLETE", args.output, flush=True)


if __name__ == "__main__":
    main()
