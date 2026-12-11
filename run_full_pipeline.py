"""Continue the official 16-generator DRCT-2M evaluation after the pilot."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path


ROOT = Path("/root/saysee_pe_v7/drct_v1")
PYTHON = "/root/venv_pe_v27/bin/python"
PILOT = ("ldm-text2im-large-256", "stable-diffusion-v1-4")
SIMPLE = (
    "stable-diffusion-v1-5", "stable-diffusion-2-1",
    "stable-diffusion-xl-base-1.0", "stable-diffusion-xl-refiner-1.0",
    "sd-turbo", "sdxl-turbo", "lcm-lora-sdv1-5", "lcm-lora-sdxl",
    "sd-controlnet-canny", "sd21-controlnet-canny", "controlnet-canny-sdxl-1.0",
)
SPLIT = (
    "stable-diffusion-inpainting", "stable-diffusion-2-inpainting",
    "stable-diffusion-xl-1.0-inpainting-0.1",
)
ALL = PILOT + SIMPLE + SPLIT


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    partial.write_text(json.dumps(value, indent=2))
    partial.replace(path)


def alive(name: str) -> bool:
    path = ROOT / f"{name}.pid"
    if not path.is_file():
        return False
    process = Path("/proc") / path.read_text().strip() / "stat"
    return process.is_file() and process.read_text().split()[2] not in {"Z", "X"}


def ready(group: str) -> bool:
    if group in SIMPLE:
        return (ROOT / "archives/images" / f"{group}.zip.verified.json").is_file()
    return all((ROOT / "archives/images" / f"{group}_split.{suffix}.verified.json").is_file()
               for suffix in ("z01", "z02", "z03", "zip"))


def feature_complete(group: str) -> bool:
    progress = ROOT / "features" / group / "progress.json"
    if not progress.is_file():
        return False
    data = json.loads(progress.read_text())
    return data.get("complete") and data.get("completed") == 5000


def run(*arguments: str) -> None:
    print("RUN", *arguments, flush=True)
    subprocess.run([PYTHON, "-u", *arguments], cwd=ROOT, check=True)


def main() -> None:
    started = time.time()
    while not (ROOT / "results/zero_shot.json").is_file():
        if not alive("pilot"):
            raise RuntimeError("Pilot stopped before producing zero-shot results")
        if time.time() - started > 24 * 3600:
            raise TimeoutError("Pilot exceeded 24 hours")
        time.sleep(30)
    result = json.loads((ROOT / "results/zero_shot.json").read_text())
    if not set(PILOT).issubset(result["per_generator"]):
        raise ValueError("Pilot result lacks a locked generator")
    completed = [group for group in ALL if feature_complete(group)]
    if not set(PILOT).issubset(completed):
        raise ValueError("Pilot features are incomplete")
    for group in ("real", *PILOT):
        run("pack_drct_features.py", group)
    pending = set(ALL) - set(completed)
    calibrated = (ROOT / "results/coco_realonly_threshold.json").is_file()
    while pending or not calibrated:
        cal_status = ROOT / "manifests/coco_train_cal.status.json"
        if not calibrated and (cal_status.is_file() or (ROOT / "archives/coco/train2017.zip.verified.json").is_file()):
            if not cal_status.is_file():
                run("prepare_coco_cal.py")
            run("extract_coco_cal.py")
            run("calibrate_drct_threshold.py")
            run("pack_drct_features.py", "coco_train_cal")
            calibrated = True
            run("evaluate_calibrated.py")
            continue
        candidates = [group for group in ALL if group in pending and ready(group)]
        if not candidates:
            if pending and not any(alive(task) for task in ("download_remaining", "download_split")):
                raise RuntimeError(f"Missing official archives after downloads ended: {sorted(pending)}, calibration={calibrated}")
            if time.time() - started > 72 * 3600:
                raise TimeoutError("DRCT official archive acquisition exceeded 72 hours")
            time.sleep(30)
            continue
        group = candidates[0]
        if group in SPLIT:
            run("merge_split.py", group)
        if not feature_complete(group):
            run("prepare_drct.py", group)
            run("extract_drct_features.py", group)
        run("pack_drct_features.py", group)
        pending.remove(group)
        completed.append(group)
        atomic_json(ROOT / "results/full_pipeline_status.json", {
            "complete": False, "completed": completed, "pending": sorted(pending),
            "coco_calibrated": calibrated,
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        if len(completed) in (6, 10, 14, 16):
            run("score_drct.py", *completed)
            if calibrated:
                run("evaluate_calibrated.py")
    final = json.loads((ROOT / "results/zero_shot.json").read_text())
    if not final["complete"]:
        run("score_drct.py", *completed)
        final = json.loads((ROOT / "results/zero_shot.json").read_text())
    if not final["complete"] or set(final["per_generator"]) != set(ALL):
        raise ValueError("Full 16-generator report incomplete")
    run("evaluate_calibrated.py")
    calibrated_final = json.loads((ROOT / "results/coco_calibrated.json").read_text())
    if not calibrated_final["complete"]:
        raise ValueError("Calibrated DRCT report incomplete")
    run("verify_full_drct.py")
    verification = json.loads((ROOT / "results/full_independent_verification.json").read_text())
    if not verification["passed"]:
        raise ValueError("Independent DRCT audit failed")
    atomic_json(ROOT / "results/full_pipeline_status.json", {
        "complete": True, "completed": completed, "pending": [],
        "coco_calibrated": True,
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    print("FULL_DRCT_16_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
