"""Run label-safe four-stage score tuning after the full DRCT baseline audit."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path


ROOT = Path("/root/saysee_pe_v7/drct_v1")
PYTHON = "/root/venv_pe_v27/bin/python"


def alive(name: str) -> bool:
    path = ROOT / f"{name}.pid"
    if not path.is_file():
        return False
    process = Path("/proc") / path.read_text().strip() / "stat"
    return process.is_file() and process.read_text().split()[2] not in {"Z", "X"}


def run(script: str):
    print("RUN", script, flush=True)
    subprocess.run([PYTHON, "-u", script], cwd=ROOT, check=True)


def main():
    start = time.time()
    while True:
        status_path = ROOT / "results/full_pipeline_status.json"
        if status_path.is_file() and json.loads(status_path.read_text()).get("complete"):
            break
        if not alive("full_pipeline"):
            raise RuntimeError("Full DRCT baseline stopped before the train2017 score study")
        if time.time() - start > 72 * 3600:
            raise TimeoutError("Full DRCT baseline exceeded 72 hours")
        time.sleep(60)
    audit = json.loads((ROOT / "results/full_independent_verification.json").read_text())
    if not audit["passed"] or audit["n_generators"] != 16:
        raise ValueError("Full DRCT baseline audit failed")
    run("extract_train_fake_features.py")
    run("fit_train_stage_weights.py")
    run("evaluate_train_stage_weights.py")
    output = ROOT / "results/train_stage_pipeline_status.json"
    temporary = output.with_suffix(".part")
    temporary.write_text(json.dumps({"complete": True, "generator_count": 16,
                                     "train_fake_generators": 4,
                                     "test_labels_used_for_fit_or_threshold": False}, indent=2))
    temporary.replace(output)
    print("TRAIN_STAGE_PIPELINE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
