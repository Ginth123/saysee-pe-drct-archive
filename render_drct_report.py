"""Render the audited DRCT-2M PE result without old GenImage metric tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ORDER = (
    "ldm-text2im-large-256", "stable-diffusion-v1-4", "stable-diffusion-v1-5",
    "stable-diffusion-2-1", "stable-diffusion-xl-base-1.0",
    "stable-diffusion-xl-refiner-1.0", "sd-turbo", "sdxl-turbo",
    "lcm-lora-sdv1-5", "lcm-lora-sdxl", "sd-controlnet-canny",
    "sd21-controlnet-canny", "controlnet-canny-sdxl-1.0",
    "stable-diffusion-inpainting", "stable-diffusion-2-inpainting",
    "stable-diffusion-xl-1.0-inpainting-0.1",
)


def pc(value: float) -> str:
    return f"{100 * value:.2f}%"


def table(result: dict) -> list[str]:
    lines = [
        "| 生成器 | AUROC | AP | Acc | bAcc | 真实图误报率 | 生成图召回率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ORDER:
        row = result["per_generator"][name]
        if row["n_real"] != 5000 or row["n_fake"] != 5000 or row["paired_id_overlap"] != 5000:
            raise ValueError(f"Unexpected DRCT sample count or paired ID set: {name}")
        lines.append("| " + " | ".join([
            name, *(pc(row[key]) for key in
                    ("auroc", "ap", "acc", "bacc", "real_fpr", "fake_recall")),
        ]) + " |")
    macro = result["macro"]
    lines.append("| **16 组宏平均** | " + " | ".join(
        pc(macro[key]) for key in
        ("auroc", "ap", "acc", "bacc", "real_fpr", "fake_recall")) + " |")
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path, help="Directory containing audited JSON results")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    zero = json.loads((args.results / "zero_shot.json").read_text())
    calibrated = json.loads((args.results / "coco_calibrated.json").read_text())
    selection = json.loads((args.results / "coco_realonly_threshold.json").read_text())
    audit = json.loads((args.results / "full_independent_verification.json").read_text())
    status = json.loads((args.results / "full_pipeline_status.json").read_text())
    if not all([zero["complete"], calibrated["complete"], selection["complete"],
                audit["passed"], status["complete"]]):
        raise ValueError("Full DRCT report is not independently verified")
    if (set(zero["per_generator"]) != set(ORDER)
            or set(calibrated["per_generator"]) != set(ORDER)):
        raise ValueError("Expected all 16 official DRCT generators")
    lines = [
        "# PE 模糊预测清晰：DRCT-2M 完整测试",
        "",
        "每组使用同一份 5,000 张 MSCOCO val2017 真实图和对应生成器的 5,000 张 val2017 生成图。",
        "保留原始文件格式，采用冻结的 PE-Core-G14-448、四步模糊轨迹、既有两层预测器和既有分数权重。",
        "下表的阈值仅由另外 4,096 张 COCO train2017 真实图确定；DRCT 测试标签未用于选阈值。",
        "",
        "## 独立真实图校准后的结果",
        "",
        *table(calibrated),
        "",
        f"校准目标真实图误报率：{pc(selection['target_real_fpr'])}；"
        f"校准样本经验误报率：{pc(selection['empirical_calibration_fpr'])}。",
        "",
        "## 跨数据集固定阈值结果",
        "",
        "此阈值在接触 DRCT 数据前已由 GenImage 真实训练图选定；架构和连续分数与上表相同。",
        "",
        *table(zero),
        "",
        "## 验证与复用",
        "",
        "- 官方 16 组及真实图均按 ZIP/图像 SHA256 与清单校验。",
        "- 提取特征保存为 64 张一份的可恢复 PE 轨迹，附 SHA256 校验回执。",
        "- 完整结果通过独立脚本核对。特征和清单打包后可直接重新评分，无须重新提取。",
        "- [DRCT 官方仓库](https://github.com/beibuwandeluori/DRCT)；"
        "[DRCT-2M 官方数据集](https://modelscope.cn/datasets/BokingChen/DRCT-2M/files)；"
        "[COCO 下载页](https://cocodataset.org/#download)。",
        "",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print("REPORT_READY", args.output)


if __name__ == "__main__":
    main()
