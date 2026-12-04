"""Suite 4b: Flagship Inkling-2-Mini (Fixed 3-Loop) Multimodal Generalization Check.

Validates whether the Visual Saccade, Causal Pass>=2 Image Masking, 1-Pass Image-Token Freeze,
and Per-Modality MoE Expert Routing findings from TML-d24-varloop-research hold identically on
the flagship fixed-3-pass checkpoint thinkingmachines/Inkling-2-Mini.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor

from exp1_visual_saccades import run_dataset_suite, verify_exactness


MODEL_ID = "thinkingmachines/Inkling-2-Mini"


def main() -> None:
    out_dir = Path("results/exp4_fixed_mini")
    viz_dir = out_dir / "viz_imgs"
    out_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading flagship {MODEL_ID}...", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForMultimodalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    print(f"Loaded! VRAM={torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)

    nhop_data = json.loads(Path("data/visual_nhop.json").read_text())
    count_data = json.loads(Path("data/visual_count.json").read_text())[:100]
    chart_data = json.loads(Path("data/visual_chart.json").read_text())[:100]

    verify_exactness(model, processor, nhop_data[0])

    summary = {}
    for name, data, do_hop in [("visual_nhop", nhop_data, True), ("visual_count", count_data, False), ("visual_chart", chart_data, False)]:
        res = run_dataset_suite(
            model, processor, data, task_name=name, num_passes=3,
            do_causal_masking=True, do_hop_masking=do_hop,
            save_saccade_viz_count=0, viz_dir=viz_dir,
        )
        (out_dir / f"{name}.json").write_text(json.dumps(res, indent=2))
        items = res["items"]
        summary[name] = {
            "n": len(items),
            "normal_acc_by_pass": [float(np.mean([r["normal_correct"][p] for r in items])) for p in range(3)],
            "mask_img_acc_by_pass": [float(np.mean([r["mask_img_correct"][p] for r in items])) for p in range(3)],
            "mask_ctrl_acc_by_pass": [float(np.mean([r["mask_ctrl_correct"][p] for r in items if r["mask_ctrl_correct"]])) for p in range(3)],
            "freeze_img_acc_by_pass": [float(np.mean([r["freeze_img_correct"][p] for r in items])) for p in range(3)],
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print("ALL EXP4 (INKLING-2-MINI) SUITES COMPLETE!", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
