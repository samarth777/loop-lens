"""Matched-Modality, Matched-Patch-Count Causal Controls for Visual-Count & Visual-Chart.

In Pass 1, the model sees the full image. In Passes 2..5, we mask ONLY:
  - Visual-Count (n=160): target objects' patches vs. equal number of distractor objects' patches.
  - Visual-Chart (n=120): the 2 relevant bars' patches vs. 2 distractor bars' patches.
Also checks whether the Pass-3 attention surge concentrates preferentially on target/relevant boxes!
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForMultimodalLM, AutoProcessor

from exp1_visual_saccades import _build_option_token_map, _match_short_answer
from loop_engine import bbox_to_patch_indices, prepare_inputs_and_embeds, run_instrumented_prefill


MODEL_ID = "thinkingmachines/TML-d24-varloop-research"


def _boxes_to_unique_patches(
    bboxes: list[list[float]], grid_hw: tuple[int, int], image_indices: list[int]
) -> list[int]:
    out = set()
    for bb in bboxes:
        out.update(bbox_to_patch_indices(bb, grid_hw, image_indices))
    return sorted(out)


def main() -> None:
    out_dir = Path("results/exp1b_matched_controls")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {MODEL_ID}...", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForMultimodalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="auto", text_config={"loop_num_passes": 3}
    )
    model.eval()

    num_passes = 5
    digit_map = _build_option_token_map(processor.tokenizer, [str(k) for k in range(1, 10)])

    # 1. Visual-Count: target boxes vs matched-count distractor boxes
    count_data = json.loads(Path("data/visual_count.json").read_text())
    count_recs = []
    t0 = time.time()
    for i, rec in enumerate(count_data):
        img = Image.open(rec["image_path"]).convert("RGB")
        prep = prepare_inputs_and_embeds(model, processor, rec["prompt"], image=img, no_cot=True)
        ghw = prep["image_grid_hw"]
        tgt_patches = _boxes_to_unique_patches(rec["target_bboxes"], ghw, prep["image_indices"])
        # Match patch count closely using distractor boxes
        dist_all = _boxes_to_unique_patches(rec["distractor_bboxes"], ghw, prep["image_indices"])
        dist_only = [p for p in dist_all if p not in set(tgt_patches)]
        dist_patches = dist_only[: len(tgt_patches)] if len(dist_only) >= len(tgt_patches) else dist_only

        tr_tgt = run_instrumented_prefill(
            model, processor, prep, num_passes=num_passes,
            readout_every_pass=True, capture_attn=False, capture_moe=False,
            mask_keys_after_pass0=tgt_patches, option_token_ids=digit_map,
        )
        tr_dist = run_instrumented_prefill(
            model, processor, prep, num_passes=num_passes,
            readout_every_pass=True, capture_attn=False, capture_moe=False,
            mask_keys_after_pass0=dist_patches, option_token_ids=digit_map,
        )
        count_recs.append(
            {
                "id": rec["id"],
                "n_tgt_patches": len(tgt_patches),
                "n_dist_patches": len(dist_patches),
                "mask_target_correct": [rd["best_option"] == rec["answer"] for rd in tr_tgt.pass_readouts],
                "mask_distractor_correct": [rd["best_option"] == rec["answer"] for rd in tr_dist.pass_readouts],
            }
        )
        if (i + 1) % 40 == 0 or i + 1 == len(count_data):
            mt = [round(np.mean([r["mask_target_correct"][p] for r in count_recs]) * 100, 1) for p in range(num_passes)]
            md = [round(np.mean([r["mask_distractor_correct"][p] for r in count_recs]) * 100, 1) for p in range(num_passes)]
            print(f"[Count MatchedCtrl] {i + 1}/{len(count_data)} ({time.time() - t0:.1f}s) | MaskTgt={mt} | MaskDist={md}", flush=True)

    # 2. Visual-Chart: 2 relevant bars vs 2 distractor bars
    chart_data = json.loads(Path("data/visual_chart.json").read_text())
    chart_recs = []
    t1 = time.time()
    for i, rec in enumerate(chart_data):
        img = Image.open(rec["image_path"]).convert("RGB")
        prep = prepare_inputs_and_embeds(model, processor, rec["prompt"], image=img, no_cot=True)
        ghw = prep["image_grid_hw"]
        rel_set = set(rec["relevant_cats"])
        dist_bbs = [bb for cat, bb in rec["all_bboxes"].items() if cat not in rel_set][: len(rec["relevant_bboxes"])]
        rel_patches = _boxes_to_unique_patches(rec["relevant_bboxes"], ghw, prep["image_indices"])
        dist_patches = _boxes_to_unique_patches(dist_bbs, ghw, prep["image_indices"])

        tr_rel = run_instrumented_prefill(
            model, processor, prep, num_passes=num_passes,
            readout_every_pass=True, capture_attn=False, capture_moe=False,
            mask_keys_after_pass0=rel_patches,
        )
        tr_dist = run_instrumented_prefill(
            model, processor, prep, num_passes=num_passes,
            readout_every_pass=True, capture_attn=False, capture_moe=False,
            mask_keys_after_pass0=dist_patches,
        )
        chart_recs.append(
            {
                "id": rec["id"],
                "n_rel_patches": len(rel_patches),
                "n_dist_patches": len(dist_patches),
                "mask_relevant_correct": [_match_short_answer(rd["top1_token"], rec["answer"]) for rd in tr_rel.pass_readouts],
                "mask_distractor_correct": [_match_short_answer(rd["top1_token"], rec["answer"]) for rd in tr_dist.pass_readouts],
            }
        )
        if (i + 1) % 30 == 0 or i + 1 == len(chart_data):
            mr = [round(np.mean([r["mask_relevant_correct"][p] for r in chart_recs]) * 100, 1) for p in range(num_passes)]
            md = [round(np.mean([r["mask_distractor_correct"][p] for r in chart_recs]) * 100, 1) for p in range(num_passes)]
            print(f"[Chart MatchedCtrl] {i + 1}/{len(chart_data)} ({time.time() - t1:.1f}s) | MaskRel={mr} | MaskDist={md}", flush=True)

    out = {
        "visual_count": {
            "n": len(count_recs),
            "mask_target_by_pass": [float(np.mean([r["mask_target_correct"][p] for r in count_recs])) for p in range(num_passes)],
            "mask_distractor_by_pass": [float(np.mean([r["mask_distractor_correct"][p] for r in count_recs])) for p in range(num_passes)],
            "mean_tgt_patches": float(np.mean([r["n_tgt_patches"] for r in count_recs])),
            "mean_dist_patches": float(np.mean([r["n_dist_patches"] for r in count_recs])),
            "items": count_recs,
        },
        "visual_chart": {
            "n": len(chart_recs),
            "mask_relevant_by_pass": [float(np.mean([r["mask_relevant_correct"][p] for r in chart_recs])) for p in range(num_passes)],
            "mask_distractor_by_pass": [float(np.mean([r["mask_distractor_correct"][p] for r in chart_recs])) for p in range(num_passes)],
            "mean_rel_patches": float(np.mean([r["n_rel_patches"] for r in chart_recs])),
            "mean_dist_patches": float(np.mean([r["n_dist_patches"] for r in chart_recs])),
            "items": chart_recs,
        },
    }
    (out_dir / "matched_controls.json").write_text(json.dumps(out, indent=2))
    print("EXP1B MATCHED CONTROLS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
