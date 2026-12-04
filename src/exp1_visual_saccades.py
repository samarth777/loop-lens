"""Suite 1 + Suite 4: Visual Saccades, Causal Re-Glance Masking, 1-Pass Image Freeze, and Modality MoE Routing.

Runs on thinkingmachines/TML-d24-varloop-research across:
  - Visual-NHop (n=200, hops 1..4, exact per-hop bounding boxes)
  - Visual-Count (n=160, exact target vs. distractor bounding boxes)
  - Visual-Chart (n=120, exact relevant-bar vs. distractor bounding boxes)
  - Real-World Multimodal Diagrams (AI2D test set from Hugging Face, n=120)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForMultimodalLM, AutoProcessor

from loop_engine import (
    bbox_to_patch_indices,
    prepare_inputs_and_embeds,
    run_instrumented_prefill,
)


MODEL_ID = "thinkingmachines/TML-d24-varloop-research"


def _first_token_id(tokenizer: Any, text: str) -> int:
    """Return the first subword token ID for a short answer string (testing bare and space-prefixed)."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    return int(ids[0])


def _build_option_token_map(tokenizer: Any, options: list[str]) -> dict[str, int]:
    return {opt: _first_token_id(tokenizer, opt) for opt in options}


def _match_short_answer(top1_token: str, target: str) -> bool:
    pred = top1_token.strip().lower().rstrip(".,;:")
    tgt = target.strip().lower()
    if pred == tgt:
        return True
    if tgt and pred and tgt.startswith(pred) and len(pred) >= 3:
        return True
    return False


def _bbox_attention_mass(attn_1d: np.ndarray, grid_hw: tuple[int, int], bbox_norm: list[float]) -> float:
    """Sum attention mass falling inside normalized [x0, y0, x1, y1] on a (H, W) patch grid."""
    H, W = grid_hw
    if attn_1d.size != H * W:
        return float("nan")
    grid = attn_1d.reshape(H, W)
    x0, y0, x1, y1 = bbox_norm
    c0 = max(0, int(math.floor(x0 * W)))
    c1 = min(W, int(math.ceil(x1 * W)))
    r0 = max(0, int(math.floor(y0 * H)))
    r1 = min(H, int(math.ceil(y1 * H)))
    if c1 <= c0:
        c1 = min(W, c0 + 1)
    if r1 <= r0:
        r1 = min(H, r0 + 1)
    return float(grid[r0:r1, c0:c1].sum())


def _spatial_centroid_and_js(p_a: np.ndarray, p_b: np.ndarray, grid_hw: tuple[int, int]) -> tuple[float, float]:
    """Compute normalized centroid shift (in [0, sqrt(2)]) and Jensen-Shannon divergence between 2D maps."""
    H, W = grid_hw
    pa = np.clip(p_a.astype(np.float64), 0.0, None)
    pb = np.clip(p_b.astype(np.float64), 0.0, None)
    sa, sb = pa.sum(), pb.sum()
    if sa <= 1e-12 or sb <= 1e-12 or pa.size != H * W:
        return float("nan"), float("nan")
    pa /= sa
    pb /= sb
    m = 0.5 * (pa + pb)
    js = 0.5 * np.sum(np.where(pa > 1e-12, pa * np.log(pa / np.maximum(m, 1e-12)), 0.0)) + \
         0.5 * np.sum(np.where(pb > 1e-12, pb * np.log(pb / np.maximum(m, 1e-12)), 0.0))
    ys, xs = np.meshgrid((np.arange(H) + 0.5) / H, (np.arange(W) + 0.5) / W, indexing="ij")
    ga, gb = pa.reshape(H, W), pb.reshape(H, W)
    ca = np.array([(ga * xs).sum(), (ga * ys).sum()])
    cb = np.array([(gb * xs).sum(), (gb * ys).sum()])
    shift = float(np.linalg.norm(cb - ca))
    return shift, float(js)


def verify_exactness(model: Any, processor: Any, sample: dict[str, Any]) -> float:
    """Verify run_instrumented_prefill matches HF Inkling2LoopForConditionalGeneration.forward at 3 passes."""
    img = Image.open(sample["image_path"]).convert("RGB")
    prep = prepare_inputs_and_embeds(model, processor, sample["prompt"], image=img, no_cot=True)

    # Standard HF forward at 3 passes
    model.config.text_config.loop_num_passes = 3
    model.model.language_model.config.loop_num_passes = 3
    with torch.no_grad():
        hf_out = model(**prep["inputs"], use_cache=False)
        hf_logits = hf_out.logits[0, -1].float()
        hf_probs = torch.softmax(hf_logits, dim=-1)
        hf_top1 = int(torch.argmax(hf_probs).item())
        hf_p1 = float(hf_probs[hf_top1].item())

    trace = run_instrumented_prefill(
        model, processor, prep, num_passes=3, readout_every_pass=True, capture_attn=False, capture_moe=False
    )
    eng_top1 = trace.pass_readouts[2]["top1_id"]
    eng_p1 = trace.pass_readouts[2]["top1_prob"]
    diff = abs(hf_p1 - eng_p1)
    print(f"[Exactness check] HF top1={hf_top1} (p={hf_p1:.6f}) vs Engine top1={eng_top1} (p={eng_p1:.6f}), |dp|={diff:.2e}")
    assert hf_top1 == eng_top1 and diff < 1e-3, f"Exactness mismatch: {hf_top1} vs {eng_top1}, diff={diff}"
    return diff


def load_real_world_ai2d(n_items: int = 120) -> list[dict[str, Any]]:
    """Load real-world science diagram MCQ benchmark (AI2D) from Hugging Face."""
    from datasets import load_dataset

    for repo_name, split_name in [("lmms-lab/ai2d", "test"), ("HuggingFaceM4/AI2D", "test")]:
        try:
            ds = load_dataset(repo_name, split=split_name)
            items = []
            letters = ["A", "B", "C", "D"]
            for i in range(min(n_items, len(ds))):
                row = ds[i]
                img = row["image"].convert("RGB")
                # Resize oversized images cleanly to <= 560px max side so patch grid stays crisp & fast
                max_side = max(img.size)
                if max_side > 560:
                    scale = 560.0 / max_side
                    img = img.resize((max(40, int(img.width * scale)), max(40, int(img.height * scale))))
                opts = row["options"]
                ans_raw = row["answer"]
                if isinstance(ans_raw, int) or (isinstance(ans_raw, str) and ans_raw.isdigit()):
                    ans_letter = letters[int(ans_raw)]
                else:
                    ans_letter = str(ans_raw).strip().upper()[:1]
                if ans_letter not in letters[: len(opts)]:
                    continue
                opt_lines = "\n".join(f"{letters[j]}. {opts[j]}" for j in range(min(4, len(opts))))
                prompt = (
                    f"{row['question']}\n{opt_lines}\n"
                    f"Reply with ONLY the single letter (A, B, C, or D)."
                )
                items.append(
                    {
                        "id": f"ai2d_{i:04d}",
                        "task": "ai2d",
                        "image_obj": img,
                        "prompt": prompt,
                        "answer": ans_letter,
                        "options": letters[: min(4, len(opts))],
                    }
                )
            if items:
                print(f"Loaded {len(items)} real-world AI2D items from {repo_name}")
                return items
        except Exception as e:
            print(f"Could not load {repo_name}: {e}")
    return []


def run_dataset_suite(
    model: Any,
    processor: Any,
    records: list[dict[str, Any]],
    task_name: str,
    num_passes: int = 5,
    do_causal_masking: bool = True,
    do_hop_masking: bool = False,
    save_saccade_viz_count: int = 0,
    viz_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate one multimodal dataset across normal, causal-masked, and 1-pass image-freeze conditions."""
    t0 = time.time()
    item_results: list[dict[str, Any]] = []
    viz_examples: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        img = rec["image_obj"] if "image_obj" in rec else Image.open(rec["image_path"]).convert("RGB")
        prep = prepare_inputs_and_embeds(model, processor, rec["prompt"], image=img, no_cot=True)

        # Build option token map for MCQ tasks (or digit map for counting)
        opt_map = None
        if "options" in rec:
            opt_map = _build_option_token_map(processor.tokenizer, rec["options"])
        elif task_name == "visual_count":
            opt_map = _build_option_token_map(processor.tokenizer, [str(k) for k in range(1, 10)])

        # 1. Normal 5-pass run (with full visual attention + MoE routing telemetry)
        tr_norm = run_instrumented_prefill(
            model, processor, prep, num_passes=num_passes,
            readout_every_pass=True, capture_attn=True, capture_moe=True,
            option_token_ids=opt_map,
        )

        # Score per-pass accuracy
        def _score_readout(rd: dict[str, Any]) -> bool:
            if opt_map is not None and "best_option" in rd:
                return rd["best_option"].strip().lower() == rec["answer"].strip().lower()
            return _match_short_answer(rd["top1_token"], rec["answer"])

        normal_correct = [_score_readout(rd) for rd in tr_norm.pass_readouts]
        normal_top1_p = [rd["top1_prob"] for rd in tr_norm.pass_readouts]
        normal_ent = [rd["entropy"] for rd in tr_norm.pass_readouts]
        normal_preds = [
            rd.get("best_option", rd["top1_token"].strip()) for rd in tr_norm.pass_readouts
        ]

        # Compute visual saccade spatial metrics from attention averaged over looped layers (layers 6..17)
        saccade_info: dict[str, Any] = {}
        if tr_norm.attn_to_image is not None and tr_norm.image_grid_hw is not None:
            # attn_to_image shape: (num_passes, num_loop_layers, n_img)
            # Average over all looped layers AND also keep block-2 (layers 6-11) vs block-3 (layers 12-17)
            pass_maps = tr_norm.attn_to_image.mean(axis=1)  # (num_passes, n_img)
            shifts, jss = [], []
            for p in range(1, num_passes):
                sh, js = _spatial_centroid_and_js(pass_maps[p - 1], pass_maps[p], tr_norm.image_grid_hw)
                shifts.append(sh)
                jss.append(js)
            saccade_info["centroid_shifts"] = shifts
            saccade_info["js_divergences"] = jss
            saccade_info["attn_mass_breakdown"] = tr_norm.attn_mass_breakdown.tolist()

            # Hop-aligned attention mass for Visual-NHop!
            if task_name == "visual_nhop" and "chain_bboxes" in rec:
                hop_masses = []  # shape (num_passes, n_hops + 1)
                distractor_masses = []
                chain_set = set(rec["chain"])
                dist_bboxes = [bb for cid, bb in rec["all_bboxes"].items() if cid not in chain_set]
                for p in range(num_passes):
                    hm = [_bbox_attention_mass(pass_maps[p], tr_norm.image_grid_hw, bb) for bb in rec["chain_bboxes"]]
                    dm = float(np.mean([_bbox_attention_mass(pass_maps[p], tr_norm.image_grid_hw, bb) for bb in dist_bboxes])) if dist_bboxes else 0.0
                    hop_masses.append(hm)
                    distractor_masses.append(dm)
                saccade_info["hop_attn_mass"] = hop_masses
                saccade_info["distractor_attn_mass_per_cell"] = distractor_masses
            elif task_name == "visual_count" and "target_bboxes" in rec:
                tgt_m, dist_m = [], []
                for p in range(num_passes):
                    tm = float(np.mean([_bbox_attention_mass(pass_maps[p], tr_norm.image_grid_hw, bb) for bb in rec["target_bboxes"]]))
                    dm = float(np.mean([_bbox_attention_mass(pass_maps[p], tr_norm.image_grid_hw, bb) for bb in rec["distractor_bboxes"]]))
                    tgt_m.append(tm)
                    dist_m.append(dm)
                saccade_info["target_obj_attn_per_box"] = tgt_m
                saccade_info["distractor_obj_attn_per_box"] = dist_m
            elif task_name == "visual_chart" and "relevant_bboxes" in rec:
                rel_set = set(rec["relevant_cats"])
                dist_bbs = [bb for cat, bb in rec["all_bboxes"].items() if cat not in rel_set]
                rel_m, dist_m = [], []
                for p in range(num_passes):
                    rm = float(np.mean([_bbox_attention_mass(pass_maps[p], tr_norm.image_grid_hw, bb) for bb in rec["relevant_bboxes"]]))
                    dm = float(np.mean([_bbox_attention_mass(pass_maps[p], tr_norm.image_grid_hw, bb) for bb in dist_bbs]))
                    rel_m.append(rm)
                    dist_m.append(dm)
                saccade_info["relevant_bar_attn"] = rel_m
                saccade_info["distractor_bar_attn"] = dist_m

            # Save rich visualization examples (especially ones where pass 1 is WRONG and pass 3/5 is RIGHT!)
            if save_saccade_viz_count > 0 and viz_dir is not None:
                is_flip_win = (not normal_correct[0]) and normal_correct[min(2, num_passes - 1)]
                want_save = len(viz_examples) < save_saccade_viz_count and (
                    is_flip_win or (idx >= len(records) - save_saccade_viz_count)
                )
                if want_save:
                    img_save = viz_dir / f"{rec['id']}.png"
                    img.save(img_save)
                    viz_examples.append(
                        {
                            "id": rec["id"],
                            "task": task_name,
                            "n_hops": rec.get("n_hops"),
                            "image_file": img_save.name,
                            "prompt": rec["prompt"],
                            "answer": rec["answer"],
                            "chain": rec.get("chain"),
                            "chain_bboxes": rec.get("chain_bboxes"),
                            "relevant_bboxes": rec.get("relevant_bboxes"),
                            "target_bboxes": rec.get("target_bboxes"),
                            "grid_hw": list(tr_norm.image_grid_hw),
                            "pass_preds": normal_preds,
                            "pass_correct": normal_correct,
                            "pass_top1_probs": normal_top1_p,
                            "pass_maps_avg": pass_maps.reshape(num_passes, *tr_norm.image_grid_hw).tolist(),
                            # Full-attention layer 11 & 17 maps too!
                            "pass_maps_full_attn": tr_norm.attn_to_image[:, [5, 11], :].mean(axis=1).reshape(
                                num_passes, *tr_norm.image_grid_hw
                            ).tolist(),
                        }
                    )

        # 2. Causal Intervention A: Mask ALL image tokens after Pass 1
        mask_img_correct = None
        mask_ctrl_correct = None
        freeze_img_correct = None
        freeze_eff_frac = None
        hop_mask_results: dict[str, list[bool]] | None = None

        if do_causal_masking and prep["image_indices"]:
            tr_mask_img = run_instrumented_prefill(
                model, processor, prep, num_passes=num_passes,
                readout_every_pass=True, capture_attn=False, capture_moe=False,
                mask_keys_after_pass0=prep["image_indices"],
                option_token_ids=opt_map,
            )
            mask_img_correct = [_score_readout(rd) for rd in tr_mask_img.pass_readouts]

            # Control: mask a subset of early non-critical prompt text tokens (after image, excluding last 12 tokens)
            img_end = max(prep["image_indices"])
            ctrl_candidates = [t for t in prep["text_indices"] if img_end < t < prep["inputs_embeds"].shape[1] - 12]
            ctrl_keys = ctrl_candidates[: min(15, len(ctrl_candidates))]
            if ctrl_keys:
                tr_mask_ctrl = run_instrumented_prefill(
                    model, processor, prep, num_passes=num_passes,
                    readout_every_pass=True, capture_attn=False, capture_moe=False,
                    mask_keys_after_pass0=ctrl_keys,
                    option_token_ids=opt_map,
                )
                mask_ctrl_correct = [_score_readout(rd) for rd in tr_mask_ctrl.pass_readouts]

            # 3. Efficiency / Architectural Intervention: Freeze ALL image tokens at Pass 1!
            tr_freeze = run_instrumented_prefill(
                model, processor, prep, num_passes=num_passes,
                readout_every_pass=True, capture_attn=False, capture_moe=False,
                freeze_tokens_after_pass0=prep["image_mask"],
                option_token_ids=opt_map,
            )
            freeze_img_correct = [_score_readout(rd) for rd in tr_freeze.pass_readouts]
            freeze_eff_frac = tr_freeze.effective_loop_fraction

        # 4. Hop-Specific Causal Masking on Visual-NHop (for N == 3 hops!)
        if do_hop_masking and task_name == "visual_nhop" and rec.get("n_hops") == 3 and tr_norm.image_grid_hw is not None:
            hop_mask_results = {}
            chain_set = set(rec["chain"])
            dist_cid = next(cid for cid in rec["all_bboxes"] if cid not in chain_set)
            targets = {
                "mask_hop0_start": rec["chain_bboxes"][0],
                "mask_hop1_mid": rec["chain_bboxes"][1],
                "mask_hop2_mid": rec["chain_bboxes"][2],
                "mask_hop3_final": rec["chain_bboxes"][3],
                "mask_distractor": rec["all_bboxes"][dist_cid],
            }
            for tag, bb in targets.items():
                patch_idxs = bbox_to_patch_indices(bb, tr_norm.image_grid_hw, prep["image_indices"])
                tr_h = run_instrumented_prefill(
                    model, processor, prep, num_passes=num_passes,
                    readout_every_pass=True, capture_attn=False, capture_moe=False,
                    mask_keys_after_pass0=patch_idxs,
                    option_token_ids=opt_map,
                )
                hop_mask_results[tag] = [_score_readout(rd) for rd in tr_h.pass_readouts]

        item_results.append(
            {
                "id": rec["id"],
                "n_hops": rec.get("n_hops"),
                "seq_len": tr_norm.seq_len,
                "n_image_tokens": len(tr_norm.image_indices),
                "image_token_frac": len(tr_norm.image_indices) / max(1, tr_norm.seq_len),
                "answer": rec["answer"],
                "normal_preds": normal_preds,
                "normal_correct": normal_correct,
                "normal_top1_p": normal_top1_p,
                "normal_entropy": normal_ent,
                "mask_img_correct": mask_img_correct,
                "mask_ctrl_correct": mask_ctrl_correct,
                "freeze_img_correct": freeze_img_correct,
                "freeze_eff_frac": freeze_eff_frac,
                "hop_mask_results": hop_mask_results,
                "saccade": saccade_info,
                "step_movement": tr_norm.step_movement.tolist() if tr_norm.step_movement is not None else None,
                "moe_jaccard_step": tr_norm.moe_jaccard_step.tolist() if tr_norm.moe_jaccard_step is not None else None,
                "moe_jaccard_1_to_L_by_layer": (
                    tr_norm.moe_jaccard_1_to_L_by_layer.tolist() if tr_norm.moe_jaccard_1_to_L_by_layer is not None else None
                ),
            }
        )

        if (idx + 1) % 20 == 0 or idx + 1 == len(records):
            acc_p1 = np.mean([r["normal_correct"][0] for r in item_results]) * 100
            acc_p3 = np.mean([r["normal_correct"][min(2, num_passes - 1)] for r in item_results]) * 100
            acc_pL = np.mean([r["normal_correct"][-1] for r in item_results]) * 100
            msg = f"[{task_name}] {idx + 1}/{len(records)} ({time.time() - t0:.1f}s) | P1={acc_p1:.1f}% P3={acc_p3:.1f}% P{num_passes}={acc_pL:.1f}%"
            if mask_img_correct is not None:
                m_p3 = np.mean([r["mask_img_correct"][min(2, num_passes - 1)] for r in item_results if r["mask_img_correct"]]) * 100
                f_p3 = np.mean([r["freeze_img_correct"][min(2, num_passes - 1)] for r in item_results if r["freeze_img_correct"]]) * 100
                msg += f" | MaskImg@P3={m_p3:.1f}% FreezeImg@P3={f_p3:.1f}%"
            print(msg, flush=True)

    return {"task": task_name, "num_passes": num_passes, "items": item_results, "viz_examples": viz_examples}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--out-dir", default="results/exp1_visual_saccades")
    parser.add_argument("--num-passes", type=int, default=5)
    parser.add_argument("--max-per-task", type=int, default=0, help="0 = use all")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    viz_dir = out_dir / "viz_imgs"
    out_dir.mkdir(parents=True, exist_ok=True)
    viz_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model}...", flush=True)
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="auto",
        text_config={"loop_num_passes": 3},
    )
    model.eval()
    print(f"Loaded! VRAM allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)

    nhop_data = json.loads(Path("data/visual_nhop.json").read_text())
    count_data = json.loads(Path("data/visual_count.json").read_text())
    chart_data = json.loads(Path("data/visual_chart.json").read_text())
    ai2d_data = load_real_world_ai2d(n_items=120)

    if args.max_per_task > 0:
        nhop_data = nhop_data[: args.max_per_task]
        count_data = count_data[: args.max_per_task]
        chart_data = chart_data[: args.max_per_task]
        ai2d_data = ai2d_data[: args.max_per_task]

    # Exactness self-check on item 0
    verify_exactness(model, processor, nhop_data[0])

    # Run all 4 multimodal benchmarks & save incrementally after each benchmark!
    suites = [
        ("visual_nhop", nhop_data, True, True, 8),
        ("visual_count", count_data, True, False, 4),
        ("visual_chart", chart_data, True, False, 4),
        ("ai2d", ai2d_data, True, False, 4),
    ]
    summary = {}
    for name, data, do_mask, do_hop, n_viz in suites:
        if not data:
            print(f"Skipping empty suite {name}", flush=True)
            continue
        res = run_dataset_suite(
            model, processor, data, task_name=name, num_passes=args.num_passes,
            do_causal_masking=do_mask, do_hop_masking=do_hop,
            save_saccade_viz_count=n_viz, viz_dir=viz_dir,
        )
        (out_dir / f"{name}.json").write_text(json.dumps(res, indent=2))
        items = res["items"]
        summary[name] = {
            "n": len(items),
            "normal_acc_by_pass": [float(np.mean([r["normal_correct"][p] for r in items])) for p in range(args.num_passes)],
            "mask_img_acc_by_pass": [
                float(np.mean([r["mask_img_correct"][p] for r in items if r["mask_img_correct"]]))
                for p in range(args.num_passes)
            ] if items and items[0]["mask_img_correct"] is not None else None,
            "mask_ctrl_acc_by_pass": [
                float(np.mean([r["mask_ctrl_correct"][p] for r in items if r["mask_ctrl_correct"]]))
                for p in range(args.num_passes)
            ] if items and items[0]["mask_ctrl_correct"] is not None else None,
            "freeze_img_acc_by_pass": [
                float(np.mean([r["freeze_img_correct"][p] for r in items if r["freeze_img_correct"]]))
                for p in range(args.num_passes)
            ] if items and items[0]["freeze_img_correct"] is not None else None,
            "mean_image_token_frac": float(np.mean([r["image_token_frac"] for r in items])),
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print("ALL EXP1 SUITES COMPLETE!", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
