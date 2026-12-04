"""Suite 2: Asymmetric Role-Decoupled Looping & Forward-Broadcast Selective Token Looping.

Tests two open systems/mechanistic questions on thinkingmachines/TML-d24-varloop-research:
  Part A — Asymmetric Prefill vs. Decode Looping (with CoT generation):
    (1, 1), (3, 3), (1, 3), (3, 1), and (3, 3 + 1-pass frozen image prefill)
    on Visual-Chart (n=60) and Multi-Step Math (n=60).
  Part B — Forward-Broadcast Selective Decode Looping Pareto Frontier:
    For each generated token, execute Pass 0; if Pass-0 entropy < threshold, skip Passes 2..3
    and forward-broadcast Pass-0 KV/conv states into Pass 2..3 cache slots!
    Compares entropy-gated thresholds vs. matched random skipping and logs per-token loop
    allocation (digits, operators, hesitation markers, stopwords) for interactive visualizations.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForMultimodalLM, AutoProcessor

from loop_engine import generate_with_loop_policy, prepare_inputs_and_embeds


MODEL_ID = "thinkingmachines/TML-d24-varloop-research"


def extract_final_answer(text: str, is_letter: bool = False) -> str | None:
    """Extract the final integer or single-letter answer from a completion."""
    if "<|content_text|>" in text:
        body = text.split("<|content_text|>")[-1]
        body = body.split("<|end_message|>")[0]
    else:
        body = text
    if is_letter:
        m = re.search(r"ANSWER\s*:\s*([A-Z])\b", body, re.IGNORECASE)
        if m:
            return m.group(1).upper()
        # Look for standalone single uppercase letter near the end of visible response
        stripped = body.strip()
        if len(stripped) == 1 and stripped.isalpha():
            return stripped.upper()
        letters = re.findall(r"\b([A-Z])\b", body)
        if letters:
            return letters[-1].upper()
        return None
    m = re.search(r"ANSWER\s*:\s*(-?\d+)", body, re.IGNORECASE)
    if m:
        return m.group(1)
    nums = re.findall(r"-?\d+", body)
    if nums:
        return nums[-1]
    nums_all = re.findall(r"-?\d+", text)
    return nums_all[-1] if nums_all else None


def classify_token_category(tok_str: str) -> str:
    s = tok_str.strip().lower()
    if not s or s.startswith("<|"):
        return "special"
    if any(ch.isdigit() for ch in s):
        return "number"
    if s in {"+", "-", "*", "/", "=", "==", "!=", "<", ">", "(", ")", "%"}:
        return "operator"
    if s in {"wait", "actually", "hmm", "let", "check", "verify", "so", "therefore", "thus", "hence", "but", "however"}:
        return "reasoning_pivot"
    if all(not ch.isalnum() for ch in s):
        return "punctuation"
    if s in {"the", "a", "an", "is", "are", "of", "to", "in", "for", "and", "or", "we", "it", "this", "that", "with"}:
        return "stopword"
    return "content_word"


def run_condition(
    model: Any,
    processor: Any,
    items: list[dict[str, Any]],
    cond_name: str,
    prefill_passes: int,
    decode_passes: int,
    freeze_image_prefill: bool = False,
    selective_mode: str = "none",
    entropy_threshold: float = 0.25,
    random_skip_prob: float = 0.5,
    max_new_tokens: int = 160,
    save_token_traces: int = 0,
) -> dict[str, Any]:
    t0 = time.time()
    records = []
    cat_loop_stats: dict[str, list[int]] = {}
    saved_traces = []

    for i, item in enumerate(items):
        img = Image.open(item["image_path"]).convert("RGB") if "image_path" in item else None
        prep = prepare_inputs_and_embeds(model, processor, item["prompt"], image=img, no_cot=False)
        out = generate_with_loop_policy(
            model, processor, prep,
            prefill_passes=prefill_passes,
            decode_passes=decode_passes,
            max_new_tokens=max_new_tokens,
            freeze_image_prefill=freeze_image_prefill,
            selective_mode=selective_mode,
            entropy_threshold=entropy_threshold,
            random_skip_prob=random_skip_prob,
            seed=1000 + i,
        )
        tgt = str(item.get("answer", item.get("true_answer")))
        is_letter = len(tgt.strip()) == 1 and tgt.strip().isalpha()
        pred = extract_final_answer(out["text"], is_letter=is_letter)
        correct = (pred is not None) and (pred.strip().upper() == tgt.strip().upper())

        # Token category loop stats (skip index 0 which is prefill)
        tok_strs = [processor.tokenizer.decode([tid]) for tid in out["generated_ids"]]
        for ts, p_used in zip(tok_strs[1:], out["token_passes"][1:]):
            cat = classify_token_category(ts)
            cat_loop_stats.setdefault(cat, []).append(int(p_used))

        if len(saved_traces) < save_token_traces:
            saved_traces.append(
                {
                    "id": item["id"],
                    "prompt": item["prompt"],
                    "target": tgt,
                    "pred": pred,
                    "correct": correct,
                    "tokens": tok_strs,
                    "token_passes": out["token_passes"],
                    "token_entropies": [None] + [
                        None if (e != e) else round(float(e), 4) for e in out["token_entropies"]
                    ],
                }
            )

        records.append(
            {
                "id": item["id"],
                "target": tgt,
                "pred": pred,
                "correct": correct,
                "num_tokens": out["num_tokens"],
                "mean_decode_passes": out["mean_decode_passes"],
                "text": out["text"],
            }
        )
        if (i + 1) % 15 == 0 or i + 1 == len(items):
            acc = np.mean([r["correct"] for r in records]) * 100
            mp = np.mean([r["mean_decode_passes"] for r in records])
            mt = np.mean([r["num_tokens"] for r in records])
            print(
                f"[{cond_name}] {i + 1}/{len(items)} ({time.time() - t0:.1f}s) | "
                f"acc={acc:.1f}% mean_passes={mp:.2f} mean_toks={mt:.1f}",
                flush=True,
            )

    cat_summary = {
        k: {
            "count": len(v),
            "mean_passes": float(np.mean(v)),
            "frac_full_loop": float(np.mean([p > 1 for p in v])),
        }
        for k, v in cat_loop_stats.items()
    }
    return {
        "condition": cond_name,
        "config": {
            "prefill_passes": prefill_passes,
            "decode_passes": decode_passes,
            "freeze_image_prefill": freeze_image_prefill,
            "selective_mode": selective_mode,
            "entropy_threshold": entropy_threshold,
            "random_skip_prob": random_skip_prob,
        },
        "n": len(records),
        "accuracy": float(np.mean([r["correct"] for r in records])),
        "mean_decode_passes": float(np.mean([r["mean_decode_passes"] for r in records])),
        "mean_tokens": float(np.mean([r["num_tokens"] for r in records])),
        "category_loop_stats": cat_summary,
        "saved_traces": saved_traces,
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--out-dir", default="results/exp2_asymmetric_selective")
    parser.add_argument("--n-chart", type=int, default=60)
    parser.add_argument("--n-count", type=int, default=60)
    parser.add_argument("--domain", choices=["all", "chart", "count"], default="all")
    parser.add_argument("--subset", choices=["all", "asym", "selective"], default="all")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model}...", flush=True)
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="auto",
        text_config={"loop_num_passes": 3},
    )
    model.eval()
    print(f"Loaded! VRAM={torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)

    chart_items = json.loads(Path("data/visual_chart.json").read_text())[: args.n_chart]
    count_items = json.loads(Path("data/visual_count.json").read_text())[: args.n_count]

    all_results: dict[str, Any] = {"visual_chart": {}, "visual_count": {}}

    # Part A: Asymmetric Prefill x Decode Matrix on Visual-Chart (multimodal CoT)
    chart_conds = [
        ("p1_d1", dict(prefill_passes=1, decode_passes=1, freeze_image_prefill=False, selective_mode="none")),
        ("p3_d3", dict(prefill_passes=3, decode_passes=3, freeze_image_prefill=False, selective_mode="none")),
        ("p1_d3", dict(prefill_passes=1, decode_passes=3, freeze_image_prefill=False, selective_mode="none")),
        ("p3_d1", dict(prefill_passes=3, decode_passes=1, freeze_image_prefill=False, selective_mode="none")),
        ("p3_freezeImg_d3", dict(prefill_passes=3, decode_passes=3, freeze_image_prefill=True, selective_mode="none")),
        ("p3_sel_ent0.15", dict(prefill_passes=3, decode_passes=3, selective_mode="entropy", entropy_threshold=0.15)),
        ("p3_sel_ent0.45", dict(prefill_passes=3, decode_passes=3, selective_mode="entropy", entropy_threshold=0.45)),
        ("p3_sel_ent1.00", dict(prefill_passes=3, decode_passes=3, selective_mode="entropy", entropy_threshold=1.00)),
        ("p3_sel_rand0.50", dict(prefill_passes=3, decode_passes=3, selective_mode="random", random_skip_prob=0.50)),
        ("p3_sel_rand0.75", dict(prefill_passes=3, decode_passes=3, selective_mode="random", random_skip_prob=0.75)),
    ]
    if args.domain in ("all", "chart"):
        for cname, kw in chart_conds:
            n_tr = 5 if cname in ("p3_sel_ent0.45", "p3_sel_ent0.15") else 0
            res = run_condition(
                model, processor, chart_items, f"chart_{cname}", max_new_tokens=160, save_token_traces=n_tr, **kw
            )
            all_results["visual_chart"][cname] = res
            (out_dir / f"chart_{cname}.json").write_text(json.dumps(res, indent=2))

    # Part B: Asymmetric + Forward-Broadcast Selective Looping on Visual-Count (multimodal CoT)
    count_conds = [
        ("p1_d1", dict(prefill_passes=1, decode_passes=1, freeze_image_prefill=False, selective_mode="none")),
        ("p3_d3", dict(prefill_passes=3, decode_passes=3, freeze_image_prefill=False, selective_mode="none")),
        ("p1_d3", dict(prefill_passes=1, decode_passes=3, freeze_image_prefill=False, selective_mode="none")),
        ("p3_d1", dict(prefill_passes=3, decode_passes=1, freeze_image_prefill=False, selective_mode="none")),
        ("p3_freezeImg_d3", dict(prefill_passes=3, decode_passes=3, freeze_image_prefill=True, selective_mode="none")),
        ("p3_sel_ent0.15", dict(prefill_passes=3, decode_passes=3, selective_mode="entropy", entropy_threshold=0.15)),
        ("p3_sel_ent0.45", dict(prefill_passes=3, decode_passes=3, selective_mode="entropy", entropy_threshold=0.45)),
        ("p3_sel_ent1.00", dict(prefill_passes=3, decode_passes=3, selective_mode="entropy", entropy_threshold=1.00)),
        ("p3_sel_rand0.50", dict(prefill_passes=3, decode_passes=3, selective_mode="random", random_skip_prob=0.50)),
        ("p3_sel_rand0.75", dict(prefill_passes=3, decode_passes=3, selective_mode="random", random_skip_prob=0.75)),
    ]
    if args.domain in ("all", "count"):
        for cname, kw in count_conds:
            is_sel = "sel_" in cname
            if args.subset == "asym" and is_sel:
                continue
            if args.subset == "selective" and not is_sel:
                continue
            out_file = out_dir / f"count_{cname}.json"
            if out_file.exists():
                print(f"Skipping existing {out_file}", flush=True)
                continue
            n_tr = 5 if cname in ("p3_sel_ent0.45", "p3_sel_ent0.15") else 0
            res = run_condition(
                model, processor, count_items, f"count_{cname}", max_new_tokens=160, save_token_traces=n_tr, **kw
            )
            all_results["visual_count"][cname] = res
            out_file.write_text(json.dumps(res, indent=2))

    # Compact summary (reload all saved condition files so split domain jobs merge cleanly)
    merged: dict[str, dict[str, Any]] = {"visual_chart": {}, "visual_count": {}}
    for p in sorted(out_dir.glob("chart_*.json")):
        d = json.loads(p.read_text())
        cname = p.stem[len("chart_"):]
        merged["visual_chart"][cname] = {
            "accuracy": d["accuracy"],
            "mean_decode_passes": d["mean_decode_passes"],
            "mean_tokens": d["mean_tokens"],
            "category_loop_stats": d["category_loop_stats"],
        }
    for p in sorted(out_dir.glob("count_*.json")):
        d = json.loads(p.read_text())
        cname = p.stem[len("count_"):]
        merged["visual_count"][cname] = {
            "accuracy": d["accuracy"],
            "mean_decode_passes": d["mean_decode_passes"],
            "mean_tokens": d["mean_tokens"],
            "category_loop_stats": d["category_loop_stats"],
        }
    (out_dir / "summary.json").write_text(json.dumps(merged, indent=2))
    print(f"EXP2 ({args.domain}) COMPLETE!", flush=True)
    print(json.dumps(merged, indent=2), flush=True)


if __name__ == "__main__":
    main()
