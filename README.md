# Loop-Lens: Visual Saccades Inside the Loop

Code and raw results for the article **[Visual Saccades Inside the Loop](https://samarth777.github.io/loop-lens/)**. It studies what a multimodal looped transformer does with its image on loop passes 2 and 3. The models are `thinkingmachines/TML-d24-varloop-research` (1–5 loops, RL-trained at 3) and `thinkingmachines/Inkling-2-Mini` (fixed 3 loops).

## Findings

1. **Later passes re-read task-relevant image patches, and that re-reading is causal.** No-CoT accuracy rises by +10.8 to +27.5 points from pass 1 to pass 3. Masking the relevant patches from pass 2 on makes accuracy collapse; masking matched distractor patches does not.
2. **Pass 2→3 is where image attention peaks and the answer token's MoE expert set turns over.**
3. **With CoT, an entropy gate on decode tokens matches uniform 3-pass decoding with 39–47% fewer decode passes.** Whether prefill loops can be cut depends on the task.
4. **Extra passes make the model follow a corrupted chain of thought.** On visual counting it goes from 10% to 84–95%, and silent overrides fall to zero.

## Layout

| path | contents |
|---|---|
| `src/loop_engine.py` | Instrumented forward engine. It provides a per-pass coda-lens readout, attention extraction, pass ≥ 2 key masking, image-token freezing, and entropy-gated decoding with cache forward-fill. At L=3 it matches the HF forward exactly. |
| `src/datasets_builder.py` | Generators for Visual-Count / Visual-Chart / Visual-NHop (with exact boxes) and the corrupted-CoT arithmetic set |
| `src/exp1_visual_saccades.py` | Accuracy by pass, attention, image masking/freeze, MoE routing (varloop) |
| `src/exp1b_matched_visual_controls.py` | Matched target vs distractor patch masking |
| `src/exp2_asymmetric_selective.py` | CoT prefill/decode depth matrix and entropy-gated decode (`--domain chart|count`) |
| `src/exp3_cot_faithfulness.py` | Corrupted-CoT tests (visual counting, text arithmetic) and coda-lens probe |
| `src/exp4_fixed_mini_check.py` | Repeats the key results on Inkling-2-Mini |
| `src/analyze_and_plot.py` | McNemar statistics, figures, interactive HTML |
| `data/` | Generated benchmarks (images and JSON) |
| `results/` | Raw per-item results and summaries for every experiment (`stats_summary.json` has the paired tests) |
| `site/` | The published article (Distill page) |

## Running

Each experiment needs one 80 GB GPU (the models run in BF16 with eager attention). On an LSF cluster:

```bash
bsub -q normal -n 4 -gpu "num=1:mode=exclusive_process" -o logs/x.%J.log ./job.sh src/exp1_visual_saccades.py
```

`job.sh` builds the uv environment on node-local `/tmp` and runs the script. Afterwards, `python src/analyze_and_plot.py` regenerates the statistics and figures.

## Not completed

The CoT versions of Experiment 2 on Visual-NHop and text math (`--domain nhop|math`) were started but not completed, so Section 3 of the article covers charts and counting only. Every number comes from a single greedy run.
