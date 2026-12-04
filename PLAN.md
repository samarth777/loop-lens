# ICLR 2027 Blogposts Plan — Loop-Lens

**Target Venue:** ICLR 2027 Blogposts Track  
**Deadline:** December 1, 2026, 23:59 AOE (OpenReview + anonymized GitHub PR `2027-04-30-[SUBMISSION-NAME]`)  
**Working Title:** *Do Looped Transformers Take Visual Saccades? (And Which Tokens Actually Need to Loop?)*  
**Model:** `thinkingmachines/TML-d24-varloop-research` (Apache 2.0, released Nov 20, 2026) + fixed-loop `thinkingmachines/Inkling-2-Mini` comparison

---

## Why This Is Novel (Beyond Nov 20–22 Posts)

Existing early analyses (Thinking Machines release post, Goodfire Nov 20, `drhb` Nov 22, Jarrod Barnes Nov 22) all studied **text-only** workloads (WikiText, synthetic table lookup, GSM8K/MATH-500) with **uniform loop depth** across every token.

Three completely open, high-impact questions remain:
1. **Multimodal Looping ("Visual Saccades"):** `TML-d24-varloop-research` is *natively multimodal*, yet nobody has opened the loop on image-text reasoning.
   - How does cross-modal attention from text tokens to image patches evolve from Pass 1 → Pass 2 → Pass 3 → Pass 5 on visual counting, spatial relations, charts, and multi-hop visual puzzles?
   - Causal test: If we mask attention to image tokens during Passes 2..L (letting Pass 1 read the image once), does visual reasoning collapse — proving later loops actively *re-glance* at the image?
   - Efficiency test: Do **image tokens themselves** need to be looped during prefill, or can image patch tokens run 1 pass while only text/decode tokens loop?
2. **Asymmetric & Selective Token Looping (Who Actually Needs the Loop?):**
   - Decouple loop counts across token roles: $L_{\text{image}}$ vs. $L_{\text{prompt}}$ vs. $L_{\text{thinking}}$ vs. $L_{\text{answer}}$.
   - Test **forward-broadcast selective looping**: run 1 pass on low-entropy/filler tokens (broadcasting their pass-1 state/KV forward to passes $2..L$) and run full $L=3..5$ loops only on high-entropy / branching / visual-query tokens. Compare accuracy vs. effective FLOPs against uniform looping and contrast with the backward-overwrite *Prefill Mirage*.
3. **CoT Faithfulness vs. Silent Looping (Causal CoT Corruption):**
   - Does deeper looping make models more *unfaithful* to their written CoT, or more *resilient* to early CoT mistakes?
   - Inject controlled arithmetic/visual errors into the CoT prefix and measure recovery/override rate at $L=1, 2, 3, 5$ passes (both with coda-lens internal readout and final answer).

---

## 6-Day Execution Schedule (Nov 25 – Dec 1, 2026)

- **Day 1 (Nov 25 — Today):** Verify `TML-d24-varloop-research` loading & inspect `modeling_inkling2_loop.py` internals; build clean surgical hook wrapper for per-pass attention maps, message gates, image-token masking, and selective token looping.
- **Day 2 (Nov 26):** Run **Suite 1 (Visual Saccades & Multimodal Looping)** across visual counting, spatial/grid puzzles, charts (`ChartQA` / `MMStar` / synthetic controlled visual hops) at $L \in \{1, 2, 3, 5\}$, plus causal image-re-read masking and 1-pass-image prefill ablation.
- **Day 3 (Nov 27):** Run **Suite 2 (Asymmetric & Selective Token Looping)** — full $L_{\text{pre}} \times L_{\text{dec}}$ matrix and selective-token forward-broadcasting Pareto curves (accuracy vs. effective active FLOPs).
- **Day 4 (Nov 28):** Run **Suite 3 (CoT Corruption & Faithfulness under Looping)** + MoE expert routing divergence between image vs. text tokens across loops.
- **Day 5 (Nov 29):** Build Distill-style interactive HTML figures (interactive pass-1..5 visual-saccade heatmap slider, per-token loop activation viewer, Pareto frontier plot) and draft the anonymized Al-Folio Markdown post + `.bib`.
- **Day 6 (Nov 30 – Dec 1):** Fork `iclr-blogposts/2027`, place files strictly in `_posts/2027-04-30-...md` and `assets/{img,html,bibliography}/2027-04-30-...`, open PR, verify live GitHub Pages render, and submit on OpenReview before **Dec 1, 23:59 AOE**.
