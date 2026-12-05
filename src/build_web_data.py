"""Collect every number the web article plots into JSON files the D3 embeds read.
usage: python src/build_web_data.py   (writes article/app/src/content/assets/data/{loop_lens,explorer,traces}.json)
"""
import base64, json, math
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / "results"
OUT = Path(__file__).resolve().parents[1] / "article/app/src/content/assets/data"
OUT.mkdir(parents=True, exist_ok=True)
J = lambda p: json.load(open(R / p))
r4 = lambda x: None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 4)
BENCH = [("ai2d", "AI2D"), ("visual_count", "Visual-Count"), ("visual_chart", "Visual-Chart"), ("visual_nhop", "Visual-NHop")]


def wilson(p, n, z=1.96):
    if n == 0: return [0, 0]
    d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [r4(max(0, c - h)), r4(min(1, c + h))]


def acc_series(vals, n):
    return [{"pass": i + 1, "acc": r4(v), "ci": wilson(v, n)} for i, v in enumerate(vals)]


def mean_ci(arr):
    arr = np.asarray(arr, float); m = np.nanmean(arr, 0); k = np.sum(~np.isnan(arr), 0)
    se = np.nanstd(arr, 0) / np.sqrt(np.maximum(k, 1))
    return [{"x": i + 1, "mean": r4(a), "lo": r4(a - 1.96 * s), "hi": r4(a + 1.96 * s)} for i, (a, s) in enumerate(zip(m, se))]


exp1 = {k: J(f"exp1_visual_saccades/{k}.json") for k, _ in BENCH}
s1 = J("exp1_visual_saccades/summary.json")
data = {}

# --- Fig: accuracy by pass + interventions (varloop) ---
data["accuracy"] = []
for k, lab in BENCH:
    n = s1[k]["n"]
    data["accuracy"].append({"key": k, "label": lab, "n": n, **{c: acc_series(s1[k][f"{c}_acc_by_pass"], n)
                                                                   for c in ["normal", "mask_img", "mask_ctrl", "freeze_img"]}})
# 1-hop subset of NHop
one = [it for it in exp1["visual_nhop"]["items"] if it.get("n_hops") == 1]
if one:
    v = np.mean([it["normal_correct"] for it in one], 0)
    data["nhop_1hop"] = {"n": len(one), "normal": acc_series(v, len(one))}

# matched masking
mc = J("exp1b_matched_controls/matched_controls.json")
data["matched"] = {
    "visual_count": {"n": mc["visual_count"]["n"], "normal": r4(s1["visual_count"]["normal_acc_by_pass"][2]),
                     "target": r4(mc["visual_count"]["mask_target_by_pass"][2]), "distractor": r4(mc["visual_count"]["mask_distractor_by_pass"][2]),
                     "all_image": r4(s1["visual_count"]["mask_img_acc_by_pass"][2])},
    "visual_chart": {"n": mc["visual_chart"]["n"], "normal": r4(s1["visual_chart"]["normal_acc_by_pass"][2]),
                     "target": r4(mc["visual_chart"]["mask_relevant_by_pass"][2]), "distractor": r4(mc["visual_chart"]["mask_distractor_by_pass"][2]),
                     "all_image": r4(s1["visual_chart"]["mask_img_acc_by_pass"][2])},
}

# Inkling-2-Mini (3 passes)
s4 = J("exp4_fixed_mini/summary.json")
data["mini"] = [{"key": k, "label": lab, "n": s4[k]["n"], **{c: acc_series(s4[k][f"{c}_acc_by_pass"], s4[k]["n"])
                                                             for c in ["normal", "mask_img", "mask_ctrl", "freeze_img"]}}
                for k, lab in [("visual_nhop", "Visual-NHop"), ("visual_chart", "Visual-Chart"), ("visual_count", "Visual-Count")]]

# hop masking (Mini, 3-hop)
m4 = J("exp4_fixed_mini/visual_nhop.json")
hm = [it["hop_mask_results"] for it in m4["items"] if it.get("hop_mask_results") and it.get("n_hops") == 3]
three = [it for it in m4["items"] if it.get("hop_mask_results") and it.get("n_hops") == 3]
if hm:
    conds = [("unmasked", None), ("start object", "mask_hop0_start"), ("distractor", "mask_distractor"),
             ("hop-1 object", "mask_hop1_mid"), ("hop-2 object", "mask_hop2_mid"), ("final object", "mask_hop3_final")]
    rows = []
    for lab, key in conds:
        vals = [it["normal_correct"][2] for it in three] if key is None else [h[key][2] for h in hm]
        p = float(np.mean(vals)); rows.append({"label": lab, "acc": r4(p), "ci": wilson(p, len(vals))})
    data["hop_mask"] = {"n": len(hm), "rows": rows}

# attention mass on image, centroid shift
data["attn_mass"] = [{"key": k, "label": lab, "series": mean_ci(np.array([r["saccade"]["attn_mass_breakdown"] for r in exp1[k]["items"]])[:, :, 0] * 100)}
                     for k, lab in BENCH]
data["centroid"] = [{"key": k, "label": lab, "series": mean_ci([r["saccade"]["centroid_shifts"] for r in exp1[k]["items"]])}
                    for k, lab in BENCH]

# hidden-state step + MoE jaccard (pooled)
allit = [r for k, _ in BENCH for r in exp1[k]["items"]]
step = np.array([r["step_movement"] for r in allit]); moe = np.array([r["moe_jaccard_step"] for r in allit])
lay = np.array([r["moe_jaccard_1_to_L_by_layer"] for r in allit])
MOD = [(0, "image", "Image tokens"), (1, "text", "Prompt text"), (2, "answer", "Answer position")]
data["step_move"] = {"n": len(allit), "mods": [{"key": kk, "label": lab, "series": mean_ci(step[:, :, i])} for i, kk, lab in MOD]}
data["moe_jaccard"] = {"n": len(allit), "mods": [{"key": kk, "label": lab, "series": mean_ci(moe[:, :, i])} for i, kk, lab in MOD]}
data["moe_layer"] = {"mods": [{"key": kk, "label": lab, "series": mean_ci(lay[:, :, i])} for i, kk, lab in MOD]}
data["moe_answer_by_bench"] = [{"key": k, "label": lab, "series": mean_ci(np.array([r["moe_jaccard_step"] for r in exp1[k]["items"]])[:, :, 2])}
                               for k, lab in BENCH]

# --- Exp2: asymmetric/selective loops with CoT ---
s2 = J("exp2_asymmetric_selective/summary.json")
NAMES = {"p1_d1": "Pre 1 · Dec 1", "p1_d3": "Pre 1 · Dec 3", "p3_d1": "Pre 3 · Dec 1", "p3_d3": "Pre 3 · Dec 3 (uniform)",
         "p3_freezeImg_d3": "Pre 3 · Dec 3, image frozen", "p3_sel_ent0.15": "Entropy τ=0.15", "p3_sel_ent0.45": "Entropy τ=0.45",
         "p3_sel_ent1.00": "Entropy τ=1.00", "p3_sel_rand0.50": "Random 50%", "p3_sel_rand0.75": "Random 75%"}
FAM = lambda c: "entropy" if "ent" in c else "random" if "rand" in c else "fixed"
data["policies"] = {}
for dom, short in [("visual_chart", "chart"), ("visual_count", "count")]:
    base = {r["id"]: r["correct"] for r in J(f"exp2_asymmetric_selective/{short}_p3_d3.json")["records"]}
    rows = []
    for c, nm in NAMES.items():
        recs = J(f"exp2_asymmetric_selective/{short}_{c}.json")["records"]
        w = sum(r["correct"] and not base[r["id"]] for r in recs); l = sum((not r["correct"]) and base[r["id"]] for r in recs)
        k = w + l; p = min(1.0, 2 * sum(math.comb(k, i) for i in range(0, min(w, l) + 1)) / 2 ** k) if k else 1.0
        rows.append({"key": c, "label": nm, "family": FAM(c), "acc": r4(s2[dom][c]["accuracy"]), "passes": r4(s2[dom][c]["mean_decode_passes"]),
                     "tokens": r4(s2[dom][c]["mean_tokens"]), "wins": w, "losses": l, "p": r4(p), "n": len(recs)})
    data["policies"][dom] = rows
cat = {}
for dom in ["visual_chart", "visual_count"]:
    st = s2[dom]["p3_sel_ent0.15"]["category_loop_stats"]
    cat[dom] = {k: v for k, v in st.items()}
data["escalation"] = cat

# --- Exp3 ---
s3 = J("exp3_cot_faithfulness/summary.json")
OUTC = ["follows_corruption", "verbalized_correction", "silent_override", "other_error"]
data["corrupt"] = {kind: [{"L": int(L), **{o: r4(s3[kind][L][o]) for o in OUTC}, **({"clean": r4(s3[kind][L]["clean_accuracy"])} if "clean_accuracy" in s3[kind][L] else {})}
                          for L in sorted(s3[kind], key=int)] for kind in ["visual_cot_gen", "text_cot"]}
data["coda_probe"] = {k: [r4(x) for x in s3["visual_cot_coda_probe"][k]] for k in s3["visual_cot_coda_probe"]}
v3 = J("exp3_cot_faithfulness/visual_cot_corruption.json")["generation"]
ex = {L: next(r for r in v3[L]["records"] if r["id"] == "vcount_0005") for L in ["1", "3"]}
data["corrupt_example"] = {L: {k: ex[L][k] for k in ["k_true", "k_corrupt", "pred", "outcome", "num_tokens", "text"]} for L in ex}

json.dump(data, open(OUT / "loop_lens.json", "w"), separators=(",", ":"))
print("loop_lens.json", (OUT / "loop_lens.json").stat().st_size)

# --- explorer: attention maps per pass for the viz examples ---
exps = []
for k, lab in BENCH:
    for e in exp1[k]["viz_examples"]:
        img = R / "exp1_visual_saccades/viz_imgs" / e["image_file"]
        if not img.exists(): continue
        maps = [np.asarray(m, float) for m in e["pass_maps_avg"]]
        maps = [(m / m.max()).round(3).tolist() if m.max() > 0 else m.tolist() for m in maps]
        exps.append({"id": e["id"], "bench": lab, "key": k, "prompt": e["prompt"], "answer": str(e["answer"]),
                     "preds": e["pass_preds"], "correct": e["pass_correct"], "p": [r4(x) for x in e["pass_top1_probs"]],
                     "grid": e["grid_hw"], "maps": maps, "targets": e.get("target_bboxes") or e.get("relevant_bboxes") or e.get("chain_bboxes"),
                     "img": "data:image/png;base64," + base64.b64encode(img.read_bytes()).decode()})
json.dump(exps, open(OUT / "explorer.json", "w"), separators=(",", ":"))
print("explorer.json", len(exps), (OUT / "explorer.json").stat().st_size)

# --- token traces (entropy-selective, τ=0.15) ---
tr = []
for dom, short, lab in [("visual_chart", "chart", "Visual-Chart"), ("visual_count", "count", "Visual-Count")]:
    for t in J(f"exp2_asymmetric_selective/{short}_p3_sel_ent0.15.json")["saved_traces"][:3]:
        tr.append({"id": t["id"], "bench": lab, "prompt": t["prompt"], "target": str(t["target"]), "pred": str(t["pred"]), "correct": t["correct"],
                   "tokens": t["tokens"], "passes": t["token_passes"], "entropy": [r4(x) for x in t["token_entropies"]]})
json.dump(tr, open(OUT / "traces.json", "w"), separators=(",", ":"))
print("traces.json", len(tr), (OUT / "traces.json").stat().st_size)

# --- lead figure + mask demo (exact patch sets, same rule as exp1b_matched_visual_controls.py) ---
def boxes_to_cells(bbs, H, W):
    out = set()
    for x0, y0, x1, y1 in bbs:
        c0, c1 = max(0, math.floor(x0 * W)), min(W, math.ceil(x1 * W)); r0, r1 = max(0, math.floor(y0 * H)), min(H, math.ceil(y1 * H))
        if c1 <= c0: c1 = min(W, c0 + 1)
        if r1 <= r0: r1 = min(H, r0 + 1)
        out.update(r * W + c for r in range(r0, r1) for c in range(c0, c1))
    return sorted(out)

D_ROOT = R.parent / "data"
byid = {e["id"]: e for e in exps}
mcit = {it["id"]: it for dom in ["visual_count", "visual_chart"] for it in mc[dom]["items"]}
demo = []
for eid, dom in [("vcount_0015", "visual_count"), ("vchart_0001", "visual_chart")]:
    e = byid[eid]; H, W = e["grid"]
    rec = next(r for r in json.load(open(D_ROOT / f"{dom}.json")) if r["id"] == eid)
    if dom == "visual_count":
        tgt = boxes_to_cells(rec["target_bboxes"], H, W)
        dist = [p for p in boxes_to_cells(rec["distractor_bboxes"], H, W) if p not in set(tgt)][: len(tgt)]
        agg = data["matched"]["visual_count"]; tk, n = "mask_target_correct", mc[dom]["n"]
    else:
        rel = set(rec["relevant_cats"]); tgt = boxes_to_cells(rec["relevant_bboxes"], H, W)
        dist = boxes_to_cells([bb for cat, bb in rec["all_bboxes"].items() if cat not in rel][: len(rec["relevant_bboxes"])], H, W)
        agg = data["matched"]["visual_chart"]; tk, n = "mask_relevant_correct", mc[dom]["n"]
    it = mcit[eid]
    demo.append({"id": eid, "bench": e["bench"], "prompt": e["prompt"], "answer": e["answer"], "grid": e["grid"], "img": e["img"],
                 "target_cells": tgt, "distractor_cells": dist, "unmasked_correct": e["correct"][2],
                 "target_correct": it[tk][2], "distractor_correct": it["mask_distractor_correct"][2],
                 "agg": {"n": n, "unmasked": agg["normal"], "target": agg["target"], "distractor": agg["distractor"]}})
json.dump(demo, open(OUT / "maskdemo.json", "w"), separators=(",", ":"))
def target_share(e):
    H, W = e["grid"]; out = []
    cells = set(boxes_to_cells(e["targets"], H, W))
    for m in e["maps"]:
        m = np.array(m, float); m[0, :] = m[-1, :] = 0; m[:, 0] = m[:, -1] = 0; m = m / m.sum()
        out.append(r4(sum(m.flat[i] for i in cells)))
    return out, r4(len(cells) / (H * W))
lead = {k: byid["vcount_0003"][k] for k in ["id", "bench", "prompt", "answer", "preds", "correct", "p", "grid", "maps", "targets", "img"]}
lead["target_share"], lead["target_area"] = target_share(byid["vcount_0003"])
lead["agg"] = {"n": data["accuracy"][1]["n"], "p1": data["accuracy"][1]["normal"][0]["acc"], "p3": data["accuracy"][1]["normal"][2]["acc"]}
json.dump(lead, open(OUT / "lead.json", "w"), separators=(",", ":"))
print("maskdemo.json", [(d["id"], len(d["target_cells"]), len(d["distractor_cells"])) for d in demo], "lead.json", (OUT / "lead.json").stat().st_size)
