"""Build the image assets + inlined numbers for the HyperFrames explainer video from the article's data files.
usage: python video/make_assets.py   (writes video/project/assets/*.png and video/project/assets/data.js)
"""
import base64, io, json, shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "article/app/src/content/assets/data"
OUT = ROOT / "video/project/assets"
OUT.mkdir(parents=True, exist_ok=True)

# same ramp as the live site's heatmaps (light blue -> lavender -> orchid -> deep magenta)
RAMP = [(255, 255, 255), (0xCF, 0xE3, 0xF5), (0xB9, 0xA8, 0xE8), (0xD2, 0x7A, 0xB8), (0xA2, 0x28, 0x8F)]


def ramp(t):
    t = np.clip(t, 0, 1) * (len(RAMP) - 1)
    i = np.minimum(np.floor(t).astype(int), len(RAMP) - 2)
    f = (t - i)[..., None]
    a = np.array(RAMP, float)
    return a[i] * (1 - f) + a[i + 1] * f


def heat_png(raw, size=768, blur=14):
    """12x12 attention map -> soft transparent overlay. Same normalisation and ramp as the site's d3-lead embed,
    with a stronger alpha curve and less blur so it reads at video size."""
    m = np.array(raw, float)
    gh, gw = m.shape
    edge = np.zeros_like(m, bool); edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    ref = np.quantile(m[~edge], 0.995) or 1.0
    v = np.clip(m / ref, 0, 1); v[edge] = 0
    rgb = ramp(v ** 0.7)
    alpha = np.minimum(0.92, (v ** 0.5) * 1.0) * 255
    rgba = np.dstack([rgb, alpha]).astype(np.uint8)
    im = Image.fromarray(rgba, "RGBA").convert("RGBa").resize((size, size), Image.BILINEAR).filter(ImageFilter.GaussianBlur(blur)).convert("RGBA")
    return im


def b64png(s):
    return Image.open(io.BytesIO(base64.b64decode(s.split(",", 1)[1]))).convert("RGB")


lead = json.load(open(DATA / "lead.json"))
b64png(lead["img"]).resize((768, 768), Image.LANCZOS).save(OUT / "count.png")
for p, raw in enumerate(lead["maps"], 1):
    heat_png(raw).save(OUT / f"heat_p{p}.png")

md = {m["id"]: m for m in json.load(open(DATA / "maskdemo.json"))}
mc = md["vcount_0015"]
b64png(mc["img"]).resize((768, 768), Image.LANCZOS).save(OUT / "mask_count.png")

shutil.copy(ROOT / "article/app/public/watercolor-mountain-background.webp", OUT / "bg.webp")

D = json.load(open(DATA / "loop_lens.json"))
acc = {b["key"]: [s["acc"] for s in b["normal"]] for b in D["accuracy"]}
attn = {b["key"]: [s["mean"] for s in b["series"]] for b in D["attn_mass"]}
jac = {m["key"]: [s["mean"] for s in m["series"]] for m in D["moe_jaccard"]["mods"]}
pol = {dom: {r["key"]: {"acc": r["acc"], "passes": r["passes"]} for r in rows} for dom, rows in D["policies"].items()}
corr = {k: [{"L": r["L"], "follows": r["follows_corruption"], "verbal": r["verbalized_correction"]} for r in v] for k, v in D["corrupt"].items()}
out = {
    "lead": {"prompt": lead["prompt"], "answer": lead["answer"], "preds": lead["preds"], "correct": lead["correct"],
             "targets": lead["targets"], "share": lead["target_share"], "area": lead["target_area"], "agg": lead["agg"]},
    "mask": {"grid": mc["grid"], "target": mc["target_cells"], "distractor": mc["distractor_cells"], "agg": mc["agg"]},
    "matched": D["matched"], "acc": acc, "attn": attn, "jac": jac, "pol": pol, "corr": corr,
}
(OUT / "data.js").write_text("window.LL = " + json.dumps(out, separators=(",", ":")) + ";\n")
print("assets:", sorted(p.name for p in OUT.iterdir()))
