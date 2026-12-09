"""R3 texture variants on the AI-like set, from finished runs (no shape regeneration).

  C:/i23d/venv/Scripts/python.exe scripts/r3/texlab.py --input AI_one_image --variants mir,mir_nf2 \
      --out D:/i23d_out/r3/lab/AI_one_image [--assets tv,alarm_clock]

Reads each object's stage folders from D:/i23d_out/runs/ai_<asset>_<input>/report.json (scripts/r2/bakeoff.py's
stage_dirs), builds the base colour with the variant and scores it with scripts/ai/texture_score.py at the truth
view. A variant is a base name plus options joined by "_":
  mir    hero + left-right and front-back mirror, no de-light (R2 default for one image)
  lr     hero + left-right mirror only, no de-light
  proj   v1 projection of every image (R2 default for 2-4 images, with option dl)
  warp   R2 T2: the other views warped onto the hero by optical flow, hero first
  options: nf<p> normal-aware fill power p; c<nn> grazing cut-off cos 0.nn; dl de-light soft
Writes rows.json (resumable) and table.md; also each texture and sheet under <out>/<asset>/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "engine"))
sys.path.insert(0, str(REPO / "scripts" / "ai"))
sys.path.insert(0, str(REPO / "scripts" / "r2"))
sys.path.insert(0, str(REPO / "scripts" / "regression"))

from bakeoff import TRUTH_VIEW, stage_dirs  # noqa: E402
from engine_table import ASSETS  # noqa: E402

AI = REPO / "datasets" / "ai"


def parse(v: str) -> tuple[str, dict]:
    base, *opts = v.split("_")
    o = {"nrm_power": 0.0, "min_cos": 0.0, "delight": "off"}
    for x in opts:
        if x.startswith("nf"):
            o["nrm_power"] = float(x[2:])
        elif x.startswith("c"):
            o["min_cos"] = float("0." + x[1:])
        elif x == "dl":
            o["delight"] = "soft"
        elif x.startswith("dl"):  # dlm: light scaled to mean 1 over seen texels; dl<nn>: to its nn-th percentile
            o["delight"] = "soft"
            o["light_ref"] = x[2:]
    return base, o


def make(v: str, tin):
    from i23d.texturing import finish
    from i23d.texturing.hero import hero_only

    base, o = parse(v)
    t0 = time.perf_counter()
    if base in ("mir", "lr"):
        col, w, info = hero_only(tin, front_back=base == "mir", min_cos=o["min_cos"], nrm_power=o["nrm_power"])
    elif base == "proj":
        from i23d import texture as TX

        a = tin.atlas
        cams = tin.camera(list(tin.views))
        cols, wgts = zip(*[TX.view_samples(a, cams[v], tin.views[v], tin.V, tin.tris) for v in tin.views])
        info = disagreement(list(cols), list(wgts))
        col, w, _ = TX.blend(list(cols), list(wgts), False, 2.0)
        col = TX.fill_unseen(a, col, w > 1e-3)
    elif base == "warp":
        from i23d.texturing.warp import warped_multiview

        col, w, info = warped_multiview(tin)
    else:
        raise ValueError(v)
    if o.get("light_ref"):
        out = finish_ref(tin, col, w, o["light_ref"], info)
    else:
        out, _ = finish(tin, col, w, o["delight"])
    info["seconds"] = round(time.perf_counter() - t0, 1)
    return out, info


def finish_ref(tin, col, w, ref: str, info: dict):
    """Soft de-light with the light scaled to a reference other than its brightest direction: 'm' its weighted
    mean over the seen texels (shading is taken out, overall exposure kept), '<nn>' its nn-th percentile."""
    from i23d import texture as TX
    from i23d.texturing import texel_ao

    a = tin.atlas
    ws = np.minimum(w, 1.0)
    _, light, _ = TX.delight(col, a.nrm, texel_ao(tin), ws, 0.5, order=1)
    seen = ws > 0.1
    ls = light[seen] if seen.any() else light
    k = float(np.average(ls, weights=ws[seen]) if ref == "m" and seen.any() else
              np.mean(ls) if ref == "m" else np.percentile(ls, float(ref)))
    info["light_ref"] = round(k, 3)
    info["light_mean"] = round(float(np.mean(ls)), 3)
    alb = col / np.maximum(light / k, 0.35)[:, None]
    return TX.dilate(a.image(TX.linear_to_srgb(alb)), a.mask)


def disagreement(cols, wgts) -> dict:
    """How much the views disagree on brightness where two see a texel well: median |log luminance ratio| of
    the two strongest views per texel. One light over all photos gives small values; AI views, each lit its
    own way, larger ones (does de-light make sense?)."""
    Y = np.array([0.2126, 0.7152, 0.0722], np.float32)
    L = np.log(np.maximum(np.stack(cols) @ Y, 1e-3))
    W = np.stack(wgts)
    if len(W) < 2:
        return {"view_dis": None}
    o = np.argsort(-W, 0)
    i0, i1 = o[0], o[1]
    n = np.arange(W.shape[1])
    ok = W[i1, n] > 0.15
    if ok.sum() < 200:
        return {"view_dis": None}
    r = np.abs(L[i0, n] - L[i1, n])[ok]
    return {"view_dis": round(float(np.median(r)), 4), "view_dis_n": int(ok.sum())}


def main() -> int:
    from texture_score import texture_score

    from i23d.texturing import load_stage_dirs

    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="AI_one_image")
    ap.add_argument("--variants", required=True)
    ap.add_argument("--assets", default=",".join(ASSETS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--prior-w", type=float, default=None, help="override project.ONE_IMAGE_PRIOR_W (tilt prior)")
    a = ap.parse_args()
    if a.prior_w is not None:
        import i23d.project as PJ

        PJ.ONE_IMAGE_PRIOR_W = a.prior_w
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rp = out / "rows.json"
    rows = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else []
    done = {(r["asset"], r["variant"]) for r in rows if not r.get("error")}
    rows = [r for r in rows if (r["asset"], r["variant"]) in done]
    tv = TRUTH_VIEW.get(a.input, "gt/albedo/view_AI_multi_00_front.png")
    variants = a.variants.split(",")
    for asset in a.assets.split(","):
        todo = [v for v in variants if (asset, v) not in done]
        if not todo:
            continue
        try:
            d = stage_dirs(asset, a.input)
        except (OSError, KeyError) as e:
            print(f"{asset}: no run ({e})", flush=True)
            continue
        glb = str(Path(d["export"]) / "asset.glb")
        tin = load_stage_dirs(d["prepare"], d["retopo"], d["bake"])
        od = out / asset
        od.mkdir(exist_ok=True)
        for v in todo:
            row = {"asset": asset, "variant": v}
            try:
                tex, info = make(v, tin)
                Image.fromarray((np.clip(tex, 0, 1) * 255 + 0.5).astype(np.uint8)).save(od / f"{v}.png")
                s = texture_score(glb, AI / asset, tv, od / f"{v}_sheet.jpg", tex=tex)
                s.pop("tex_views")
                row.update(info)
                row.update(s)
            except Exception as e:  # report, keep going
                row["error"] = f"{type(e).__name__}: {e}"
                row["trace"] = traceback.format_exc()[-1500:]
            rows.append(row)
            rp.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
            print(json.dumps({k: row.get(k) for k in ("asset", "variant", "tex_hero_err", "tex_turns_err",
                                                       "tex_turns_ssim", "seconds", "error")}), flush=True)
    table(rows, out, variants)
    return 0


def table(rows, out: Path, variants: list[str]) -> None:
    by = {(r["asset"], r["variant"]): r for r in rows if not r.get("error")}
    assets = list(dict.fromkeys(r["asset"] for r in rows))
    vs = [v for v in dict.fromkeys([*variants, *(r["variant"] for r in rows)])]
    L = ["| object | " + " | ".join(vs) + " |", "|-|" + "-|" * len(vs)]
    for x in assets:
        L.append(f"| {x} | " + " | ".join(f"{by[(x, v)]['tex_hero_err']:.3f} / {by[(x, v)]['tex_turns_err']:.3f}"
                                         if (x, v) in by else "" for v in vs) + " |")
    common = [x for x in assets if all((x, v) in by for v in vs)]
    if common:
        L += ["", f"Means over {len(common)} objects (truth view / 8 turns / SSIM 8 turns / back):", ""]
        for v in vs:
            r = [by[(x, v)] for x in common]
            L.append(f"* {v}: {np.mean([q['tex_hero_err'] for q in r]):.4f} / {np.mean([q['tex_turns_err'] for q in r]):.4f}"
                     f" / {np.mean([q['tex_turns_ssim'] for q in r]):.3f} / {np.mean([q['tex_back_err'] for q in r]):.4f}")
    (out / "table.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    raise SystemExit(main())
