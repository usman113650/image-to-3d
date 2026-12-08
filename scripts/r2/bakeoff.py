"""R2 texture bake-off: every texturing method on the same shapes, scored against the AI-like set's true colour.

  set I23D_SET=ai
  C:/i23d/venv/Scripts/python.exe scripts/r2/bakeoff.py --input AI_multi --methods base,t1,t2,t3,t3d
  C:/i23d/venv/Scripts/python.exe scripts/r2/bakeoff.py --input AI_multi --report      # tables and sheets only

The shapes are the ones the R0/R1 runs made (D:/i23d_out/runs/ai_<object>_<input>/report.json names their stage
folders), so every method textures exactly the same quads and UVs and only the colour differs. Each method's base
colour replaces the exported asset's in scripts/ai/texture_score.py (same pose, same cameras). Methods:

  base   the v1 materials stage as exported (projection of every image, blended, de-lit)
  t1     hero image only, mirror (left-right) and nearest fill, de-lit (engine/i23d/texturing/hero.py)
  t1fb   t1 that also mirrors front-back
  t2     t1 plus the other images warped onto the mesh first (texturing/warp.py)
  t3     Hunyuan3D-Paint v2.0 turbo from the hero image, six views projected (texturing/paint.py)
  t3d    t3 with Hunyuan's de-light model on the hero image first (T3+)

Writes <out>/rows.json (one row per object and method, resumable), <out>/<object>/<method>.png (base colour) and
<method>_sheet.jpg (truth vs method from the truth view and 8 turns), table.md and overview.jpg.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
os.environ.setdefault("I23D_SET", "ai")
sys.path.insert(0, str(REPO / "engine"))
sys.path.insert(0, str(REPO / "scripts" / "regression"))
sys.path.insert(0, str(REPO / "scripts" / "bakeoff"))
sys.path.insert(0, str(REPO / "scripts" / "ai"))

from engine_table import ASSETS, REG  # noqa: E402

TRUTH_VIEW = {"AI_one_image": "gt/albedo/view_AI_one_image_00.png"}
ALL = ["base", "t1", "t1n", "t1s", "t1fb", "t1fbn", "t1fbs", "t2", "t2n", "t2s", "t3", "t3h", "t3hn", "t3d", "t3dh", "t3dhn", "t23", "t23d"]


def stage_dirs(asset: str, inp: str) -> dict:
    rep = Path("D:/i23d_out/runs") / f"{REG.name}_{asset}_{inp}" / "report.json"
    st = json.loads(rep.read_text(encoding="utf-8"))["stages"]
    return {k: v["dir"] for k, v in st.items()}


# method: (painted views, what comes first, de-light). first: "paint" (Paint alone), "hero" (the hero image where
# it sees well, Paint elsewhere), "views" (T2: every input image, warped, hero first; Paint only where no image
# sees the surface). "n": without de-light
PAINT = {"t3": ("t3", "paint", "off"), "t3h": ("t3", "hero", "soft"), "t3hn": ("t3", "hero", "off"),
         "t3d": ("t3d", "paint", "off"), "t3dh": ("t3d", "hero", "soft"), "t3dhn": ("t3d", "hero", "off"),
         "t23": ("t3", "views", "off"), "t23d": ("t3d", "views", "off")}
GPU = set(PAINT)


def painted(src: str, tin, get_painter, cache: Path):
    """Hunyuan's six views for this object (src t3: plain reference, t3d: de-lit reference), cached in
    `cache`, so the variants that reuse them cost no GPU time. Returns views, keep, info."""
    from i23d.texturing.paint import condition_maps, paint_texture

    meta = cache / "info.json"
    if meta.exists():
        views = [Image.open(cache / f"view_{i}.png").convert("RGB") for i in range(6)]
        normals, positions = condition_maps(tin.V, tin.tris)
        keep = {"ref": Image.open(cache / "ref.png"), "views": views, "normals": normals, "positions": positions}
        return views, keep, json.loads(meta.read_text(encoding="utf-8"))
    keep: dict = {}
    _, _, info = paint_texture(tin, get_painter(), delight=src == "t3d", keep=keep)
    cache.mkdir(parents=True, exist_ok=True)
    for i, v in enumerate(keep["views"]):
        v.save(cache / f"view_{i}.png")
    keep["ref"].save(cache / "ref.png")
    meta.write_text(json.dumps(info), encoding="utf-8")
    return keep["views"], keep, info


def make(method: str, tin, get_painter=None, od: Path | None = None):
    """Base colour (res, res, 3) sRGB for one method, and its info."""
    from i23d.texturing import finish
    from i23d.texturing.hero import hero_only

    t0 = time.perf_counter()
    # suffix "n": no de-light (AI images come evenly lit; taking light out of them brightens them)
    # suffix "s": de-light's brightest direction taken among the seen normals (one image sees few)
    dl = "soft"
    if method[-1:] in ("n", "s") and method[:-1] in ("t1", "t1fb", "t2"):
        dl = "off" if method[-1] == "n" else "softseen"
        method = method[:-1]
    if method in ("t1", "t1fb"):
        col, w, info = hero_only(tin, front_back=method == "t1fb")
        base, _ = finish(tin, col, w, dl)
    elif method == "t2":
        from i23d.texturing.warp import warped_multiview

        col, w, info = warped_multiview(tin)
        base, _ = finish(tin, col, w, dl)
    elif method in PAINT:
        from i23d import texture as TX
        from i23d.texturing.paint import back_project, hero_merge

        src, first, pdl = PAINT[method]
        views, keep, info = painted(src, tin, get_painter, od / f"{src}_paint")
        info = dict(info)  # paint_s, delight_s and peak VRAM are the true cost even when the views are reused
        t0 = time.perf_counter() - info["maps_s"] - info["paint_s"] - info["delight_s"]
        col, w = back_project(tin, views)
        col, w, mi = hero_merge(tin, col, w, hero_first=first == "hero")
        info.update(mi)
        if first == "views":
            from i23d.texturing.warp import warped_multiview

            c2, w2, i2 = warped_multiview(tin)
            info.update({k: v for k, v in i2.items() if k in ("flow_px", "seen_all_pct")})
            W = np.stack([np.minimum(w2, 1.0), 0.25 * w / max(float(w.max()), 1e-9)]) ** 4
            tot = W.sum(0)
            m = tot > 1e-12
            col = col.copy()
            col[m] = (c2[m] * W[0, m, None] + col[m] * W[1, m, None]) / tot[m, None]
            info["photo_pct"] = round(100 * float((W[0] > W[1]).mean()), 1)
            w = np.maximum(w2, w)
        seen = w > 1e-6
        col = TX.fill_unseen(tin.atlas, col, seen)
        info["seen_pct"] = round(100 * float(seen.mean()), 1)
        # the generated views carry little light to take out; the hero's light is taken out where it wins
        base, _ = finish(tin, col, w, pdl)
        info["_keep"] = keep
    else:
        raise ValueError(method)
    info["seconds"] = round(time.perf_counter() - t0, 1)
    return base, info


def run(a) -> None:
    from texture_score import texture_score

    from i23d.texturing import load_stage_dirs

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.json"
    rows = json.loads(rows_path.read_text(encoding="utf-8")) if rows_path.exists() else []
    done = {(r["asset"], r["method"]) for r in rows if not r.get("error")}
    rows = [r for r in rows if (r["asset"], r["method"]) in done]
    methods = a.methods.split(",")
    import psutil

    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    holder: dict = {}

    def get_painter():
        if "p" not in holder:
            from i23d.texturing.paint import Painter

            holder["p"] = Painter()
        return holder["p"]
    tv = TRUTH_VIEW.get(a.input, "gt/albedo/view_AI_multi_00_front.png")
    for asset in a.assets.split(","):
        todo = [m for m in methods if (asset, m) not in done]
        if not todo:
            continue
        try:
            d = stage_dirs(asset, a.input)
            glb = str(Path(d["export"]) / "asset.glb")
        except (OSError, KeyError) as e:
            print(f"{asset}: no run ({e})", flush=True)
            continue
        tin = None
        od = out / asset
        od.mkdir(exist_ok=True)
        for m in todo:
            row = {"asset": asset, "method": m}
            try:
                if m == "base":
                    tex, info = None, {}
                else:
                    if tin is None:
                        tin = load_stage_dirs(d["prepare"], d["retopo"], d["bake"])
                    base, info = make(m, tin, get_painter, od)
                    keep = info.pop("_keep", None)
                    Image.fromarray((np.clip(base, 0, 1) * 255 + 0.5).astype(np.uint8)).save(od / f"{m}.png")
                    if keep:
                        _save_keep(keep, od / f"{m}_views.jpg")
                    tex = base
                s = texture_score(glb, REG / asset, tv, od / f"{m}_sheet.jpg", tex=tex)
                s.pop("tex_views")
                row.update(info)
                row.update(s)
            except Exception as e:  # report, keep going
                row["error"] = f"{type(e).__name__}: {e}"
                row["trace"] = traceback.format_exc()[-2000:]
            rows.append(row)
            rows_path.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
            print(json.dumps({k: row.get(k) for k in ("asset", "method", "tex_hero_err", "tex_turns_err",
                                                       "tex_turns_ssim", "seconds", "peak_vram_gb", "error")}),
                  flush=True)
    report(rows, out, a.input)


def _save_keep(keep: dict, path: Path) -> None:
    """The reference image and Hunyuan's six generated views (with their normal maps under them)."""
    t = 192
    views, normals = keep["views"], keep["normals"]
    im = Image.new("RGB", ((len(views) + 1) * t, 2 * t), "white")
    im.paste(keep["ref"].convert("RGB").resize((t, t)), (0, 0))
    for i, (v, n) in enumerate(zip(views, normals)):
        im.paste(v.convert("RGB").resize((t, t)), ((i + 1) * t, 0))
        im.paste(n.convert("RGB").resize((t, t)), ((i + 1) * t, t))
    im.save(path, quality=88)


def report(rows: list[dict], out: Path, inp: str) -> None:
    methods = [m for m in ALL if any(r["method"] == m for r in rows)]
    assets = list(dict.fromkeys(r["asset"] for r in rows))
    by = {(r["asset"], r["method"]): r for r in rows}
    head = "| object | " + " | ".join(methods) + " |"
    lines = [f"# R2 texture bake-off, {inp}", "",
             "Texture error at the truth view (mean |sRGB| to the true albedo; lower is better) / SSIM over 8 turns "
             "(higher is better: doubled edges and smears lower it).", "", head,
             "|-|" + "-|" * len(methods)]
    for a_ in assets:
        cells = []
        for m in methods:
            r = by.get((a_, m))
            if not r:
                cells.append("")
            elif r.get("error"):
                cells.append("error")
            else:
                cells.append(f"{r['tex_hero_err']:.3f} / {r['tex_turns_ssim']:.2f}")
        lines.append(f"| {a_} | " + " | ".join(cells) + " |")
    def summary(ms, title):
        common = [a_ for a_ in assets if all((a_, m) in by and not by[(a_, m)].get("error") for m in ms)]
        if not common:
            return
        lines.extend(["", f"{title}: means over the {len(common)} objects all of {', '.join(ms)} finished.", "",
                      "| method | truth view err | 8 turns err | back err | SSIM 8 turns | <= 0.10 at truth view "
                      "| <= 0.05 | mean s | peak VRAM GB |", "|-|-|-|-|-|-|-|-|-|"])
        for m in ms:
            rs = [by[(a_, m)] for a_ in common]
            mean = lambda k: np.mean([r[k] for r in rs if r.get(k) is not None])  # noqa: E731
            secs = [r["seconds"] for r in rs if r.get("seconds") is not None]
            vram = [r["peak_vram_gb"] for r in rs if r.get("peak_vram_gb") is not None]
            lines.append(f"| {m} | {mean('tex_hero_err'):.3f} | {mean('tex_turns_err'):.3f} | "
                         f"{mean('tex_back_err'):.3f} | {mean('tex_turns_ssim'):.3f} | "
                         f"{sum(r['tex_hero_err'] <= 0.10 for r in rs)} | {sum(r['tex_hero_err'] <= 0.05 for r in rs)} | "
                         + (f"{np.mean(secs):.0f}" if secs else "-") + " | "
                         + (f"{max(vram):.1f}" if vram else "-") + " |")

    cpu = [m for m in methods if m not in GPU]
    summary(cpu, "CPU methods")
    if len(cpu) < len(methods):
        summary(methods, "All methods (paired)")
    (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="AI_multi")
    ap.add_argument("--methods", default="base,t1,t2")
    ap.add_argument("--assets", default=",".join(ASSETS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    a.out = a.out or f"D:/i23d_out/r2/{a.input}"
    if a.report:
        report(json.loads((Path(a.out) / "rows.json").read_text(encoding="utf-8")), Path(a.out), a.input)
        return 0
    run(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
