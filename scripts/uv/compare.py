"""M5 step 1: compare UV methods on the regression quads (the retopo outputs).

  python scripts/uv/compare.py <in_dir> <out_dir> [--methods smart,smart_relax,xatlas] [--assets a,b]

<in_dir>/<asset>/quads.obj is the retopo stage's mesh. Every method gets the same texture size (from the
real size, i23d.texel) and margin; it writes <out_dir>/<asset>/<method>.npz and results.json.
The Blender methods ran engine/i23d/blender/uv.py, removed in R4 PR 6: check out 1de45f5 to rerun them.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "engine"))
sys.path.insert(0, str(REPO / "engine" / "tests"))  # blender_tools: Blender as a test tool

import blender_tools as BL  # noqa: E402
from i23d import texel  # noqa: E402
from i23d.quality import read_obj, tidy, triangulate  # noqa: E402
from i23d.uvq import uv_metrics  # noqa: E402


def run_xatlas(V, F, res, margin_px):
    import xatlas

    T = triangulate(F)
    owner = np.repeat(np.arange(len(F)), [len(p) - 2 for p in F])
    atlas = xatlas.Atlas()
    atlas.add_mesh(V.astype(np.float32), T.astype(np.uint32))
    po = xatlas.PackOptions()
    po.resolution, po.padding, po.bilinear, po.rotate_charts = res, margin_px, True, True
    atlas.generate(xatlas.ChartOptions(), po)
    vmap, idx, uvs = atlas[0]
    # back to polygon corners; a polygon whose triangles landed in different charts is "split"
    uv = np.zeros((sum(len(p) for p in F), 2))
    starts = np.concatenate([[0], np.cumsum([len(p) for p in F])[:-1]])
    seen = {}
    split = set()
    for t, (tri, xi) in enumerate(zip(T, idx)):
        f = owner[t]
        for vid, x in zip(tri, xi):
            c = starts[f] + F[f].index(vid)
            if (f, vid) in seen and seen[(f, vid)] != x:
                split.add(f)
            seen[(f, vid)] = x
            uv[c] = uvs[x]
    return uv, {"split_polygons": len(split)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--methods", default="smart,smart_relax,xatlas")
    ap.add_argument("--assets", default=None)
    a = ap.parse_args()
    assets = a.assets.split(",") if a.assets else sorted(p.name for p in a.inp.iterdir() if p.is_dir())
    res_all = {}
    rp = a.out / "results.json"
    if rp.exists():
        res_all = json.loads(rp.read_text())
    for asset in assets:
        V, F, fixed = tidy(*read_obj(a.inp / asset / "quads.obj"))
        print(asset, fixed)
        tex = texel.texture_size(V, F)
        od = a.out / asset
        od.mkdir(parents=True, exist_ok=True)
        BL.save_mesh(od / "low.npz", V, F)
        for m in a.methods.split(","):
            t0 = time.perf_counter()
            extra = {}
            name, _, opts = m.partition("?")
            opts = {k: (float(v) if v.replace(".", "").isdigit() else v)
                    for k, v in (o.split("=") for o in opts.split("&") if o)}
            if m == "xatlas":
                uv, extra = run_xatlas(V, F, tex.res, tex.margin_px)
            else:
                r = BL.run("uv.py", {"mesh": str(od / "low.npz"), "out": str(od / f"{m}.npz"), "method": name,
                                     "margin": tex.margin_px / tex.res, **opts}, od / f"work_{m}")
                uv = np.load(od / f"{m}.npz")["uv"]
                extra = {k: r[k] for k in ("unwrap_s", "merged", "rounds", "cuts", "still_broken") if k in r}
            secs = round(time.perf_counter() - t0, 2)
            np.savez(od / f"{m}.npz", uv=uv)
            met = uv_metrics(V, F, uv, tex.res)
            row = {**met, **extra, "seconds": secs, "target_px_per_m": tex.px_per_m}
            res_all.setdefault(asset, {})[m] = row
            print(asset, m, json.dumps(row), flush=True)
            rp.write_text(json.dumps(res_all, indent=1))


if __name__ == "__main__":
    main()
