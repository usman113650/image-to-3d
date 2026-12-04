"""Collision (CoACD) settings: seconds against coverage, on the LOD0 meshes a run left in the cache.

  python scripts/speed/collision_bench.py <cache dir> [--variants base,fast] [--json out.json]
  python scripts/speed/collision_bench.py --gt          # the regression ground truth meshes instead

Every bake result in the cache folder is one mesh (its low.npz). Each variant is a set of CoACD settings; the
coverage and excess are measured the way the collision stage measures them.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import trimesh

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "engine"))

from i23d.stages.collision import _inside_hull, simplify_hull  # noqa: E402
from i23d.stages.lods import tris_mesh  # noqa: E402

VARIANTS = {
    "base": {},
    "iters60": {"mcts_iterations": 60},
    "iters60_nodes10": {"mcts_iterations": 60, "mcts_nodes": 10},
    "res1000": {"resolution": 1000},
    "fast": {"mcts_iterations": 60, "mcts_nodes": 10, "resolution": 1000},
    "fast_depth2": {"mcts_iterations": 60, "mcts_nodes": 10, "resolution": 1000, "mcts_max_depth": 2},
    "prep30": {"preprocess_resolution": 30},
}


def meshes(cache: Path | None) -> dict[str, trimesh.Trimesh]:
    out = {}
    if cache is None:
        for d in sorted((REPO / "datasets" / "regression").iterdir()):
            if (d / "gt" / "mesh.glb").exists():
                out[d.name] = trimesh.load(d / "gt" / "mesh.glb", force="mesh")
        return out
    for res in sorted((cache / "bake").glob("*/result.json")):
        if (res.parent / "low.npz").exists():
            out[res.parent.name[:8]] = tris_mesh(res.parent / "low.npz")
    return out


def run(m: trimesh.Trimesh, settings: dict, max_hulls: int = 8, max_verts: int = 64) -> dict:
    import coacd

    coacd.set_log_level("error")
    kw = dict(threshold=0.05, max_convex_hull=max_hulls, preprocess_mode="auto", merge=True, decimate=False, seed=0)
    kw.update(settings)
    t = time.perf_counter()
    parts = coacd.run_coacd(coacd.Mesh(np.asarray(m.vertices), np.asarray(m.faces)), **kw)
    sec = time.perf_counter() - t
    parts = [trimesh.Trimesh(v, f, process=True) for v, f in parts]
    parts = [h for h in parts if len(h.vertices) >= 4 and h.volume > 0]
    parts = [simplify_hull(np.asarray(h.vertices), max_verts) if len(h.vertices) > max_verts else h for h in parts]
    diag = float(np.linalg.norm(m.bounds[1] - m.bounds[0]))
    q, _ = trimesh.sample.sample_surface(m, 20_000, seed=0)
    cov = np.zeros(len(q), bool)
    for h in parts:
        cov |= _inside_hull(h, q, 0.01 * diag)
    vol = abs(float(m.volume)) if m.is_watertight else float(m.convex_hull.volume)
    hv = sum(float(h.volume) for h in parts)
    return {"s": round(sec, 1), "hulls": len(parts), "covered": round(100 * float(cov.mean()), 2),
            "excess": round(100 * (hv / max(vol, 1e-12) - 1), 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", nargs="?", default=None)
    ap.add_argument("--gt", action="store_true")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--only", default=None, help="comma list of mesh names")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    ms = meshes(None if a.gt else Path(a.cache))
    if a.only:
        ms = {k: v for k, v in ms.items() if k in a.only.split(",")}
    rows = []
    for name, m in ms.items():
        m.merge_vertices()
        for v in a.variants.split(","):
            r = {"mesh": name, "variant": v, "tris": len(m.faces), **run(m, VARIANTS[v])}
            rows.append(r)
            print(json.dumps(r), flush=True)
    print("\n| variant | mean s | min covered % | mean excess % |\n|-|-|-|-|")
    for v in a.variants.split(","):
        rs = [r for r in rows if r["variant"] == v]
        print(f"| {v} | {np.mean([r['s'] for r in rs]):.1f} | {min(r['covered'] for r in rs)} | "
              f"{np.mean([r['excess'] for r in rs]):.1f} |")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
