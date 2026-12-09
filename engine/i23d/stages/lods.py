"""lods: lower-detail copies of the asset for when it is small on screen (LOD1, LOD2, ...).

LOD0 is the triangles the maps were baked on (the bake stage's split of the quads). Each further LOD is
simplified from LOD0 with meshoptimizer (simplify.py: edge collapses weighed on position and UV; UV seams
collapse only along themselves), keeping the UVs, so every LOD uses the same texture set. Then each LOD vertex
moves along its normal onto LOD0's surface (a collapse can only put it where a vertex already was). Default steps are 1/2, 1/4 and 1/8 of LOD0's triangles; a LOD whose target is under
`min_triangles` is not made.

Check: the shape error of each LOD against LOD0 (99th-percentile distance, both ways, % of the diagonal), and
the share of its area that faces the wrong way. A LOD is shown when the object is about 1/2^k of its LOD0
size on screen, so the error it may have doubles at each step: LOD k passes when p99 <= 0.75 % x 2^k (0.75 %
is the retopo gate for LOD0 itself). `err_ratio` is the worst p99 over its allowance (must be <= 1).
"""
from __future__ import annotations

import numpy as np
import trimesh

import time

from .. import simplify, uvq
from ..mikk import vertex_normals
from ..quality import Surface, shape
from ..stage import Params, Rung, Stage, StageError, StageResult, Warn

LOD0_P99 = 0.75  # % of the diagonal, the retopo gate


class LodsParams(Params):
    ratios: tuple[float, ...] = (0.5, 0.25, 0.125)  # triangles of LOD k as a share of LOD0's
    min_triangles: int = 100
    attributes: bool = True  # weigh UV changes too (False: position only, the fallback rung)
    fit: bool = True  # then move each LOD vertex along its normal onto LOD0's surface (simplify.fit)


def tris_mesh(npz) -> trimesh.Trimesh:
    d = np.load(npz)
    return trimesh.Trimesh(d["verts"], d["corners"].reshape(-1, 3), process=False)


class Lods(Stage):
    id = "lods"
    title = "Levels of detail"
    version = 2  # 2: meshoptimizer, no Blender (R4); 1: Blender Decimate
    Params = LodsParams
    needs = ("bake",)
    gates = {"err_ratio": ("<=", 1.0), "reduction_ok": ("==", 1)}
    rungs = (Rung("position-only simplification", {"attributes": False}), Rung("no LODs", {"ratios": ()}))

    def run(self, ctx, p: LodsParams) -> StageResult:
        bake = ctx.input("bake")
        lod0 = tris_mesh(bake.path("low_tris"))
        n0 = len(lod0.faces)
        ratios = [r for r in p.ratios if 0 < r < 1 and r * n0 >= p.min_triangles]
        files, data, metrics, warns = {}, {"lods": []}, {"lod0_tris": n0, "lods": len(ratios)}, []
        if len(ratios) < len(p.ratios):
            warns.append(Warn("few_lods", f"LOD0 has only {n0} triangles, so {len(p.ratios) - len(ratios)} of "
                              f"the {len(p.ratios)} LODs would have fewer than {p.min_triangles} and aren't made",
                              "nothing to do; a small object needs fewer LODs"))
        if not p.ratios:
            warns.append(Warn("fallback_no_lods", "no LODs were made", "retry the LODs"))
        if not p.attributes:
            warns.append(Warn("fallback_position_only", "the LODs were simplified on position alone, so the texture "
                              "may slide more at a distance", "retry the LODs"))
        if not ratios:
            metrics.update({"err_ratio": 0.0, "reduction_ok": 1})
            return StageResult(files=files, data=data, metrics=metrics, warnings=warns)
        ctx.progress(0.05, f"simplifying {len(ratios)} LODs")
        d0 = np.load(bake.path("low_tris"))
        t0 = time.perf_counter()
        for k, ratio in enumerate(ratios, start=1):
            T0 = d0["corners"].reshape(-1, 3)
            V, T, uv, N, _ = simplify.decimate(d0["verts"], T0, d0["uv"], ratio, p.attributes)
            if len(T) == 0:
                raise StageError(f"LOD{k} came out empty", "use fewer LODs (lods.ratios)")
            if p.fit:
                V = simplify.fit(V, T, d0["verts"], T0)
                N = vertex_normals(V, T)
            np.savez(ctx.dir / f"lod{k}.npz", verts=V, sizes=np.full(len(T), 3, np.int32), corners=T.ravel(),
                     uv=uv, normals=N.astype(np.float32))
        simplify_s = round(time.perf_counter() - t0, 2)
        ctx.progress(0.5, "measuring each LOD against LOD0")
        ref = Surface(lod0, n_samples=200_000)
        prev, ok, worst = n0, 1, 0.0
        for k, ratio in enumerate(ratios, start=1):
            name = f"lod{k}.npz"
            m = tris_mesh(ctx.dir / name)
            s = shape(m, lod0, ref, n=50_000)
            d = np.load(ctx.dir / name)
            uv_bad = int(len(uvq.bad_polygons(d["corners"].reshape(-1, 3).tolist(), d["uv"])))
            nt = len(m.faces)
            allow = LOD0_P99 * 2 ** k
            worst = max(worst, s["dist_p99_pct"] / allow)
            if nt > 0.65 * prev:
                ok = 0
            prev = nt
            files[f"lod{k}"] = name
            row = {"k": k, "ratio": ratio, "tris": nt, "p99_pct": s["dist_p99_pct"], "allow_pct": allow,
                   "flipped_pct": s["flipped_pct"], "uv_flipped": uv_bad}
            data["lods"].append(row)
            metrics[f"lod{k}_tris"] = nt
            metrics[f"lod{k}_p99_pct"] = s["dist_p99_pct"]
            if s["flipped_pct"] > 0.5:
                warns.append(Warn("lod_flipped", f"LOD{k}: {s['flipped_pct']} % of its area faces the wrong way",
                                  "use a gentler ratio for this LOD (lods.ratios)"))
            if uv_bad:
                warns.append(Warn("lod_uv_flipped", f"LOD{k}: {uv_bad} triangles are mirrored in UV, so the "
                                  "texture shows mirrored there", "nothing to do unless it shows at that distance"))
        metrics.update({"err_ratio": round(worst, 3), "reduction_ok": ok, "simplify_s": simplify_s})
        return StageResult(files=files, data=data, metrics=metrics, warnings=warns)
