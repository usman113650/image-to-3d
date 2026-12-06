"""retopo: turn the dense generated triangles into editable quads, at a budget set by the real size.

Remesher: AutoRemesher (picked in M4, docs/stages/retopo.md). Budget: i23d.budget. The result is measured
against the cleaned high-poly, which later stages (UV, bake) also use as the bake source.
"""
from __future__ import annotations

import time
from typing import Literal

from .. import budget as B
from .. import quality as Q
from ..remesh import RemeshError, autoremesh, clean, find_autoremesher
from ..stage import Params, Stage, StageError, StageResult, Warn
from . import _mesh


# A round this many times worse than the best is a collapse (AutoRemesher fails at some counts: camera at
# 1,427 quads, p99 40 %), not a sign that more quads won't help.
COLLAPSE = 3.0


class RetopoParams(Params):
    platform: Literal["mobile", "pc", "hero"] = "pc"  # sets the quad density and cap
    kind: Literal["hard-surface", "organic"] = "hard-surface"  # organic gets smaller quads for curvature
    target_quads: int | None = None  # set to override the budget
    tolerance: float = 0.15  # accepted miss of the budget before retrying
    fit_p99_pct: float = 0.75  # if the quads stray further than this, raise the budget (shape over budget)
    max_raises: int = 5  # each raise multiplies the budget by 1.6, up to the platform's cap


class Retopo(Stage):
    id = "retopo"
    title = "Quad retopology"
    version = 4
    Params = RetopoParams
    needs = ("scale",)
    gates = {"quad_pct": (">=", 98.0), "irregular_pct": ("<=", 10.0), "dist_p99_pct": ("<=", 0.75)}  # M4 gate

    def run(self, ctx, p: RetopoParams) -> StageResult:
        exe = find_autoremesher()
        if exe is None:
            raise StageError("AutoRemesher isn't installed",
                             "unpack the AutoRemesher 1.2 release into C:\\i23d\\tools\\autoremesher, "
                             "or set I23D_AUTOREMESHER to its exe")
        mesh = _mesh.load(ctx.input("scale").path("mesh"))
        ctx.progress(0.05, "cleaning the generated mesh")
        cl = clean(mesh)
        ext = cl.reference.bounds[1] - cl.reference.bounds[0]
        bud = B.quad_budget(float(ext.max()), float(cl.reference.area), p.platform, p.kind)
        target = p.target_quads or bud.quads
        ref_euler = int(len(cl.reference.vertices) - len(cl.reference.edges_unique) + len(cl.reference.faces))
        surf = Q.Surface(cl.reference)
        cap = B.QUAD_CAP[p.platform]
        t0 = time.perf_counter()
        rounds = []
        stalls = 0
        best = None  # (p99, round, rm, sc, target): a raise can collapse (AutoRemesher fails at some counts), so keep the best
        # The size budget is where we start. Thin or detailed objects (a hammer: a small head on a long handle)
        # can't keep their shape at it, so the budget is raised until the quads fit the high-poly, up to the cap.
        # A target set by hand is kept as it is.
        for r in range(1 + (0 if p.target_quads else p.max_raises)):
            ctx.progress(0.1 + 0.8 * r / (1 + p.max_raises), f"remeshing to about {target:,} quads")
            try:
                rm = autoremesh(cl, target, ctx.dir / f"work{r}", exe, tolerance=p.tolerance)
            except RemeshError as e:
                raise StageError(str(e), "try another seed or size for the generated mesh, "
                                         "or set retopo.target_quads")
            ctx.check_cancelled()
            sc = Q.score((rm.verts, rm.faces), cl.reference, surf, ref_euler=ref_euler, n=100_000)
            rounds.append({"target": target, "faces": sc["faces"], "dist_p99_pct": sc["dist_p99_pct"]})
            d = sc["dist_p99_pct"]
            if best is None or d < best[0]:
                best = (d, r, rm, sc, target)
            elif d <= COLLAPSE * best[0]:
                stalls += 1  # a real result that more quads didn't improve; a collapse says nothing about that
            if d <= p.fit_p99_pct or target >= cap:
                break
            # Stop when more quads stop helping: two rounds that didn't beat the best fit.
            if stalls >= 2:
                break
            target = min(cap, round(target * 1.6))
        _, best_r, rm, sc, target = best
        seconds = round(time.perf_counter() - t0, 2)
        Q.write_obj(ctx.dir / "quads.obj", rm.verts, rm.faces)
        cl.reference.export(str(ctx.dir / "highpoly.ply"))

        warns = [Warn("cleanup", n) for n in cl.notes if n.startswith("pymeshlab")]
        if best_r > 0:
            warns.append(Warn("budget_raised", f"the size budget of {rounds[0]['target']:,} quads left the shape "
                              f"{rounds[0]['dist_p99_pct']:.2f} % off, so it was raised to {target:,}",
                              "set retopo.target_quads to force a count"))
        if sc["quad_pct"] < 100:
            warns.append(Warn("triangles_left", f"{sc['tris'] + sc['ngons']} faces aren't quads "
                              f"({100 - sc['quad_pct']:.2f} %)", "fix them by hand in Blender, or rerun with "
                              "another retopo.target_quads"))
        if sc["dist_p99_pct"] > 0.75:
            warns.append(Warn("loose_fit", f"the quads stray {sc['dist_p99_pct']:.2f} % of the size from the "
                              "high-poly (99th percentile); thin or sharp parts may be soft",
                              "raise the budget: retopo.platform=hero or a larger retopo.target_quads"))
        if sc["boundary_edges"] or sc["euler_change"]:
            warns.append(Warn("topology_changed", f"the quad mesh has {sc['boundary_edges']} open edges and its "
                              f"handles/pieces differ (Euler change {sc['euler_change']:+d}); a thin part may "
                              "have merged or vanished", "check the wireframe; raise the budget if a part is lost"))
        miss = sc["faces"] / target - 1
        if abs(miss) > p.tolerance:
            warns.append(Warn("budget_missed", f"{sc['faces']:,} faces against a budget of {target:,} "
                              f"({miss:+.0%})", "set retopo.target_quads to steer it"))
        metrics = {
            "target_quads": target, "faces": sc["faces"], "quad_pct": sc["quad_pct"],
            "irregular_pct": sc["irregular_pct"], "sj_bad_pct": sc["sj_bad_pct"],
            "dist_p99_pct": sc["dist_p99_pct"], "hausdorff_pct": sc["hausdorff_pct"],
            "dist_mean_pct": sc["dist_mean_pct"], "edge_mm": round(bud.edge_m * 1000, 2),
            "remesh_s": seconds, "tries": len(rm.tries), "budget_quads": bud.quads, "raises": len(rounds) - 1, "kept_round": best_r,
        }
        data = {"budget": {"quads": bud.quads, "edge_m": bud.edge_m, "capped": bud.capped,
                           "platform": p.platform, "kind": p.kind}, "tries": rm.tries, "rounds": rounds,
                "score": {k: v for k, v in sc.items() if k != "gates"}}
        return StageResult(files={"mesh": "quads.obj", "highpoly": "highpoly.ply"}, data=data, metrics=metrics,
                           warnings=warns)

