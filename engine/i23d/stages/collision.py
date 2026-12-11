"""collision: a few convex pieces that together wrap the object, for physics in a game engine.

Engines collide fastest with convex shapes, and concave objects (a bucket, a chair) need several of them, or
the inside is solid. The pieces come from CoACD (approximate convex decomposition, MIT), run on the quads (triangulated); each
piece is kept under `max_hull_verts` points (PhysX, which Unity and Unreal use, takes at most 255). If CoACD
isn't installed, one convex hull is used and a warning says so.

The stage needs only the quads (R5), so it starts right after retopo and runs beside the UV, bake, texture and
LOD stages (Pipeline.overlap); CoACD runs in a child process, so it doesn't compete for Python's lock.

The pieces are named UCX_<basename>_00, _01, ... in the exported files, the name Unreal reads as custom
collision; other engines can take them as convex mesh colliders.

Check: `covered_pct`, the share of points on the object's surface that lie inside a piece or within 1 % of
the diagonal of one (a piece that misses part of the object lets things pass through it there), and
`excess_pct`, how much bigger the pieces are than the object (their summed volume over the object's, - 1).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import ConvexHull

from .. import simplify
from ..quality import read_obj, tidy, triangulate
from ..stage import Params, Rung, Stage, StageError, StageResult, Warn

MAX_HULLS = {"mobile": 4, "pc": 8, "hero": 16}


class CollisionParams(Params):
    max_hulls: int | None = None  # None: by platform (mobile 4, pc 8, hero 16)
    concavity: float = 0.05  # CoACD threshold: lower = more, tighter pieces
    max_hull_verts: int = 64
    near_pct: float = 1.0  # a surface point within this (% of the diagonal) of a piece counts as covered
    method: str = "coacd"  # "coacd" or "hull" (one convex hull)
    # CoACD's search effort. Its defaults (150 iterations, 20 nodes, depth 3, resolution 2000) took 82 s a mesh
    # on the PC; these took 35 s with the same coverage (100 % on all 10 regression meshes, docs/speed/).
    mcts_iterations: int = 60
    mcts_nodes: int = 10
    mcts_max_depth: int = 2
    resolution: int = 1000
    # CoACD's time grows with the triangles it gets, and 8 pieces don't need the quads' detail (alarm clock, 14k
    # triangles: 430 s). It splits the quads simplified by halves (meshoptimizer, as the LODs) down to the
    # smallest with at least this many triangles whose error stays within `input_p99_pct` % of the size;
    # coverage is still measured on the full mesh.
    input_min_tris: int = 4000
    input_p99_pct: float = 0.5
    # CoACD runs in its own process and is stopped after this long (R1: on a shapeless generated mesh it ran
    # for over 16 minutes without ending); the job then falls back to one convex hull with a quality flag.
    # The regression meshes take 20-60 s.
    timeout_s: float = 300.0


def _coacd_parts(V, F, kw: dict):
    import coacd

    coacd.set_log_level("error")
    return coacd.run_coacd(coacd.Mesh(np.asarray(V), np.asarray(F)), **kw)


def _coacd_files(src: str, dst: str) -> None:
    """Child process: read the mesh and settings from src, write the pieces to dst."""
    d = np.load(src, allow_pickle=False)
    kw = json.loads(str(d["kw"]))
    parts = _coacd_parts(d["V"], d["F"], kw)
    np.savez(dst, n=len(parts), **{f"v{i}": v for i, (v, f) in enumerate(parts)},
             **{f"f{i}": f for i, (v, f) in enumerate(parts)})


def _decompose(m: trimesh.Trimesh, p: CollisionParams, max_hulls: int, work: Path, check=lambda: None):
    """CoACD in a child process with a time cap, so a decomposition that never ends can't hold the job."""
    import importlib.util

    if importlib.util.find_spec("coacd") is None:
        raise ImportError("coacd")
    kw = dict(threshold=p.concavity, max_convex_hull=max_hulls, preprocess_mode="auto", merge=True,
              decimate=False, mcts_iterations=p.mcts_iterations, mcts_nodes=p.mcts_nodes,
              mcts_max_depth=p.mcts_max_depth, resolution=p.resolution, seed=0)
    src, dst = work / "coacd_in.npz", work / "coacd_out.npz"
    np.savez(src, V=np.asarray(m.vertices), F=np.asarray(m.faces), kw=json.dumps(kw))
    env = dict(os.environ)
    root = str(Path(__file__).resolve().parents[2])  # the folder that holds the i23d package
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    code = "import sys; from i23d.stages.collision import _coacd_files; _coacd_files(sys.argv[1], sys.argv[2])"
    err = work / "coacd_err.txt"
    try:
        with open(err, "w", encoding="utf-8") as ef:
            proc = subprocess.Popen([sys.executable, "-c", code, str(src), str(dst)], env=env,
                                    stdout=subprocess.DEVNULL, stderr=ef)
            t0 = time.monotonic()
            try:
                while proc.poll() is None:  # checked often, so a cancelled or failed job doesn't wait for it
                    if time.monotonic() - t0 > p.timeout_s:
                        raise StageError(f"CoACD didn't finish in {p.timeout_s:g} s", "use one convex hull "
                                         "(collision.method=hull), or raise collision.timeout_s")
                    check()  # raises Cancelled
                    time.sleep(0.2)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
    finally:
        src.unlink(missing_ok=True)
    if proc.returncode != 0 or not dst.exists():
        tail = err.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:]
        raise StageError(f"CoACD failed: {tail or proc.returncode}", "use one convex hull (collision.method=hull)")
    err.unlink(missing_ok=True)
    d = np.load(dst)
    parts = [trimesh.Trimesh(d[f"v{i}"], d[f"f{i}"], process=True) for i in range(int(d["n"]))]
    d.close()
    dst.unlink(missing_ok=True)
    return parts


def _hull(points) -> trimesh.Trimesh:
    points = np.asarray(points, np.float64)
    h = ConvexHull(points)
    used = np.unique(h.simplices)
    remap = np.full(len(points), -1)
    remap[used] = np.arange(len(used))
    V, F = points[used], remap[h.simplices]
    # every face outwards: its normal points away from the hull's centre
    t = V[F]
    out = (np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) * (t.mean(1) - V.mean(0))).sum(1) < 0
    F[out] = F[out][:, ::-1]
    return trimesh.Trimesh(V, F, process=False)


def _inside_hull(h: trimesh.Trimesh, q: np.ndarray, tol: float) -> np.ndarray:
    """Points inside the convex hull, or within tol outside it (signed distance to its face planes)."""
    c = ConvexHull(h.vertices)
    eq = c.equations  # n . x + d <= 0 inside, n unit length
    return (q @ eq[:, :3].T + eq[:, 3]).max(axis=1) <= tol


class Collision(Stage):
    id = "collision"
    title = "Collision shapes"
    version = 3  # 3: from the quads, so it runs beside UV/bake/texture (R5); 2: from LOD0 and a LOD
    Params = CollisionParams
    needs = ("retopo",)
    rungs = (Rung("one convex hull", {"method": "hull"}),)
    gates = {"covered_pct": (">=", 98.0), "max_hull_verts": ("<=", 255)}

    def run(self, ctx, p: CollisionParams) -> StageResult:
        rt = ctx.input("retopo")
        V, F, _ = tidy(*read_obj(rt.path("mesh")))  # as the UV stage does: no doubled or collapsed polygons
        m = trimesh.Trimesh(V, triangulate(F), process=False)
        m.merge_vertices()
        ctx.progress(0.05, "simplifying the input")
        src, src_k = lighter(m, p.input_min_tris, p.input_p99_pct)
        platform = rt.data.get("budget", {}).get("platform", "pc")
        max_hulls = p.max_hulls or MAX_HULLS.get(platform, 8)
        warns = []
        method = p.method
        ctx.progress(0.1, "splitting into convex pieces")
        if method == "coacd":
            try:
                parts = _decompose(src, p, max_hulls, ctx.dir, ctx.check_cancelled)
            except ImportError:
                method = "hull"
                warns.append(Warn("no_coacd", "CoACD isn't installed, so the collision is one convex hull (a "
                                  "concave object will be solid inside it)", "pip install coacd"))
        elif method != "hull":
            raise StageError(f"unknown collision method {method!r}", "use coacd or hull")
        if method == "hull":
            parts = [_hull(np.asarray(m.vertices))]  # LOD0: it is quick, and LOD0 is what must be inside
        parts = [h for h in parts if len(h.vertices) >= 4 and h.volume > 0]
        if not parts:
            raise StageError("the convex decomposition gave no pieces", "set collision.method=hull")
        # a piece over the vertex limit gets a simpler hull that still contains it (CoACD's own decimation
        # shrinks the pieces, so things would sink into the object)
        for i, h in enumerate(parts):
            if len(h.vertices) > p.max_hull_verts:
                parts[i] = simplify_hull(np.asarray(h.vertices), p.max_hull_verts)
        ctx.progress(0.7, "checking coverage")
        diag = float(np.linalg.norm(m.bounds[1] - m.bounds[0]))
        q, _ = trimesh.sample.sample_surface(m, 20_000, seed=0)
        cov = np.zeros(len(q), bool)
        for h in parts:
            cov |= _inside_hull(h, q, p.near_pct / 100 * diag)
        vol = abs(float(m.volume)) if m.is_watertight else float(m.convex_hull.volume)
        hv = sum(float(h.volume) for h in parts)
        np.savez(ctx.dir / "hulls.npz", **{f"v{i}": h.vertices for i, h in enumerate(parts)},
                 **{f"f{i}": h.faces for i, h in enumerate(parts)}, n=len(parts))
        metrics = {"hulls": len(parts), "max_hulls": max_hulls, "method": method,
                   "max_hull_verts": max(len(h.vertices) for h in parts),
                   "covered_pct": round(100 * float(cov.mean()), 2),
                   "excess_pct": round(100 * (hv / max(vol, 1e-12) - 1), 1),
                   "watertight": bool(m.is_watertight),
                   "input_lod": src_k, "input_tris": len(src.faces)}
        if not m.is_watertight:
            warns.append(Warn("open_mesh", "LOD0 isn't closed, so excess_pct is measured against its convex hull",
                              "nothing to do"))
        return StageResult(files={"hulls": "hulls.npz"}, data={"hulls": len(parts)}, metrics=metrics,
                           warnings=warns)


def lighter(m: trimesh.Trimesh, min_tris: int, max_err_pct: float) -> tuple[trimesh.Trimesh, int]:
    """The mesh simplified by halves while it keeps at least min_tris triangles and meshoptimizer's error estimate
    stays within max_err_pct % of its size. Returns (mesh, halvings)."""
    best, k = m, 0
    V, T = np.asarray(m.vertices), np.asarray(m.faces)
    while True:
        ratio = 0.5 ** (k + 1)
        if len(T) * ratio < min_tris:
            break
        Vc, Tc, _, _, err = simplify.decimate(V, T, np.zeros((T.size, 2)), ratio, attributes=False)
        if len(Tc) == 0 or 100 * err > max_err_pct:
            break
        best, k = trimesh.Trimesh(Vc, Tc, process=False), k + 1
        best.merge_vertices()
    return best, k


def simplify_hull(pts: np.ndarray, max_verts: int) -> trimesh.Trimesh:
    """A convex hull with at most max_verts corners that contains every point of pts: the hull of a spread-out
    subset, with each face plane pushed out until no point is outside it. Pushing the planes can add corners,
    so the subset shrinks until the result fits."""
    from scipy.spatial import HalfspaceIntersection

    c = pts.mean(0)
    n = max_verts
    best = None
    while n >= 8:
        sub = ConvexHull(_fps(pts, n))
        eq = sub.equations.copy()
        eq[:, 3] = -(pts @ eq[:, :3].T).max(axis=0)  # n . x + d <= 0 for every point
        try:
            v = HalfspaceIntersection(eq, c).intersections
        except Exception:
            n = int(n * 0.8)
            continue
        h = _hull(v[np.isfinite(v).all(1)])
        best = h
        if len(h.vertices) <= max_verts:
            return h
        n = int(n * 0.8)
    return best if best is not None else _hull(pts)


def _fps(pts: np.ndarray, n: int) -> np.ndarray:
    """n points spread over pts (farthest-point sampling), starting from the extreme ones."""
    pick = [int(np.argmax(pts[:, 0]))]
    d = np.linalg.norm(pts - pts[pick[0]], axis=1)
    for _ in range(n - 1):
        i = int(np.argmax(d))
        pick.append(i)
        d = np.minimum(d, np.linalg.norm(pts - pts[i], axis=1))
    return pts[pick]


def load_hulls(path) -> list[tuple[np.ndarray, np.ndarray]]:
    d = np.load(path)
    return [(d[f"v{i}"], d[f"f{i}"]) for i in range(int(d["n"]))]
