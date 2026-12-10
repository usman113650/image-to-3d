"""Cut a polygon mesh into UV charts and flatten each one, without Blender (R4).

The chart logic is the one blender/uv.py had, moved to numpy:
  1. first charts: every polygon goes to the projection direction nearest its normal, the directions picked
     greedily so no polygon is more than `angle_limit` from one (as Blender's Smart UV Project does); polygons
     sharing an edge and a direction make a chart;
  2. charts under `min_chart_faces` polygons or `min_chart_area` of the surface are merged into the neighbour
     they share most border with;
  3. each chart is flattened: LSCM (libigl) with two far boundary points pinned, then SLIM (symmetric
     Dirichlet, libigl), which evens out the area stretch LSCM leaves on curved charts and cannot fold a
     layout that starts unfolded; if SLIM fails or folds, the LSCM layout is kept;
  4. charts the flattening got wrong (a polygon collapsed, mirrored or folded, the chart covering itself, or a
     closed chart with no border) are cut in two across their longest 3D axis; charts much longer than wide are
     cut across, and sprawling L/V charts in two; back to 3, up to `rounds` times;
  5. polygons still mirrored, folded or covering their own chart (folded in 3D) get a chart of their own.
Blender flattened with ABF++, which keeps angles; LSCM keeps angles too, and SLIM trades a little angle for
much less area stretch. Every chart comes out at 1 UV unit per metre.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.sparse import bmat, coo_matrix
from scipy.sparse.csgraph import connected_components

from .uvq import bad_polygons, overlapping_polygons, rasterise

SLIM_ITERS = 8  # SLIM rounds per chart: its energy stops falling much after 5-10 on the regression charts


class Topo:
    """Corner, edge and polygon tables of a polygon mesh, built once."""

    def __init__(self, V: np.ndarray, F: list[list[int]]):
        self.V = np.asarray(V, np.float64)
        self.tot = np.array([len(f) for f in F], np.int64)
        self.starts = np.concatenate([[0], np.cumsum(self.tot)[:-1]]).astype(np.int64)
        self.nf = len(F)
        self.lv = np.concatenate([np.asarray(f, np.int64) for f in F])
        self.owner = np.repeat(np.arange(self.nf), self.tot)
        self.nxt = np.arange(len(self.lv)) + 1
        self.nxt[self.starts + self.tot - 1] = self.starts
        lco = self.V[self.lv]
        self.centre = np.add.reduceat(lco, self.starts) / self.tot[:, None]
        nrm = np.add.reduceat(np.cross(lco, lco[self.nxt]), self.starts)  # Newell normal, |n| = 2 x area
        self.area = 0.5 * np.linalg.norm(nrm, axis=1)
        self.normal = nrm / np.maximum(2 * self.area, 1e-30)[:, None]
        a, b = self.lv, self.lv[self.nxt]
        key = np.minimum(a, b) * len(self.V) + np.maximum(a, b)
        _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        order = np.argsort(inv, kind="stable")
        first = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        two = np.flatnonzero(cnt == 2)  # edges shared by exactly two corners; others are always seams
        self.c1, self.c2 = order[first[two]], order[first[two] + 1]
        self.pa, self.pb = self.owner[self.c1], self.owner[self.c2]
        self.elen = np.linalg.norm(self.V[a[self.c1]] - self.V[b[self.c1]], axis=1)
        self.faces_c = [list(range(s, s + n)) for s, n in zip(self.starts.tolist(), self.tot.tolist())]

    def corners_of(self, polys: np.ndarray) -> np.ndarray:
        return np.concatenate([np.arange(self.starts[i], self.starts[i] + self.tot[i]) for i in polys])


def components(T: Topo, chart: np.ndarray) -> np.ndarray:
    """Charts split into their edge-connected pieces, numbered 0..n-1."""
    keep = chart[T.pa] == chart[T.pb]
    g = coo_matrix((np.ones(int(keep.sum())), (T.pa[keep], T.pb[keep])), shape=(T.nf, T.nf))
    return connected_components(g, directed=False)[1]


def first_charts(T: Topo, angle_limit: float) -> np.ndarray:
    """Projection directions picked greedily (largest polygons first) until every polygon is within
    `angle_limit` of one; each polygon goes to its nearest direction; connected pieces are the charts."""
    cos_lim = math.cos(math.radians(angle_limit))
    n, w = T.normal, T.area
    dirs: list[np.ndarray] = []
    covered = np.zeros(T.nf, bool)
    for i in np.argsort(-w):
        if covered[i]:
            continue
        near = n @ n[i] >= cos_lim
        d = (n[near] * w[near, None]).sum(0)
        d = d / (np.linalg.norm(d) or 1.0)
        dirs.append(d)
        covered |= n @ d >= cos_lim
        covered[i] = True
    group = np.argmax(n @ np.array(dirs).T, axis=1)
    return components(T, group)


def merge_small(T: Topo, chart: np.ndarray, min_faces: int, min_area_frac: float) -> int:
    """Merge charts under `min_faces` polygons or `min_area_frac` of the surface into the neighbour they share
    the longest border with, smallest first, in place. Returns how many were merged."""
    merged = 0
    total = float(T.area.sum())
    alone: set[int] = set()  # pieces with no neighbour to merge into
    while True:
        ids, inv = np.unique(chart, return_inverse=True)
        if len(ids) == 1:
            return merged
        n_f = np.bincount(inv)
        a_f = np.bincount(inv, weights=T.area)
        small = np.flatnonzero(((n_f < min_faces) | (a_f < min_area_frac * total))
                               & ~np.isin(ids, list(alone)))
        if not len(small):
            return merged
        c = ids[small[np.argmin(a_f[small])]]
        ca, cb = chart[T.pa], chart[T.pb]
        m = (ca != cb) & ((ca == c) | (cb == c))
        if not m.any():
            alone.add(int(c))
            continue
        other = np.where(ca[m] == c, cb[m], ca[m])
        o_ids, o_inv = np.unique(other, return_inverse=True)
        chart[chart == c] = o_ids[np.argmax(np.bincount(o_inv, weights=T.elen[m]))]
        merged += 1


def _flatten_chart(T: Topo, polys: np.ndarray, slim: bool) -> tuple[np.ndarray, bool]:
    """UVs for the corners of one chart (in T.corners_of order), at 1 UV unit per metre, and whether it could
    be flattened (False: no border, or the solver failed; the caller cuts it)."""
    import igl

    cs = T.corners_of(polys)
    verts, loc = np.unique(T.lv[cs], return_inverse=True)
    Vc = T.V[verts]
    tris, k = [], 0
    for i in polys:
        n = int(T.tot[i])
        tris += [(loc[k], loc[k + j], loc[k + j + 1]) for j in range(1, n - 1)]
        k += n
    Ft = np.asarray(tris, np.int64)
    try:
        bnd = igl.boundary_loop(Ft)
    except Exception:  # noqa: BLE001  non-manifold piece
        bnd = np.zeros(0, np.int64)
    if len(bnd) < 3:
        return np.zeros((len(cs), 2)), False
    p = bnd[np.argmax(np.linalg.norm(Vc[bnd] - Vc[bnd[0]], axis=1))]
    q = bnd[np.argmax(np.linalg.norm(Vc[bnd] - Vc[p], axis=1))]
    d = float(np.linalg.norm(Vc[p] - Vc[q]))
    if p == q or d <= 0:
        return np.zeros((len(cs), 2)), False
    try:
        uv, _ = igl.lscm(Vc, Ft, np.array([p, q], np.int64), np.array([[0.0, 0.0], [d, 0.0]]))
    except Exception:  # noqa: BLE001
        return np.zeros((len(cs), 2)), False
    if not np.isfinite(uv).all():
        return np.zeros((len(cs), 2)), False
    if len(igl.flipped_triangles(uv, Ft)) > len(Ft) // 2:
        uv[:, 0] *= -1  # LSCM came out mirrored as a whole
    a3 = 0.5 * np.linalg.norm(np.cross(Vc[Ft[:, 1]] - Vc[Ft[:, 0]], Vc[Ft[:, 2]] - Vc[Ft[:, 0]]), axis=1)
    if slim and len(Ft) > 1 and not len(igl.flipped_triangles(uv, Ft)) and a3.min() > 1e-14 * max(a3.max(), 1e-30):
        try:
            data = igl.slim_precompute(np.asfortranarray(Vc), np.asfortranarray(Ft.astype(np.int32)),
                                       np.asfortranarray(uv), igl.MappingEnergyType.SYMMETRIC_DIRICHLET,
                                       np.zeros(0, np.int32), np.zeros((0, 2), order="F"), 0.0)
            u2 = np.ascontiguousarray(igl.slim_solve(data, SLIM_ITERS))
            if np.isfinite(u2).all() and not len(igl.flipped_triangles(u2, Ft)):
                uv = u2
        except Exception:  # noqa: BLE001  keep the LSCM layout
            pass
    e1, e2 = uv[Ft[:, 1]] - uv[Ft[:, 0]], uv[Ft[:, 2]] - uv[Ft[:, 0]]
    a2 = 0.5 * abs(float((e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum()))
    if a2 <= 0:
        return np.zeros((len(cs), 2)), False
    uv = (uv - uv.mean(0)) * math.sqrt(float(a3.sum()) / a2)
    return uv[loc], True


def flatten(T: Topo, chart: np.ndarray, slim: bool, memo: dict) -> tuple[np.ndarray, set[int]]:
    """UVs per corner for every chart, and the charts that could not be flattened. `memo` keeps each chart's
    layout by its polygons, so a round only redoes the charts the cuts changed."""
    uv = np.zeros((len(T.lv), 2))
    failed: set[int] = set()
    order = np.argsort(chart, kind="stable")
    ids, first = np.unique(chart[order], return_index=True)
    bounds = list(first[1:]) + [len(order)]
    for c, s, e in zip(ids.tolist(), first.tolist(), bounds):
        polys = np.sort(order[s:e])
        key = polys.tobytes()
        if key not in memo:
            memo[key] = _flatten_chart(T, polys, slim)
        u, ok = memo[key]
        uv[T.corners_of(polys)] = u
        if not ok:
            failed.add(c)
    return uv, failed


def chart_defects(T: Topo, chart: np.ndarray, uv: np.ndarray, memo: dict | None = None) -> set[int]:
    """Charts the flattening got wrong: a polygon collapsed, mirrored or folded, or the chart covers itself.
    `memo` keeps the self-cover answer by the chart's polygons (its layout only changes when they do)."""
    memo = {} if memo is None else memo
    bad = {int(chart[f]) for f in bad_polygons(T.faces_c, uv)}
    order = np.argsort(chart, kind="stable")
    ids, first = np.unique(chart[order], return_index=True)
    for c, s, e in zip(ids.tolist(), first.tolist(), list(first[1:]) + [len(order)]):
        if c in bad:
            continue
        polys = np.sort(order[s:e])
        key = polys.tobytes()
        if key not in memo:
            t = [(s0, s0 + j, s0 + j + 1) for s0, n in zip(T.starts[polys].tolist(), T.tot[polys].tolist())
                 for j in range(1, n - 1)]
            P = uv[np.asarray(t)]
            lo, hi = P.reshape(-1, 2).min(0), P.reshape(-1, 2).max(0)
            span = max(float((hi - lo).max()), 1e-12)
            grid = int(min(max(10 * math.sqrt(len(t)), 64), 1024))  # several texels across each polygon
            memo[key] = bool((rasterise((P - lo) / span * 0.98 + 0.01, grid) > 1).any())
        if memo[key]:
            bad.add(c)
    return bad


def defective_polygons(T: Topo, chart: np.ndarray, uv: np.ndarray) -> list[int]:
    """The polygons themselves (not just their charts) that are mirrored, folded or cover their own chart."""
    bad = set(bad_polygons(T.faces_c, uv).tolist())
    for c in np.unique(chart):
        f = np.flatnonzero(chart == c)
        sub = [T.faces_c[i] for i in f]
        P = np.concatenate([uv[q] for q in sub])
        lo, span = P.min(0), max(float(np.ptp(P, 0).max()), 1e-12)
        grid = int(min(max(10 * math.sqrt(len(f)), 64), 1024))
        local = [list(range(k, k + len(q))) for k, q in zip(np.cumsum([0] + [len(q) for q in sub[:-1]]), sub)]
        for j in overlapping_polygons(local, (P - lo) / span * 0.98 + 0.01, grid):
            bad.add(int(f[j]))
    return sorted(bad)


def _solidity_hull(pts: np.ndarray) -> float:
    from scipy.spatial import ConvexHull

    try:
        return float(ConvexHull(pts).volume)  # in 2-D, volume is the area
    except Exception:  # noqa: BLE001  collinear points
        return 0.0


def split(T: Topo, chart: np.ndarray, uv: np.ndarray, broken: set[int], max_aspect: float, min_solidity: float,
          min_faces: int) -> tuple[np.ndarray, dict]:
    """Cut broken charts in two across their longest 3D axis; cut long charts into pieces about `max_aspect`
    long and sprawling ones in two, across their UV length. Returns the new chart ids and the cuts made."""
    new = chart.copy()
    nxt = int(chart.max()) + 1
    cuts = {"broken": 0, "long": 0, "sprawling": 0}
    centre_uv = np.add.reduceat(uv, T.starts) / T.tot[:, None]
    un = uv[T.nxt]
    poly_area = np.abs(0.5 * np.add.reduceat(uv[:, 0] * un[:, 1] - un[:, 0] * uv[:, 1], T.starts))
    for c in np.unique(chart):
        f = np.flatnonzero(chart == c)
        if len(f) < 2:
            continue
        if int(c) in broken:
            x = T.centre[f] - T.centre[f].mean(0)
            ax = np.linalg.eigh(np.cov(x.T))[1][:, -1]
            t = x @ ax
            new[f[t > np.median(t)]] = nxt
            nxt += 1
            cuts["broken"] += 1
            continue
        if len(f) < 2 * min_faces:
            continue
        pts = uv[T.corners_of(f)]
        mu = pts.mean(0)
        vec = np.linalg.eigh(np.cov((pts - mu).T))[1]
        along = (pts - mu) @ vec[:, 1]
        length, width = np.ptp(along), max(np.ptp((pts - mu) @ vec[:, 0]), 1e-9)
        t = ((centre_uv[f] - mu) @ vec[:, 1] - along.min()) / max(length, 1e-9)
        k = int(length / width / max_aspect + 0.5)
        if k >= 2:
            piece = np.minimum((t * k).astype(np.int64), k - 1)
            for j in range(1, k):
                new[f[piece == j]] = nxt
                nxt += 1
            cuts["long"] += k - 1
            continue
        area = float(poly_area[f].sum())
        hull = _solidity_hull(pts)
        if hull > 0 and area / hull < min_solidity:
            new[f[t > np.median(t)]] = nxt
            nxt += 1
            cuts["sprawling"] += 1
    return new, cuts


def xatlas_flat(V, F) -> tuple[dict, dict]:
    """The fallback: xatlas (MIT) charts and flattens the triangulated polygons. A polygon whose triangles it
    put in different charts gets a chart of its own (a regular polygon of its area), since a polygon must
    take one chart's UVs. Returns ({"uv", "chart"} per corner, info), at xatlas' scale."""
    import xatlas

    t0 = time.perf_counter()
    T = Topo(V, F)
    tri = []  # triangles as corner ids
    for s, n in zip(T.starts.tolist(), T.tot.tolist()):
        tri += [(s, s + j, s + j + 1) for j in range(1, n - 1)]
    tri = np.asarray(tri, np.int64)
    vmap, idx, uvs = xatlas.parametrize(T.V.astype(np.float32), T.lv[tri].astype(np.uint32))
    new = np.full(len(T.lv), -1, np.int64)
    split_polys: set[int] = set()
    for t, row in zip(tri, idx.astype(np.int64)):
        for c, nv in zip(t, row):
            if new[c] < 0:
                new[c] = nv
            elif new[c] != nv:
                split_polys.add(int(T.owner[c]))
    uv = uvs[new].astype(np.float64)
    ok = ~np.isin(T.owner, list(split_polys))
    g = coo_matrix((np.ones(int(ok.sum())), (T.owner[ok], new[ok])), shape=(T.nf, len(uvs)))
    graph = bmat([[None, g], [g.T, None]])  # polygons joined through the xatlas vertices they share
    chart = connected_components(graph, directed=False)[1][:T.nf]
    _, chart = np.unique(chart, return_inverse=True)
    un = uv[T.nxt]
    sa = 0.5 * np.add.reduceat(uv[:, 0] * un[:, 1] - un[:, 0] * uv[:, 1], T.starts)  # signed polygon area
    mirrored = np.bincount(chart, sa) < 0  # xatlas may hand back a whole chart mirrored: mirror it back
    uv[mirrored[chart[T.owner]], 0] *= -1
    split_polys |= set(bad_polygons(T.faces_c, uv).tolist())  # still bad: a chart of its own
    if split_polys:
        nxt = int(chart.max()) + 1
        a3 = float(T.area.sum())
        a2 = 0.5 * abs(float(sum((np.roll(uv[c], 1, 0)[:, 0] * uv[c][:, 1]
                                  - uv[c][:, 0] * np.roll(uv[c], 1, 0)[:, 1]).sum() for c in T.faces_c)))
        k = math.sqrt(a2 / a3) if a3 > 0 and a2 > 0 else 1.0
        for j, i in enumerate(sorted(split_polys)):
            chart[i] = nxt + j
            uv[T.faces_c[i]] = _regular(int(T.tot[i]), float(T.area[i])) * k
    return {"uv": uv, "chart": chart[T.owner]}, {"split_polygons": len(split_polys),
                                                  "total_s": round(time.perf_counter() - t0, 2)}


def _regular(n: int, area: float) -> np.ndarray:
    r = math.sqrt(max(area, 1e-12) / (0.5 * n * math.sin(2 * math.pi / n)))
    ang = np.pi / 4 + 2 * np.pi * np.arange(n) / n
    return np.stack([np.cos(ang), np.sin(ang)], 1) * r


def unwrap(V, F, angle_limit: float = 66.0, max_aspect: float = 2.5, min_solidity: float = 0.6,
           min_chart_faces: int = 6, min_chart_area: float = 0.004, rounds: int = 6,
           slim: bool = True) -> tuple[dict, dict]:
    """Charts and flat UVs for polygon mesh (V, F). Returns ({"uv", "chart"} per corner, info)."""
    t0 = time.perf_counter()
    T = Topo(V, F)
    info = {"merged": 0, "rounds": 0, "cuts": {"broken": 0, "long": 0, "sprawling": 0}, "still_broken": 0}
    chart = first_charts(T, angle_limit)
    info["first_charts"] = int(chart.max()) + 1
    info["merged"] = merge_small(T, chart, min_chart_faces, min_chart_area)
    memo: dict = {}
    covers: dict = {}
    for r in range(rounds):
        chart = components(T, chart)
        uv, failed = flatten(T, chart, slim, memo)
        broken = chart_defects(T, chart, uv, covers) | failed
        info["still_broken"], info["rounds"] = len(broken), r + 1
        chart, cuts = split(T, chart, uv, broken, max_aspect, min_solidity, min_chart_faces)
        for k in cuts:
            info["cuts"][k] += cuts[k]
        if not sum(cuts.values()):
            break
    else:  # the last round's cuts still need flattening
        chart = components(T, chart)
        uv, failed = flatten(T, chart, slim, memo)
    isolated: set[int] = set()
    for _ in range(3):  # what the cuts couldn't fix: polygons folded in 3D, set apart one by one
        bad = [i for i in defective_polygons(T, chart, uv) if i not in isolated]
        bad += [int(i) for i in np.flatnonzero(np.isin(chart, list(failed))) if i not in isolated]
        if not bad:
            break
        isolated.update(bad)
        nxt = int(chart.max()) + 1
        for j, i in enumerate(sorted(isolated)):
            chart[i] = nxt + j
        chart = components(T, chart)
        uv, failed = flatten(T, chart, slim, memo)
        for i in isolated:
            uv[T.faces_c[i]] = _regular(int(T.tot[i]), float(T.area[i]))
    info["isolated"] = len(isolated)
    info["still_broken"] = len(defective_polygons(T, chart, uv))
    info["total_s"] = round(time.perf_counter() - t0, 2)
    return {"uv": uv, "chart": chart[T.owner]}, info
