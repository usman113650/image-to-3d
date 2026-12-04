"""Measure a UV layout. Numpy only, so it runs the same in the cloud and on the PC.

  uv_metrics(verts, faces, uv, res) -> dict

`uv` holds one (u, v) per polygon corner, in the order of `faces`. `res` is the texture size in pixels.

  islands, seam_pct          UV charts, and seam length as % of all edge length (seams are where the
                             texture is cut, so fewer and shorter is easier to paint)
  flipped                    polygons mirrored, collapsed or folded in UV (bad_polygons)
  overlap_px                 texels covered by two or more polygons (rasterised at texel centres)
  outside                    corners outside the 0-1 square
  coverage                   share of the texture the charts fill
  px_per_m                   median texel density, pixels per metre (area-weighted)
  density_spread             95th / 5th percentile of the per-polygon density (1 = perfectly even)
  stretch                    area-weighted mean of the larger over the smaller singular value of the 3D->UV
                             map (1 = no shape distortion; 1.1 = squares become 10 % rectangles)
"""
from __future__ import annotations

import numpy as np


def split(faces: list[list[int]], uv: np.ndarray, verts: np.ndarray | None = None
          ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Triangles as vertex ids, as corner (loop) ids, and the polygon each belongs to. A quad is cut along the
    diagonal that keeps both triangles the right way round in UV (a quad concave in UV has only one), else
    along the shorter diagonal in 3D (when `verts` is given). Other polygons are fanned. The bake and the
    export use this same split, so the measured layout is the baked one."""
    uv = np.asarray(uv, np.float64)
    vt, lt, owner = [], [], []
    k = 0
    for fi, p in enumerate(faces):
        n = len(p)
        if n == 4:
            c = uv[k:k + 4]

            def pos(a, b, d):
                e1, e2 = c[b] - c[a], c[d] - c[a]
                return e1[0] * e2[1] - e1[1] * e2[0] > 0

            ok02 = pos(0, 1, 2) and pos(0, 2, 3)
            ok13 = pos(1, 2, 3) and pos(1, 3, 0)
            short13 = verts is not None and (np.linalg.norm(verts[p[1]] - verts[p[3]])
                                              < np.linalg.norm(verts[p[0]] - verts[p[2]]))
            idx = [(1, 2, 3), (1, 3, 0)] if ok13 and (not ok02 or short13) else [(0, 1, 2), (0, 2, 3)]
        else:
            idx = [(0, i, i + 1) for i in range(1, n - 1)]
        for t in idx:
            vt.append([p[i] for i in t])
            lt.append([k + i for i in t])
            owner.append(fi)
        k += n
    return (np.asarray(vt, np.int64).reshape(-1, 3), np.asarray(lt, np.int64).reshape(-1, 3),
            np.asarray(owner, np.int64))


def _wpct(x: np.ndarray, w: np.ndarray, q: float) -> float:
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][min(np.searchsorted(c, q / 100 * c[-1]), len(x) - 1)])


def bad_polygons(faces: list[list[int]], uv: np.ndarray) -> np.ndarray:
    """Polygons that are mirrored (negative UV area), collapsed (zero area) or folded over themselves in UV.
    A simple polygon turns one way at all its corners but at most one (a concave quad has one reflex corner);
    a folded one (a bow-tie) turns back at two or more."""
    bad = []
    k = 0
    for fi, p in enumerate(faces):
        q = uv[k:k + len(p)]
        k += len(p)
        a = np.roll(q, 1, 0) - q
        b = np.roll(q, -1, 0) - q
        turn = b[:, 0] * a[:, 1] - b[:, 1] * a[:, 0]  # > 0 at a left (CCW) turn
        area = 0.5 * float((np.roll(q, 1, 0)[:, 0] * q[:, 1] - q[:, 0] * np.roll(q, 1, 0)[:, 1]).sum())
        if area <= 1e-14 or (turn < 0).sum() >= 2:
            bad.append(fi)
    return np.asarray(bad, np.int64)


def rasterise(tri_uv: np.ndarray, res: int) -> np.ndarray:
    """How many triangles cover each texel centre (res x res, uint16). Edges shared by two triangles count
    once (top-left rule), so a clean layout has no texel above 1."""
    cover = np.zeros((res, res), np.uint16)
    P = tri_uv * res - 0.5  # texel centre (i, j) sits at (i + 0.5) / res
    for a, b, c in P:
        if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) < 0:
            b, c = c, b
        x0, x1 = max(int(np.ceil(min(a[0], b[0], c[0]))), 0), min(int(np.floor(max(a[0], b[0], c[0]))), res - 1)
        y0, y1 = max(int(np.ceil(min(a[1], b[1], c[1]))), 0), min(int(np.floor(max(a[1], b[1], c[1]))), res - 1)
        if x0 > x1 or y0 > y1:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        inside = np.ones(xs.shape, bool)
        for p, q in ((a, b), (b, c), (c, a)):
            e = (q[0] - p[0]) * (ys - p[1]) - (q[1] - p[1]) * (xs - p[0])
            top_left = (q[1] < p[1]) or (q[1] == p[1] and q[0] < p[0])  # in y-up, CCW: edges that own ties
            inside &= (e > 0) | ((e == 0) & top_left)
        cover[ys[inside], xs[inside]] += 1
    return cover


def islands(faces: list[list[int]], uv: np.ndarray, verts: np.ndarray) -> tuple[int, float, float]:
    """Number of UV charts, seam length (m) and total edge length (m). Two polygons are in one chart when
    they share a mesh edge whose two ends have the same UVs on both sides."""
    key = {}
    edge_len = {}
    parent = list(range(len(faces)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    k = 0
    for fi, p in enumerate(faces):
        n = len(p)
        for i in range(n):
            a, b = p[i], p[(i + 1) % n]
            ua, ub = tuple(np.round(uv[k + i], 6)), tuple(np.round(uv[k + (i + 1) % n], 6))
            e = (a, b) if a < b else (b, a)
            u = (ua, ub) if a < b else (ub, ua)
            edge_len.setdefault(e, float(np.linalg.norm(verts[a] - verts[b])))
            key.setdefault(e, []).append((fi, u))
        k += n
    seam = 0.0
    for e, uses in key.items():
        if len(uses) != 2:
            continue
        (f1, u1), (f2, u2) = uses
        if u1 == u2:
            parent[find(f1)] = find(f2)
        else:
            seam += edge_len[e]
    n_isl = len({find(i) for i in range(len(faces))})
    return n_isl, seam, float(sum(edge_len.values()))


def uv_metrics(verts: np.ndarray, faces: list[list[int]], uv: np.ndarray, res: int,
               raster_res: int | None = None) -> dict:
    verts, uv = np.asarray(verts, np.float64), np.asarray(uv, np.float64)
    if len(uv) != sum(len(p) for p in faces):
        raise ValueError(f"{len(uv)} UVs for {sum(len(p) for p in faces)} polygon corners")
    vt, lt, owner = split(faces, uv, verts)
    if len(uv) != sum(len(p) for p in faces):
        raise ValueError(f"{len(uv)} UVs for {sum(len(p) for p in faces)} polygon corners")
    T3, T2 = verts[vt], uv[lt]
    e1, e2 = T3[:, 1] - T3[:, 0], T3[:, 2] - T3[:, 0]
    a3 = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    f1, f2 = T2[:, 1] - T2[:, 0], T2[:, 2] - T2[:, 0]
    a2 = 0.5 * (f1[:, 0] * f2[:, 1] - f1[:, 1] * f2[:, 0])  # signed: > 0 for a front-facing chart
    flipped = int(len(bad_polygons(faces, uv)))
    ok = (a3 > 1e-14) & (a2 > 1e-14)
    # texel density per triangle, px/m
    dens = np.sqrt(np.abs(a2[ok]) / a3[ok]) * res
    w = a3[ok]
    med = _wpct(dens, w, 50) if len(dens) else 0.0
    spread = _wpct(dens, w, 95) / max(_wpct(dens, w, 5), 1e-12) if len(dens) else float("inf")
    # shape distortion: singular values of the 2x2 map from the triangle's own plane to UV
    x = e1[ok] / np.linalg.norm(e1[ok], axis=1, keepdims=True)
    nrm = np.cross(e1[ok], e2[ok])
    y = np.cross(nrm / np.linalg.norm(nrm, axis=1, keepdims=True), x)
    S = np.stack([np.stack([(e1[ok] * x).sum(1), (e1[ok] * y).sum(1)], 1),
                  np.stack([(e2[ok] * x).sum(1), (e2[ok] * y).sum(1)], 1)], 1)  # rows: edges in 2D
    U = np.stack([f1[ok], f2[ok]], 1)
    J = np.linalg.solve(S, U)  # S @ J = U, J maps plane coords to UV
    sv = np.linalg.svd(J, compute_uv=False)
    stretch = float((sv[:, 0] / np.maximum(sv[:, 1], 1e-30) * w).sum() / max(w.sum(), 1e-30))
    rr = raster_res or min(res, 2048)
    cover = rasterise(T2, rr)
    overlap = int((cover > 1).sum()) * (res / rr) ** 2
    n_isl, seam, total = islands(faces, uv, verts)
    return {
        "islands": n_isl, "seam_pct": round(100 * seam / max(total, 1e-30), 2),
        "flipped": flipped, "overlap_px": int(round(overlap)),
        "outside": int(((uv < -1e-6) | (uv > 1 + 1e-6)).any(axis=1).sum()),
        "coverage": round(float((cover > 0).mean()), 4),
        "res": int(res), "px_per_m": round(med, 1), "density_spread": round(spread, 3),
        "stretch": round(stretch, 4),
    }


def overlapping_polygons(faces: list[list[int]], uv: np.ndarray, res: int) -> np.ndarray:
    """Polygons that share a texel centre with another polygon (see rasterise)."""
    vt, lt, owner = split(faces, uv)
    T2 = np.asarray(uv, np.float64)[lt]
    cover = rasterise(T2, res)
    hot = cover > 1
    if not hot.any():
        return np.zeros(0, np.int64)
    out = set()
    P = T2 * res - 0.5
    for t, (a, b, c) in enumerate(P):
        x0, x1 = max(int(np.ceil(min(a[0], b[0], c[0]))), 0), min(int(np.floor(max(a[0], b[0], c[0]))), res - 1)
        y0, y1 = max(int(np.ceil(min(a[1], b[1], c[1]))), 0), min(int(np.floor(max(a[1], b[1], c[1]))), res - 1)
        if x0 <= x1 and y0 <= y1 and hot[y0:y1 + 1, x0:x1 + 1].any():
            one = rasterise(T2[t:t + 1], res)
            if (hot & (one > 0)).any():
                out.add(int(owner[t]))
    return np.asarray(sorted(out), np.int64)
