"""Vertex normals and MikkTSpace tangents for triangle meshes, in numpy.

A tangent-space normal map is only right if the program that shows it uses the same tangents as the program
that baked it. glTF viewers and game engines compute MikkTSpace tangents (or read the ones in the file), so the
bake and the export use this port of the reference implementation (mikktspace.c, Morten Mikkelsen, zlib
licence) with its default settings (angular threshold 180 degrees, as Blender and most engines call it):

  1. Per triangle: the directions of increasing u (vOs) and v (vOt) on the surface, from positions and UVs;
     the triangle "preserves orientation" when its UV area is positive (else it is mirrored in UV).
  2. Corners are welded when position, normal and UV are equal. Around each welded vertex the triangles that
     share an edge with it and have the same orientation form one group.
  3. A group's tangent is the corner-angle-weighted mean of its triangles' vOs, each first projected onto the
     plane of the vertex normal. Its sign (the bitangent's direction) is +1 for a group that preserves
     orientation, -1 for a mirrored one.

The shader rebuilds the frame per pixel: bitangent = sign * cross(normal, tangent). Checked against Blender's
`calc_tangents` (the reference code) in tests and in scripts/r4.
"""
from __future__ import annotations

import numpy as np

EPS = 1.17549435e-38  # mikktspace's "not zero" test is on float32's smallest normal number


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > EPS, v / np.where(n > EPS, n, 1), v)


def vertex_normals(V: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Smooth vertex normals, each face's normal weighted by its corner angle (as Blender computes them).
    Unused or collapsed vertices get +Y."""
    V = np.asarray(V, np.float64)
    T = np.asarray(T, np.int64)
    P = V[T]
    fn = _unit(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]))
    N = np.zeros_like(V)
    for k in range(3):
        a = _unit(P[:, (k + 1) % 3] - P[:, k])
        b = _unit(P[:, (k + 2) % 3] - P[:, k])
        ang = np.arccos(np.clip((a * b).sum(1), -1, 1))
        np.add.at(N, T[:, k], fn * ang[:, None])
    n = np.linalg.norm(N, axis=1, keepdims=True)
    N = np.where(n > 1e-12, N / np.maximum(n, 1e-30), 0)
    N[n[:, 0] <= 1e-12] = (0, 1, 0)
    return N


def tangents(V: np.ndarray, T: np.ndarray, uv: np.ndarray, N: np.ndarray) -> np.ndarray:
    """MikkTSpace tangents per corner: (3 * len(T), 4) as (x, y, z, sign), corner k of triangle t at row 3t + k.

    V (n, 3) positions, T (t, 3) vertex ids, uv (t, 3, 2) the UV of each corner, N (n, 3) vertex normals."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    V = np.asarray(V, np.float64)
    T = np.asarray(T, np.int64)
    uv = np.asarray(uv, np.float64).reshape(len(T), 3, 2)
    N = np.asarray(N, np.float64)
    nt = len(T)
    if nt == 0:
        return np.zeros((0, 4), np.float32)

    # 1. per triangle (InitTriInfo)
    P = V[T]
    d1, d2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    t21, t31 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    area = t21[:, 0] * t31[:, 1] - t21[:, 1] * t31[:, 0]
    vOs = t31[:, 1:2] * d1 - t21[:, 1:2] * d2
    vOt = -t31[:, 0:1] * d1 + t21[:, 0:1] * d2
    preserve = area > 0
    s = np.where(preserve, 1.0, -1.0)[:, None]
    los, lot = np.linalg.norm(vOs, axis=1), np.linalg.norm(vOt, axis=1)
    has_area = np.abs(area) > EPS
    vOs = np.where((has_area & (los > EPS))[:, None], s * vOs / np.maximum(los, EPS)[:, None], vOs)
    vOt = np.where((has_area & (lot > EPS))[:, None], s * vOt / np.maximum(lot, EPS)[:, None], vOt)
    any_group = ~(has_area & (los > EPS) & (lot > EPS))  # GROUP_WITH_ANY: no usable UV direction

    # 2. weld corners on (position, normal, uv); triangles whose corners weld together are degenerate
    corner_v = T.ravel()
    key = np.concatenate([V[corner_v], N[corner_v], uv.reshape(-1, 2)], 1)
    _, weld = np.unique(key, axis=0, return_inverse=True)
    weld = weld.ravel().reshape(nt, 3)
    degen = (weld[:, 0] == weld[:, 1]) | (weld[:, 1] == weld[:, 2]) | (weld[:, 0] == weld[:, 2])

    # neighbours across welded edges, traversed in opposite directions (BuildNeighborsFast)
    ea = weld.ravel()
    eb = weld[:, [1, 2, 0]].ravel()
    tri = np.repeat(np.arange(nt), 3)
    kk = np.tile(np.arange(3), nt)
    ok = ~degen[tri]
    lo, hi = np.minimum(ea, eb), np.maximum(ea, eb)
    fwd = ea < eb
    order = np.lexsort((~fwd, hi, lo))
    order = order[ok[order]]
    lo_s, hi_s, fwd_s = lo[order], hi[order], fwd[order]
    same = (lo_s[1:] == lo_s[:-1]) & (hi_s[1:] == hi_s[:-1]) & (fwd_s[1:] != fwd_s[:-1])
    # an edge used by exactly one triangle in each direction (open or non-manifold edges stay unlinked)
    first = np.nonzero(same)[0]
    run_start = np.r_[True, (lo_s[1:] != lo_s[:-1]) | (hi_s[1:] != hi_s[:-1])]
    run_id = np.cumsum(run_start) - 1
    run_len = np.bincount(run_id)
    first = first[run_len[run_id[first]] == 2]
    e1, e2 = order[first], order[first + 1]  # half-edges (tri*3 + k): ea -> eb in one, eb -> ea in the other
    f1, f2 = tri[e1], tri[e2]
    k1, k2 = kk[e1], kk[e2]
    # the edge's two welded vertices: corner k1 of f1 matches corner (k2+1)%3 of f2, and (k1+1)%3 matches k2
    ca1, cb1 = f1 * 3 + k1, f1 * 3 + (k1 + 1) % 3
    ca2, cb2 = f2 * 3 + (k2 + 1) % 3, f2 * 3 + k2
    link = (preserve[f1] == preserve[f2]) & ~any_group[f1] & ~any_group[f2]

    # groups: corners of one welded vertex joined across those edges (Build4RuleGroups)
    nc = 3 * nt
    src = np.concatenate([ca1[link], cb1[link]])
    dst = np.concatenate([ca2[link], cb2[link]])
    g = coo_matrix((np.ones(len(src)), (src, dst)), shape=(nc, nc))
    _, comp = connected_components(g, directed=False)

    # 3. per corner: projected, normalised vOs and the corner angle (EvalTspace)
    n = N[corner_v]
    tt = np.repeat(vOs, 3, axis=0)
    tt = _unit(tt - n * (n * tt).sum(1, keepdims=True))
    p_prev = P[:, [2, 0, 1]].reshape(-1, 3)
    p_cur = P.reshape(-1, 3)
    p_next = P[:, [1, 2, 0]].reshape(-1, 3)
    a = p_prev - p_cur
    b = p_next - p_cur
    a = _unit(a - n * (n * a).sum(1, keepdims=True))
    b = _unit(b - n * (n * b).sum(1, keepdims=True))
    ang = np.arccos(np.clip((a * b).sum(1), -1, 1))
    use = ~(any_group | degen)[tri]
    acc = np.zeros((comp.max() + 1, 3))
    np.add.at(acc, comp[use], tt[use] * ang[use, None])
    tan = _unit(acc[comp])
    sign = np.where(np.repeat(preserve, 3), 1.0, -1.0)

    # corners left without a tangent (GROUP_WITH_ANY or degenerate triangles, or a zero sum): take the tangent of
    # another corner on the same welded vertex (DegenEpilogue), else any direction perpendicular to the normal
    bad = np.linalg.norm(tan, axis=1) < 0.5
    if bad.any():
        wv = weld.ravel()
        good = ~bad
        donor = np.full(wv.max() + 1, -1, np.int64)
        donor[wv[good]] = np.nonzero(good)[0]
        dn = donor[wv[bad]]
        idx = np.nonzero(bad)[0]
        has = dn >= 0
        tan[idx[has]] = tan[dn[has]]
        sign[idx[has]] = sign[dn[has]]
        rest = idx[~has]
        if len(rest):
            nn = n[rest]
            ref = np.where(np.abs(nn[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
            tan[rest] = _unit(ref - nn * (nn * ref).sum(1, keepdims=True))
    return np.concatenate([tan, sign[:, None]], 1).astype(np.float32)
