"""Triangle-mesh simplification for the LODs, with meshoptimizer (MIT): edge collapses ordered by a quadric
error on position, UV and normal.

The input is the bake's triangles: vertices shared across UV seams, one UV per corner. meshoptimizer wants
one UV per vertex, so each (vertex, UV) pair becomes its own vertex first. meshoptimizer finds the copies that
share a position and treats them as a seam: a seam vertex only collapses along the seam, onto another seam
vertex, so both sides of a seam move together and the charts stay closed. Every collapse moves a vertex onto
one of its neighbours, so the result uses a subset of the input's vertices and UVs; it is joined back on the
input's vertex ids.
"""
from __future__ import annotations

import ctypes

import numpy as np

from .mikk import vertex_normals

# Attribute weights against position. meshoptimizer scales positions to a unit box, so with weight 1 a UV
# drift of one texel (1/512 to 1/2048 of the texture) costs as much as a move of 0.05-0.2 % of the object's
# size. (UV weight 0.1 gave the same LODs on the regression set: the seams, which meshoptimizer keeps anyway,
# decide most of it.)
UV_WEIGHT = 1.0
# No weight on normals: the normal map carries the shading and the LOD's vertex normals are recomputed. On the
# regression set a weight of 0.5 (meshoptimizer's suggestion) halved the triangles mirrored in UV (53 vs 103 over
# 30 LODs) but made the shape error 1.76x Blender's instead of 1.37x.
NORMAL_WEIGHT = 0.0


_FN = {}


def _c(name: str):
    """meshoptimizer's C function, with its argument types declared (the Python binding leaves them out, so a
    float argument fails to convert)."""
    if name not in _FN:
        try:
            from meshoptimizer._loader import lib
        except ImportError as e:  # no wheel on PyPI: the installer builds it, which needs MSVC Build Tools
            raise RuntimeError("meshoptimizer is not installed (run installer/setup.ps1 again)") from e

        P, F, U, S = ctypes.c_void_p, ctypes.c_float, ctypes.c_uint, ctypes.c_size_t
        args = {"meshopt_simplify": [P, P, S, P, S, S, S, F, U, P],
                "meshopt_simplifyWithAttributes": [P, P, S, P, S, S, P, S, P, S, P, S, F, U, P]}[name]
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, S
        _FN[name] = fn
    return _FN[name]


def split_by_uv(T: np.ndarray, uv: np.ndarray):
    """Give each distinct (vertex, UV) its own id. Returns (ids of the new vertices in the input, new T, new uv)."""
    T = np.asarray(T, np.int64)
    key = np.concatenate([T.reshape(-1, 1).astype(np.float64), np.round(np.asarray(uv, np.float64).reshape(-1, 2), 7)], 1)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return T.ravel()[first], inv.reshape(-1, 3).astype(np.uint32), np.asarray(uv, np.float64).reshape(-1, 2)[first]


def decimate(V, T, uv, ratio: float, attributes: bool = True):
    """Simplify to about ratio x the triangles. V (n, 3), T (t, 3), uv (3t, 2) per corner.

    Returns (V', T', uv' per corner, normals per vertex, error) with unused vertices dropped; error is
    meshoptimizer's own estimate, relative to the mesh's size. attributes=False simplifies on position alone
    (the fallback rung)."""
    V = np.asarray(V, np.float64)
    vid, Ts, uvs = split_by_uv(T, uv)
    pos = np.ascontiguousarray(V[vid], np.float32)
    target = int(max(3, round(len(Ts) * ratio)) * 3)
    out = np.zeros(Ts.size, np.uint32)
    err = np.zeros(1, np.float32)
    idx = np.ascontiguousarray(Ts.ravel())
    ptr = lambda a: a.ctypes.data  # noqa: E731
    if attributes:
        cols, w = [uvs], [UV_WEIGHT, UV_WEIGHT]
        if NORMAL_WEIGHT > 0:
            cols.append(vertex_normals(V, np.asarray(T, np.int64))[vid])
            w += [NORMAL_WEIGHT] * 3
        attr = np.ascontiguousarray(np.concatenate(cols, 1), np.float32)
        w = np.float32(w)
        n = _c("meshopt_simplifyWithAttributes")(ptr(out), ptr(idx), idx.size, ptr(pos), len(pos), 12, ptr(attr),
                                                 attr.shape[1] * 4, ptr(w), len(w), None, target, 1.0, 0, ptr(err))
    else:
        n = _c("meshopt_simplify")(ptr(out), ptr(idx), idx.size, ptr(pos), len(pos), 12, target, 1.0, 0, ptr(err))
    Tn = out[:n].reshape(-1, 3).astype(np.int64)
    uv_c = uvs[Tn.ravel()]
    Tw = vid[Tn]  # back on the input's vertex ids
    used, Tc = np.unique(Tw, return_inverse=True)
    Tc = Tc.reshape(-1, 3)
    Vc = V[used]
    return Vc, Tc, uv_c, vertex_normals(Vc, Tc), float(err[0])


def fit(Vc, Tc, V0, T0, iters: int = 3, samples_per_tri: int = 12, stay: float = 0.05, seed: int = 0):
    """Move the LOD's vertices along their normals (not its triangles or UVs) towards LOD0's surface: a few
    rounds of linear least squares on point-to-plane distances. An edge collapse can only put a vertex where one
    already was, which leaves the LOD's surface cutting corners; this gives back the in-and-out positions an
    optimal-placement collapse chooses. Moving only along the normal keeps each vertex over the same place on
    LOD0, so its UV still points at the right texels.

    Each round takes points spread over LOD0 by area, finds the LOD triangle each one projects onto along
    LOD0's normal (Embree rays both ways), and asks that the point lie on that triangle's plane. `stay`
    (relative to the samples per vertex) keeps a vertex with few or conflicting samples where it is."""
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    from .raybake import Scene

    V0 = np.asarray(V0, np.float64)
    T0 = np.asarray(T0, np.int64)
    P0 = V0[T0]
    cr = np.cross(P0[:, 1] - P0[:, 0], P0[:, 2] - P0[:, 0])
    area = np.linalg.norm(cr, axis=1)
    rng = np.random.default_rng(seed)
    m = int(samples_per_tri * len(Tc))
    f = rng.choice(len(T0), m, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(m)), rng.random(m)
    b = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
    X = (b[:, :, None] * P0[f]).sum(1)
    n0 = cr[f] / np.maximum(area[f, None], 1e-30)
    diag = float(np.linalg.norm(V0.max(0) - V0.min(0)))
    V = np.asarray(Vc, np.float64).copy()
    T = np.asarray(Tc, np.int64)
    nv = len(V)
    for _ in range(iters):
        Nv = vertex_normals(V, T)
        sc = Scene(V, T)
        best = np.full(m, np.inf)
        prim, uu, vv = np.full(m, -1), np.zeros(m), np.zeros(m)
        for sgn in (1.0, -1.0):
            pr, u, v, t = sc.intersect(X - sgn * n0 * 1e-6 * diag, sgn * n0, 0.05 * diag)
            t = np.where(pr >= 0, t, np.inf)
            k = t < best
            best[k], prim[k], uu[k], vv[k] = t[k], pr[k], u[k], v[k]
        ok = prim >= 0
        if not ok.any():
            break
        vi = T[prim[ok]]
        Pk = V[vi]
        nt = np.cross(Pk[:, 1] - Pk[:, 0], Pk[:, 2] - Pk[:, 0])
        nt /= np.maximum(np.linalg.norm(nt, axis=1, keepdims=True), 1e-30)
        w = np.stack([1 - uu[ok] - vv[ok], uu[ok], vv[ok]], 1)
        # unknown: s_i, the move of vertex i along its normal; row: sum_i w_i (nt . n_i) s_i = nt . (x - p)
        vals = w * (nt[:, None, :] * Nv[vi]).sum(2)
        rows = np.repeat(np.arange(ok.sum()), 3)
        A = sparse.csr_matrix((vals.ravel(), (rows, vi.ravel())), shape=(ok.sum(), nv))
        rhs = (nt * (X[ok] - (w[:, :, None] * Pk).sum(1))).sum(1)
        lam = stay * samples_per_tri
        M = (A.T @ A + lam * sparse.identity(nv)).tocsc()
        s_ = spsolve(M, A.T @ rhs)
        # never turn a triangle over: hold back the vertices of any triangle the move would flip, and re-solve
        # without them (a few times; what is left of them stays put)
        P = V[T]
        before = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        free = np.ones(nv, bool)
        for _ in range(4):
            Vn = V + (s_ * free)[:, None] * Nv
            Q = Vn[T]
            after = np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0])
            bad = (before * after).sum(1) <= 0.1 * (before * before).sum(1)  # flipped or squashed to 1/10
            if not bad.any():
                break
            free[T[bad].ravel()] = False
            keep = sparse.diags(free.astype(np.float64))
            s_ = spsolve((keep @ M @ keep + sparse.diags((~free).astype(np.float64))).tocsc(), keep @ (A.T @ rhs))
        V = V + (s_ * free)[:, None] * Nv
    return V
