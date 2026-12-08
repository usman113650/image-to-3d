"""T1: the hero image alone, projected; what it can't see, by mirror where the shape is mirror-symmetric, then by
the nearest seen colour.

AI images of one object disagree, so only one of them is trusted for colour: the hero (the front image a
multi-view model is fed, or the only image). Its camera is fitted to its own cut-out alone. A texel the hero
doesn't see takes the colour of its mirror image across the object's left-right plane (x = centre), or, if
`front_back`, its front-back plane, but only where the mirror point lies on the surface (the shape is symmetric
there) and the hero sees that point. The rest is filled from the nearest seen texel in 3-D.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.spatial import cKDTree

from .. import texture as TX
from . import TexInput


def mirror_fill(inp: TexInput, col: np.ndarray, w: np.ndarray, axes=(0,), tol: float = 0.01,
                min_w: float = 0.05):
    """Copy colour onto unseen texels from their mirror images (axes: 0 = left-right, 2 = front-back).
    Returns colour, weight (mirrored texels get half their source's weight) and the share of texels filled."""
    a = inp.atlas
    V = np.asarray(inp.V)
    lo, hi = V.min(0), V.max(0)
    c = (lo + hi) / 2
    diag = float(np.linalg.norm(hi - lo))
    col, w = col.copy(), w.copy()
    all_tree = cKDTree(a.pos)
    filled = 0
    for ax in axes:
        seen = w > min_w
        todo = np.nonzero(~seen)[0]
        if not len(todo) or not seen.any():
            continue
        src = np.nonzero(seen)[0]
        p = a.pos[todo].copy()
        p[:, ax] = 2 * c[ax] - p[:, ax]
        # Only a match within tol counts, so bound the search: an unbounded nearest-neighbour query from a point
        # far off the surface (an asymmetric shape) visits most of a multi-million-texel tree and took minutes.
        r = tol * diag
        d_any, _ = all_tree.query(p, workers=-1, distance_upper_bound=r)
        d_src, j = cKDTree(a.pos[src]).query(p, workers=-1, distance_upper_bound=r)
        j = np.minimum(j, len(src) - 1)  # misses come back as len(src); `same` drops them
        nm = a.nrm[todo].copy()
        nm[:, ax] = -nm[:, ax]
        same = (d_any < r) & (d_src < r) & ((nm * a.nrm[src[j]]).sum(1) > 0.7)
        k = todo[same]
        col[k] = col[src[j[same]]]
        w[k] = 0.5 * w[src[j[same]]]
        filled += len(k)
    return col, w, filled / max(a.n, 1)


def hero_only(inp: TexInput, front_back: bool = False, edge_px: float = 6.0, power: float = 3.0,
              min_cos: float = 0.0, nrm_power: float = 0.0):
    """Returns linear colour (n, 3), weight (n,), info. `min_cos`: texels the hero sees at a grazing angle (cos
    below it) count as unseen and are filled instead. `nrm_power`: see texture.fill_unseen."""
    t0 = time.perf_counter()
    cam = inp.camera([inp.hero])[inp.hero]
    t_fit = time.perf_counter() - t0
    a = inp.atlas
    col, w = TX.view_samples(a, cam, inp.views[inp.hero], inp.V, inp.tris, edge_px, power)
    if min_cos > 0:
        w = np.where((a.nrm * cam.towards(a.pos)).sum(1) < min_cos, 0.0, w).astype(np.float32)
    seen0 = float((w > 1e-3).mean())
    col, w, mir = mirror_fill(inp, col, w, axes=(0, 2) if front_back else (0,))
    seen = w > 1e-3
    col = TX.fill_unseen(a, col, seen, nrm_power=nrm_power)
    info = {"fit_s": round(t_fit, 1), "hero_iou": round(cam.iou, 3), "seen_pct": round(100 * seen0, 1),
            "mirror_pct": round(100 * mir, 1)}
    return col, w, info
