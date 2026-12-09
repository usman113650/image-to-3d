"""Material regions on the texture: colour clusters, so roughness and metal can differ per part (a metal hammer
head on a wooden handle) instead of one value for the whole object.

regions()    k-means on the base colour (CIE Lab) of the texels, near-equal clusters merged, tiny ones folded
             into their nearest, then each texel takes the majority label of its 3-D neighbours (colour noise
             and texture detail don't split a part).
guess_orm()  one preset per region from its colour (see PRESETS in stages/materials.py), or the job's own
             preset / per-region choices when the user gave them.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

PALETTE = [(0.90, 0.30, 0.25), (0.25, 0.55, 0.90), (0.95, 0.75, 0.20), (0.35, 0.75, 0.40), (0.65, 0.40, 0.80),
           (0.95, 0.55, 0.75), (0.40, 0.80, 0.80), (0.55, 0.55, 0.55)]


def srgb_to_lab(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0, 1)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = lin @ M.T / np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def _kmeans(X: np.ndarray, k: int, iters: int = 20, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), 1)]
    for _ in range(1, k):  # k-means++ seeding
        d = ((X[:, None] - C[None]) ** 2).sum(-1).min(1)
        if d.sum() <= 1e-9:  # every point already on a centre (one flat colour)
            break
        C = np.vstack([C, X[rng.choice(len(X), 1, p=d / d.sum())]])
    for _ in range(iters):
        lab = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        C = np.array([X[lab == i].mean(0) if (lab == i).any() else C[i] for i in range(len(C))])
    return C


def regions(base: np.ndarray, pos: np.ndarray, seen: np.ndarray | None = None, k: int = 6, merge_de: float = 14.0,
            min_share: float = 0.03, smooth_k: int = 24) -> tuple[np.ndarray, list[dict]]:
    """base: (n, 3) sRGB 0-1 per texel; pos: (n, 3). Returns a label per texel and, per region, its share and
    mean colour."""
    L = srgb_to_lab(base)
    src = np.nonzero(seen)[0] if seen is not None and seen.sum() > 1000 else np.arange(len(base))
    sub = src[:: max(1, len(src) // 20000)]
    C = _kmeans(L[sub], min(k, len(sub)))
    while len(C) > 1:  # merge the closest pair while it is within merge_de
        D = np.sqrt(((C[:, None] - C[None]) ** 2).sum(-1)) + np.eye(len(C)) * 1e9
        i, j = np.unravel_index(D.argmin(), D.shape)
        if D[i, j] > merge_de:
            break
        C = np.vstack([np.delete(C, [i, j], 0), (C[i] + C[j]) / 2])
    lab = ((L[:, None] - C[None]) ** 2).sum(-1).argmin(1)
    share = np.bincount(lab, minlength=len(C)) / len(lab)
    keep = share >= min_share
    if not keep.all() and keep.any():
        C = C[keep]
        lab = ((L[:, None] - C[None]) ** 2).sum(-1).argmin(1)
    # majority of the 3-D neighbours, so speckles of texture detail join the part around them
    tree = cKDTree(pos)
    s = np.arange(0, len(pos), max(1, len(pos) // 200000))
    _, nb = tree.query(pos, k=min(smooth_k, len(s)), workers=-1) if len(s) == len(pos) else \
        cKDTree(pos[s]).query(pos, k=min(smooth_k, len(s)), workers=-1)
    votes = lab[s][nb] if len(s) != len(pos) else lab[nb]
    cnt = np.stack([(votes == i).sum(1) for i in range(len(C))], 1)
    lab = cnt.argmax(1)
    info = []
    for i in range(len(C)):
        m = lab == i
        info.append({"share": round(float(m.mean()), 3),
                     "rgb": [round(float(x), 3) for x in (base[m].mean(0) if m.any() else np.zeros(3))]})
    return lab, info


def features(base: np.ndarray, lit: np.ndarray, lab: np.ndarray, i: int) -> dict:
    m = lab == i
    b, li = base[m], lit[m]
    mx, mn = b.max(1), b.min(1)
    sat = np.where(mx > 1e-3, (mx - mn) / np.maximum(mx, 1e-3), 0)
    Y = b @ [0.2126, 0.7152, 0.0722]
    Yl = li @ [0.2126, 0.7152, 0.0722]
    return {"sat": round(float(np.median(sat)), 3), "val": round(float(np.median(mx)), 3),
            "y_std": round(float(Y.std()), 3), "lit_std": round(float(Yl.std()), 3),
            "lit_p95_p50": round(float(np.percentile(Yl, 95) / max(np.percentile(Yl, 50), 1e-3)), 2),
            "hue": round(float(_hue(b.mean(0))), 0)}


def _hue(c) -> float:
    r, g, b = c
    mx, mn = max(c), min(c)
    if mx - mn < 1e-6:
        return 0.0
    if mx == r:
        h = (g - b) / (mx - mn) % 6
    elif mx == g:
        h = (b - r) / (mx - mn) + 2
    else:
        h = (r - g) / (mx - mn) + 4
    return 60 * h


def guess_orm(base, lit, lab, info, nrm, default=(0.5, 0.0)):
    """Roughness and metal per texel; per region the features and the guess."""
    rough = np.full(len(lab), default[0], np.float32)
    metal = np.full(len(lab), default[1], np.float32)
    out = []
    for i in range(len(info)):
        f = features(base, lit, lab, i)
        out.append({**info[i], **f, "preset": None})
    return rough, metal, out
