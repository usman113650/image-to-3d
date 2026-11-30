"""Shape score of a generated mesh against the ground truth.

Generators work in their own normalised space: unknown scale, centre and facing. The app sets the real
size afterwards from the user's size hint, so the score must not punish scale or pose. We therefore:

1. sample points on both surfaces (area-weighted),
2. try all 24 axis-aligned rotations of the generated mesh (generators disagree on up/front axes),
   each combined with 24 turns of 15 degrees about the GT up axis (+Y), scale each so its bounding
   box best matches GT, and centre it,
3. refine the best few with ICP (rotation + translation + one uniform scale),
4. report symmetric Chamfer distance and F-score, both relative to the GT bounding-box diagonal.

  python scripts/bakeoff/score.py <generated.glb> <gt.glb>

`transform` is the 4x4 similarity that puts the generated mesh onto the GT (used for the side-by-side renders).

Numbers: chamfer_pct (mean of both directions, % of GT diagonal, lower is better),
fscore_1 / fscore_2 (share of points within 1 % / 2 % of the diagonal both ways, higher is better).
"""
from __future__ import annotations

import itertools
import json
import sys

import numpy as np
import trimesh
from scipy.spatial import cKDTree

N_POINTS = 30000
SEED = 0


def load_mesh(path: str) -> trimesh.Trimesh:
    m = trimesh.load(path, force="mesh", process=False)
    if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
        raise ValueError(f"no triangles in {path}")
    return m


def sample(m: trimesh.Trimesh, n: int = N_POINTS) -> np.ndarray:
    pts, _ = trimesh.sample.sample_surface(m, n, seed=SEED)
    return np.asarray(pts, dtype=np.float64)


def cube_rotations() -> list[np.ndarray]:
    """The 24 proper rotations that map axes onto axes."""
    rots = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            r = np.zeros((3, 3))
            for i, (p, s) in enumerate(zip(perm, signs)):
                r[i, p] = s
            if np.linalg.det(r) > 0:
                rots.append(r)
    return rots


def bbox(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = p.min(0), p.max(0)
    return (lo + hi) / 2, hi - lo


def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Similarity transform (s, R, t) minimising |s R src + t - dst|."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    u, d, vt = np.linalg.svd(cov)
    e = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        e[2, 2] = -1
    r = u @ e @ vt
    var_s = (xs ** 2).sum() / len(src)
    s = float(np.trace(np.diag(d) @ e) / var_s)
    t = mu_d - s * r @ mu_s
    return s, r, t


def chamfer(a: np.ndarray, b: np.ndarray, tb: cKDTree | None = None) -> tuple[float, np.ndarray, np.ndarray]:
    tb = tb or cKDTree(b)
    d_ab, _ = tb.query(a, workers=-1)
    d_ba, _ = cKDTree(a).query(b, workers=-1)
    return float((d_ab.mean() + d_ba.mean()) / 2), d_ab, d_ba


def icp(src: np.ndarray, dst: np.ndarray, tree: cKDTree, iters: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric ICP with uniform scale; returns the moved src and the 4x4 similarity that moved it."""
    cur = src.copy()
    total = np.eye(4)
    for _ in range(iters):
        _, i_ab = tree.query(cur, workers=-1)
        tsrc = cKDTree(cur)
        _, i_ba = tsrc.query(dst, workers=-1)
        a = np.vstack([cur, cur[i_ba]])
        b = np.vstack([dst[i_ab], dst])
        s, r, t = umeyama(a, b)
        nxt = s * cur @ r.T + t
        step = np.eye(4)
        step[:3, :3], step[:3, 3] = s * r, t
        total = step @ total
        moved = np.abs(nxt - cur).max()
        cur = nxt
        if moved < 1e-7:
            break
    return cur, total


def score(gen_path: str, gt_path: str, keep_top: int = 6) -> dict:
    gt = sample(load_mesh(gt_path))
    gen = sample(load_mesh(gen_path))
    tree = cKDTree(gt)
    c_gt, e_gt = bbox(gt)
    diag = float(np.linalg.norm(e_gt))

    coarse = []
    sub = gen[:: max(1, len(gen) // 3000)]
    gt_sub = gt[:: max(1, len(gt) // 3000)]
    sub_tree = cKDTree(gt_sub)
    for r0 in cube_rotations():
      for yaw in range(0, 360, 15):
        a = np.radians(yaw)
        ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        r = ry @ r0
        p = sub @ r.T
        c, e = bbox(p)
        s = float(np.exp(np.mean(np.log(np.maximum(e_gt, 1e-9) / np.maximum(e, 1e-9)))))
        p = (p - c) * s + c_gt
        d = float(sub_tree.query(p, workers=-1)[0].mean() + cKDTree(p).query(gt_sub, workers=-1)[0].mean())
        coarse.append((d, r, s, c))
    coarse.sort(key=lambda x: x[0])

    best = None
    for _, r, s, c in coarse[:keep_top]:
        init = np.eye(4)
        init[:3, :3], init[:3, 3] = s * r, c_gt - s * c  # c is the centre after rotating
        p = gen @ init[:3, :3].T + init[:3, 3]
        p, m = icp(p, gt, tree)
        d, d_ab, d_ba = chamfer(p, gt, tree)
        if best is None or d < best[0]:
            best = (d, d_ab, d_ba, m @ init)
    d, d_ab, d_ba, transform = best

    def fscore(tau: float) -> float:
        prec = float((d_ab < tau).mean())
        rec = float((d_ba < tau).mean())
        return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)

    return {
        "chamfer_pct": round(100 * d / diag, 3),
        "fscore_1": round(fscore(0.01 * diag), 4),
        "fscore_2": round(fscore(0.02 * diag), 4),
        "gt_diag_m": round(diag, 4),
        "transform": transform.round(6).tolist(),
    }


if __name__ == "__main__":
    print(json.dumps(score(sys.argv[1], sys.argv[2]), indent=1))
