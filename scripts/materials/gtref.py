"""Ground truth for the materials stage: the regression objects' own textures (Poly Haven, CC0), looked up at
the texels of our generated asset.

The generated shape is not the true shape, so each texel's surface point is moved onto the true mesh by a
similarity fit (bounding box, then ICP with one scale), and takes the true base colour, roughness and metal of
the nearest point there. Texels further than 2 % of the size from the true surface get no answer (the
generator made something that isn't there).

Needs datasets/regression/raw/ (scripts/regression/fetch.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
REG = REPO / "datasets" / "regression"
sys.path.insert(0, str(REPO / "scripts" / "bakeoff"))
from score import icp  # noqa: E402


def _tex(img, uv, default):
    if img is None:
        return np.broadcast_to(np.asarray(default, np.float32), (len(uv), len(default))).copy()
    a = np.asarray(img.convert("RGB"), np.float32) / 255
    h, w = a.shape[:2]
    x = np.mod(uv[:, 0], 1.0) * w
    y = np.mod(1 - np.mod(uv[:, 1], 1.0), 1.0) * h
    return a[np.clip(y.astype(int), 0, h - 1), np.clip(x.astype(int), 0, w - 1)]


def gt_samples(asset: str, n: int = 1_500_000, seed: int = 0):
    """Points on the true surface (engine frame: +Y up, front +Z, on the floor, centred) with their base colour
    (sRGB 0-1), roughness and metal."""
    src = json.loads((REG / "sources.json").read_text())
    obj = next(o for o in src["objects"] if o["id"] == asset)
    yaw = np.radians(obj.get("front_yaw_deg", 0))
    gltf = next((REG / "raw" / asset).glob("*.gltf"))
    meshes = trimesh.load(str(gltf)).dump(concatenate=False)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    areas = np.array([m.area for m in meshes])
    P, COL, RO, ME = [], [], [], []
    rng = np.random.default_rng(seed)
    for m, a in zip(meshes, areas):
        k = max(1000, int(n * a / areas.sum()))
        pts, fi = trimesh.sample.sample_surface(m, k, seed=int(rng.integers(1 << 30)))
        b = trimesh.triangles.points_to_barycentric(m.triangles[fi], pts)
        mat = m.visual.material
        uv = (b[:, :, None] * m.visual.uv[m.faces[fi]]).sum(1)
        bc = _tex(getattr(mat, "baseColorTexture", None), uv, [1, 1, 1])
        f = getattr(mat, "baseColorFactor", None)
        if f is not None:
            bc = bc * (np.asarray(f[:3], np.float32) / (255 if np.max(f) > 1 else 1))
        mr = _tex(getattr(mat, "metallicRoughnessTexture", None), uv, [0, 1, 1])
        rf = getattr(mat, "roughnessFactor", None)
        mf = getattr(mat, "metallicFactor", None)
        RO.append(mr[:, 1] * (1.0 if rf is None else rf))
        ME.append(mr[:, 2] * (1.0 if mf is None else mf))
        P.append(pts @ R.T)
        COL.append(bc)
    P = np.concatenate(P)
    lo, hi = P.min(0), P.max(0)
    P = P - np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
    return P, np.concatenate(COL), np.concatenate(RO), np.concatenate(ME)


def align(V: np.ndarray, P: np.ndarray) -> np.ndarray:
    """4x4 similarity that puts the generated vertices V onto the true surface points P."""
    lo, hi = V.min(0), V.max(0)
    glo, ghi = P.min(0), P.max(0)
    s = float(np.exp(np.mean(np.log((ghi - glo) / np.maximum(hi - lo, 1e-9)))))
    init = np.eye(4)
    init[:3, :3] = s * np.eye(3)
    init[:3, 3] = (glo + ghi) / 2 - s * (lo + hi) / 2
    sub = P[:: max(1, len(P) // 60000)]
    src = V @ init[:3, :3].T + init[:3, 3]
    src = src[:: max(1, len(src) // 30000)]
    _, m = icp(src, sub, cKDTree(sub))
    return m @ init


class GT:
    def __init__(self, asset: str, V: np.ndarray):
        self.P, self.col, self.rough, self.metal = gt_samples(asset)
        self.T = align(V, self.P)
        self.tree = cKDTree(self.P)
        self.diag = float(np.linalg.norm(self.P.max(0) - self.P.min(0)))
        # where the true colour is flat around a point (not at a colour edge), a small shape error can't change
        # the answer; scores on those points measure the colour, not the generator's shape error
        r = 0.01 * self.diag
        sub = np.arange(0, len(self.P), max(1, len(self.P) // 60000))
        ts = cKDTree(self.P[sub])
        groups = ts.query_ball_point(self.P[sub], r, workers=-1)
        csub = self.col[sub]
        flat_sub = np.array([csub[g].std(0).max() < 0.04 for g in groups])
        self.flat = flat_sub[ts.query(self.P, workers=-1)[1]]

    def lookup(self, X: np.ndarray):
        Y = X @ self.T[:3, :3].T + self.T[:3, 3]
        d, i = self.tree.query(Y, workers=-1)
        ok = d < 0.02 * self.diag
        return ok, self.flat[i] & ok, self.col[i], self.rough[i], self.metal[i]
