"""Colour from the input photos onto the UV atlas: projection, blending, fill, gutters, de-lighting.

Everything works on the texels of the atlas: each covered texel gets its 3-D point and normal on the quad
mesh (the bake's triangles, rasterized in UV space), each photo is asked what colour it sees there, and the
answers are blended. All maths is in linear light; textures are written as sRGB.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .project import Camera
from .raster import rasterize


def srgb_to_linear(c):
    c = np.asarray(c, np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, np.float32), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def bilinear(img: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Sample img (H, W, C) at pixel coordinates xy (N, 2), pixel centres at +0.5, clamped at the border."""
    h, w = img.shape[:2]
    x = np.clip(xy[:, 0] - 0.5, 0, w - 1)
    y = np.clip(xy[:, 1] - 0.5, 0, h - 1)
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    im = img.reshape(h, w, -1)
    out = (im[y0, x0] * (1 - fx) * (1 - fy) + im[y0, x1] * fx * (1 - fy)
           + im[y1, x0] * (1 - fx) * fy + im[y1, x1] * fx * fy)
    return out


class Atlas:
    """The covered texels of a res x res atlas, with their surface point and smooth normal."""

    def __init__(self, V, tris, corner_uv, normals, res: int):
        self.res = res
        uvc = np.asarray(corner_uv, np.float64).reshape(-1, 2)
        xy = np.stack([uvc[:, 0] * res, (1 - uvc[:, 1]) * res], 1)
        T = len(tris)
        tid, bary, _ = rasterize(xy, np.arange(3 * T).reshape(T, 3), res, res)
        self.mask = tid >= 0
        t = tid[self.mask]
        b = bary[self.mask].astype(np.float64)
        tri_v = np.asarray(tris)[t]
        self.pos = (b[:, :, None] * np.asarray(V)[tri_v]).sum(1)
        n = (b[:, :, None] * np.asarray(normals)[tri_v]).sum(1)
        self.nrm = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        self.n = int(self.mask.sum())

    def image(self, values, fill=0.0) -> np.ndarray:
        v = np.asarray(values)
        out = np.full((self.res, self.res) + v.shape[1:], fill, v.dtype)
        out[self.mask] = v
        return out


def view_samples(atlas: Atlas, cam: Camera, rgba: np.ndarray, V, tris, edge_px: float = 6.0, power: float = 3.0):
    """What one photo says about each texel: linear colour (n, 3) and a weight (n,) that is 0 where the photo
    can't see the texel (behind something, outside the cut-out, facing away) and grows as the surface faces
    the camera and lies further inside the cut-out (edges of a mask carry background colour)."""
    h, w = rgba.shape[:2]
    xy, depth = cam.project(V)
    _, _, zbuf = rasterize(xy, tris, w, h, depth)
    p, d = cam.project(atlas.pos)
    inside = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
    pi = np.clip(p.astype(np.int64), 0, [w - 1, h - 1])
    z = zbuf[pi[:, 1], pi[:, 0]]
    tol = max(0.01 * cam.radius, 3.0 / cam.s)
    visible = inside & (d <= z + tol)
    alpha = rgba[..., 3] > 0.5
    edge = ndimage.distance_transform_edt(alpha)
    e = bilinear(edge[..., None].astype(np.float32), p)[:, 0]
    feather = np.clip((e - 1.0) / edge_px, 0, 1)
    cos = (atlas.nrm * cam.towards(atlas.pos)).sum(1)
    wgt = visible * feather * np.clip(cos, 0, 1) ** power
    wgt[cos < 0.08] = 0
    col = srgb_to_linear(bilinear(rgba[..., :3], p))
    return col.astype(np.float32), wgt.astype(np.float32)


def blend(cols: list[np.ndarray], wgts: list[np.ndarray], level: bool = True, spec_k: float = 0.0):
    """Weighted blend of the views. `level`: match each view's exposure to the others on texels they share
    (photos taken with auto exposure differ). `spec_k`: down-weight a view where it is much brighter than the
    darkest view that sees the texel well (a highlight that moves with the camera is not the surface colour).
    Returns colour (n, 3), total weight (n,), gains per view."""
    C, W = np.stack(cols), np.stack(wgts)  # (k, n, 3), (k, n)
    k = len(cols)
    gains = np.ones((k, 3), np.float32)
    if level and k > 1:
        # one brightness gain per photo (not per channel: dark, saturated colours make per-channel ratios
        # noisy), least squares on the texels it shares with the others, kept within +-25 %
        Y = np.array([0.2126, 0.7152, 0.0722], np.float32)
        L = C @ Y
        for _ in range(3):
            Lg = L * gains[:, :1]
            tot = W.sum(0)
            ref = (Lg * W).sum(0) / np.maximum(tot, 1e-9)
            for i in range(k):
                share = (W[i] > 0.2) & (tot - W[i] > 0.2)
                if share.sum() < 500:
                    continue
                a, b = Lg[i][share], ref[share]
                gains[i] *= float(np.clip((a * b).sum() / max((a * a).sum(), 1e-9), 0.8, 1.25))
            gains /= float(np.exp(np.log(gains[:, 0]).mean()))
    C = C * gains[:, None]
    if spec_k > 0 and k > 1:
        L = C @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        good = W > 0.25 * W.max(0, keepdims=True)
        Lmin = np.where(good, L, np.inf).min(0)
        excess = np.maximum(L - 1.15 * Lmin - 0.01, 0) / np.maximum(Lmin, 0.02)
        W = W * np.exp(-spec_k * excess)
    tot = W.sum(0)
    col = (C * W[..., None]).sum(0) / np.maximum(tot, 1e-9)[:, None]
    return col, tot, gains


def fill_unseen(atlas: Atlas, col: np.ndarray, seen: np.ndarray, k: int = 8, nrm_power: float = 0.0) -> np.ndarray:
    """Texels no photo saw (the underside, deep cavities) take the colour of the nearest seen surface in 3-D,
    averaged over a few neighbours so the fill isn't speckled. `nrm_power` > 0: neighbours whose surface faces
    the same way count more (weight x max(n.n', 0.05)^p over 4k candidates), so a fill doesn't carry a face's
    colour round a sharp edge onto the side next to it."""
    if seen.all() or not seen.any():
        return col
    out = col.copy()
    src = np.nonzero(seen)[0]
    src = src[:: max(1, len(src) // 200_000)]  # plenty for a fill; far queries into a huge tree are slow
    tree = cKDTree(atlas.pos[src])
    kk = min(k * 4 if nrm_power > 0 else k, len(src))
    d, i = tree.query(atlas.pos[~seen], k=kk, workers=-1)
    if i.ndim == 1:
        i, d = i[:, None], d[:, None]
    w = 1.0 / np.maximum(d, 1e-6)
    if nrm_power > 0:
        dots = np.einsum("nkc,nc->nk", atlas.nrm[src][i], atlas.nrm[~seen])
        w = w * np.clip(dots, 0.05, 1.0) ** nrm_power
    out[~seen] = (col[src][i] * w[..., None]).sum(1) / w.sum(1, keepdims=True)
    return out


def dilate(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fill every texel outside the charts with the nearest chart texel, so mip-maps and filtering don't pull
    the empty background into the seams."""
    if mask.all():
        return img
    _, (iy, ix) = ndimage.distance_transform_edt(~mask, return_indices=True)
    return img[iy, ix]


def sh_basis(n: np.ndarray) -> np.ndarray:
    """Real spherical harmonics up to order 2 (9 terms) of unit normals."""
    x, y, z = n[:, 0], n[:, 1], n[:, 2]
    return np.stack([np.ones_like(x), y, z, x, x * y, y * z, 3 * z * z - 1, x * z, x * x - y * y], 1)


def delight(col: np.ndarray, nrm: np.ndarray, ao: np.ndarray, w: np.ndarray, ao_strength: float = 1.0,
            order: int = 2, iters: int = 8, min_light: float = 0.35, peak_seen: bool = False,
            ref_q: float | None = None):
    """Take the light baked into the photos out of the colour. Model: colour = albedo x light(normal) x AO.
    light(normal) is smooth (order-2 spherical harmonics, one set for all channels: the light's tint can't be
    told from the surface's) and is fitted to log-brightness with a robust fit, so that patches of a different
    colour count as outliers rather than as light. The light is scaled so its brightest direction is 1:
    the albedo is the colour the surface shows when fully lit. `peak_seen`: take that brightest direction among
    the normals the photos saw (weight > 0), not the whole sphere: with one or few images the fitted light is
    extrapolated to directions nobody saw, and a peak there brightens every colour.
    `ref_q`: scale the light instead so its ref_q-th percentile over the well-seen texels is 1. With the peak,
    every texel lit less than the brightest one is brightened, which over-brightens objects whose pictures are
    already bright (AI views: alarm clock 0.17 -> 0.29 colour error); the 90th percentile keeps most of the gain
    where the pictures are dark (R3 lab: AI 4 views 0.126 -> 0.124, regression photos 0.109 -> 0.108)."""
    L = np.log(np.maximum(col @ np.array([0.2126, 0.7152, 0.0722], np.float32), 1e-4))
    aoc = np.clip(ao, 0.05, 1.0)
    A = sh_basis(nrm)[:, : (order + 1) ** 2]
    y = L - ao_strength * np.log(aoc)
    ww = w.astype(np.float64).copy()
    coef = np.zeros(A.shape[1])
    for _ in range(iters):
        sw = np.sqrt(ww)
        coef = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
        r = y - A @ coef
        s = 1.4826 * np.median(np.abs(r[ww > 0])) + 1e-6
        ww = w * (1.0 / np.maximum(1.0, np.abs(r) / (1.5 * s)))  # Huber
    # brightest direction on the sphere
    if peak_seen and (w > 0).any():
        g = nrm[w > 0.1 * float(w.max())]
    else:
        g = np.random.default_rng(0).normal(size=(4000, 3))
        g /= np.linalg.norm(g, axis=1, keepdims=True)
    peak = float((sh_basis(g)[:, : (order + 1) ** 2] @ coef).max())
    light = np.exp(A @ coef - peak) * aoc ** ao_strength
    light = np.maximum(light, min_light)  # never brighten a texel more than 1/min_light times
    if ref_q is not None:
        s_ = w > 0.1
        k = float(np.percentile(light[s_] if s_.any() else light, ref_q))
        light = np.maximum(light / k, min_light)
    alb = col / light[:, None]
    return alb, light, coef


def render_texture(cam: Camera, V, tris, corner_uv, tex: np.ndarray, size: int, src_size: int):
    """Unlit render of the textured mesh as the photo's camera sees it, at `size` px (the camera was fitted on
    images `src_size` px wide). Returns colour (size, size, C) and the mask of covered pixels."""
    k = size / src_size
    xy, depth = cam.project(V, scale=k)
    tid, bary, _ = rasterize(xy, tris, size, size, depth)
    m = tid >= 0
    T = len(tris)
    uvc = np.asarray(corner_uv, np.float64).reshape(T, 3, 2)
    uv = (bary[m][:, :, None] * uvc[tid[m]]).sum(1)
    res = tex.shape[0]
    pix = np.stack([uv[:, 0] * res, (1 - uv[:, 1]) * res], 1)
    out = np.zeros((size, size, tex.shape[2]), np.float32)
    out[m] = bilinear(tex.astype(np.float32), pix)
    return out, m
