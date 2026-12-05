"""A small triangle rasterizer in numpy: which triangle covers each pixel, where inside it, and how deep.

Used by the materials stage for three jobs: the silhouette of the mesh seen by a camera (camera fitting),
the depth buffer of a view (what each photo can see), and the surface point under each texel of the UV
atlas (rasterizing the triangles in UV space). No GPU and no Blender, so it runs anywhere and is testable.

Pixel (i, j) is row i, column j; its centre is at x = j + 0.5, y = i + 0.5. A pixel belongs to a triangle
when its centre is inside it (edges included), so neighbouring triangles leave no gaps.
"""
from __future__ import annotations

import numpy as np

CHUNK = 4_000_000  # candidate pixels handled at once


def rasterize(xy: np.ndarray, tris: np.ndarray, width: int, height: int, depth: np.ndarray | None = None):
    """xy: (N, 2) vertex positions in pixels; tris: (T, 3) vertex indices; depth: (N,) or None.

    Returns (tri_id, bary, z): tri_id (H, W) int32, -1 where nothing is drawn; bary (H, W, 3) float32,
    the barycentric weights of the pixel centre in that triangle; z (H, W) float32, the interpolated depth
    (inf where empty). With `depth`, the nearest triangle wins. Without it, any covering triangle may win
    (meant for UV layouts, where triangles don't overlap)."""
    xy = np.asarray(xy, np.float64)
    tris = np.asarray(tris, np.int64)
    P = xy[tris]  # (T, 3, 2)
    x0 = np.maximum(np.ceil(P[..., 0].min(1) - 0.5), 0).astype(np.int64)
    x1 = np.minimum(np.floor(P[..., 0].max(1) - 0.5), width - 1).astype(np.int64)
    y0 = np.maximum(np.ceil(P[..., 1].min(1) - 0.5), 0).astype(np.int64)
    y1 = np.minimum(np.floor(P[..., 1].max(1) - 0.5), height - 1).astype(np.int64)
    w, h = x1 - x0 + 1, y1 - y0 + 1
    e1, e2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    ok = (w > 0) & (h > 0) & (np.abs(area) > 1e-12)
    side = np.maximum(w, h)
    k_of = np.where(ok, 1 << np.ceil(np.log2(np.maximum(side, 1))).astype(np.int64), 0)

    pix_all, tid_all, bary_all, z_all = [], [], [], []
    dz = None if depth is None else np.asarray(depth, np.float64)[tris]  # (T, 3)
    for k in np.unique(k_of[ok]):
        ids = np.nonzero(k_of == k)[0]
        per = max(1, CHUNK // int(k * k))
        oy, ox = np.mgrid[0:k, 0:k]
        oy, ox = oy.ravel(), ox.ravel()
        for s in range(0, len(ids), per):
            t = ids[s:s + per]
            px = x0[t, None] + ox[None]
            py = y0[t, None] + oy[None]
            valid = (px <= x1[t, None]) & (py <= y1[t, None])
            cx, cy = px + 0.5, py + 0.5
            ax, ay = P[t, 0, 0][:, None], P[t, 0, 1][:, None]
            dx, dy = cx - ax, cy - ay
            inv = 1.0 / area[t][:, None]
            b1 = (dx * e2[t, 1][:, None] - dy * e2[t, 0][:, None]) * inv
            b2 = (e1[t, 0][:, None] * dy - e1[t, 1][:, None] * dx) * inv
            b0 = 1.0 - b1 - b2
            eps = -1e-9
            inside = valid & (b0 >= eps) & (b1 >= eps) & (b2 >= eps)
            r, c = np.nonzero(inside)
            if not len(r):
                continue
            tt = t[r]
            bb = np.stack([b0[r, c], b1[r, c], b2[r, c]], 1)
            pix_all.append(py[r, c] * width + px[r, c])
            tid_all.append(tt)
            bary_all.append(bb.astype(np.float32))
            if dz is not None:
                z_all.append((bb * dz[tt]).sum(1))
    tri_id = np.full(height * width, -1, np.int32)
    bary = np.zeros((height * width, 3), np.float32)
    z = np.full(height * width, np.inf, np.float32)
    if pix_all:
        pix = np.concatenate(pix_all)
        tid = np.concatenate(tid_all)
        bar = np.concatenate(bary_all)
        if dz is not None:
            zz = np.concatenate(z_all)
            order = np.lexsort((zz, pix))
            pix, tid, bar, zz = pix[order], tid[order], bar[order], zz[order]
            first = np.ones(len(pix), bool)
            first[1:] = pix[1:] != pix[:-1]
            pix, tid, bar, zz = pix[first], tid[first], bar[first], zz[first]
            z[pix] = zz
        tri_id[pix] = tid
        bary[pix] = bar
    return tri_id.reshape(height, width), bary.reshape(height, width, 3), z.reshape(height, width)


def silhouette(xy: np.ndarray, polys, width: int, height: int) -> np.ndarray:
    """Fast filled silhouette (bool (H, W)) of polygons given as vertex-index lists (or an (F, k) array),
    drawn with PIL. xy are in PIL's convention (pixel centres at integer coordinates)."""
    from PIL import Image, ImageDraw

    im = Image.new("1", (width, height), 0)
    d = ImageDraw.Draw(im)
    groups = polys if isinstance(polys, dict) else group_polys(polys)
    draw = getattr(d, "draw", None)
    for arr in groups.values():
        flat = xy[arr].reshape(len(arr), -1).tolist()
        if draw is not None and hasattr(draw, "draw_polygon"):
            # Pillow's own C call, without ImageDraw.polygon's per-call colour lookup: the same pixels, ~2x faster
            # (camera fitting draws millions of polygons)
            for q in flat:
                draw.draw_polygon(q, 1, 1)
        else:
            for q in flat:
                d.polygon(q, fill=1)
    return np.asarray(im, bool)


def group_polys(polys) -> dict[int, np.ndarray]:
    """Polygons grouped by corner count as index arrays, for `silhouette`."""
    if isinstance(polys, np.ndarray):
        return {polys.shape[1]: polys}
    out: dict[int, list] = {}
    for p in polys:
        out.setdefault(len(p), []).append(p)
    return {k: np.asarray(v, np.int64) for k, v in out.items()}
