"""Pack UV charts into the 0-1 square. Numpy + scipy + Pillow, outside Blender.

Blender's packer filled 50-60 % of the square on the regression charts. This one rasterises the charts and
places them greedily, biggest first, each at the spot (and in the turn: four turns of its tightest bounding
rectangle) that keeps the used area most compact. Overlap tests are one FFT correlation per chart and
turn. The scale is the largest that fits, found by trying decreasing coverages.

  pack(charts, uv, margin_px, res) -> (new uv, info)

`charts` is a chart id per UV corner; `uv` is (corners, 2), already at one texel density for every chart
(Blender's average_islands_scale). `margin_px` is the gap between charts, in pixels of a `res` texture.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw
from scipy import fft as sfft
from scipy.ndimage import maximum_filter

from . import resources


def _cross2(a, b) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _hull(p: np.ndarray) -> np.ndarray:
    p = np.unique(p.round(9), axis=0)
    if len(p) < 3:
        return p
    p = p[np.lexsort((p[:, 1], p[:, 0]))]

    def half(pts):
        h = []
        for q in pts:
            while len(h) >= 2 and _cross2(h[-1] - h[-2], q - h[-2]) <= 0:
                h.pop()
            h.append(q)
        return h

    lo, up = half(p), half(p[::-1])
    return np.asarray(lo[:-1] + up[:-1])


def _tight_angle(p: np.ndarray) -> float:
    """Rotation that gives the smallest-area bounding rectangle (it is aligned with a hull edge)."""
    h = _hull(p)
    if len(h) < 3:
        return 0.0
    best, ang = math.inf, 0.0
    for i in range(len(h)):
        e = h[(i + 1) % len(h)] - h[i]
        a = -math.atan2(e[1], e[0])
        c, s = math.cos(a), math.sin(a)
        r = h @ np.array([[c, s], [-s, c]])
        area = np.ptp(r[:, 0]) * np.ptp(r[:, 1])
        if area < best:
            best, ang = area, a
    return ang


def _rot(p, a):
    c, s = math.cos(a), math.sin(a)
    return p @ np.array([[c, s], [-s, c]])


class _Chart:
    def __init__(self, polys: list[np.ndarray]):
        self.polys = polys
        pts = np.concatenate(polys)
        self.area = sum(abs(0.5 * float((np.roll(q, 1, 0)[:, 0] * q[:, 1] - q[:, 0] * np.roll(q, 1, 0)[:, 1]).sum()))
                        for q in polys)
        a0 = _tight_angle(pts)
        self.turns = [a0 + k * math.pi / 2 for k in range(4)]

    def mask(self, turn: float, scale: float, pad: int):
        """Raster of the chart turned by `turn` at `scale` pixels per UV unit, grown by `pad` pixels; and the
        offset that maps the turned UVs into the mask."""
        rp = [_rot(q, turn) for q in self.polys]
        lo = np.concatenate(rp).min(0)
        size = np.ceil((np.concatenate(rp).max(0) - lo) * scale).astype(int) + 2 * pad + 2
        im = Image.new("L", (int(size[0]), int(size[1])), 0)
        dr = ImageDraw.Draw(im)
        off = pad + 1 - lo * scale
        for q in rp:
            pts = q * scale + off
            dr.polygon([tuple(x) for x in pts], fill=1, outline=1)
        m = np.asarray(im, np.float32)
        if pad:  # grow by pad pixels (a square neighbourhood); the mask has a pad + 1 empty border
            m = maximum_filter(m, size=2 * pad + 1, mode="constant")
        return m, off


class _Grid:
    """Correlations of one fixed image (the occupied grid) with many small masks, by FFT. The image's transform
    is made once and reused for every mask and turn; the FFT runs on several threads. Same numbers as
    scipy's fftconvolve(img, mask[::-1, ::-1], "valid"), up to rounding."""

    def __init__(self, img: np.ndarray, max_mask: int):
        self.h, self.w = img.shape
        self.shape = (sfft.next_fast_len(self.h + max_mask, True), sfft.next_fast_len(self.w + max_mask, True))
        self.F = sfft.rfft2(img, self.shape, workers=resources.threads())

    def valid(self, m: np.ndarray, workers: int | None = None) -> np.ndarray:
        mh, mw = m.shape
        w = workers or resources.threads()
        k = sfft.rfft2(m[::-1, ::-1], self.shape, workers=w)
        full = sfft.irfft2(self.F * k, self.shape, workers=w)
        return full[mh - 1:self.h, mw - 1:self.w]


DIRECT_TOUCH = 1_000_000  # spots x ring pixels below which the touch count is read directly (exact either way)
_POOL = None


def _pool():
    global _POOL
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor

        _POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="uvpack")
    return _POOL


def _place(charts: list[_Chart], scale: float, grid: int, pad: int):
    occ = np.zeros((grid, grid), np.float32)
    ext = np.zeros(2)  # used width, height
    out = []
    for ch in charts:
        best = None
        masks = [(t, *ch.mask(t, scale, pad)) for t in ch.turns]
        masks = [(t, m, off) for t, m, off in masks if m.shape[0] <= grid and m.shape[1] <= grid]
        if masks:
            big = max(max(m.shape) for _, m, _ in masks) + 2
            g_occ = _Grid(occ, big)
            wall = np.pad(occ, 1, constant_values=1)
            g_wall = None  # made only if a touch count is cheaper by FFT than by looking up the ring's pixels
            # the turns' overlap tests side by side: one 2-D FFT doesn't use more than one core (R5: 3.8 ms
            # with 1 or 8 workers), but four run at once in about half the time each
            hits = list(_pool().map(lambda tm: g_occ.valid(tm[1], workers=1) > 0.5, masks))
        for (t, m, off), hit in zip(masks, hits if masks else []):
            h, w = m.shape
            ys, xs = np.nonzero(~hit)
            if not len(ys):
                continue
            # keep the used area square and small: grow its larger side as little as possible; among those
            # spots, take the one that touches the most already-placed charts (and the edges of the square)
            grow = np.maximum(np.maximum(ext[0], xs + w), np.maximum(ext[1], ys + h))
            keep = grow == grow.min()
            ys, xs = ys[keep], xs[keep]
            ring = np.pad(m, 1)
            ring = (np.maximum.reduce([np.roll(ring, 1, 0), np.roll(ring, -1, 0), np.roll(ring, 1, 1),
                                       np.roll(ring, -1, 1)]) - ring).clip(0)
            # how many ring pixels are taken, at each spot: a count of pixels, whole numbers, so ties stay ties.
            # Few spots or a short ring (most small charts): read those pixels directly; else one FFT.
            ry, rx = np.nonzero(ring)
            if len(ys) * len(ry) <= DIRECT_TOUCH:
                touch = np.zeros(len(ys))
                for j in range(0, len(ry), 64):
                    touch += wall[ys[:, None] + ry[None, j:j + 64], xs[:, None] + rx[None, j:j + 64]].sum(1)
            else:
                if g_wall is None:
                    g_wall = _Grid(wall, big)
                touch = np.rint(g_wall.valid(ring)[ys, xs])
            cost = grow.min() * 1e6 - touch * 1e3 + ys * 1e-3 + xs * 1e-6
            i = int(np.argmin(cost))
            if best is None or cost[i] < best[0]:
                best = (cost[i], int(xs[i]), int(ys[i]), t, m, off)
        if best is None:
            return None
        _, x, y, t, m, off = best
        occ[y:y + m.shape[0], x:x + m.shape[1]] = np.maximum(occ[y:y + m.shape[0], x:x + m.shape[1]], m)
        ext = np.maximum(ext, [x + m.shape[1], y + m.shape[0]])
        out.append((x, y, t, off))
    return out


def _search(objs, order, total, grid, pad, start, step, halvings):
    """The largest coverage at which `_place` fits every chart in this order: (coverage, placements) or None."""
    cov, fail, placed = start, None, None
    while cov > 0.01:  # big steps down until everything fits, then halve the gap to the first miss: about
        # half the tries of small steps, for the same final precision (step / 2**halvings). Below 0.26 the
        # steps halve the coverage instead: a poor layout still beats no layout (the coverage gate flags it)
        placed = _place([objs[i] for i in order], math.sqrt(cov / total) * grid, grid, pad)
        if placed is not None:
            break
        fail, cov = cov, (cov - step if cov - step > 0.25 else cov / 2)
    else:
        return None
    ok = (cov, placed)
    for _ in range(halvings if fail else 0):
        mid = (ok[0] + fail) / 2
        got = _place([objs[i] for i in order], math.sqrt(mid / total) * grid, grid, pad)
        if got is None:
            fail = mid
        else:
            ok = (mid, got)
    return ok


def pack(charts: np.ndarray, uv: np.ndarray, faces_corners: list[np.ndarray], margin_px: float, res: int,
         grid: int = 512, start: float = 0.82, step: float = 0.08, halvings: int = 4) -> tuple[np.ndarray, dict]:
    """`faces_corners`: the corner ids of each polygon (polygons never span two charts)."""
    by_chart: dict[int, list[np.ndarray]] = {}
    for fc in faces_corners:
        by_chart.setdefault(int(charts[fc[0]]), []).append(fc)
    ids = list(by_chart)
    objs = [_Chart([uv[fc] for fc in by_chart[c]]) for c in ids]
    total = sum(o.area for o in objs)
    grid = min(grid, res)
    # each chart grows by half the gap; one more pixel when the search grid is coarser than the texture, so
    # edges the coarse raster rounds away still keep their gap
    pad = max(1, int(math.ceil(margin_px * grid / res / 2))) + (1 if res > grid else 0)
    orders = [np.argsort([-o.area for o in objs])]  # biggest first
    best = None
    for order in orders:
        got = _search(objs, order, total, grid, pad, start, step, halvings)
        if got is not None and (best is None or got[0] > best[0] + 1e-9):
            best = (*got, order)
    if best is None:
        raise RuntimeError("the charts don't fit the square at any scale")
    cov, placed, order = best
    scale = math.sqrt(cov / total) * grid
    new = uv.copy()
    for (x, y, t, off), i in zip(placed, order):
        for fc in by_chart[ids[i]]:
            new[fc] = (_rot(uv[fc], t) * scale + off + [x, y]) / grid
    return new, {"pack_target_coverage": round(cov, 3), "pack_grid": grid}
