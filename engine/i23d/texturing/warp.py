"""T2: every image, each warped onto the shape before it is projected, with the hero first.

AI images of one object disagree with the shape and with each other: a side view is a few pixels (or a few
percent) off where the shape says it should be, and its colours are a little different. Projected as they are,
they ghost (the same edge lands twice) and blotch. Here each non-hero view is fitted alone, the mesh is drawn
from its camera with the hero's colour on it, and a dense optical flow (DIS) from that drawing to the image
says where each surface point really shows in the image; the image is resampled through that flow before
projection. Its colour is matched to the hero on the texels both see. The hero wins wherever it sees the
surface well; another view counts there only where it agrees with the hero, and it decides alone where the
hero is weak (weights are sharpened, so one view is picked per texel rather than an average of several).
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from .. import texture as TX
from . import TexInput
from .hero import hero_only

Y = np.array([0.2126, 0.7152, 0.0722], np.float32)


def _grey(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    g = (np.clip(rgb, 0, 1) @ Y) * mask + 0.5 * (~mask)
    return (g * 255).astype(np.uint8)


def view_flow(inp: TexInput, view: str, hero_tex: np.ndarray, max_frac: float = 0.08, smooth: float = 3.0):
    """Flow (H, W, 2) from the hero-textured render of the mesh in this view's camera to the image."""
    cam = inp.cams[view]
    img = inp.views[view]
    h = img.shape[0]
    ren, m = TX.render_texture(cam, inp.V, inp.tris, inp.cuv, hero_tex, h, h)
    a = _grey(ren, m)
    b = _grey(img[..., :3], img[..., 3] > 0.5)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = dis.calc(a, b, None)
    # silhouettes must line up too: a second flow on the cut-outs alone, used where the render is empty or
    # textureless, so the outline of the shape lands on the outline of the image
    fs = dis.calc((m * 255).astype(np.uint8), ((img[..., 3] > 0.5) * 255).astype(np.uint8), None)
    tex = cv2.Laplacian(a, cv2.CV_32F, ksize=3)
    conf = np.clip(cv2.GaussianBlur(np.abs(tex), (0, 0), 4) / 8.0, 0, 1)[..., None]
    flow = conf * flow + (1 - conf) * fs
    flow = cv2.GaussianBlur(flow, (0, 0), smooth)
    lim = max_frac * h
    mag = np.linalg.norm(flow, axis=2, keepdims=True)
    flow = flow * np.minimum(1.0, lim / np.maximum(mag, 1e-6))
    return flow.astype(np.float32), m


def warp_image(img: np.ndarray, flow: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img.astype(np.float32), gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _gain(c: np.ndarray, ref: np.ndarray, share: np.ndarray) -> np.ndarray:
    if share.sum() < 200:
        return np.ones(3, np.float32)
    a, b = c[share], ref[share]
    g = (a * b).sum(0) / np.maximum((a * a).sum(0), 1e-9)
    return np.clip(g, 0.7, 1.4).astype(np.float32)


def warped_multiview(inp: TexInput, hero_boost: float = 3.0, sigma: float = 0.08, sharpen: float = 4.0,
                     edge_px: float = 6.0, power: float = 3.0):
    """Returns linear colour (n, 3), weight (n,), info."""
    t0 = time.perf_counter()
    a = inp.atlas
    # the hero's own projection (with mirror and nearest fill) is both the colour truth and the guide image
    # the flows are computed against
    h_col, h_w, info = hero_only(inp, edge_px=edge_px, power=power)
    h_raw, h_w0 = TX.view_samples(a, inp.cams[inp.hero], inp.views[inp.hero], inp.V, inp.tris, edge_px, power)
    hero_tex = TX.linear_to_srgb(a.image(h_col))
    cols, wgts, flows = [], [], {}
    for v in inp.views:
        if v == inp.hero:
            continue
        inp.camera([v])  # fitted alone
        flow, _ = view_flow(inp, v, hero_tex)
        flows[v] = round(float(np.linalg.norm(flow, axis=2).mean()), 2)
        img = warp_image(inp.views[v], flow)
        c, w = TX.view_samples(a, inp.cams[v], img, inp.V, inp.tris, edge_px, power)
        share = (w > 0.2) & (h_w0 > 0.2)
        c = c * _gain(c, h_raw, share)
        # where the hero sees the texel, the view counts only as far as it agrees with the hero
        d = np.abs(c - h_raw) @ Y
        agree = np.exp(-((d / sigma) ** 2))
        w = w * np.where(h_w0 > 1e-3, agree, 1.0)
        cols.append(c)
        wgts.append(w)
    W = np.stack([hero_boost * h_w0] + wgts) ** sharpen
    C = np.stack([h_raw] + cols)
    tot = W.sum(0)
    col = (C * W[..., None]).sum(0) / np.maximum(tot, 1e-12)[:, None]
    seen = tot > 1e-9
    w_out = np.maximum(np.stack([h_w0] + wgts).max(0), 0)
    # what nobody sees: the hero's mirror and nearest fill
    col[~seen] = h_col[~seen]
    w_out[~seen] = h_w[~seen]
    info.update({"views": len(cols) + 1, "flow_px": flows, "seen_all_pct": round(100 * float(seen.mean()), 1),
                 "t2_s": round(time.perf_counter() - t0, 1)})
    return col.astype(np.float32), w_out.astype(np.float32), info
