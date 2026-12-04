"""Draw UV layouts as images: charts filled in pale colours, polygon edges in grey, flipped polygons red."""
from __future__ import annotations

import colorsys

import numpy as np
from PIL import Image, ImageDraw


def layout(faces, uv, size=512, title=None):
    im = Image.new("RGB", (size, size), (250, 250, 250))
    dr = ImageDraw.Draw(im)
    k = 0
    polys = []
    for fi, p in enumerate(faces):
        pts = uv[k:k + len(p)]
        k += len(p)
        a = 0.5 * sum(pts[i - 1][0] * pts[i][1] - pts[i][0] * pts[i - 1][1] for i in range(len(pts)))
        polys.append(([(float(x) * size, (1 - float(y)) * size) for x, y in pts], a))
    for i, (pp, a) in enumerate(polys):
        h = (i * 0.618034) % 1
        col = tuple(int(255 * c) for c in colorsys.hls_to_rgb(h, 0.82, 0.55)) if a > 0 else (230, 20, 20)
        dr.polygon(pp, fill=col)
    for pp, a in polys:
        dr.line(pp + [pp[0]], fill=(110, 110, 110), width=1)
    dr.rectangle([0, 0, size - 1, size - 1], outline=(0, 0, 0))
    if title:
        dr.rectangle([0, 0, size, 18], fill=(255, 255, 255))
        dr.text((4, 3), title, fill=(0, 0, 0))
    return im
