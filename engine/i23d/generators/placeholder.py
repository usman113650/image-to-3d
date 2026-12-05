"""A stand-in generator for testing the pipeline without a GPU or model weights.

It makes a smooth ellipsoid with the object's proportions: width and height from the front view's mask,
depth from a side view's mask if there is one, otherwise equal to the width. It is not a shape model.
"""
from __future__ import annotations

import numpy as np
import trimesh

from . import Generator, Hints, View


def _extent(view: View) -> tuple[float, float]:
    a = np.asarray(view.image.getchannel("A")) > 127
    ys, xs = np.nonzero(a)
    if len(xs) == 0:
        return 1.0, 1.0
    return float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)


class Placeholder(Generator):
    key = "placeholder"
    title = "Placeholder ellipsoid (tests only)"
    licence = "part of this repo"
    min_views, max_views = 1, 4
    needs_gpu = False

    def settings(self, hints: Hints) -> dict:
        return {"subdivisions": hints.resolution or 4}

    def generate(self, views: list[View], hints: Hints) -> trimesh.Trimesh:
        by_name = {v.name: v for v in views}
        front = by_name.get("front", views[0])
        w, h = _extent(front)
        side = by_name.get("right") or by_name.get("left")
        d = _extent(side)[0] if side is not None else w
        m = trimesh.creation.icosphere(subdivisions=self.settings(hints)["subdivisions"], radius=0.5)
        s = np.array([w, h, d]) / max(w, h, d)  # normalised like a model's output: longest side 1
        m.apply_scale(s)
        if hints.extra.get("on_preview"):  # like the real models: a rough shape first
            hints.extra["on_preview"](trimesh.creation.icosphere(subdivisions=1, radius=0.5))
        return m
