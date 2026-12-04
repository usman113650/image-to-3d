"""Texture size from the object's real size.

Texel density targets (pixels per metre of surface) are the usual game-art ones: 256 px/m for mobile,
512 px/m for PC (5.12 px/cm, a third-person prop), 1024 px/m for hero assets seen up close. The texture is
the smallest power of two that reaches the target once the charts fill about `EXPECTED_COVERAGE` of it,
between 512 and 4096 px. The pack margin grows with the texture (2 px per 512), so mip levels don't bleed
across charts.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

PX_PER_M = {"mobile": 256, "pc": 512, "hero": 1024}
MIN_RES, MAX_RES = 512, 4096
EXPECTED_COVERAGE = 0.7


@dataclass(frozen=True)
class Texel:
    res: int
    px_per_m: int  # the target
    margin_px: int
    capped: bool  # the target needed more than MAX_RES


def surface_area(verts: np.ndarray, faces: list[list[int]]) -> float:
    from .quality import triangulate

    T = np.asarray(verts)[triangulate(faces)]
    return float(0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1).sum())


def texture_size(verts: np.ndarray, faces: list[list[int]], platform: str = "pc",
                 px_per_m: int | None = None) -> Texel:
    if platform not in PX_PER_M:
        raise ValueError(f"unknown platform {platform!r}; use one of {sorted(PX_PER_M)}")
    target = px_per_m or PX_PER_M[platform]
    need = math.sqrt(surface_area(verts, faces) / EXPECTED_COVERAGE) * target
    res = 1 << max(0, math.ceil(math.log2(max(need, 1))))
    capped = res > MAX_RES
    res = min(max(res, MIN_RES), MAX_RES)
    return Texel(res=res, px_per_m=target, margin_px=max(2, res // 256), capped=capped)
