"""Polygon budget from the object's real size.

MeshSmith set the quad edge as a fixed share of the object's largest side (1/48 on "pc"), so a toy car and a
real car of the same shape got the same quad count. Here the edge length in metres grows with the square root
of the real size, so the quad count grows in proportion to size: a 1 m armchair gets about twice the quads of a 50 cm
copy, and an 8 cm apple gets a sixth of what a 50 cm ball would. At 50 cm the two formulas agree.

  edge  = largest_side / k[platform] * kind_factor * sqrt(0.5 m / largest_side)
  quads = surface_area / edge^2, clamped to [min, cap[platform]]

k is 24 / 48 / 96 for mobile / pc / hero. Organic shapes (creatures, characters, plants) get a 0.75 factor
(more, smaller quads for curvature), hard surfaces 1.25 (flat panels need fewer).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

REF_SIZE_M = 0.5
EDGE_K = {"mobile": 24, "pc": 48, "hero": 96}
QUAD_CAP = {"mobile": 2_500, "pc": 10_000, "hero": 30_000}
QUAD_MIN = 300
KIND_FACTOR = {"organic": 0.75, "hard-surface": 1.25}


@dataclass(frozen=True)
class Budget:
    quads: int
    edge_m: float
    capped: bool  # hit the floor or the ceiling


def quad_budget(largest_side_m: float, area_m2: float, platform: str = "pc", kind: str = "hard-surface") -> Budget:
    if platform not in EDGE_K:
        raise ValueError(f"unknown platform {platform!r}; use one of {sorted(EDGE_K)}")
    if kind not in KIND_FACTOR:
        raise ValueError(f"unknown kind {kind!r}; use one of {sorted(KIND_FACTOR)}")
    if largest_side_m <= 0 or area_m2 <= 0:
        raise ValueError("size and area must be positive")
    edge = largest_side_m / EDGE_K[platform] * KIND_FACTOR[kind] * math.sqrt(REF_SIZE_M / largest_side_m)
    raw = area_m2 / (edge * edge)
    quads = int(min(max(round(raw), QUAD_MIN), QUAD_CAP[platform]))
    return Budget(quads=quads, edge_m=edge, capped=quads != round(raw))
