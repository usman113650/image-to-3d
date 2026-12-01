import math

import pytest

from i23d.budget import QUAD_CAP, QUAD_MIN, quad_budget


def sphere(d):
    return d, math.pi * d * d  # largest side, area of a sphere of that diameter


def test_matches_meshsmith_at_half_a_metre():
    L, A = sphere(0.5)
    edge = L / 48 * 1.25
    assert quad_budget(L, A).quads == round(A / edge ** 2)


def test_quads_grow_in_proportion_to_real_size():
    small, big = quad_budget(*sphere(0.3)).quads, quad_budget(*sphere(0.6)).quads
    assert big / small == pytest.approx(2.0, rel=0.01)


def test_platform_kind_and_clamps():
    L, A = sphere(0.5)
    assert quad_budget(L, A, "hero").quads > quad_budget(L, A, "pc").quads > quad_budget(L, A, "mobile").quads
    assert quad_budget(L, A, kind="organic").quads > quad_budget(L, A).quads
    assert quad_budget(*sphere(0.01)).quads == QUAD_MIN and quad_budget(*sphere(0.01)).capped
    assert quad_budget(*sphere(5.0)).quads == QUAD_CAP["pc"]
    with pytest.raises(ValueError):
        quad_budget(L, A, "console")
