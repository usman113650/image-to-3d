"""Charts and flattening without Blender (unwrap.py): every polygon gets one chart, nothing folds, scale is 1 m."""
import math

import numpy as np

from i23d import unwrap, uvq


def capped_tube(n=24, rings=8, r=0.5, h=2.0):
    """A closed quad tube: n quads around, `rings` high, each end closed by a fan of quads to a centre ring."""
    V, F = [], []
    for j in range(rings + 1):
        for i in range(n):
            a = 2 * math.pi * i / n
            V.append((r * math.cos(a), r * math.sin(a), h * j / rings))
    idx = lambda i, j: j * n + i % n  # noqa: E731
    for j in range(rings):
        for i in range(n):
            F.append([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)])
    for z, j, flip in ((0.0, 0, True), (h, rings, False)):  # caps: an inner ring at half radius, then a centre
        base = len(V)
        for i in range(n):
            a = 2 * math.pi * i / n
            V.append((0.5 * r * math.cos(a), 0.5 * r * math.sin(a), z))
        c = len(V)
        V.append((0.0, 0.0, z))
        for i in range(n):
            q = [idx(i, j), base + i, base + (i + 1) % n, idx(i + 1, j)]
            F.append(q if flip else q[::-1])
        for i in range(0, n, 2):
            q = [base + i, c, base + (i + 2) % n, base + (i + 1) % n]
            F.append(q if flip else q[::-1])
    return np.array(V), F


def _area3(V, F):
    tot = 0.0
    for f in F:
        p = V[f]
        tot += 0.5 * np.linalg.norm(np.cross(p, np.roll(p, -1, 0)).sum(0))
    return tot


def _check(V, F, flat):
    uv, chart = flat["uv"], flat["chart"]
    k = 0
    for f in F:  # one chart per polygon
        assert len(set(chart[k:k + len(f)].tolist())) == 1
        k += len(f)
    assert not len(uvq.bad_polygons([list(range(s, s + len(f))) for s, f in
                                     zip(np.cumsum([0] + [len(f) for f in F[:-1]]), F)], uv))
    return uv, chart


def test_charts_flatten_without_folds_at_one_unit_per_metre():
    V, F = capped_tube()
    flat, info = unwrap.unwrap(V, F)
    uv, chart = _check(V, F, flat)
    assert info["still_broken"] == 0
    assert 2 <= len(np.unique(chart)) <= 20  # a closed tube needs cuts, but not a chart per polygon
    a2 = sum(abs(0.5 * float((np.roll(q, 1, 0)[:, 0] * q[:, 1] - q[:, 0] * np.roll(q, 1, 0)[:, 1]).sum()))
             for q in np.split(uv, np.cumsum([len(f) for f in F])[:-1]))
    assert abs(a2 / _area3(V, F) - 1) < 0.05  # charts come out at their 3D area


def test_lscm_alone_also_works():
    V, F = capped_tube()
    flat, info = unwrap.unwrap(V, F, slim=False)
    _check(V, F, flat)
    assert info["still_broken"] == 0


def test_xatlas_fallback_gives_one_chart_per_polygon():
    V, F = capped_tube()
    flat, info = unwrap.xatlas_flat(V, F)
    _check(V, F, flat)


def test_a_diagonal_through_texel_centres_is_counted_once():
    """Two triangles sharing a 45-degree edge that runs through texel centres: each centre goes to one only,
    whatever the rounding of the edge test (it was counted twice: false overlaps on set-apart squares)."""
    res = 512
    for lo, size in ((372.0, 13.4), (19.0, 13.53), (2.0, 13.77)):
        q = np.array([[lo, lo], [lo + size, lo], [lo + size, lo + size], [lo, lo + size]]) / res
        for tri in ([[0, 1, 2], [0, 2, 3]], [[1, 2, 3], [1, 3, 0]]):
            assert uvq.rasterise(q[np.array(tri)], res).max() == 1


def test_a_nearly_collapsed_quad_is_set_apart_before_packing():
    """A quad with two corners almost on top of each other (seen on an AI-set cash register) passes or fails
    the fold test depending on how the packer turns it; with a margin it is flagged at every turn."""
    q = np.array([[-8.675642329377302e-06, 5.095185604274921e-06], [0.0001635386443737041, -7.707396952741621e-05],
                  [-6.475917076889411e-06, 7.1591351840615026e-06], [0.00013712199234877667, 0.00014189361826649603]])
    plain, margin = set(), set()
    for ang in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        r = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        u = (q @ r.T) * 3.7 + 0.59
        plain.add(len(uvq.bad_polygons([[0, 1, 2, 3]], u)))
        margin.add(len(uvq.bad_polygons([[0, 1, 2, 3]], u, margin=1e-4)))
    assert plain == {0, 1} and margin == {1}
