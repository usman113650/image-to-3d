"""LOD simplification (simplify.py): target counts, UVs taken from the input, seams kept closed."""
import numpy as np

from i23d import simplify


def cylinder(n=48, m=24):
    """A closed-around tube, welded, with one UV seam (u wraps 1 -> 0) and per-corner UVs."""
    a = np.arange(n) * 2 * np.pi / n
    z = np.linspace(0, 1, m + 1)
    V = np.array([(np.cos(t), np.sin(t), h) for h in z for t in a])
    T, uv = [], []
    for j in range(m):
        for i in range(n):
            i2 = (i + 1) % n
            q = [j * n + i, j * n + i2, (j + 1) * n + i2, (j + 1) * n + i]
            u0, u1 = i / n, (i + 1) / n  # the last column ends at u = 1, its vertices start at u = 0
            quv = [(u0, z[j]), (u1, z[j]), (u1, z[j + 1]), (u0, z[j + 1])]
            for t in ((0, 1, 2), (0, 2, 3)):
                T.append([q[k] for k in t])
                uv += [quv[k] for k in t]
    return V, np.array(T), np.array(uv)


def test_hits_the_target_and_keeps_input_uvs():
    V, T, uv = cylinder()
    Vc, Tc, uvc, N, err = simplify.decimate(V, T, uv, 0.25)
    assert abs(len(Tc) - 0.25 * len(T)) <= 0.02 * len(T)
    # every corner's (position, UV) pair is one of the input's: nothing is interpolated or invented
    pairs = {(tuple(np.round(V[v], 9)), tuple(np.round(u, 9))) for v, u in zip(T.ravel(), uv)}
    for v, u in zip(Tc.ravel(), uvc):
        assert (tuple(np.round(Vc[v], 9)), tuple(np.round(u, 9))) in pairs
    assert np.allclose(np.linalg.norm(N, axis=1), 1)


def test_seam_stays_closed():
    """Both sides of the seam keep the same vertices: each seam position that survives is used with u = 0 on
    one side and u = 1 on the other, never just one of them."""
    V, T, uv = cylinder()
    Vc, Tc, uvc, _, _ = simplify.decimate(V, T, uv, 0.25)
    seam = np.isclose(Vc[:, 1], 0) & (Vc[:, 0] > 0)  # angle 0: the seam line
    us = {}
    for v, u in zip(Tc.ravel(), uvc):
        if seam[v]:
            us.setdefault(v, set()).add(round(float(u[0]), 6))
    assert us, "the seam should survive"
    assert all(s == {0.0, 1.0} for s in us.values()), us


def test_position_only_fallback_runs():
    V, T, uv = cylinder()
    _, Tc, _, _, _ = simplify.decimate(V, T, uv, 0.5, attributes=False)
    assert abs(len(Tc) - 0.5 * len(T)) <= 0.02 * len(T)
