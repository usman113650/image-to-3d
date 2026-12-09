"""The ray-cast bake and the MikkTSpace port, on meshes small enough to reason about. No Blender."""
import numpy as np
import pytest

from i23d import mikk

embreex = pytest.importorskip("embreex")
from i23d import raybake as RB  # noqa: E402


def grid(n=8, z=lambda x, y: 0 * x):
    """An n x n quad grid over [0, 1]^2 in the XY plane (normal +Z), split into triangles, UV = (x, y)."""
    xs, ys = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1))
    V = np.stack([xs.ravel(), ys.ravel(), z(xs, ys).ravel()], 1)
    T = []
    for j in range(n):
        for i in range(n):
            a, b, c, d = j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i
            T += [[a, b, c], [a, c, d]]
    T = np.asarray(T)
    return V, T, V[T][:, :, :2].copy()


def test_tangents_follow_u_and_mirroring_flips_the_sign():
    V, T, uv = grid(2)
    N = mikk.vertex_normals(V, T)
    assert np.allclose(N, [0, 0, 1])
    tg = mikk.tangents(V, T, uv, N)
    assert np.allclose(tg[:, :3], [1, 0, 0], atol=1e-6) and np.all(tg[:, 3] == 1)
    uv_m = uv.copy()
    uv_m[..., 0] = 1 - uv_m[..., 0]  # mirrored in u: tangent points to -x, bitangent sign flips
    tg = mikk.tangents(V, T, uv_m, N)
    assert np.allclose(tg[:, :3], [-1, 0, 0], atol=1e-6) and np.all(tg[:, 3] == -1)


def test_flat_onto_flat_bakes_a_flat_normal_map_and_open_ao():
    V, T, uv = grid(4)
    N = mikk.vertex_normals(V, T)
    tan = mikk.tangents(V, T, uv, N)
    hi_V, hi_T, _ = grid(16)
    r = RB.bake(V, T, uv, N, tan, hi_V, hi_T, res=32, margin=2, extrusion=0.01, max_ray=0.02,
                normal_ss=1, ao_samples=16, threads=2)
    nm = r["normal"].astype(int)
    assert np.abs(nm - [128, 128, 255]).max() <= 1
    assert r["stats"]["normal_miss_pct"] == 0
    assert r["ao"].min() >= 254  # nothing above an open plane


def test_tilted_detail_shows_in_the_right_channel():
    """The high-poly rises along +x (normal leans to -x): the map's red (tangent = +u = +x) goes below 128."""
    V, T, uv = grid(4)
    N = mikk.vertex_normals(V, T)
    tan = mikk.tangents(V, T, uv, N)
    hi_V, hi_T, _ = grid(16, z=lambda x, y: 0.2 * x - 0.1)
    r = RB.bake(V, T, uv, N, tan, hi_V, hi_T, res=32, margin=2, extrusion=0.2, max_ray=0.4, normal_ss=2,
                ao_samples=8, threads=2)
    c = r["normal"][8:24, 8:24].reshape(-1, 3).astype(float) / 127.5 - 1
    want = np.array([-0.2, 0, 1]) / np.linalg.norm([-0.2, 0, 1])
    assert np.abs(c.mean(0) - want).max() < 0.02


def test_render_shows_the_normal_map_as_baked():
    """Low-poly + the baked map renders like the high-poly where they overlap."""
    V, T, uv = grid(4)
    N = mikk.vertex_normals(V, T)
    tan = mikk.tangents(V, T, uv, N)
    hi_V, hi_T, _ = grid(32, z=lambda x, y: 0.03 * np.sin(6 * x))
    r = RB.bake(V, T, uv, N, tan, hi_V, hi_T, res=128, margin=4, extrusion=0.05, max_ray=0.1, ao_samples=4,
                threads=2)
    view = RB.View([0.5, 0.5, 0], 0.7, 0, 0, 96)  # azimuth 0, elevation 0: looking down -Z in glTF axes
    hN = mikk.vertex_normals(hi_V, hi_T)
    gh, dh = RB.render(view, hi_V, hi_T, hN)
    gl, _ = RB.render(view, V, T, N)
    gm, _ = RB.render(view, V, T, N, tan, uv, r["normal"])
    m = (gh[..., 3] > 0) & (gm[..., 3] > 0)
    err_map = np.abs(gm[..., 0].astype(float) - gh[..., 0])[m].mean()
    err_flat = np.abs(gl[..., 0].astype(float) - gh[..., 0])[m].mean()
    assert err_map < 0.3 * err_flat
