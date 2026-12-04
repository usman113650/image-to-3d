import json

import numpy as np
import pytest

from i23d import texel, uvq
from i23d.job import Job
from i23d.pipeline import Pipeline
from i23d.uvpack import pack


def grid(n=4):
    """An n x n quad grid of 1 m squares in the XY plane, and its own UVs (the square scaled into 0-1)."""
    V = np.array([(x, y, 0.0) for y in range(n + 1) for x in range(n + 1)], float)
    F = [[y * (n + 1) + x, y * (n + 1) + x + 1, (y + 1) * (n + 1) + x + 1, (y + 1) * (n + 1) + x]
         for y in range(n) for x in range(n)]
    uv = np.concatenate([V[f, :2] / n for f in F])
    return V, F, uv


def test_metrics_on_a_perfect_layout():
    V, F, uv = grid()
    m = uvq.uv_metrics(V, F, uv, 256)
    assert m["flipped"] == 0 and m["overlap_px"] == 0 and m["outside"] == 0
    assert m["islands"] == 1 and m["seam_pct"] == 0
    assert m["coverage"] == pytest.approx(1.0, abs=0.01)
    assert m["px_per_m"] == pytest.approx(64, rel=1e-6)  # 256 px over 4 m
    assert m["stretch"] == pytest.approx(1.0, abs=1e-9) and m["density_spread"] == pytest.approx(1.0)


def test_metrics_catch_mirror_fold_and_overlap():
    V, F, uv = grid(2)
    bad = uv.copy()
    bad[0:4] = bad[0:4][::-1]  # polygon 0 mirrored
    assert 0 in uvq.bad_polygons(F, bad)
    bow = uv.copy()
    bow[[4 + 1, 4 + 2]] = bow[[4 + 2, 4 + 1]]  # polygon 1 folded into a bow-tie
    assert 1 in uvq.bad_polygons(F, bow)
    ov = uv.copy()
    ov[12:16] = ov[0:4]  # polygon 3 placed on polygon 0
    m = uvq.uv_metrics(V, F, ov, 128)
    assert m["overlap_px"] > 0 and set(uvq.overlapping_polygons(F, ov, 128)) == {0, 3}
    assert m["islands"] == 2


def test_split_follows_the_uv_shape():
    V, F, _ = grid(1)
    uv = np.array([[0, 0], [1, 0], [0.4, 0.4], [0, 1]], float)  # concave at corner 2: only diagonal 0-2 works
    _, lt, _ = uvq.split(F, uv, V)
    assert sorted(map(tuple, lt.tolist())) == [(0, 1, 2), (0, 2, 3)]
    uv = np.array([[0, 0], [0.6, 0.6], [1, 1], [0, 1]], float)  # concave at corner 1: only diagonal 1-3
    _, lt, _ = uvq.split(F, uv, V)
    assert sorted(map(tuple, lt.tolist())) == [(1, 2, 3), (1, 3, 0)]


def test_texture_size_follows_real_size():
    V, F, _ = grid(1)  # 1 m2
    assert texel.texture_size(V, F, "pc").res == 1024  # sqrt(1 / 0.7) * 512 = 612 -> 1024
    assert texel.texture_size(V, F, "mobile").res == 512
    assert texel.texture_size(V * 0.05, F, "pc").res == texel.MIN_RES
    t = texel.texture_size(V * 20, F, "hero")
    assert t.res == texel.MAX_RES and t.capped


def test_packer_keeps_shapes_and_never_overlaps():
    rng = np.random.default_rng(0)
    polys, chart = [], []
    for c in range(30):  # rectangles of mixed sizes, each its own chart, all over the place
        w, h = rng.uniform(0.05, 0.4, 2)
        x, y = rng.uniform(-2, 2, 2)
        polys.append(np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]))
        chart += [c] * 4
    uv = np.concatenate(polys)
    F = [list(range(4 * i, 4 * i + 4)) for i in range(30)]
    corners = [np.asarray(f) for f in F]
    new, info = pack(np.asarray(chart), uv, corners, margin_px=2, res=512)
    V = np.concatenate([np.c_[p, np.zeros(4)] for p in polys])
    m = uvq.uv_metrics(V, F, new, 512)
    assert m["overlap_px"] == 0 and m["outside"] == 0 and m["flipped"] == 0
    assert m["coverage"] > 0.6
    assert m["density_spread"] == pytest.approx(1.0, abs=0.01)  # one scale for every chart
    assert m["stretch"] == pytest.approx(1.0, abs=1e-6)  # turned and moved, never bent


def test_uv_bake_export_on_the_pipeline(views, home):
    ev = []
    last = Pipeline().run(Job(images=views, size="90 cm tall", params={"generate": {"model": "placeholder"},
                                                                       "bake": {"ao_samples": 8}},
                              formats=["glb", "obj"]), emit=ev.append)
    assert last["type"] == "job_done", last
    st = {e["stage"]: e for e in ev if e["type"] == "stage_done"}
    u, b = st["uv"]["metrics"], st["bake"]["metrics"]
    assert u["flipped"] == 0 and u["overlap_px"] == 0 and u["density_ok"] == 1
    assert b["map_ok"] == 1 and b["shading_err"] <= 3
    out = home / "runs" / "00_front"
    import trimesh

    g = trimesh.load(out / "asset.glb", force="mesh")
    assert g.visual.uv is not None and g.visual.material.normalTexture is not None
    assert "mtllib asset.mtl" in (out / "asset.obj").read_text()
    rep = json.loads((out / "report.json").read_text())
    assert rep["stages"]["uv"]["metrics"]["res"] >= texel.MIN_RES
