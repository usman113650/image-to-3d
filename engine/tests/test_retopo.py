import json
from pathlib import Path

import numpy as np
import pytest
import trimesh

from i23d import quality as Q
from i23d.job import Job
from i23d.pipeline import Pipeline


def quad_sphere(n=12):
    """An all-quad cube-sphere of radius 1."""
    verts, faces, idx = [], [], {}
    for ax in range(3):
        o = [i for i in range(3) if i != ax]
        for sgn in (-1, 1):
            for i in range(n):
                for j in range(n):
                    q = []
                    for u, v in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                        p = np.zeros(3)
                        p[ax], p[o[0]], p[o[1]] = sgn, -1 + 2 * u / n, -1 + 2 * v / n
                        k = tuple(np.round(p, 9))
                        idx.setdefault(k, len(verts))
                        if idx[k] == len(verts):
                            verts.append(p)
                        q.append(idx[k])
                    faces.append(q[::-1] if (sgn > 0) == (ax == 1) else q)
    V = np.array(verts)
    return V / np.linalg.norm(V, axis=1, keepdims=True), faces


def test_quality_on_a_known_quad_sphere():
    V, F = quad_sphere()
    ref = trimesh.creation.icosphere(subdivisions=5)
    s = Q.score((V, F), ref, n=50_000)
    assert s["quad_pct"] == 100 and s["faces"] == 864
    assert s["irregular_pct"] == pytest.approx(100 * 8 / 866, abs=0.01)  # the 8 cube corners
    assert s["boundary_edges"] == 0 and s["euler_change"] == 0 and s["flipped_pct"] == 0
    assert 0.1 < s["hausdorff_pct"] < 0.3  # chord error of a 12 x 12 grid per face


def test_distance_is_exact_point_to_triangle():
    ref = trimesh.creation.icosphere(subdivisions=3)
    q = np.random.default_rng(0).normal(size=(500, 3)) * 0.7
    d, _ = Q.Surface(ref, n_samples=50_000).distance(q)
    _, exact, _ = trimesh.proximity.closest_point(ref, q)
    assert np.abs(d - exact).max() < 1e-9


def run(job):
    ev = []
    last = Pipeline().run(job, emit=ev.append)
    return last, {e["stage"]: e for e in ev if e["type"] == "stage_done"}


def test_retopo_writes_quads_and_export_keeps_them(views, home):
    last, st = run(Job(images=views, size="90 cm tall", params={"generate": {"model": "placeholder"}},
                       formats=["glb", "obj"]))
    assert last["type"] == "job_done", last
    m = st["retopo"]["metrics"]
    assert m["quad_pct"] == 100 and m["dist_p99_pct"] < 1.5
    assert abs(m["faces"] / m["target_quads"] - 1) <= 0.15 or "budget_missed" in [
        w["code"] for w in st["retopo"]["warnings"]]
    V, F = Q.read_obj(home / "runs" / "00_front" / "asset.obj")
    assert {len(f) for f in F} == {4}  # quads survive in .obj
    glb = trimesh.load(home / "runs" / "00_front" / "asset.glb", force="mesh")
    assert len(glb.faces) == 2 * len(F)  # triangulated in .glb
    rep = json.loads((home / "runs" / "00_front" / "report.json").read_text())
    assert rep["stages"]["retopo"]["metrics"]["edge_mm"] > 0


def test_budget_follows_real_size(views, home):
    base = {"generate": {"model": "placeholder"}}
    _, a = run(Job(images=views, size="50 cm tall", params=base, stop_after="retopo"))
    _, b = run(Job(images=views, size="1 m tall", params=base, stop_after="retopo"))
    ratio = b["retopo"]["metrics"]["target_quads"] / a["retopo"]["metrics"]["target_quads"]
    assert ratio == pytest.approx(2.0, rel=0.02)


def test_target_override_and_missing_tool(views, home, monkeypatch):
    base = {"generate": {"model": "placeholder"}}
    _, st = run(Job(images=views, size="1 m", stop_after="retopo",
                    params={**base, "retopo": {"target_quads": 600}}))
    assert st["retopo"]["metrics"]["target_quads"] == 600
    monkeypatch.setenv("I23D_AUTOREMESHER", str(home / "nope.exe"))
    last, st = run(Job(images=views, size="1.1 m", stop_after="retopo", params=base))
    assert last["type"] == "job_done" and st["retopo"]["metrics"]["method"] == "quad-dominant"
    assert "fallback_quad_dominant" in [w["code"] for w in st["retopo"]["warnings"]]
    last, _ = run(Job(images=views, size="1.1 m", stop_after="retopo", strict=True,
                      params={**base, "retopo": {"method": "autoremesher"}}))
    assert last["type"] == "job_failed" and last["stage"] == "retopo" and "autoremesher" in last["fix"].lower()


def test_budget_raised_until_the_shape_fits(views, home):
    _, st = run(Job(images=views, size="1 m", stop_after="retopo",
                    params={"generate": {"model": "placeholder"}, "retopo": {"fit_p99_pct": 0.001}}))
    m = st["retopo"]["metrics"]
    t = m["budget_quads"]
    for _ in range(m["kept_round"]):
        t = min(10_000, round(t * 1.6))
    assert m["raises"] >= 1 and m["target_quads"] == t  # the best round is the one kept
    assert m["kept_round"] <= m["raises"] <= 5
    # it stops at the cap, after 5 raises, or after two raises that didn't beat the best fit
    assert m["raises"] == 5 or m["raises"] - m["kept_round"] >= 2 or m["target_quads"] == 10_000
    codes = [w["code"] for w in st["retopo"]["warnings"]]
    assert ("budget_raised" in codes) == (m["kept_round"] > 0)


def test_failed_gate_reports_its_reason(views, home):
    from i23d.pipeline import default_stages
    from i23d.stage import Stage, StageResult

    class Strict(Stage):
        id = "strict"
        needs = ("ingest",)
        gates = {"score": (">=", 1.0)}

        def run(self, ctx, p):
            return StageResult(metrics={"score": 0.5})

    last = Pipeline([default_stages()[0], Strict()]).run(Job(images=views))
    assert last["type"] == "job_done"  # R1: a missed check is a quality flag, not a stop
    assert last["quality"] == [{"stage": "strict", "kind": "gate", "rung": None, "fix": "", "retry": None,
                                "message": "strict: strict.score = 0.5, needs >= 1.0"}]
    assert "strict.score = 0.5" in (Path(last["out"]) / "quality.md").read_text(encoding="utf-8")
    last = Pipeline([default_stages()[0], Strict()]).run(Job(images=views, strict=True))
    assert last["type"] == "job_failed" and last["stage"] == "strict"
    assert "strict.score = 0.5, needs >= 1.0" in last["error"]
