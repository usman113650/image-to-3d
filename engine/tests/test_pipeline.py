from pathlib import Path
import json

import numpy as np
import pytest
import trimesh

from conftest import blob
from i23d.job import Job
from i23d.pipeline import Pipeline


def run(job):
    events = []
    last = Pipeline().run(job, emit=events.append)
    return last, events


ORDER = ["ingest", "prepare", "generate", "scale", "retopo", "uv", "bake", "materials", "lods", "collision", "export"]


def done_stages(events, cached=None):
    """Stages done, in pipeline order (stages that don't need each other overlap, so events can come in any order)."""
    return sorted((e["stage"] for e in events if e["type"] == "stage_done" and (cached is None or e["cached"] == cached)),
                  key=ORDER.index)


def test_end_to_end_multiview(views, home):
    job = Job(images=views, size="about 90 cm tall", params={"generate": {"model": "placeholder"}},
              formats=["glb", "obj"])
    last, events = run(job)
    assert last["type"] == "job_done", last
    assert done_stages(events) == ["ingest", "prepare", "generate", "scale", "retopo", "uv", "bake", "materials", "lods", "collision", "export"]
    m = trimesh.load(home / "runs" / "00_front" / "asset.glb", force="mesh")
    lo, hi = m.bounds
    assert hi[1] - lo[1] == pytest.approx(0.9, rel=1e-4)  # height set from the words
    assert lo[1] == pytest.approx(0, abs=1e-6)  # stands on the floor
    assert (hi[0] - lo[0]) == pytest.approx(0.45, rel=0.02)  # front blob is 300 x 600 px
    assert (hi[2] - lo[2]) == pytest.approx(0.30, rel=0.02)  # side blob is 200 px wide
    assert (home / "runs" / "00_front" / "asset.obj").exists()
    rep = json.loads((home / "runs" / "00_front" / "report.json").read_text())
    assert rep["stages"]["prepare"]["metrics"]["mask"] == "alpha"


def test_cache_reuses_and_reruns_only_downstream(views, home):
    job = Job(images=views, size="90 cm tall", params={"generate": {"model": "placeholder"}})
    run(job)
    _, ev = run(job)
    assert done_stages(ev, cached=False) == []
    _, ev = run(job.model_copy(update={"size": "1.2 m tall"}))
    assert done_stages(ev, cached=False) == ["scale", "retopo", "uv", "bake", "materials", "lods", "collision", "export"]
    _, ev = run(job.model_copy(update={"params": {"generate": {"model": "placeholder", "resolution": 3}}}))
    assert done_stages(ev, cached=False) == ["generate", "scale", "retopo", "uv", "bake", "materials", "lods", "collision", "export"]
    _, ev = run(job.model_copy(update={"use_cache": False}))
    assert done_stages(ev, cached=False) == ["ingest", "prepare", "generate", "scale", "retopo", "uv", "bake", "materials", "lods", "collision", "export"]


def test_changed_image_reruns_everything(views, home):
    job = Job(images=views, size="90 cm tall", params={"generate": {"model": "placeholder"}})
    run(job)
    blob(views[0], box=(100, 100, 500, 700))
    _, ev = run(job)
    assert done_stages(ev, cached=False) == ["ingest", "prepare", "generate", "scale", "retopo", "uv", "bake", "materials", "lods", "collision", "export"]


def test_single_image_auto_picks_mini_and_order_names(tmp_path, home):
    one = blob(tmp_path / "chair.png")
    last, ev = run(Job(images=[one], size="1 m", stop_after="prepare"))
    assert last["type"] == "job_done" and done_stages(ev) == ["ingest", "prepare"]
    from i23d.generators import choose

    assert choose("auto", 1) == "hy-mini" and choose("auto", 3) == "hy-mv"


def test_unnamed_views_taken_in_order_with_warning(tmp_path, home):
    paths = [blob(tmp_path / f"img{i}.png") for i in range(3)]
    last, ev = run(Job(images=paths, size="1 m", stop_after="ingest"))
    ing = [e for e in ev if e["type"] == "stage_done"][0]
    assert [w["code"] for w in ing["warnings"]] == ["views_by_order"]


@pytest.mark.parametrize("job_kw,stage,needle", [
    ({"formats": ["usd"]}, "export", "unknown format"),
    ({"params": {"prepare": {"fill": "big"}}}, "prepare", "bad settings"),
    ({"params": {"lod": {}}}, None, "unknown stages"),
    ({"params": {"retopo": {"platform": "console"}}}, "retopo", "bad settings"),
    ({"stop_after": "lod"}, None, "unknown stage"),
])
def test_user_errors_are_clear(views, home, job_kw, stage, needle):
    params = {"generate": {"model": "placeholder"}, **job_kw.pop("params", {})}
    last, _ = run(Job(images=views, size=job_kw.pop("size", "1 m"), params=params, **job_kw))
    assert last["type"] == "job_failed" and last["stage"] == stage and needle in last["error"], last
    assert "trace" not in last


def test_too_many_images_uses_the_first_four(tmp_path, home):
    paths = [blob(tmp_path / f"{n}.png") for n in ("front", "right", "back", "left", "top")]
    last, ev = run(Job(images=paths, stop_after="ingest"))
    assert last["type"] == "job_done"
    assert [e for e in ev if e["type"] == "fallback"][0]["error"].endswith("at most 4 are used")
    ing = [e for e in ev if e["type"] == "stage_done"][0]
    assert ing["rung"] == "use what can be read" and ing["metrics"]["images"] == 4
    (q,) = last["quality"]  # one flag for the stage: the rung, and what it gave up (the fifth image)
    assert q["kind"] == "fallback" and "use what can be read because" in q["message"] and "first 4" in q["message"]


def test_bad_size_keeps_the_scale_with_a_flag(views, home):
    last, ev = run(Job(images=views, size="90 x 40 cm", params={"generate": {"model": "placeholder"}},
                       stop_after="scale"))
    assert last["type"] == "job_done"
    sc = [e for e in ev if e["type"] == "stage_done" and e["stage"] == "scale"][0]
    assert sc["rung"] == "keep the model's scale" and sc["metrics"]["scale_factor"] == 1.0
    assert "one measurement" in last["quality"][0]["message"]
    strict, _ = run(Job(images=views, size="90 x 40 cm", params={"generate": {"model": "placeholder"}},
                        stop_after="scale", strict=True))
    assert strict["type"] == "job_failed" and "one measurement" in strict["error"]


def test_no_size_warns_and_keeps_scale(views, home):
    last, ev = run(Job(images=views, params={"generate": {"model": "placeholder"}}))
    sc = [e for e in ev if e["type"] == "stage_done" and e["stage"] == "scale"][0]
    assert last["type"] == "job_done" and sc["metrics"]["scale_factor"] == 1.0
    assert [w["code"] for w in sc["warnings"]] == ["no_size"]


def test_photo_without_alpha_uses_border_key(tmp_path, home, monkeypatch):
    import i23d.images as I

    monkeypatch.setattr(I, "rembg_available", lambda: False)
    p = blob(tmp_path / "front.png", alpha=False)
    last, ev = run(Job(images=[p], size="1 m", params={"generate": {"model": "placeholder"}}))
    prep = [e for e in ev if e["type"] == "stage_done" and e["stage"] == "prepare"][0]
    assert prep["metrics"]["mask"] == "border" and "rough_mask" in [w["code"] for w in prep["warnings"]]
    m = trimesh.load(home / "runs" / "front" / "asset.glb", force="mesh")
    ext = m.bounds[1] - m.bounds[0]
    assert ext[1] == pytest.approx(1.0) and ext[0] == pytest.approx(0.5, rel=0.02)


def test_hunyuan_without_gpu_falls_back_to_the_placeholder(views, home):
    try:
        import torch

        if torch.cuda.is_available():
            pytest.skip("has a GPU")
    except ImportError:
        pass
    last, ev = run(Job(images=views, size="1 m", stop_after="generate"))
    gen = [e for e in ev if e["type"] == "stage_done" and e["stage"] == "generate"][0]
    assert last["type"] == "job_done" and gen["rung"] == "placeholder shape"
    assert last["quality"][0]["stage"] == "generate" and "placeholder" in last["quality"][0]["fix"]


def test_bug_in_a_stage_keeps_trace_and_cleans_tmp(views, home):
    from i23d.pipeline import default_stages
    from i23d.stage import Stage

    class Boom(Stage):
        id = "boom"
        needs = ("ingest",)

        def run(self, ctx, p):
            (ctx.dir / "half.txt").write_text("x")
            raise RuntimeError("kaboom")

    pipe = Pipeline([default_stages()[0], Boom()])
    last = pipe.run(Job(images=views))
    assert last["type"] == "job_failed" and "kaboom" in last["error"] and "trace" in last
    assert not list((home / "cache" / "boom").glob("*"))


@pytest.mark.parametrize("free", [0.5, 64.0])
def test_generate_drops_the_model_when_ram_is_low(views, home, monkeypatch, free):
    from i23d import generators as G
    from i23d import resources

    monkeypatch.setattr(resources, "free_ram_gb", lambda: free)
    job = Job(images=views, size="50 cm wide", params={"generate": {"model": "placeholder"}}, stop_after="generate")
    ev = Pipeline().run(job)
    assert ev["type"] == "job_done", ev
    rep = json.loads((job.out_dir() / "report.json").read_text())["stages"]["generate"]["metrics"]
    assert rep.get("model_unloaded", False) is (free < 8)
    assert (G.loaded_key() is None) is (free < 8)
    G.unload()


def test_generate_sends_a_rough_preview_outside_the_stage_folder(views, home):
    job = Job(images=views, size="50 cm wide", params={"generate": {"model": "placeholder"}}, stop_after="generate")
    last, ev = run(job)
    assert last["type"] == "job_done"
    pv = [e for e in ev if e["type"] == "preview"]
    assert len(pv) == 1 and pv[0]["stage"] == "generate"
    f = Path(pv[0]["file"])
    assert f.is_file() and f.suffix == ".glb"
    done = next(e for e in ev if e["type"] == "stage_done" and e["stage"] == "generate")
    assert Path(done["dir"]) not in f.parents


def _timed_stages(log, fail=None):
    """Fake stages a -> (b, c) -> d; b and c record when they run; `fail` raises in that stage on every rung."""
    import threading
    import time

    from i23d.stage import Stage, StageError, StageResult

    lock = threading.Lock()

    def make(sid, needs, secs):
        class S(Stage):
            id = sid

            def run(self, ctx, p):
                with lock:
                    log.append((sid, "start", time.perf_counter()))
                end = time.perf_counter() + secs
                while time.perf_counter() < end:
                    ctx.check_cancelled()
                    time.sleep(0.01)
                if sid == fail:
                    raise StageError("no way", "none")
                with lock:
                    log.append((sid, "end", time.perf_counter()))
                return StageResult()
        S.needs = needs
        S.__name__ = sid
        return S()

    # when b fails, c runs much longer, so only a stop can end it before b's failure is reported
    return [make("a", (), 0), make("b", ("a",), 0.4), make("c", ("a",), 5 if fail else 0.4), make("d", ("b", "c"), 0)]


def _job(tmp_path):
    return Job(images=[], cache=tmp_path, out=tmp_path / "out")


def test_independent_stages_overlap(tmp_path):
    log = []
    ev = []
    last = Pipeline(_timed_stages(log), overlap=True).run(_job(tmp_path), emit=ev.append)
    assert last["type"] == "job_done", last
    t = {(s, k): v for s, k, v in log}
    assert t[("b", "start")] < t[("c", "end")] and t[("c", "start")] < t[("b", "end")]  # side by side
    assert t[("d", "start")] >= max(t[("b", "end")], t[("c", "end")])  # waits for both
    assert list(json.loads(Path(last["report"]).read_text())["stages"]) == ["a", "b", "c", "d"]


def test_serial_mode_runs_one_at_a_time(tmp_path):
    log = []
    last = Pipeline(_timed_stages(log), overlap=False).run(_job(tmp_path))
    assert last["type"] == "job_done", last
    assert [s for s, k, _ in log if k == "start"] == ["a", "b", "c", "d"]
    t = {(s, k): v for s, k, v in log}
    assert t[("c", "start")] >= t[("b", "end")]


def test_a_failed_stage_stops_the_one_beside_it(tmp_path):
    """b fails on every rung while c runs: c is stopped at its next check, d never starts, and job_failed is the
    last event, after every running stage has ended."""
    import time

    log = []
    ev = []
    t0 = time.perf_counter()
    last = Pipeline(_timed_stages(log, fail="b"), overlap=True).run(_job(tmp_path), emit=ev.append)
    assert last["type"] == "job_failed" and last["stage"] == "b" and "no way" in last["error"]
    assert ev[-1] is last or ev[-1] == last
    assert [e for e in ev if e["type"] == "job_failed"] == [last]
    assert ("c", "end") not in {(s, k) for s, k, _ in log}  # cancelled, not finished
    assert time.perf_counter() - t0 < 3
    assert "d" not in {s for s, _, _ in log}
