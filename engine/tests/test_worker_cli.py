import json
import subprocess
import sys

import trimesh

from i23d.job import Job
from i23d.worker import Worker


def test_worker_runs_two_jobs_in_one_process(views, home, monkeypatch):
    job = Job(images=views, size="50 cm wide", params={"generate": {"model": "placeholder"}})
    with Worker() as w:
        ev1 = list(w.run(job))
        pid = w._proc.pid
        ev2 = list(w.run(job.model_copy(update={"size": "60 cm wide"})))
        assert w._proc.pid == pid
    assert ev1[-1]["type"] == "job_done" and ev2[-1]["type"] == "job_done"
    assert len({e["job"] for e in ev1}) == 1 and ev1[0]["job"] != ev2[0]["job"]
    assert ev2[-1]["files"][0].endswith("asset.glb")
    m = trimesh.load(ev2[-1]["files"][0], force="mesh")
    assert abs((m.bounds[1] - m.bounds[0])[0] - 0.6) < 1e-4


def test_cli_run_json(views, home, tmp_path):
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "-m", "i23d.cli", "run", str(views[0].parent), "--size", "90 cm tall",
                        "--generator", "placeholder", "--format", "glb,obj", "--out", str(out), "--json"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    events = [json.loads(line) for line in r.stdout.splitlines()]
    assert events[-1]["type"] == "job_done"
    names = sorted(p.name for p in out.iterdir())
    lods = [f"asset_LOD{k}.{f}" for k in (1, 2, 3) for f in ("glb", "obj")]
    assert names == sorted(["asset.glb", "asset.mtl", "asset.obj", "asset_collision.glb", "asset_collision.obj",
                            *lods, *(f"asset_{m}.png" for m in ("ao", "basecolor", "metallic", "normal", "orm",
                                                                "roughness")), "report.json", "quality.md"])


def test_cli_failure_exit_code(views, home):
    r = subprocess.run([sys.executable, "-m", "i23d.cli", "run", str(views[0]), "--size", "tall", "--strict",
                        "--generator", "placeholder", "--in-process"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "fix:" in r.stderr


def test_preload_then_job_skips_the_load(views, home):
    job = Job(images=views, size="50 cm wide", params={"generate": {"model": "placeholder"}}, stop_after="generate")
    with Worker() as w:
        w.preload("placeholder")
        w.preload("no-such-model")  # a failed preload must not stop the worker
        ev = list(w.run(job))
    assert ev[-1]["type"] == "job_done"
    gen = [e for e in ev if e["type"] == "stage_done" and e["stage"] == "generate"][0]
    assert gen["metrics"]["load_s"] == 0.0 and all(e["job"] != "preload" for e in ev)


def test_worker_ends_when_its_parent_dies(tmp_path):
    """A worker whose app was killed must not stay behind holding memory."""
    import time

    code = ("import sys, time; sys.path.insert(0, r'%s')\n"
            "from i23d.worker import Worker\n"
            "w = Worker(); w.start(); print(w._proc.pid, flush=True); time.sleep(60)\n") % str(
                (__import__('pathlib').Path(__file__).parents[1]))
    parent = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    child = int(parent.stdout.readline())
    parent.kill()
    parent.wait()
    import os

    for _ in range(40):
        try:
            os.kill(child, 0)
        except OSError:
            return
        time.sleep(0.25)
    raise AssertionError("the worker outlived its parent")


def test_window_fits_a_small_or_scaled_screen():
    from types import SimpleNamespace as N

    from i23d.cli import window_size

    # 1920x1080 at 150 % scaling is 1280x720 in the window's units: smaller than the wanted 1440x920
    w, h, normal = window_size(N(screens=[N(width=1280, height=720)]))
    assert w <= 1280 and h <= 720 and not normal  # opened maximised
    assert window_size(N(screens=[N(width=2560, height=1440)])) == (1440, 920, True)
    assert window_size(N(screens=[])) == (1440, 920, True)  # no screen info: the wanted size
