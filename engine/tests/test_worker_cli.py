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
    assert sorted(p.name for p in out.iterdir()) == ["asset.glb", "asset.mtl", "asset.obj", "asset_ao.png",
                                                     "asset_basecolor.png", "asset_metallic.png",
                                                     "asset_normal.png", "asset_roughness.png", "report.json"]


def test_cli_failure_exit_code(views, home):
    r = subprocess.run([sys.executable, "-m", "i23d.cli", "run", str(views[0]), "--size", "tall",
                        "--generator", "placeholder", "--in-process"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "fix:" in r.stderr
