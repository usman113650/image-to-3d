"""Run one quad remesher on the prepared regression meshes.

  C:/i23d/venv/Scripts/python.exe scripts/retopo/run.py <remesher> [--assets a,b] [--force]
  remesher: quadriflow | instant | quadwild | autoremesher

Each tool runs with its own defaults; only the target size is set. Every tool aims at the same quad budget
(common.target_quads, from the real surface area). A tool that misses it by more than 15 % gets up to two more
tries with its size knob corrected by the miss, so the comparison is at the same polycount. Each attempt is
a separate process with a time limit, so a crash or hang in a tool is a recorded failure, not a dead run.

Writes OUT/<remesher>/<asset>/{quads.obj (metres, glTF axes), run.json}.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
from score import read_obj, write_obj  # noqa: E402

TIMEOUT_S = 900
TOLERANCE = 0.15
TRIES = 3
THREADS = os.cpu_count() or 4


def _run(cmd: list[str], log: Path, timeout: int = TIMEOUT_S, env: dict | None = None) -> None:
    with open(log, "a", encoding="utf-8", errors="replace") as f:
        f.write("\n$ " + " ".join(cmd) + "\n")
        f.flush()
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout, env=env)
    if p.returncode != 0:
        raise RuntimeError(f"exit code {p.returncode} (see {log.name})")


# ---------------------------------------------------------------- adapters
# Each takes (prepared dir, work dir, knob value, log) and returns the path of a polygon OBJ in the
# normalised input space. `knob` is the tool's size setting; `first_knob(target)` and `next_knob` turn the
# budget and a miss into a setting.

class Quadriflow:
    """Blender's built-in QuadriFlow (Remesh > Quad). GPL as part of Blender; QuadriFlow itself is MIT."""
    version_note = "Blender 4.5 built-in"

    def first_knob(self, target):
        return target

    def next_knob(self, knob, got, target):
        return max(50, round(knob * target / max(got, 1)))

    def __call__(self, prep: Path, work: Path, knob, log: Path) -> Path:
        out = work / "out.obj"
        _run([C.BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(HERE / "blender_quadriflow.py"), "--",
              str(prep / "input.obj"), str(out), str(int(knob))], log)
        return out


class InstantMeshes:
    """Instant Meshes (Jakob et al. 2015), BSD-3. Pure-quad output, 4-RoSy / 4-PoSy, deterministic mode."""
    version_note = "instant-meshes-windows.zip (nightly build)"

    def __init__(self):
        exe = list((C.TOOLS / "instant-meshes").rglob("Instant Meshes.exe")) or \
              list((C.TOOLS / "instant-meshes").rglob("*.exe"))
        self.exe = str(exe[0]) if exe else "Instant Meshes.exe"

    def first_knob(self, target):
        return target

    def next_knob(self, knob, got, target):
        return max(50, round(knob * target / max(got, 1)))

    def __call__(self, prep: Path, work: Path, knob, log: Path) -> Path:
        out = work / "out.obj"
        _run([self.exe, str(prep / "input.ply"), "-o", str(out), "-f", str(int(knob)), "-d", "-b",
              "-r", "4", "-p", "4", "-t", str(THREADS)], log)
        return out


class QuadWild:
    """QuadWild with Bi-MDF quantisation (Pietroni et al. 2021, Heuschling et al. 2024), GPL-3, through the
    libraries bundled in the QRemeshify Blender extension, with QRemeshify's default settings. Its size knob
    is a scale factor on the quad edge length, so the quad count goes as 1 / factor^2."""
    version_note = "QRemeshify release libraries"

    def first_knob(self, target):
        return None  # first try: factor 1, then correct from the count it gives

    def next_knob(self, knob, got, target):
        return (knob or 1.0) * math.sqrt(max(got, 1) / target)

    def __call__(self, prep: Path, work: Path, knob, log: Path) -> Path:
        out = work / "out.obj"
        # field and tracing are shared by all tries; only the quadrangulation is redone with a new factor
        _run([sys.executable, str(HERE / "quadwild_run.py"), str(prep / "input.obj"), str(work.parent / "qw"), str(out),
              str(knob or 1.0)], log)
        return out


class AutoRemesher:
    """AutoRemesher (huxingyi), MIT. Headless mode of the release build."""
    version_note = "release build, headless CLI"

    def __init__(self):
        exe = list((C.TOOLS / "autoremesher").rglob("autoremesher*.exe")) or \
              list((C.TOOLS / "autoremesher").rglob("*.exe"))
        self.exe = str(exe[0]) if exe else "autoremesher.exe"

    def first_knob(self, target):
        return target

    def next_knob(self, knob, got, target):
        return max(50, round(knob * target / max(got, 1)))

    def __call__(self, prep: Path, work: Path, knob, log: Path) -> Path:
        out = work / "out.obj"
        _run([self.exe, "-i", str(prep / "input.obj"), "-o", str(out), "--target-quads", str(int(knob)),
              "--report", str(work / "report.txt")], log)
        return out


REMESHERS = {"quadriflow": Quadriflow, "instant": InstantMeshes, "quadwild": QuadWild,
             "autoremesher": AutoRemesher}


def remesh_one(name: str, asset: str, force: bool = False) -> dict:
    d = C.run_dir(name, asset)
    rec_path = d / "run.json"
    if rec_path.exists() and not force:
        return json.loads(rec_path.read_text(encoding="utf-8"))
    info = C.prepare(asset)
    prep = C.OUT / "_prepared" / asset
    tool = REMESHERS[name]()
    target = info["target_quads"]
    rec = {"remesher": name, "asset": asset, "target_quads": target, "tool": tool.version_note,
           "attempts": [], "ok": False, "seconds": 0.0}
    log = d / "log.txt"
    log.write_text("", encoding="utf-8")
    knob = tool.first_knob(target)
    best = None
    for i in range(TRIES):
        work = d / f"try{i}"
        work.mkdir(exist_ok=True)
        att = {"knob": knob}
        try:
            with C.timed(att, "seconds"):
                path = tool(prep, work, knob, log)
            if not path.exists():
                raise RuntimeError("the tool wrote no output")
            V, F = read_obj(path)
            if not F:
                raise RuntimeError("the output has no faces")
            att["faces"] = len(F)
            att["ok"] = True
        except subprocess.TimeoutExpired:
            att.update(ok=False, error=f"timed out after {TIMEOUT_S} s")
        except Exception as e:  # noqa: BLE001 - every failure is a result here
            att.update(ok=False, error=str(e) or type(e).__name__)
            with open(log, "a", encoding="utf-8") as f:
                f.write(traceback.format_exc())
        rec["attempts"].append(att)
        rec["seconds"] = round(rec["seconds"] + att["seconds"], 2)
        print(f"  {name} {asset} try {i}: knob {knob} -> {att.get('faces', att.get('error'))} "
              f"({att['seconds']} s)", flush=True)
        if not att["ok"]:
            break
        if best is None or C.budget_error(att["faces"], target) < C.budget_error(best[1], target):
            best = (path, att["faces"], att["seconds"])
        if abs(att["faces"] / target - 1) <= TOLERANCE:
            break
        knob = tool.next_knob(knob, att["faces"], target)
    if best is not None:
        V, F = read_obj(best[0])
        write_obj(d / "quads.obj", C.to_metres(V, info), F)
        rec.update(ok=True, faces=best[1], last_try_s=best[2])
    else:
        rec["error"] = rec["attempts"][-1].get("error")
    C.write_json(rec_path, rec)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("remesher", choices=sorted(REMESHERS))
    ap.add_argument("--assets", default=",".join(C.ASSETS))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for asset in a.assets.split(","):
        rec = remesh_one(a.remesher, asset, a.force)
        print(json.dumps({k: rec.get(k) for k in ("remesher", "asset", "ok", "target_quads", "faces", "seconds",
                                                  "error")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
