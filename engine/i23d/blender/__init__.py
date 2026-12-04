"""Running Blender headless for the stages that need it (uv, bake).

Each call is one Blender process: `blender -b --factory-startup --python <script> -- <job.json>`. The job file
names its inputs and outputs; meshes cross as .npz (vertices, polygon sizes, polygon corners, and per-corner
UVs), so Blender never re-orders or re-orients them and there is no axis conversion to get wrong.

Blender is found at $I23D_BLENDER, else the Blender 4.5 LTS install on the PC, else `blender` on PATH.
$I23D_BLENDER may also name a Python that has the `bpy` module (`pip install bpy`), which is how the cloud
sessions and the tests run the same scripts without a Blender install.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from .. import resources as R

SCRIPTS = Path(__file__).parent
DEFAULT = r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"
TIMEOUT_S = 1800
CALLS: list[tuple[str, float]] = []  # (script, wall seconds) of each call; the pipeline reads and clears it per stage


class BlenderError(Exception):
    pass


def find_blender() -> str | None:
    env = os.environ.get("I23D_BLENDER") or os.environ.get("BLENDER")
    if env:
        return env if Path(env).exists() else None
    if Path(DEFAULT).exists():
        return DEFAULT
    return shutil.which("blender")


def run(script: str, job: dict, work: Path, timeout: int = TIMEOUT_S) -> dict:
    """Run `script` (a file in this folder) on `job`; returns the JSON the script wrote to job["result"]."""
    exe = find_blender()
    if exe is None:
        raise BlenderError("Blender isn't installed (or I23D_BLENDER points nowhere)")
    work.mkdir(parents=True, exist_ok=True)
    job = {**job, "result": str(work / f"{Path(script).stem}_result.json")}
    jp = work / f"{Path(script).stem}_job.json"
    jp.write_text(json.dumps(job), encoding="utf-8")
    path = str(SCRIPTS / script)
    if "python" in Path(exe).name.lower():
        cmd = [exe, path, "--", str(jp)]
    else:
        cmd = [exe, "-b", "--factory-startup", "-t", str(R.threads()), "--python-exit-code", "1", "--python", path,
               "--", str(jp)]
    t = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **R.popen_kwargs())
    except subprocess.TimeoutExpired:
        raise BlenderError(f"Blender took longer than {timeout} s on {script}") from None
    finally:
        CALLS.append((Path(script).stem, round(time.perf_counter() - t, 2)))
    log = work / f"{Path(script).stem}_log.txt"
    log.write_text(p.stdout + p.stderr, encoding="utf-8", errors="replace")
    res = Path(job["result"])
    if p.returncode != 0 or not res.exists():
        tail = (p.stdout + p.stderr).strip().splitlines()[-6:]
        raise BlenderError(f"Blender failed on {script} (exit code {p.returncode}): " + " | ".join(tail))
    return json.loads(res.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- mesh exchange

def save_mesh(path: Path, verts: np.ndarray, faces: list[list[int]], uv: np.ndarray | None = None) -> None:
    sizes = np.asarray([len(f) for f in faces], np.int32)
    corners = np.asarray([i for f in faces for i in f], np.int32)
    arrays = {"verts": np.asarray(verts, np.float64), "sizes": sizes, "corners": corners}
    if uv is not None:
        arrays["uv"] = np.asarray(uv, np.float64).reshape(-1, 2)
    np.savez(path, **arrays)


def load_mesh(path: Path) -> tuple[np.ndarray, list[list[int]], np.ndarray | None]:
    d = np.load(path)
    sizes, corners = d["sizes"], d["corners"]
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    faces = [corners[s:s + n].tolist() for s, n in zip(starts, sizes)]
    return d["verts"], faces, (d["uv"] if "uv" in d.files else None)
