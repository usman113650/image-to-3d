"""Blender script (test tool only): the old bake check's Cycles renders for a given normal map, so a ray-cast
bake can be judged by the same check the Blender bake was. Reuses render_views from the old Blender bake
script, read from git (removed from the app in R4 PR 6; last at 1de45f5:engine/i23d/blender/bake.py).

  blender -b --factory-startup --python scripts/r4/blender_render_check.py -- job.json
  job: {"low": low.npz, "high": high.npz, "normal": normal.png, "out_dir": dir, "views": [[az, el], ...],
        "view_res": 384, "low_normals": .npy (optional: custom normals, glTF axes)}
"""
import json
import subprocess
import sys
from pathlib import Path

import bpy
import numpy as np

REPO = Path(__file__).resolve().parents[2]
src = "1de45f5:engine/i23d/blender/bake.py"
code = subprocess.run(["git", "-C", str(REPO), "show", src], capture_output=True, text=True, encoding="utf-8",
                      check=True).stdout
code = code[: code.rindex("\nmain()")]  # the functions only
ns = {"__name__": "bake_lib"}
exec(compile(code, src, "exec"), ns)

job = json.loads(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8").read())
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
ns["setup_cycles"](job)
low = ns["build"]("low", job["low"])
high = ns["build"]("high", job["high"])
if job.get("low_normals"):
    R = np.asarray(ns["Y2Z"].to_3x3())
    n = np.load(job["low_normals"]).astype(np.float64) @ R.T
    low.data.normals_split_custom_set_from_vertices([tuple(v) for v in n])
ns["render_views"](job, low, high, job["normal"])
Path(job["out_dir"], "done.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
