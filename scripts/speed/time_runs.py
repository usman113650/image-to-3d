"""M9 speed profile: where the time goes, per stage, on this machine.

  python scripts/speed/time_runs.py [--assets a,b] [--method B_few_photos] [--cold] [--json out.json]
  python scripts/speed/time_runs.py --breakdown          # model load steps and Blender start-up only

Every run uses a fresh cache folder, so nothing is reused. --cold starts a new worker for every asset, the way
the first run after opening the app does (the model loads each time); without it one worker runs them all and
the model loads once. Prints one row per asset with the seconds of each stage, and the Blender calls inside it.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REG = REPO / "datasets" / "regression"
GENERATOR = "auto"
sys.path.insert(0, str(REPO / "engine"))
sys.path.insert(0, str(REPO / "scripts" / "regression"))

from engine_table import ASSETS, ORGANIC  # noqa: E402
from i23d.job import Job, default_home  # noqa: E402
from i23d.worker import Worker  # noqa: E402

LOAD_STEPS = r'''
import os, sys, time, json
t = time.perf_counter(); T = {}
def mark(k):
    global t
    T[k] = round(time.perf_counter() - t, 2); t = time.perf_counter()
import torch; mark("import_torch")
torch.zeros(1, device="cuda"); mark("cuda_init")
sys.path.insert(0, os.path.join(os.environ.get("I23D_THIRD_PARTY", r"C:\i23d\third_party"), "Hunyuan3D-2"))
os.environ.setdefault("HY3DGEN_MODELS", os.environ.get("I23D_MODELS", r"C:\i23d\models"))
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline; mark("import_hy3dgen")
repo, sub = sys.argv[1], sys.argv[2]
p = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(repo, subfolder=sub, use_safetensors=True, variant="fp16",
                                                     device="cpu", dtype=torch.float32); mark("from_pretrained")
p.enable_flashvdm(topk_mode="merge"); mark("flashvdm")
p.to("cpu", torch.float32); mark("to_fp32")
p.model.to("cuda"); torch.cuda.synchronize(); mark("dit_to_gpu")
print(json.dumps(T))
'''


def breakdown() -> dict:
    out = {}
    for repo, sub in (("tencent/Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv-turbo"),
                      ("tencent/Hunyuan3D-2mini", "hunyuan3d-dit-v2-mini-turbo")):
        t = time.perf_counter()
        p = subprocess.run([sys.executable, "-c", LOAD_STEPS, repo, sub], capture_output=True, text=True)
        wall = round(time.perf_counter() - t, 1)
        try:
            steps = json.loads(p.stdout.strip().splitlines()[-1])
        except Exception:
            steps = {"error": (p.stdout + p.stderr)[-800:]}
        out[repo] = {"wall_s": wall, **steps}
        print(repo, out[repo], flush=True)
    sys.path.insert(0, str(REPO / "engine" / "tests"))
    import blender_tools as BL

    exe = BL.find_blender()
    if exe and "python" not in Path(exe).name.lower():
        with tempfile.TemporaryDirectory() as d:
            s = Path(d) / "empty.py"
            s.write_text("import bpy\n")
            ts = []
            for _ in range(3):
                t = time.perf_counter()
                subprocess.run([exe, "-b", "--factory-startup", "--python", str(s)], capture_output=True)
                ts.append(round(time.perf_counter() - t, 2))
        out["blender_empty_start_s"] = ts
        print("blender empty start", ts, flush=True)
    return out


def run(assets: list[str], method: str, cold: bool, tag: str) -> list[dict]:
    cache = default_home() / "m9" / f"cache_{tag}"
    rows = []
    w = Worker()
    for asset in assets:
        meta = json.loads((REG / asset / "meta.json").read_text(encoding="utf-8"))
        images = [REG / asset / p for p in meta["inputs"][method]]
        job = Job(images=images, size=meta["size_hint"],
                  params={"retopo": {"kind": "organic" if asset in ORGANIC else "hard-surface"},
                          "generate": {"model": GENERATOR}},
                  formats=["glb", "fbx", "obj"], name=f"m9_{tag}_{asset}", cache=cache)
        if cold:
            w.close()
            w = Worker()
        t = time.perf_counter()
        row = {"asset": asset, "stages": {}, "blender": {}}
        last = {}
        for ev in w.run(job):
            if ev["type"] == "stage_done":
                row["stages"][ev["stage"]] = ev["seconds"]
                row["blender"][ev["stage"]] = ev.get("blender", [])
                if ev["stage"] == "generate":
                    row["load_s"] = ev["metrics"].get("load_s")
                    row["generate_s"] = ev["metrics"].get("generate_s")
                    row["free_ram_gb"] = ev["metrics"].get("free_ram_gb")
                    row["model_unloaded"] = ev["metrics"].get("model_unloaded", False)
            last = ev
        row["total_s"] = round(time.perf_counter() - t, 1)
        row["ok"] = last.get("type") == "job_done"
        row["error"] = last.get("error")
        rows.append(row)
        print(json.dumps(row), flush=True)
    w.close()
    return rows


def table(rows: list[dict]) -> str:
    stages = [s for s in rows[0]["stages"]] if rows else []
    head = "| asset | total s | " + " | ".join(stages) + " |\n|" + "-|" * (len(stages) + 2) + "\n"
    lines = []
    for r in rows:
        cells = []
        for s in stages:
            v = r["stages"].get(s, "")
            if s == "generate" and r.get("load_s") is not None:
                v = f"{v} (load {r['load_s']})"
            cells.append(str(v))
        lines.append(f"| {r['asset']} | {r['total_s']} | " + " | ".join(cells) + " |")
    if rows:
        mean = {s: sum(r["stages"].get(s, 0) for r in rows) / len(rows) for s in stages}
        lines.append(f"| **mean** | {sum(r['total_s'] for r in rows) / len(rows):.1f} | "
                     + " | ".join(f"{mean[s]:.1f}" for s in stages) + " |")
    return head + "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", default=",".join(ASSETS))
    ap.add_argument("--method", default="B_few_photos")
    ap.add_argument("--cold", action="store_true")
    ap.add_argument("--breakdown", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--generator", default="auto")
    a = ap.parse_args()
    global GENERATOR
    GENERATOR = a.generator
    out: dict = {}
    if a.breakdown:
        out["breakdown"] = breakdown()
    else:
        tag = a.tag or time.strftime("%m%d_%H%M%S")
        rows = run(a.assets.split(","), a.method, a.cold, tag)
        out["rows"] = rows
        print("\n" + table(rows))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
