"""R5: shape model settings against time and shape error, on cached prepared views.

  set I23D_SET=regression
  C:/i23d/venv/Scripts/python.exe scripts/r5/gen_variants.py --assets school_chair,armchair,drill,bust \
      --method B_few_photos --cache D:/i23d_out/r5/gen/cache --out D:/i23d_out/r5/gen/reg.json

For each asset: the prepared views come from the pipeline (cached), then the shape model (loaded once, kept)
runs each variant (seed, steps, octree resolution). Each raw mesh is scored against the ground truth after pose
and scale alignment (scripts/bakeoff/score.py, the M2 measure). A second seed at the default settings shows the
noise: a variant is "within noise" when its change is no bigger than what the seed alone changes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "engine"))
sys.path.insert(0, str(REPO / "scripts" / "regression"))
sys.path.insert(0, str(REPO / "scripts" / "bakeoff"))

from engine_table import REG  # noqa: E402

VARIANTS = [  # (name, seed, steps, resolution)
    ("default", 0, 5, 380),
    ("seed1", 1, 5, 380),
    ("oct256", 0, 5, 256),
    ("steps4", 0, 4, 380),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True)
    ap.add_argument("--method", default="B_few_photos")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default=",".join(v[0] for v in VARIANTS))
    a = ap.parse_args()

    from PIL import Image

    from i23d import generators as G
    from i23d import resources
    from i23d.job import Job
    from i23d.worker import Worker
    from score import score

    resources.apply_to_this_process()
    views = {}
    with Worker() as w:
        for asset in a.assets.split(","):
            job_dirs = {}
            meta = json.loads((REG / asset / "meta.json").read_text(encoding="utf-8"))
            job = Job(images=[REG / asset / p for p in meta["inputs"][a.method]], size=meta["size_hint"],
                      stop_after="prepare", name=f"r5gen_{asset}", cache=Path(a.cache))
            for ev in w.run(job):
                if ev["type"] == "stage_done":
                    job_dirs[ev["stage"]] = Path(ev["dir"])
            d = job_dirs["prepare"]
            names = json.loads((d / "result.json").read_text(encoding="utf-8"))["result"]["data"]["views"]
            views[asset] = [G.View(Image.open(d / f"{n}.png").convert("RGBA"), n) for n in names]

    gen = G.get(G.choose("auto", len(next(iter(views.values())))))
    want = set(a.variants.split(","))
    out = {}
    tmp = Path(tempfile.mkdtemp(prefix="r5gen_"))
    for asset, vs in views.items():
        gt = REG / asset / "gt" / "mesh.glb"
        row = {}
        for name, seed, steps, res in VARIANTS:
            if name not in want:
                continue
            t = time.perf_counter()
            m = gen.generate(vs, G.Hints(seed=seed, steps=steps, resolution=res))
            s = round(time.perf_counter() - t, 1)
            p = tmp / f"{asset}_{name}.ply"
            m.export(p)
            sc = score(str(p), str(gt))
            row[name] = {"s": s, "faces": len(m.faces), "chamfer_pct": sc["chamfer_pct"], "fscore_1": sc["fscore_1"]}
            print(asset, name, json.dumps(row[name]), flush=True)
        out[asset] = row
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
