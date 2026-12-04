"""Run the uv and bake stages on saved retopo results, without the rest of the pipeline.

  python scripts/uv/run_stages.py <in_dir> <out_dir> [--assets a,b] [--stages uv,bake] [--set uv.packer=blender]

<in_dir>/<asset>/ holds quads.obj, highpoly.ply and the job's report.json (the retopo stage's files and
metrics, as copied from D:\\i23d_out\\runs and the cache). Each stage writes into <out_dir>/<asset>/<stage>/;
one JSON line per asset and stage is printed and collected in <out_dir>/results.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "engine"))

from i23d.job import Job  # noqa: E402
from i23d.stage import Context, Output, StageResult  # noqa: E402
from i23d.stages import Bake, UV  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--assets", default=None)
    ap.add_argument("--stages", default="uv,bake")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    over: dict[str, dict] = {}
    for s in a.set:
        k, v = s.split("=", 1)
        st, name = k.split(".", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        over.setdefault(st, {})[name] = v
    assets = a.assets.split(",") if a.assets else sorted(p.name for p in a.inp.iterdir() if p.is_dir())
    rp = a.out / "results.json"
    allres = json.loads(rp.read_text()) if rp.exists() else {}
    for asset in assets:
        src = a.inp / asset
        rep = json.loads((src / "report.json").read_text(encoding="utf-8"))["stages"]["retopo"]
        done = {"retopo": Output("retopo", src, StageResult(files={"mesh": "quads.obj", "highpoly": "highpoly.ply"},
                                                            data={"budget": {"platform": "pc"}},
                                                            metrics=rep["metrics"]), "retopo")}
        job = Job(images=[src / "report.json"], name=asset)
        for cls in (UV, Bake):
            stage = cls()
            if stage.id not in a.stages.split(","):
                prev = a.out / asset / stage.id / "result.json"
                if prev.exists():
                    done[stage.id] = Output(stage.id, prev.parent, StageResult.from_json(json.loads(prev.read_text())),
                                            stage.id)
                continue
            d = a.out / asset / stage.id
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True)
            ctx = Context(job, d, {n: done[n] for n in stage.needs})
            t0 = time.perf_counter()
            res = stage.run(ctx, stage.Params(**over.get(stage.id, {})))
            secs = round(time.perf_counter() - t0, 1)
            (d / "result.json").write_text(json.dumps(res.to_json(), indent=1))
            done[stage.id] = Output(stage.id, d, res, stage.id)
            failed = stage.check_gates(res.metrics)
            row = {"seconds": secs, **res.metrics, "gates_failed": failed,
                   "warnings": [w.code for w in res.warnings]}
            allres.setdefault(asset, {})[stage.id] = row
            print(asset, stage.id, json.dumps(row), flush=True)
            rp.write_text(json.dumps(allres, indent=1))


if __name__ == "__main__":
    main()
