"""R5: run the subset up to one stage on a seeded cache and print that stage's seconds and metrics.

  set I23D_SET=regression
  C:/i23d/venv/Scripts/python.exe scripts/r5/stage_bench.py --stage retopo --assets drill,bust \
      --method B_few_photos --cache D:/i23d_out/r5/rt/cache --out D:/i23d_out/r5/rt/reg.json

Seed the cache with the earlier stages first (copy their folders from a bench run's cache), so only the stage
under test runs. One worker for all assets, as the app keeps one open.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "engine"))
sys.path.insert(0, str(REPO / "scripts" / "regression"))

from engine_table import ORGANIC, REG  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--assets", required=True)
    ap.add_argument("--method", default="B_few_photos")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from i23d.job import Job
    from i23d.worker import Worker

    out = {}
    with Worker() as w:
        for asset in a.assets.split(","):
            meta = json.loads((REG / asset / "meta.json").read_text(encoding="utf-8"))
            job = Job(images=[REG / asset / p for p in meta["inputs"][a.method]], size=meta["size_hint"],
                      params={"generate": {"model": "auto"},
                              "retopo": {"kind": "organic" if asset in ORGANIC else "hard-surface"}},
                      stop_after=a.stage, name=f"{REG.name}_{asset}_{a.method}", cache=Path(a.cache))
            row = {}
            for ev in w.run(job):
                if ev["type"] == "stage_done" and ev["stage"] == a.stage:
                    row = {"s": ev.get("seconds"), "cached": ev.get("cached"), "dir": ev["dir"], **ev["metrics"]}
                if ev["type"] == "job_failed":
                    row = {"error": ev.get("error")}
            out[asset] = row
            print(asset, json.dumps(row), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
