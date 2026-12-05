"""Where a stage spends its time: re-run chosen stages of cached runs under cProfile.

  python scripts/speed/stage_profile.py <cache dir> --stages uv,materials,collision [--assets school_chair]
                                        [--method B_few_photos] [--top 25] [--out folder]

Every other stage comes from the cache (run time_runs.py with that cache first). The chosen stages run again in
this process, are written back to the cache with the same key, and their profiles are printed (cumulative time)
and saved as .prof files for snakeviz. Blender's own time shows as subprocess waits; the report's "blender" list
splits it by script.
"""
from __future__ import annotations

import argparse
import cProfile
import io
import json
import pstats
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REG = REPO / "datasets" / "regression"
GENERATOR = "auto"
sys.path.insert(0, str(REPO / "engine"))
sys.path.insert(0, str(REPO / "scripts" / "regression"))

from engine_table import ASSETS, ORGANIC  # noqa: E402
from i23d import cache as C  # noqa: E402
from i23d import resources  # noqa: E402
from i23d.job import Job  # noqa: E402
from i23d.pipeline import Pipeline  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("--stages", required=True)
    ap.add_argument("--assets", default=",".join(ASSETS))
    ap.add_argument("--method", default="B_few_photos")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--out", default=None)
    ap.add_argument("--generator", default="auto")
    a = ap.parse_args()
    global GENERATOR
    GENERATOR = a.generator
    resources.apply_to_this_process()
    stages = a.stages.split(",")
    load = C.Cache.load
    C.Cache.load = lambda self, sid, key: None if sid in stages else load(self, sid, key)
    pipe = Pipeline()
    order = pipe.stage_ids()
    last = max(stages, key=order.index)
    out = Path(a.out) if a.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    for asset in a.assets.split(","):
        meta = json.loads((REG / asset / "meta.json").read_text(encoding="utf-8"))
        job = Job(images=[REG / asset / p for p in meta["inputs"][a.method]], size=meta["size_hint"],
                  params={"retopo": {"kind": "organic" if asset in ORGANIC else "hard-surface"},
                          "generate": {"model": GENERATOR}},
                  formats=["glb", "fbx", "obj"], name=f"m9_prof_{asset}", cache=Path(a.cache), stop_after=last)
        profs: dict[str, cProfile.Profile] = {}
        orig_run = {}
        for st in pipe.stages:
            if st.id in stages:
                orig_run[st.id] = st.run

                def wrapped(ctx, p, _sid=st.id, _run=st.run):
                    pr = cProfile.Profile()
                    profs[_sid] = pr
                    return pr.runcall(_run, ctx, p)

                st.run = wrapped
        times = {}
        ev = pipe.run(job, emit=lambda e: times.__setitem__(e["stage"], (e["seconds"], e.get("blender")))
                      if e["type"] == "stage_done" else None)
        for st in pipe.stages:
            if st.id in orig_run:
                st.run = orig_run[st.id]
        print(f"\n===== {asset}: {ev['type']} {ev.get('error', '')}")
        for sid in stages:
            if sid not in profs:
                continue
            sec, bl = times.get(sid, (None, None))
            print(f"\n--- {asset} / {sid}: {sec} s, blender calls {bl}")
            s = io.StringIO()
            pstats.Stats(profs[sid], stream=s).sort_stats("cumulative").print_stats(a.top)
            print(s.getvalue())
            if out:
                profs[sid].dump_stats(str(out / f"{asset}_{sid}.prof"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
