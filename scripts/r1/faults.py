"""Fault injection (PLAN2 R1): make every stage fail on its normal method and on every rung but the last, and
check that the job still exports.

  C:/i23d/venv/Scripts/python.exe scripts/r1/faults.py [--asset drill] [--method B_few_photos]
      [--stages ingest,uv,...] [--out D:/i23d_out/r1/faults]

One run without faults first (it fills the cache, so each fault run only redoes the failed stage and the ones
after it). Writes rows.json and faults.md (one row per stage: exported?, rung used, files, quality flags).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "engine"))
REG = REPO / "datasets" / "regression"

from i23d.job import Job  # noqa: E402
from i23d.pipeline import Pipeline  # noqa: E402


def job_for(asset: str, method: str, name: str) -> Job:
    meta = json.loads((REG / asset / "meta.json").read_text(encoding="utf-8"))
    return Job(images=[REG / asset / p for p in meta["inputs"][method]], size=meta["size_hint"],
               formats=["glb", "fbx", "obj"], name=name)


def run(pipe: Pipeline, job: Job, fault: str) -> dict:
    os.environ["I23D_FAULT"] = fault
    t = time.perf_counter()
    events = []
    try:
        last = pipe.run(job, emit=events.append)
    finally:
        os.environ.pop("I23D_FAULT", None)
    rungs = {e["stage"]: e.get("rung") for e in events if e["type"] == "stage_done"}
    return {"fault": fault, "ok": last["type"] == "job_done", "error": last.get("error"),
            "seconds": round(time.perf_counter() - t, 1),
            "rung": {k: v for k, v in rungs.items() if v},
            "files": sorted(Path(f).name for f in last.get("files", [])),
            "quality": [f"{q['kind']} {q['stage']}: {q['message']}" for q in last.get("quality", [])]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", default="drill")
    ap.add_argument("--method", default="B_few_photos")
    ap.add_argument("--stages", default=None)
    ap.add_argument("--out", default="D:/i23d_out/r1/faults")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pipe = Pipeline()
    stages = a.stages.split(",") if a.stages else pipe.stage_ids()
    rows = [run(pipe, job_for(a.asset, a.method, f"r1fault_{a.asset}_none"), "")]
    print(json.dumps(rows[-1]), flush=True)
    for st in pipe.stages:
        if st.id not in stages:
            continue
        n = len(st.rungs)  # ladder: 0 = normal, 1..n = rungs; fail all but the last
        fault = f"{st.id}:0-{n - 1}" if n else f"{st.id}:0"
        rows.append(run(pipe, job_for(a.asset, a.method, f"r1fault_{a.asset}_{st.id}"), fault))
        print(json.dumps(rows[-1]), flush=True)
        (out / "rows.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    exported = sum(r["ok"] and any(f.endswith(".glb") for f in r["files"]) for r in rows[1:])
    md = [f"# Fault injection: {a.asset} ({a.method})", "",
          f"{exported} of {len(rows) - 1} faulted jobs exported.", "",
          "| fault | exported | rung used | files | quality flags | s |", "|-|-|-|-|-|-|"]
    for r in rows:
        md.append(f"| {r['fault'] or 'none'} | {'yes' if r['ok'] else 'NO: ' + str(r['error'])[:80]} | "
                  f"{', '.join(f'{k}: {v}' for k, v in r['rung'].items()) or '-'} | {len(r['files'])} | "
                  f"{len(r['quality'])} | {r['seconds']} |")
    (out / "faults.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
