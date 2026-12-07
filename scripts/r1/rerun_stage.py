"""Run one stage again on cached inputs, without the rest of the pipeline (R1 debugging and fault tests).

  C:/i23d/venv/Scripts/python.exe scripts/r1/rerun_stage.py uv D:/i23d_out/cache/retopo/<key> --out <dir>
      [--param name=value ...]

The input folders are cached stage results (result.json + files). `uv` needs one retopo folder. Prints the
metrics, warnings and gate failures as JSON; the stage's files land in --out.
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
from i23d.stages import STAGES  # noqa: E402


def load_output(d: Path) -> Output:
    stored = json.loads((d / "result.json").read_text(encoding="utf-8"))
    return Output(stored["stage"], d, StageResult.from_json(stored["result"]), stored["key"])


def rerun(stage_id: str, inputs: list[Path], out: Path, params: dict | None = None) -> dict:
    stage = next(cls() for cls in STAGES if cls.id == stage_id)
    outs = {o.stage: o for o in map(load_output, inputs)}
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    job = Job(images=[])
    ctx = Context(job, out, outs)
    t = time.perf_counter()
    try:
        res = stage.run(ctx, stage.Params(**(params or {})))
    except Exception as e:  # report it, the caller compares runs
        return {"stage": stage_id, "error": f"{type(e).__name__}: {e}", "seconds": round(time.perf_counter() - t, 1)}
    return {"stage": stage_id, "seconds": round(time.perf_counter() - t, 1), "metrics": res.metrics, "data": {k: v for k, v in res.data.items() if k in ("pack", "tries")},
            "warnings": [w.code for w in res.warnings], "gates_failed": stage.check_gates(res.metrics)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--param", action="append", default=[])
    a = ap.parse_args()
    params = {}
    for kv in a.param:
        k, v = kv.split("=", 1)
        params[k] = json.loads(v) if v[:1] in "0123456789-[{tf" else v
    print(json.dumps(rerun(a.stage, a.inputs, a.out, params), default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
