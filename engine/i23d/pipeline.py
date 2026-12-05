"""Runs a job's stages in order, reusing cached results, and reports what happens as events.

Events are plain JSON dicts, so they can cross from the worker process and later go to the UI:
  {"type": "job_start", "stages": [...]}
  {"type": "stage_start", "stage", "index", "total"}
  {"type": "progress", "stage", "fraction", "message"}
  {"type": "preview", "stage", "file", "message"}           an early rough result (the shape, before it's final)
  {"type": "stage_done", "stage", "cached", "seconds", "metrics", "warnings", "dir"}
  {"type": "job_done", "out", "files", "report"}
  {"type": "job_failed", "stage", "error", "fix"}
"""
from __future__ import annotations

import json
import shutil
import time
import traceback
from pathlib import Path
from typing import Callable

from pydantic import ValidationError

from . import blender as BL
from .cache import Cache, stage_key
from .job import Job
from .stage import Cancelled, Context, Output, Stage, StageError

Emit = Callable[[dict], None]


def default_stages() -> list[Stage]:
    from .stages import STAGES

    return [cls() for cls in STAGES]


def resolve_params(stage: Stage, job: Job):
    overrides = job.params.get(stage.id, {})
    try:
        return stage.Params(**overrides)
    except ValidationError as e:
        raise StageError(f"bad settings for stage {stage.id!r}: {e.errors(include_url=False)}",
                         f"see `i23d stages` for the settings of {stage.id!r}") from None


class Pipeline:
    def __init__(self, stages: list[Stage] | None = None):
        self.stages = stages if stages is not None else default_stages()
        ids = [s.id for s in self.stages]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate stage ids: {ids}")
        for i, s in enumerate(self.stages):
            missing = [n for n in s.needs if n not in ids[:i]]
            if missing:
                raise ValueError(f"stage {s.id!r} needs {missing}, which do not run before it")

    def stage_ids(self) -> list[str]:
        return [s.id for s in self.stages]

    def run(self, job: Job, emit: Emit | None = None, cancelled: Callable[[], bool] | None = None) -> dict:
        """Run the job. Returns the final event (job_done or job_failed); every event also goes to `emit`."""
        emit = emit or (lambda e: None)
        ids = self.stage_ids()
        if job.stop_after and job.stop_after not in ids:
            ev = {"type": "job_failed", "stage": None, "error": f"unknown stage {job.stop_after!r}",
                  "fix": f"use one of {ids}"}
            emit(ev)
            return ev
        unknown = sorted(set(job.params) - set(ids))
        if unknown:
            ev = {"type": "job_failed", "stage": None, "error": f"settings for unknown stages {unknown}",
                  "fix": f"stages are {ids}"}
            emit(ev)
            return ev
        todo = self.stages[: ids.index(job.stop_after) + 1] if job.stop_after else self.stages
        cache = Cache(job.cache_dir())
        done: dict[str, Output] = {}
        report: dict[str, dict] = {}
        emit({"type": "job_start", "stages": [s.id for s in todo]})

        for i, stage in enumerate(todo):
            emit({"type": "stage_start", "stage": stage.id, "index": i, "total": len(todo)})
            t0 = time.perf_counter()
            tmp = None
            BL.CALLS.clear()
            try:
                params = resolve_params(stage, job)
                key = stage_key(stage.id, stage.version, params.model_dump(mode="json"),
                                stage.job_inputs(job), {n: done[n].key for n in stage.needs})
                result = cache.load(stage.id, key) if job.use_cache else None
                cached = result is not None
                if cached:
                    d = cache.dir_for(stage.id, key)
                else:
                    tmp = cache.new_temp_dir(stage.id)
                    ctx = Context(job, tmp, {n: done[n] for n in stage.needs},
                                  progress=lambda f, m, sid=stage.id: emit(
                                      {"type": "progress", "stage": sid, "fraction": f, "message": m}),
                                  cancelled=cancelled,
                                  preview=lambda path, m, sid=stage.id: emit(
                                      {"type": "preview", "stage": sid, "file": str(path), "message": m}))
                    ctx.check_cancelled()
                    result = stage.run(ctx, params)
                    d = cache.commit(stage.id, key, tmp, result)
                    tmp = None
            except Cancelled:
                return _fail(emit, stage.id, "cancelled", "", tmp)
            except StageError as e:
                return _fail(emit, stage.id, e.message, e.fix, tmp)
            except Exception as e:  # a bug, not a user error: keep the trace
                return _fail(emit, stage.id, f"{type(e).__name__}: {e}", "this is a bug; the trace is in the event",
                             tmp, trace=traceback.format_exc()[-4000:])

            done[stage.id] = Output(stage.id, d, result, key)
            seconds = round(time.perf_counter() - t0, 2)
            warnings = [w.__dict__ for w in result.warnings]
            blender = [list(c) for c in BL.CALLS]  # Blender processes this stage started: [script, seconds]
            report[stage.id] = {"version": stage.version, "key": key[:24], "cached": cached, "seconds": seconds,
                                "blender": blender, "metrics": result.metrics, "warnings": warnings, "dir": str(d)}
            emit({"type": "stage_done", "stage": stage.id, "cached": cached, "seconds": seconds, "blender": blender,
                  "metrics": result.metrics, "warnings": warnings, "dir": str(d)})
            failed = stage.check_gates(result.metrics)
            if failed:
                return _fail(emit, stage.id, "gate failed: " + "; ".join(failed),
                             "the stage result is cached; see its warnings", None)

        return self._finish(job, done, report, emit)

    def _finish(self, job: Job, done: dict[str, Output], report: dict, emit: Emit) -> dict:
        out = job.out_dir()
        out.mkdir(parents=True, exist_ok=True)
        files = []
        if "export" in done:
            for name in done["export"].result.files:
                src = done["export"].path(name)
                shutil.copy2(src, out / src.name)
                files.append(str(out / src.name))
        rep = {"job": json.loads(job.model_dump_json()), "stages": report, "files": files}
        (out / "report.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
        ev = {"type": "job_done", "out": str(out), "files": files, "report": str(out / "report.json")}
        emit(ev)
        return ev


def _fail(emit: Emit, stage: str | None, error: str, fix: str, tmp: Path | None, trace: str | None = None) -> dict:
    if tmp is not None:
        shutil.rmtree(tmp, ignore_errors=True)
    ev = {"type": "job_failed", "stage": stage, "error": error, "fix": fix}
    if trace:
        ev["trace"] = trace
    emit(ev)
    return ev
