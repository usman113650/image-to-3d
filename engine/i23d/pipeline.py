"""Runs a job's stages, reusing cached results, and reports what happens as events.

A stage starts once every stage it needs is done, so stages that don't need each other run at the same time
(Pipeline.overlap); their events interleave, each carries its stage id.

Events are plain JSON dicts, so they can cross from the worker process and later go to the UI:
  {"type": "job_start", "stages": [...]}
  {"type": "stage_start", "stage", "index", "total"}
  {"type": "progress", "stage", "fraction", "message"}
  {"type": "preview", "stage", "file", "message"}           an early rough result (the shape, before it's final)
  {"type": "fallback", "stage", "failed", "error", "next"}  a rung failed; the stage runs again on the next one
  {"type": "stage_done", "stage", "cached", "seconds", "metrics", "warnings", "dir", "rung"}
  {"type": "quality", "stage", "kind", "message", "fix", "retry"}  something the asset is worse for (see below)
  {"type": "job_done", "out", "files", "report", "quality"}
  {"type": "job_failed", "stage", "error", "fix"}

Never stop (PLAN2 R1): a stage that raises runs again on its next rung (Stage.rungs), down to the last one,
which always works; a failed gate is kept as a quality flag and the job goes on. Flags have a kind: "fallback"
(a rung was used, or the stage fell back inside itself: a warning whose code starts with "fallback_") or
"gate" (a check missed its threshold; `retry` names the stage's next rung, for the UI's "Retry with ..."). The
flags go into report.json and quality.md next to the exported files. Only a stage whose every rung fails stops
the job, and Job.strict brings back the old behaviour (a failed gate stops it, no rungs) for tests.

Fault injection for tests: I23D_FAULT="uv,bake:0-1" makes the uv stage's normal run and the bake stage's
normal run and first rung raise, before they look in the cache.
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Callable

from pydantic import ValidationError

from .cache import Cache, stage_key
from .job import Job
from .stage import Cancelled, Context, Output, Stage, StageError, StageResult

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
    def __init__(self, stages: list[Stage] | None = None, overlap: bool | None = None):
        self.stages = stages if stages is not None else default_stages()
        # Overlap (R5): a stage starts as soon as the stages it needs are done, so independent ones run side by
        # side (collision on the CPU while the UVs, bake and texture are made). I23D_OVERLAP=0 runs them one by
        # one in list order, as before.
        self.overlap = os.environ.get("I23D_OVERLAP", "1") != "0" if overlap is None else overlap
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

        quality: list[dict] = []

        lock = threading.Lock()
        stop = threading.Event()  # a stage failed for good: the others stop at their next check

        def flag(f: dict) -> None:
            with lock:
                quality.append(f)
            emit({"type": "quality", **f})

        def halt() -> bool:
            return stop.is_set() or (cancelled is not None and cancelled())

        index = {s.id: i for i, s in enumerate(todo)}
        pending, running, failed = list(todo), {}, None
        serial = not self.overlap
        with ThreadPoolExecutor(max_workers=max(1, len(todo))) as pool:
            while True:
                if failed is None:
                    for stage in list(pending):
                        if serial and running:
                            break
                        if all(n in done for n in stage.needs):
                            pending.remove(stage)
                            inputs = {n: done[n] for n in stage.needs}
                            running[pool.submit(self._stage, stage, index[stage.id], len(todo), job, cache,
                                                inputs, emit, halt, flag)] = stage
                        elif serial:
                            break
                if not running:
                    break
                fin, _ = wait(running, return_when=FIRST_COMPLETED)
                for f in fin:
                    stage = running.pop(f)
                    out = f.result()
                    if isinstance(out, dict):  # the stage failed on every rung, or was cancelled
                        if failed is None:
                            failed = out
                        stop.set()
                    else:
                        done[stage.id], report[stage.id] = out
        if failed is not None:
            return _fail(emit, failed["stage"], failed["error"], failed["fix"], None, trace=failed.get("trace"))
        if pending:  # cannot happen: __init__ checks every need runs earlier
            return _fail(emit, pending[0].id, "stage inputs never became ready", "this is a bug", None)
        report = {s.id: report[s.id] for s in todo}
        return self._finish(job, done, report, emit, quality)


    def _stage(self, stage: Stage, i: int, total: int, job: Job, cache: Cache, inputs: dict[str, Output],
               emit: Emit, cancelled: Callable[[], bool], flag: Callable[[dict], None]):
        """Run one stage down its ladder. Returns (Output, report entry), or a dict saying why it failed (the
        caller emits job_failed once every running stage has stopped)."""
        emit({"type": "stage_start", "stage": stage.id, "index": i, "total": total})
        t0 = time.perf_counter()
        try:
            params = resolve_params(stage, job)
        except StageError as e:
            return {"stage": stage.id, "error": e.message, "fix": e.fix}
        ladder = [("", params)] + ([] if job.strict else _rungs(stage, job, params))
        failures: list[tuple[str, str, str, str | None]] = []  # (rung, error, fix, trace)
        for k, (rung, params) in enumerate(ladder):
            tmp = None
            try:
                _injected(stage.id, k)
                key = stage_key(stage.id, stage.version, params.model_dump(mode="json"),
                                stage.job_inputs(job), {n: inputs[n].key for n in stage.needs})
                result = cache.load(stage.id, key) if job.use_cache else None
                cached = result is not None
                if cached:
                    d = cache.dir_for(stage.id, key)
                else:
                    tmp = cache.new_temp_dir(stage.id)
                    ctx = Context(job, tmp, inputs,
                                  progress=lambda f, m, sid=stage.id: emit(
                                      {"type": "progress", "stage": sid, "fraction": f, "message": m}),
                                  cancelled=cancelled,
                                  preview=lambda path, m, sid=stage.id: emit(
                                      {"type": "preview", "stage": sid, "file": str(path), "message": m}))
                    ctx.check_cancelled()
                    result = stage.run(ctx, params)
                    d = cache.commit(stage.id, key, tmp, result)
                    tmp = None
                break
            except Cancelled:
                if tmp is not None:
                    shutil.rmtree(tmp, ignore_errors=True)
                return {"stage": stage.id, "error": "cancelled", "fix": ""}
            except Exception as e:  # noqa: BLE001  every failure gets the next rung
                if tmp is not None:
                    shutil.rmtree(tmp, ignore_errors=True)
                if isinstance(e, StageError):
                    failures.append((rung, e.message, e.fix, None))
                else:  # a bug, not a user error: keep the trace
                    failures.append((rung, f"{type(e).__name__}: {e}", "this is a bug; the trace is in the report",
                                     traceback.format_exc()[-4000:]))
                if k + 1 < len(ladder):
                    emit({"type": "fallback", "stage": stage.id, "failed": rung or "normal",
                          "error": failures[-1][1], "next": ladder[k + 1][0]})
        else:
            _, err, fix, trace = failures[-1]
            if len(failures) > 1:
                err = "; ".join(f"{r or 'normal'}: {m}" for r, m, _, _ in failures)
            return {"stage": stage.id, "error": err, "fix": fix, "trace": trace}

        seconds = round(time.perf_counter() - t0, 2)
        warnings = [w.__dict__ for w in result.warnings]
        entry = {"version": stage.version, "key": key[:24], "cached": cached, "seconds": seconds,
                 "metrics": result.metrics, "warnings": warnings, "dir": str(d),
                 "rung": rung or None, "failed_rungs": [
                     {"rung": r or "normal", "error": m, "fix": f, **({"trace": t} if t else {})}
                     for r, m, f, t in failures]}
        emit({"type": "stage_done", "stage": stage.id, "cached": cached, "seconds": seconds,
              "metrics": result.metrics, "warnings": warnings, "dir": str(d), "rung": rung or None})
        inner = [w for w in result.warnings if w.code.startswith("fallback_")]
        name = stage.title or stage.id
        if failures:  # one flag for the stage: why the normal method failed, and what the rung gave up
            flag({"stage": stage.id, "kind": "fallback", "rung": rung,
                  "message": f"{name}: used {rung} because {failures[0][1]}"
                             + "".join(f". {w.message}" for w in inner),
                  "fix": "; ".join(dict.fromkeys(f for f in [failures[0][2]] + [w.fix for w in inner] if f)),
                  "retry": None})
        else:  # the stage fell back inside itself
            for w in inner:
                flag({"stage": stage.id, "kind": "fallback", "rung": w.code, "message": f"{name}: {w.message}",
                      "fix": w.fix, "retry": None})
        failed = stage.check_gates(result.metrics, skip_missing=bool(failures or inner))
        if failed:
            if job.strict:
                return {"stage": stage.id, "error": "gate failed: " + "; ".join(failed),
                        "fix": "the stage result is cached; see its warnings"}
            # the rung after the one that ran; none when the stage already fell back inside itself (retopo's
            # auto method already tried its quad-dominant rung, so offering it again would change nothing)
            nxt = ladder[k + 1] if k + 1 < len(ladder) and not inner else None
            flag({"stage": stage.id, "kind": "gate", "rung": rung or None,
                  "message": f"{stage.title or stage.id}: " + "; ".join(failed),
                  "fix": "; ".join(list(dict.fromkeys(w.fix for w in result.warnings if w.fix))[:2]),
                  "retry": {"name": nxt[0], "params": _diff(nxt[1], resolve_params(stage, job))} if nxt else None})

        return Output(stage.id, d, result, key), entry

    def _finish(self, job: Job, done: dict[str, Output], report: dict, emit: Emit, quality: list[dict]) -> dict:
        out = job.out_dir()
        out.mkdir(parents=True, exist_ok=True)
        files = []
        if "export" in done:
            for name in done["export"].result.files:
                src = done["export"].path(name)
                shutil.copy2(src, out / src.name)
                files.append(str(out / src.name))
        rep = {"job": json.loads(job.model_dump_json()), "stages": report, "files": files, "quality": quality}
        (out / "report.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
        (out / "quality.md").write_text(quality_md(quality, [s.id for s in self.stages]), encoding="utf-8")
        ev = {"type": "job_done", "out": str(out), "files": files, "report": str(out / "report.json"),
              "quality": quality}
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


def _rungs(stage: Stage, job: Job, params) -> list[tuple[str, object]]:
    """The stage's rungs as (name, settings), each merged over the job's settings; rungs that give the settings
    already tried (the job picked a rung itself) are left out."""
    seen = [params.model_dump()]
    out = []
    for r in stage.rungs:
        p = stage.Params(**{**job.params.get(stage.id, {}), **r.params})
        if p.model_dump() not in seen:
            seen.append(p.model_dump())
            out.append((r.name, p))
    return out


def _diff(p, base) -> dict:
    """The settings of `p` that differ from `base`, as JSON (what a "Retry with ..." button sends)."""
    a, b = p.model_dump(mode="json"), base.model_dump(mode="json")
    return {k: v for k, v in a.items() if b.get(k) != v}


def _injected(stage_id: str, rung: int) -> None:
    spec = os.environ.get("I23D_FAULT", "")
    for item in filter(None, (x.strip() for x in spec.split(","))):
        sid, _, rng = item.partition(":")
        if sid != stage_id:
            continue
        lo, _, hi = (rng or "0").partition("-")
        if int(lo) <= rung <= int(hi or lo):
            raise StageError(f"injected fault (I23D_FAULT={spec})", "unset I23D_FAULT")


def quality_md(quality: list[dict], order: list[str]) -> str:
    """The quality report shipped with the asset: every fallback taken and every check missed, in plain words."""
    if not quality:
        return "# Quality report\n\nEvery stage ran its normal method and passed its checks.\n"
    lines = ["# Quality report", "", "This asset was made, but with the following compromises. Each says what "
             "happened and what to try.", ""]
    for f in sorted(quality, key=lambda f: order.index(f["stage"]) if f["stage"] in order else 99):
        what = "Fallback" if f["kind"] == "fallback" else "Check missed"
        lines.append(f"* **{what}, {f['stage']}**: {f['message']}")
        if f.get("retry"):
            lines.append(f"  Retry with: {f['retry']['name']} ({json.dumps(f['retry']['params'])})")
        if f.get("fix"):
            lines.append(f"  Try: {f['fix']}")
    return "\n".join(lines) + "\n"
