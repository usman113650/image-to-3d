"""The job worker: one long-lived process that runs jobs one at a time and streams their events back.

Why a separate process: the shape model holds several GB of GPU and system memory, and a crash or a hard
cancel inside model code must not take down the CLI or (from M8) the UI server. The worker keeps the last
model loaded between jobs, so a second job skips the load.

  with Worker() as w:
      for ev in w.run(job):   # events as in pipeline.py
          ...

`preload(key)` loads a shape model ahead of the first job (the app calls it when it opens and when images are
added), so the load overlaps with the user choosing the size and settings. A job sent meanwhile waits for it.

Soft cancel (`cancel()`) stops at the next check between stages or inside a stage's loop. Model inference
can't be interrupted, so `kill()` ends the process; the next `run()` starts a fresh one.
"""
from __future__ import annotations

import multiprocessing as mp
import queue
import uuid
from typing import Iterator

from .job import Job

_STOP = "stop"
_PRELOAD = "preload"


def _loop(jobs, events, cancel) -> None:
    from . import resources

    resources.apply_to_this_process()  # before numpy/torch load, so their thread pools see the cap
    _exit_with_parent()
    from .pipeline import Pipeline

    pipe = Pipeline()
    while True:
        msg = jobs.get()
        if msg == _STOP:
            return
        if msg[0] == _PRELOAD:
            _preload(msg[1], events)
            continue
        job_id, job_json = msg
        cancel.clear()

        def emit(ev, job_id=job_id):
            events.put({**ev, "job": job_id})

        try:
            pipe.run(Job.model_validate_json(job_json), emit=emit, cancelled=cancel.is_set)
        except BaseException as e:  # never let one job kill the loop silently
            emit({"type": "job_failed", "stage": None, "error": f"worker: {type(e).__name__}: {e}", "fix": ""})


def _exit_with_parent(poll_s: float = 2.0) -> None:
    """End this process when the app or CLI that started it is gone. `daemon=True` only covers a clean exit; after
    a crash or a killed terminal on Windows an orphaned worker kept the model (many GB) in memory for hours."""
    import os
    import threading

    parent = mp.parent_process()
    if parent is None:
        return

    def watch():
        while parent.is_alive():
            parent.join(poll_s)
        os._exit(0)

    threading.Thread(target=watch, daemon=True, name="i23d-parent-watch").start()


def _preload(key: str, events) -> None:
    import time

    from . import generators as G

    t = time.perf_counter()
    try:
        if G.loaded_key() != key:
            G.get(key)
        events.put({"type": "preload_done", "job": _PRELOAD, "key": key, "seconds": round(time.perf_counter() - t, 1)})
    except BaseException as e:  # no GPU, missing weights: the job will say so with its fix
        events.put({"type": "preload_failed", "job": _PRELOAD, "key": key, "error": f"{type(e).__name__}: {e}"})


class Worker:
    def __init__(self) -> None:
        self._ctx = mp.get_context("spawn")  # same on Windows and Linux; CUDA can't be forked anyway
        self._proc = None

    def start(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            return
        self._jobs, self._events, self._cancel = self._ctx.Queue(), self._ctx.Queue(), self._ctx.Event()
        self._proc = self._ctx.Process(target=_loop, args=(self._jobs, self._events, self._cancel),
                                       name="i23d-worker", daemon=True)
        self._proc.start()

    def run(self, job: Job, poll_s: float = 0.5) -> Iterator[dict]:
        """Submit a job and yield its events until it is done or failed."""
        self.start()
        job_id = uuid.uuid4().hex[:12]
        self._jobs.put((job_id, job.model_dump_json()))
        while True:
            try:
                ev = self._events.get(timeout=poll_s)
            except queue.Empty:
                if not self._proc.is_alive():
                    yield {"type": "job_failed", "job": job_id, "stage": None,
                           "error": f"worker process ended (exit code {self._proc.exitcode})",
                           "fix": "out of memory is the usual cause; close other GPU programs and retry"}
                    self._proc = None
                    return
                continue
            if ev.get("job") != job_id:
                continue  # left over from a killed job
            yield ev
            if ev["type"] in ("job_done", "job_failed"):
                return

    def preload(self, key: str) -> None:
        """Load the shape model `key` in the background, if it isn't loaded yet. Returns at once."""
        self.start()
        self._jobs.put((_PRELOAD, key))

    def cancel(self) -> None:
        if self._proc is not None:
            self._cancel.set()

    def kill(self) -> None:
        if self._proc is not None:
            self._proc.kill()
            self._proc.join(5)
            self._proc = None

    def close(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            self._jobs.put(_STOP)
            self._proc.join(10)
            if self._proc.is_alive():
                self._proc.kill()
        self._proc = None

    def __enter__(self) -> "Worker":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()
