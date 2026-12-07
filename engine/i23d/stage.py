"""The stage contract. Every pipeline stage is a `Stage` subclass with:

* `id` and `version`: bump `version` whenever the stage's output for the same inputs changes, so old
  cached results are not reused;
* `Params`: a frozen pydantic model, the stage's settings (all have defaults);
* `needs`: the ids of earlier stages whose results it reads;
* `run(ctx, params) -> StageResult`: writes its files into `ctx.dir` and returns their names, small JSON
  values for later stages, one-line metrics, warnings (each with a suggested fix) and an optional preview;
* `gates`: thresholds on its metrics. A failed gate does not stop the job (PLAN2 R1): it becomes a quality
  flag in the report, with the next rung offered as a retry;
* `rungs`: the stage's fallback ladder, each a plain-words name and the settings that select it. When a stage
  raises, the pipeline runs it again on the next rung, down to the last one, which must always work (no Blender,
  no model, no network). Only a stage whose every rung fails stops the job.

A stage must be a pure function of (its version, its params, the results it needs, and the job fields it
names in `job_inputs`). That is what makes the cache in `cache.py` safe.
"""
from __future__ import annotations

import math
import operator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, ClassVar

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from .job import Job


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class StageError(Exception):
    """A failure the user can act on. `fix` says what to do about it."""

    def __init__(self, message: str, fix: str = ""):
        super().__init__(message)
        self.message, self.fix = message, fix


@dataclass
class Warn:
    code: str  # short, stable, for the UI and tests: "low_resolution", "rough_mask", ...
    message: str
    fix: str = ""


def finite(v: Any) -> Any:
    """v with every NaN or infinite float replaced by None, through dicts and lists."""
    if isinstance(v, dict):
        return {k: finite(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return type(v)(finite(x) for x in v)
    if isinstance(v, float) or type(v).__module__ == "numpy" and hasattr(v, "dtype") and v.dtype.kind == "f":
        return float(v) if math.isfinite(float(v)) else None
    return v


@dataclass
class StageResult:
    files: dict[str, str] = field(default_factory=dict)  # logical name -> file name inside the stage dir
    data: dict[str, Any] = field(default_factory=dict)  # small JSON values for later stages
    metrics: dict[str, Any] = field(default_factory=dict)  # one-line numbers for reports
    warnings: list[Warn] = field(default_factory=list)
    preview: str | None = None  # file name of a preview image, if the stage makes one

    def __post_init__(self) -> None:
        # a measurement that came out NaN or infinite (a degenerate mesh) is "not measured": JSON can't carry it,
        # and the app's result page failed to load on one (R1). Its gate then counts as missed.
        self.metrics = finite(self.metrics)
        self.data = finite(self.data)

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> "StageResult":
        return cls(files=d["files"], data=d["data"], metrics=d["metrics"],
                   warnings=[Warn(**w) for w in d["warnings"]], preview=d.get("preview"))


@dataclass
class Output:
    """A finished stage result as later stages see it: the result plus the folder its files are in."""
    stage: str
    dir: Path
    result: StageResult
    key: str

    def path(self, name: str) -> Path:
        try:
            return self.dir / self.result.files[name]
        except KeyError:
            raise KeyError(f"stage {self.stage!r} has no file {name!r} (has {sorted(self.result.files)})") from None

    @property
    def data(self) -> dict[str, Any]:
        return self.result.data


class Context:
    """What a running stage can see: the job, the results it needs, its own output folder, progress."""

    def __init__(self, job: "Job", dir: Path, inputs: dict[str, Output],
                 progress: Callable[[float, str], None] | None = None,
                 cancelled: Callable[[], bool] | None = None,
                 preview: Callable[[Path, str], None] | None = None):
        self.job, self.dir, self._inputs = job, dir, inputs
        self._progress = progress or (lambda f, m: None)
        self._cancelled = cancelled or (lambda: False)
        self._preview = preview or (lambda path, m: None)

    def input(self, stage_id: str) -> Output:
        try:
            return self._inputs[stage_id]
        except KeyError:
            raise KeyError(f"stage result {stage_id!r} not available; add it to `needs`") from None

    def progress(self, fraction: float, message: str = "") -> None:
        self._progress(max(0.0, min(1.0, fraction)), message)

    def preview(self, path: Path, message: str = "") -> None:
        """Show an early, rough result (a file outside the stage folder, which moves when the stage commits)."""
        self._preview(path, message)

    def check_cancelled(self) -> None:
        if self._cancelled():
            raise Cancelled()


class Cancelled(Exception):
    pass


@dataclass(frozen=True)
class Rung:
    """One fallback of a stage: `name` says in plain words what it does (the UI's "Retry with ..." button),
    `params` are the settings that select it (merged over the job's own settings for the stage)."""
    name: str
    params: dict[str, Any] = field(default_factory=dict)


_OPS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le, "==": operator.eq}


class Stage:
    id: ClassVar[str]
    version: ClassVar[int] = 1
    Params: ClassVar[type[Params]] = Params
    needs: ClassVar[tuple[str, ...]] = ()
    gates: ClassVar[dict[str, tuple[str, float]]] = {}  # metric -> (op, threshold), e.g. {"faces": (">", 0)}
    rungs: ClassVar[tuple[Rung, ...]] = ()  # fallbacks after the normal run, in order; the last always works
    title: ClassVar[str] = ""

    def job_inputs(self, job: "Job") -> dict[str, Any]:
        """The job fields this stage reads, as JSON. They go into the cache key."""
        return {}

    def run(self, ctx: Context, p: Any) -> StageResult:
        raise NotImplementedError

    def check_gates(self, metrics: dict[str, Any], skip_missing: bool = False) -> list[str]:
        """Gates the metrics miss. A missing metric fails, unless skip_missing (a fallback that can't measure
        it; the fallback is flagged on its own)."""
        failed = []
        for name, (op, limit) in self.gates.items():
            v = metrics.get(name)
            if v is None and skip_missing:
                continue
            if v is None or not _OPS[op](v, limit):
                failed.append(f"{self.id}.{name} = {'not measured' if v is None else v}, needs {op} {limit}")
        return failed
