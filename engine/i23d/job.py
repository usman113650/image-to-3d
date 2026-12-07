"""A job: what the user asked for. Plain data, so it can cross into the worker process and be saved."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


def default_home() -> Path:
    """Where caches and runs go. On the dev PC outputs live on D: (the HDD); elsewhere in the user cache."""
    env = os.environ.get("I23D_HOME")
    if env:
        return Path(env)
    if sys.platform == "win32" and Path("D:/").exists():
        return Path("D:/i23d_out")
    return Path.home() / ".cache" / "i23d"


class Job(BaseModel):
    model_config = ConfigDict(extra="forbid")

    images: list[Path]  # 1 to 4 images of one object
    size: str | None = None  # plain words, e.g. "about 90 cm tall"
    params: dict[str, dict[str, Any]] = Field(default_factory=dict)  # stage id -> param overrides
    formats: list[str] = Field(default_factory=lambda: ["glb"])
    out: Path | None = None  # where the exported files are copied; None = <home>/runs/<name>
    cache: Path | None = None  # None = <home>/cache
    use_cache: bool = True
    stop_after: str | None = None  # run up to and including this stage
    name: str | None = None
    strict: bool = False  # stop on a failed gate and use no fallbacks (the v1 behaviour; tests)

    def run_name(self) -> str:
        return self.name or (self.images[0].stem if self.images else "job")

    def cache_dir(self) -> Path:
        return self.cache or default_home() / "cache"

    def out_dir(self) -> Path:
        return self.out or default_home() / "runs" / self.run_name()
