"""Shape generators behind one interface: `generate(views, hints) -> raw mesh`.

The returned mesh is in the engine's frame (glTF: +Y up, front towards +Z), at any scale; the scale stage
sets the real size. Each adapter converts its model's own frame into this one (`to_engine`).

Only one model is kept in memory at a time (8 GB GPU, 16 GB RAM): `get()` unloads the previous one first.
The worker process keeps the loaded model between jobs, so a second job skips the load.
"""
from __future__ import annotations

import gc
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import trimesh
from PIL import Image

VIEW_NAMES = ("front", "right", "back", "left")  # camera at azimuth 0, 90, 180, 270 degrees


@dataclass
class View:
    image: Image.Image  # RGBA, object centred on a square, transparent background
    name: str  # one of VIEW_NAMES


@dataclass
class Hints:
    seed: int = 0
    steps: int | None = None  # None: the adapter's default
    resolution: int | None = None  # surface extraction resolution; None: the adapter's default
    extra: dict[str, Any] = field(default_factory=dict)


class Generator:
    key: ClassVar[str]
    title: ClassVar[str]
    licence: ClassVar[str]
    min_views: ClassVar[int] = 1
    max_views: ClassVar[int] = 1
    needs_gpu: ClassVar[bool] = True

    def load(self) -> None:
        """Load weights. Called once before the first generate()."""

    def unload(self) -> None:
        """Free memory. The default drops every attribute and empties the CUDA cache."""
        self.__dict__.clear()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def settings(self, hints: Hints) -> dict[str, Any]:
        """The settings actually used for these hints; recorded in the stage metrics."""
        return {}

    def generate(self, views: list[View], hints: Hints) -> trimesh.Trimesh:
        raise NotImplementedError


def _registry() -> dict[str, type[Generator]]:
    from .hunyuan import HunyuanMini, HunyuanMV
    from .placeholder import Placeholder

    return {g.key: g for g in (HunyuanMV, HunyuanMini, Placeholder)}


def available() -> dict[str, type[Generator]]:
    return _registry()


def choose(key: str, n_views: int) -> str:
    """`auto` picks the M2 default: Hunyuan3D-2mv for 2 to 4 views, Hunyuan3D-2mini for one image."""
    if key != "auto":
        return key
    return "hy-mv" if n_views >= 2 else "hy-mini"


_loaded: Generator | None = None


def get(key: str) -> Generator:
    global _loaded
    reg = _registry()
    if key not in reg:
        raise KeyError(f"unknown generator {key!r}; known: {sorted(reg)}")
    if _loaded is not None and _loaded.key == key:
        return _loaded
    if _loaded is not None:
        _loaded.unload()
        _loaded = None
    g = reg[key]()
    g.load()
    _loaded = g
    return g


def unload() -> None:
    """Drop the loaded model, if any (to give its RAM back to the stages after generate)."""
    global _loaded
    if _loaded is not None:
        _loaded.unload()
        _loaded = None


def loaded_key() -> str | None:
    return _loaded.key if _loaded is not None else None


def apply_frame(mesh: trimesh.Trimesh, to_engine: np.ndarray) -> trimesh.Trimesh:
    """Rotate a model's output into the engine frame. `to_engine` is a 3x3 rotation."""
    r = np.asarray(to_engine, dtype=np.float64)
    if not np.allclose(r, np.eye(3)):
        t = np.eye(4)
        t[:3, :3] = r
        mesh = mesh.copy()
        mesh.apply_transform(t)
    return mesh
