from __future__ import annotations

from pathlib import Path

import trimesh

from ..stage import StageError


def load(path: Path) -> trimesh.Trimesh:
    m = trimesh.load(str(path), force="mesh", process=False)
    if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
        raise StageError(f"no triangles in {path.name}")
    return m


def save(m: trimesh.Trimesh, path: Path) -> None:
    m.export(str(path))


def stats(m: trimesh.Trimesh) -> dict:
    return {"verts": int(len(m.vertices)), "faces": int(len(m.faces)), "watertight": bool(m.is_watertight)}
