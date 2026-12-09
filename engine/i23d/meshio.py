"""Polygon meshes with per-corner UVs as .npz: vertices, polygon sizes, polygon corners, and per-corner UVs.

Stages pass meshes this way so nothing re-orders or re-orients them (and there is no axis conversion to get
wrong). It was Blender's exchange format; the stages keep it without Blender.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def save_mesh(path: Path, verts: np.ndarray, faces: list[list[int]], uv: np.ndarray | None = None) -> None:
    sizes = np.asarray([len(f) for f in faces], np.int32)
    corners = np.asarray([i for f in faces for i in f], np.int32)
    arrays = {"verts": np.asarray(verts, np.float64), "sizes": sizes, "corners": corners}
    if uv is not None:
        arrays["uv"] = np.asarray(uv, np.float64).reshape(-1, 2)
    np.savez(path, **arrays)


def load_mesh(path: Path) -> tuple[np.ndarray, list[list[int]], np.ndarray | None]:
    d = np.load(path)
    sizes, corners = d["sizes"], d["corners"]
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    faces = [corners[s:s + n].tolist() for s, n in zip(starts, sizes)]
    return d["verts"], faces, (d["uv"] if "uv" in d.files else None)
