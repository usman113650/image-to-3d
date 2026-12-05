"""Quad remeshing with AutoRemesher (huxingyi/autoremesher, MIT), picked in the M4 comparison
(docs/stages/retopo.md).

AutoRemesher is a separate program run in headless mode, one process per try, so a crash or a hang can't take
the worker down. It is found at $I23D_AUTOREMESHER, else under C:\\i23d\\tools\\autoremesher (or
$I23D_TOOLS/autoremesher), else on PATH.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh

from . import resources as R
from .quality import read_obj, write_obj

TOOLS = Path(os.environ.get("I23D_TOOLS", r"C:\i23d\tools"))
MAX_INPUT_TRIS = 200_000
MIN_PIECE_DIAG = 0.02  # pieces under 2 % of the object's diagonal are marching-cubes crumbs
TIMEOUT_S = 900


class RemeshError(Exception):
    pass


def find_autoremesher() -> str | None:
    env = os.environ.get("I23D_AUTOREMESHER")
    if env:
        return env if Path(env).exists() else None
    base = TOOLS / "autoremesher"
    if base.exists():
        hits = sorted(base.rglob("autoremesher*.exe")) or sorted(base.rglob("autoremesher"))
        hits = [h for h in hits if h.is_file()]
        if hits:
            return str(hits[0])
    return shutil.which("autoremesher")


# ---------------------------------------------------------------- clean-up before remeshing

@dataclass
class Cleaned:
    reference: trimesh.Trimesh  # full resolution, the mesh quality is measured against
    input: trimesh.Trimesh  # what the remesher gets: decimated and normalised
    centre: np.ndarray
    scale: float  # input = (reference - centre) * scale
    notes: list[str] = field(default_factory=list)


def clean(mesh: trimesh.Trimesh) -> Cleaned:
    """Drop what any generated mesh can carry and no remesher should have to handle: duplicate and zero-area
    faces, tiny floating pieces, non-manifold edges and vertices. Then decimate to at most 200k triangles and
    scale to a bounding-box diagonal of 1 (remeshers have absolute tolerances; objects range from 8 cm to 1 m)."""
    notes = []
    try:
        import pymeshlab as ml
    except ImportError:
        ml = None
    if ml is not None:
        ms = ml.MeshSet()
        ms.add_mesh(ml.Mesh(vertex_matrix=np.asarray(mesh.vertices, np.float64),
                            face_matrix=np.asarray(mesh.faces, np.int32)))
        ms.meshing_remove_duplicate_vertices()
        ms.meshing_remove_duplicate_faces()
        ms.meshing_remove_null_faces()
        ms.meshing_remove_connected_component_by_diameter(mincomponentdiag=ml.PercentageValue(100 * MIN_PIECE_DIAG))
        ms.meshing_repair_non_manifold_edges()
        ms.meshing_repair_non_manifold_vertices()
        ms.meshing_remove_unreferenced_vertices()
        cur = ms.current_mesh()
        ref = trimesh.Trimesh(cur.vertex_matrix(), cur.face_matrix(), process=False)
        if cur.face_number() > MAX_INPUT_TRIS:
            ms.meshing_decimation_quadric_edge_collapse(targetfacenum=MAX_INPUT_TRIS, qualitythr=0.5,
                                                        preserveboundary=True, preservenormal=True,
                                                        preservetopology=True, optimalplacement=True)
            ms.meshing_repair_non_manifold_edges()
            ms.meshing_repair_non_manifold_vertices()
            ms.meshing_remove_unreferenced_vertices()
            notes.append(f"decimated {ref.faces.shape[0]:,} to {ms.current_mesh().face_number():,} triangles")
        cur = ms.current_mesh()
        inp = trimesh.Trimesh(cur.vertex_matrix(), cur.face_matrix(), process=False)
    else:
        m = mesh.copy()
        m.merge_vertices()
        m.update_faces(m.nondegenerate_faces())
        m.update_faces(m.unique_faces())
        m.remove_unreferenced_vertices()
        diag = float(np.linalg.norm(m.bounds[1] - m.bounds[0]))
        parts = m.split(only_watertight=False)
        keep = [p for p in parts if np.linalg.norm(p.bounds[1] - p.bounds[0]) >= MIN_PIECE_DIAG * diag]
        ref = trimesh.util.concatenate(keep) if len(keep) > 1 else (keep[0] if keep else m)
        inp = ref
        notes.append("pymeshlab not installed: no non-manifold repair or decimation")
    lo, hi = inp.bounds
    centre = (lo + hi) / 2
    scale = 1.0 / float(np.linalg.norm(hi - lo))
    inp = trimesh.Trimesh((inp.vertices - centre) * scale, inp.faces, process=False)
    return Cleaned(reference=ref, input=inp, centre=centre, scale=scale, notes=notes)


# ---------------------------------------------------------------- running AutoRemesher

@dataclass
class Remeshed:
    verts: np.ndarray  # metres, same frame as the reference
    faces: list[list[int]]
    tries: list[dict]


def autoremesh(cleaned: Cleaned, target_quads: int, work: Path, exe: str, tolerance: float = 0.15,
               tries: int = 3, timeout: int = TIMEOUT_S) -> Remeshed:
    """Remesh to about `target_quads`. A miss over `tolerance` gets up to `tries - 1` more runs with the
    target corrected by the miss; the closest result is kept."""
    work.mkdir(parents=True, exist_ok=True)
    src = work / "input.obj"
    write_obj(src, cleaned.input.vertices, cleaned.input.faces)
    knob, best, log = target_quads, None, []
    for i in range(tries):
        out = work / f"out{i}.obj"
        cmd = [exe, "-i", str(src), "-o", str(out), "--target-quads", str(int(knob))]
        try:
            p = subprocess.run(cmd, capture_output=True, **R.popen_kwargs(), text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise RemeshError(f"AutoRemesher took longer than {timeout} s") from None
        (work / f"log{i}.txt").write_text(p.stdout + p.stderr, encoding="utf-8", errors="replace")
        if p.returncode != 0 or not out.exists():
            raise RemeshError(f"AutoRemesher failed (exit code {p.returncode}); see log{i}.txt")
        V, F = read_obj(out)
        if not F:
            raise RemeshError("AutoRemesher wrote an empty mesh")
        log.append({"target": int(knob), "faces": len(F)})
        miss = abs(np.log(len(F) / target_quads))
        if best is None or miss < best[0]:
            best = (miss, V, F)
        if abs(len(F) / target_quads - 1) <= tolerance:
            break
        knob = max(50, round(knob * target_quads / len(F)))
    _, V, F = best
    return Remeshed(verts=V / cleaned.scale + cleaned.centre, faces=F, tries=log)
