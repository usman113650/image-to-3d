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


# ---------------------------------------------------------------- last resort: quad-dominant

def pair_quads(V: np.ndarray, T: np.ndarray, max_bend_deg: float = 30.0) -> list[list[int]]:
    """Join triangles two by two across shared edges into quads, best pairs first; unpaired triangles stay.
    A pair is allowed when the two triangles bend less than `max_bend_deg` and the quad is convex. The score
    prefers right angles (corners near 90 degrees), which keeps the quads square enough to edit."""
    V = np.asarray(V, np.float64)
    T = np.asarray(T, np.int64)
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    edges: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for t, tri in enumerate(T):
        for k in range(3):
            a, b = int(tri[k]), int(tri[(k + 1) % 3])
            edges.setdefault((min(a, b), max(a, b)), []).append((t, k))
    cand = []
    cos_bend = np.cos(np.radians(max_bend_deg))
    for (a, b), uses in edges.items():
        if len(uses) != 2:
            continue
        (t1, k1), (t2, k2) = uses
        if float(n[t1] @ n[t2]) < cos_bend:
            continue
        # quad: t1's corners starting after the shared edge, then t2's opposite corner
        x = int(T[t1][(k1 + 2) % 3])
        y = int(T[t2][(k2 + 2) % 3])
        q = [int(T[t1][k1]), y, int(T[t1][(k1 + 1) % 3]), x]  # a, opposite-in-t2, b, opposite-in-t1
        P = V[q]
        e_prev = P - np.roll(P, 1, 0)
        e_next = np.roll(P, -1, 0) - P
        cr = np.cross(e_prev, e_next) @ (n[t1] + n[t2])
        if (cr <= 0).any():
            continue  # not convex
        cosang = (-(e_prev * e_next).sum(1)) / np.maximum(
            np.linalg.norm(e_prev, axis=1) * np.linalg.norm(e_next, axis=1), 1e-30)
        cand.append((float(np.abs(cosang).max()), t1, t2, q))
    cand.sort(key=lambda c: c[0])
    used = np.zeros(len(T), bool)
    out = []
    for _, t1, t2, q in cand:
        if used[t1] or used[t2]:
            continue
        used[t1] = used[t2] = True
        out.append(q)
    out += [T[t].tolist() for t in np.flatnonzero(~used)]
    return out


def quad_dominant(cleaned: Cleaned, target_quads: int) -> Remeshed:
    """The retopo stage's last resort, which always gives a mesh: the cleaned high-poly decimated to twice the
    quad budget in triangles, then paired into quads (pair_quads). Mostly quads, some triangles, irregular
    flow; it keeps the shape, which a failed quad remesh may not."""
    import pymeshlab as ml

    ref = cleaned.reference
    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(vertex_matrix=np.asarray(ref.vertices, np.float64),
                        face_matrix=np.asarray(ref.faces, np.int32)))
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=max(2 * int(target_quads), 200), qualitythr=0.6,
                                                preservenormal=True, preservetopology=True,
                                                optimalplacement=True, planarquadric=True)
    ms.meshing_remove_unreferenced_vertices()
    V, T = ms.current_mesh().vertex_matrix(), ms.current_mesh().face_matrix()
    try:  # MeshLab's pairing gave 95 % quads on the AI-set binoculars, ours 64 %; ours is the spare
        ms.meshing_tri_to_quad_dominant(level=0)
        F = [list(map(int, p)) for p in ms.current_mesh().polygonal_face_list()]
        V = ms.current_mesh().vertex_matrix()
    except Exception:  # pymeshlab.PyMeshLabException, MemoryError
        F = pair_quads(V, T)
    return Remeshed(verts=np.asarray(V, np.float64), faces=F, tries=[{"target": int(target_quads),
                                                                      "faces": len(F), "method": "quad-dominant"}])
