"""Shared parts of the M4 remesher comparison: assets, input meshes, the quad budget, mesh preparation.

Every remesher gets exactly the same prepared input, so differences come from the remesher:

1. The input is the M3 engine output for method B (Hunyuan3D-2mv, scaled to real size, metres, glTF axes):
   runs/regression_<asset>_B_few_photos/asset.glb.
2. `prepare` removes what every generated mesh can carry and no remesher should have to handle: duplicate
   and zero-area faces, tiny floating pieces (marching-cubes crumbs), and non-manifold edges and vertices.
   The result, at full resolution, is the *reference* that every remesh is scored against.
3. The remesher input is that reference decimated to at most 200k triangles (quadric, shape-preserving),
   centred and scaled to a bounding-box diagonal of 1, because some tools have absolute tolerances and the
   regression objects range from an 8 cm apple to a 1 m armchair. Outputs are mapped back to metres.
"""
from __future__ import annotations

import json
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import trimesh

REPO = Path(__file__).resolve().parents[2]
REG = REPO / "datasets" / "regression"
SRC = Path(os.environ.get("I23D_M3_RUNS", r"D:\i23d_out\runs"))
OUT = Path(os.environ.get("I23D_RETOPO_OUT", r"D:\i23d_out\retopo"))
TOOLS = Path(os.environ.get("I23D_TOOLS", r"C:\i23d\tools"))
BLENDER = os.environ.get("BLENDER", r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe")
ASSETS = ["drill", "hammer", "tv", "vase", "watering_can", "bucket", "bust", "school_chair", "armchair", "apple"]
METHOD = "B_few_photos"
MAX_INPUT_TRIS = 200_000
MIN_PIECE_DIAG = 0.02  # pieces smaller than 2 % of the object's diagonal are crumbs


def meta(asset: str) -> dict:
    return json.loads((REG / asset / "meta.json").read_text(encoding="utf-8"))


def source_mesh(asset: str) -> Path:
    """The M3 output for this asset (method B): the scaled raw mesh in metres."""
    for pat in (f"regression_{asset}_{METHOD}/asset.glb", f"*{asset}*{METHOD}*/asset.glb", f"*{asset}*/asset.glb",
                f"**/*{asset}*{METHOD}*/asset.glb"):
        hits = sorted(SRC.glob(pat))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"no M3 output for {asset} under {SRC}")


# ---------------------------------------------------------------- budget from real size

# MeshSmith's budget (src/meshsmith/sheet/asset_size.py), "pc" platform: the quad edge is a fixed share of the
# object's largest side (1/48, x 1.25 for hard surfaces, x 0.75 for organic ones), capped at 10k quads.
EDGE_K, QUAD_CAP = 1 / 48, 10_000
KIND_FACTOR = {"organic": 0.75, "hard-surface": 1.25}
ORGANIC = {"bust", "apple"}  # MeshSmith: creature, character or plant; everything else is hard-surface


def kind(asset: str) -> str:
    return "organic" if asset in ORGANIC else "hard-surface"


def target_quads(largest_dim_m: float, area_m2: float, kind: str) -> int:
    edge = largest_dim_m * EDGE_K * KIND_FACTOR[kind]
    return int(min(max(round(area_m2 / (edge * edge)), 1), QUAD_CAP))


# ---------------------------------------------------------------- preparation

def _load_trimesh(path: Path) -> trimesh.Trimesh:
    m = trimesh.load(str(path), force="mesh", process=False)
    if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
        raise ValueError(f"no triangles in {path}")
    return m


def prepare(asset: str, force: bool = False) -> dict:
    """Writes OUT/_prepared/<asset>/{reference.ply, input.obj, input.ply, prep.json}; returns prep.json."""
    d = OUT / "_prepared" / asset
    info_path = d / "prep.json"
    if info_path.exists() and not force:
        return json.loads(info_path.read_text(encoding="utf-8"))
    import pymeshlab as ml

    d.mkdir(parents=True, exist_ok=True)
    src = source_mesh(asset)
    raw = _load_trimesh(src)
    ms = ml.MeshSet()
    ms.add_mesh(ml.Mesh(vertex_matrix=raw.vertices.astype(np.float64), face_matrix=raw.faces.astype(np.int32)))
    before = {"verts": len(raw.vertices), "faces": len(raw.faces)}
    ms.meshing_remove_duplicate_vertices()
    ms.meshing_remove_duplicate_faces()
    ms.meshing_remove_null_faces()
    ms.meshing_remove_connected_component_by_diameter(mincomponentdiag=ml.PercentageValue(100 * MIN_PIECE_DIAG))
    ms.meshing_repair_non_manifold_edges()
    ms.meshing_repair_non_manifold_vertices()
    ms.meshing_remove_unreferenced_vertices()
    ref = ms.current_mesh()
    ref_tm = trimesh.Trimesh(ref.vertex_matrix(), ref.face_matrix(), process=False)
    ref_tm.export(str(d / "reference.ply"))
    if ref.face_number() > MAX_INPUT_TRIS:
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=MAX_INPUT_TRIS, qualitythr=0.5,
                                                    preserveboundary=True, preservenormal=True,
                                                    preservetopology=True, optimalplacement=True)
        ms.meshing_repair_non_manifold_edges()
        ms.meshing_repair_non_manifold_vertices()
        ms.meshing_remove_unreferenced_vertices()
    cur = ms.current_mesh()
    V, F = cur.vertex_matrix().astype(np.float64), cur.face_matrix().astype(np.int64)
    lo, hi = V.min(0), V.max(0)
    centre = (lo + hi) / 2
    scale = 1.0 / float(np.linalg.norm(hi - lo))
    Vn = (V - centre) * scale
    inp = trimesh.Trimesh(Vn, F, process=False)
    inp.export(str(d / "input.ply"))
    from score import write_obj  # noqa: PLC0415
    write_obj(d / "input.obj", Vn, F)
    pieces = len(trimesh.graph.connected_components(ref_tm.edges, nodes=np.arange(len(ref_tm.vertices)),
                                                    min_len=1))
    info = {
        "asset": asset, "source": str(src), "raw": before,
        "reference": {"verts": int(len(ref_tm.vertices)), "faces": int(len(ref_tm.faces)),
                      "area_m2": round(float(ref_tm.area), 5), "watertight": bool(ref_tm.is_watertight),
                      "pieces": int(pieces),
                      "euler": int(len(ref_tm.vertices) - len(ref_tm.edges_unique) + len(ref_tm.faces)),
                      "diag_m": round(float(np.linalg.norm(ref_tm.bounds[1] - ref_tm.bounds[0])), 5)},
        "input": {"verts": int(len(Vn)), "faces": int(len(F))},
        "centre": centre.tolist(), "scale": scale,
        "kind": kind(asset),
        "target_quads": target_quads(float((ref_tm.bounds[1] - ref_tm.bounds[0]).max()), float(ref_tm.area),
                                     kind(asset)),
    }
    info_path.write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def to_metres(verts: np.ndarray, info: dict) -> np.ndarray:
    return verts / info["scale"] + np.asarray(info["centre"])


# ---------------------------------------------------------------- runs

def run_dir(remesher: str, asset: str) -> Path:
    d = OUT / remesher / asset
    d.mkdir(parents=True, exist_ok=True)
    return d


@contextmanager
def timed(record: dict, key: str):
    t = time.perf_counter()
    try:
        yield
    finally:
        record[key] = round(record.get(key, 0.0) + time.perf_counter() - t, 2)


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8")


def budget_error(got: int, want: int) -> float:
    return abs(math.log(max(got, 1) / max(want, 1)))
