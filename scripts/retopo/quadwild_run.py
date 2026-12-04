"""Run QuadWild + Bi-MDF on one triangle OBJ through the libraries bundled with the QRemeshify extension.

  python scripts/retopo/quadwild_run.py input.obj work_dir out.obj scale_factor

Same steps and defaults as QRemeshify's Remesh button (preprocess on, sharp detection at 35 degrees,
smoothing on), without Blender: we write the mesh and the sharp-edge file ourselves. The field and the
tracing are kept in work_dir and reused when only the scale factor changes, like QRemeshify's "Use Cache".
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import numpy as np
import trimesh

TOOLS = Path(os.environ.get("I23D_TOOLS", r"C:\i23d\tools"))
SHARP_DEG = 35.0


def find_lib() -> Path:
    for dll in ("lib_quadwild.dll", "liblib_quadwild.so", "liblib_quadwild.dylib"):
        hits = sorted((TOOLS / "qremeshify").rglob(dll))
        if hits:
            return hits[0].parent  # the extension's `lib` package
    raise FileNotFoundError(f"QRemeshify's lib_quadwild not found under {TOOLS / 'qremeshify'}")


def write_inputs(src: Path, mesh_path: Path, sharp_path: Path) -> int:
    m = trimesh.load(str(src), force="mesh", process=False)
    V, F = m.vertices, m.faces
    fn = m.face_normals
    with open(mesh_path, "w", encoding="utf-8") as f:
        f.write("# OBJ file\n")
        f.writelines(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in V)
        f.writelines(f"vn {x:.4f} {y:.4f} {z:.4f}\n" for x, y, z in fn)
        f.writelines(f"f {a + 1}//{i + 1} {b + 1}//{i + 1} {c + 1}//{i + 1}\n" for i, (a, b, c) in enumerate(F))
    # Sharp features: QRemeshify marks edges over the angle threshold and boundary edges, each written as
    # "convex,face,edge-in-face", where edge k of a face runs from its corner k to corner k+1.
    rows = []
    adj, ang = m.face_adjacency, np.degrees(m.face_adjacency_angles)
    convex = m.face_adjacency_convex
    edges = m.face_adjacency_edges
    for (fa, _), e, a, cv in zip(adj, edges, ang, convex):
        if a <= SHARP_DEG:
            continue
        tri = F[fa]
        for k in range(3):
            if {tri[k], tri[(k + 1) % 3]} == {e[0], e[1]}:
                rows.append(f"{int(cv)},{fa},{k}")
                break
    # boundary edges: used by one face only
    fe = np.sort(np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1).reshape(-1, 2), axis=1)
    uniq, inv, counts = np.unique(fe, axis=0, return_inverse=True, return_counts=True)
    for idx in np.nonzero(counts[inv.ravel()] == 1)[0]:
        rows.append(f"1,{idx // 3},{idx % 3}")
    with open(sharp_path, "w", encoding="utf-8") as f:
        f.write(f"{len(rows)}\n")
        f.writelines(r + "\n" for r in rows)
    return len(rows)


def main() -> int:
    src, work, out, factor = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4])
    libdir = find_lib()
    sys.path.insert(0, str(libdir.parent))
    from lib import Quadwild  # noqa: PLC0415 - QRemeshify's ctypes wrapper

    work.mkdir(parents=True, exist_ok=True)
    mesh_path = work / "mesh.obj"
    qw = Quadwild(str(mesh_path))
    if not Path(qw.traced_path).exists():
        n = write_inputs(src, mesh_path, Path(qw.sharp_path))
        print(f"quadwild: {n} sharp edges", flush=True)
        qw.remeshAndField(remesh=True, enableSharp=True, sharpAngle=SHARP_DEG)
        if not qw.trace():
            print("quadwild: trace reported failure", flush=True)
    for p in (qw.output_path, qw.output_smoothed_path):
        if os.path.exists(p):
            os.remove(p)
    # QRemeshify's defaults (props.py), smoothing on
    qw.quadrangulate(True, factor, 0, 0.005, "LEASTSQUARES", 200, 0.0, 0.4, True, True, True, 0.9, True, 0.1,
                     True, False, False, True, True, "SIMPLE", "DEFAULT",
                     [3.0, 5.0, 10.0, 20.0, 30.0, 60.0, 90.0, 120.0],
                     [0.005, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.3])
    res = qw.output_smoothed_path if os.path.exists(qw.output_smoothed_path) else qw.output_path
    if not os.path.exists(res):
        print("quadwild: no quadrangulation written", flush=True)
        return 2
    shutil.copyfile(res, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
