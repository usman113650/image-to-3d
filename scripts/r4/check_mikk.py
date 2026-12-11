"""R4: our vertex normals and MikkTSpace tangents (engine/i23d/mikk.py) against Blender's (test tool only).

  python scripts/r4/check_mikk.py <bake stage dir> [...] [--json out.json]

Per bake folder (its low.npz: the exported triangles and UVs): angle between our vertex normals and the ones
Blender's bake saved (low_normals.npy), and angle between our tangents and Blender's calc_tangents on the same
triangles, UVs and normals (engine/tests/blender_tools/tangents.py), plus how many bitangent signs differ.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "engine"))
sys.path.insert(0, str(REPO / "engine" / "tests"))  # blender_tools: Blender as a test tool

import blender_tools as BL  # noqa: E402
from i23d import mikk  # noqa: E402


def deg(a, b):
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-30)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-30)
    return np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1)))


def check(d: Path, work: Path) -> dict:
    z = np.load(d / "low.npz")
    V, T, uv = z["verts"], z["corners"].reshape(-1, 3), z["uv"].reshape(-1, 3, 2)
    N = mikk.vertex_normals(V, T)
    row = {"dir": str(d), "tris": len(T)}
    if (d / "low_normals.npy").exists():
        a = deg(N, np.load(d / "low_normals.npy").astype(np.float64))
        used = np.zeros(len(V), bool)
        used[T.ravel()] = True
        a = a[used]
        row.update({"normal_deg_mean": round(float(a.mean()), 4), "normal_deg_p99": round(float(np.percentile(a, 99)), 4),
                    "normal_deg_max": round(float(a.max()), 3)})
    tg = mikk.tangents(V, T, uv, N)
    mp = work / "mesh.npz"
    np.savez(mp, verts=V, sizes=np.full(len(T), 3, np.int32), corners=T.ravel().astype(np.int32),
             uv=uv.reshape(-1, 2), normals=N)
    BL.run("tangents.py", {"meshes": [{"mesh": str(mp), "out": str(work / "t.npy")}]}, work)
    ref = np.load(work / "t.npy").astype(np.float64)
    a = deg(tg[:, :3].astype(np.float64), ref[:, :3])
    row.update({"tangent_deg_mean": round(float(a.mean()), 4), "tangent_deg_p99": round(float(np.percentile(a, 99)), 4),
                "tangent_deg_max": round(float(a.max()), 3), "tangent_over_1deg_pct": round(100 * float((a > 1).mean()), 3),
                "sign_diff": int((np.sign(tg[:, 3]) != np.sign(ref[:, 3])).sum())})
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--json")
    a = ap.parse_args()
    rows = []
    for d in a.dirs:
        with tempfile.TemporaryDirectory() as t:
            rows.append(check(Path(d), Path(t)))
        print(json.dumps(rows[-1]), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
