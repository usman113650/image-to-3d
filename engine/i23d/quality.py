"""Score a remeshed (quad) mesh against the high-poly it was made from.

  from i23d.quality import score; score("quads.obj", reference_mesh)

Numpy/scipy/trimesh only, so it runs the same in the cloud and on the PC. Distances are in % of the
reference's bounding-box diagonal.

Topology
  faces, quads, tris, ngons, quad_pct      share of faces with exactly 4 corners
  irregular_pct                            interior vertices with valence != 4, as % of interior vertices
  boundary_edges, nonmanifold_edges        holes the remesher opened / edges with 3+ faces
  components, euler_change                 pieces, and V-E+F minus the reference's (non-zero = lost or
                                           added handles or pieces)
Element quality (per quad, from its four corner angles)
  sj_mean, sj_bad_pct                      scaled Jacobian (min sine of the corner angles, 1 = square);
                                           bad = below 0.5 (a corner under 30 or over 150 degrees)
  edge_cv                                  edge length spread (std / mean); low = even density
Shape
  hausdorff_pct                            two-sided max distance
  dist_p99_pct, dist_mean_pct              99th percentile and mean of both directions
  flipped_pct                              faces whose normal points against the nearest reference face
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree


# ---------------------------------------------------------------- polygon OBJ in/out

def read_obj(path: str | Path) -> tuple[np.ndarray, list[list[int]]]:
    """Vertices and polygon faces (0-based), keeping quads and n-gons as they are."""
    verts, faces = [], []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = []
                for tok in line.split()[1:]:
                    i = int(tok.split("/")[0])
                    idx.append(i - 1 if i > 0 else len(verts) + i)
                faces.append(idx)
    return np.asarray(verts, dtype=np.float64).reshape(-1, 3), faces


def write_obj(path: str | Path, verts: np.ndarray, faces: list[list[int]] | np.ndarray) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for v in verts:
            f.write(f"v {v[0]:.7g} {v[1]:.7g} {v[2]:.7g}\n")
        for p in faces:
            f.write("f " + " ".join(str(int(i) + 1) for i in p) + "\n")


def triangulate(faces: list[list[int]]) -> np.ndarray:
    """Fan-triangulate polygons (fine for scoring: quads are near-planar)."""
    tris = [(p[0], p[i], p[i + 1]) for p in faces for i in range(1, len(p) - 1)]
    return np.asarray(tris, dtype=np.int64).reshape(-1, 3)


# ---------------------------------------------------------------- topology

def edges_of(faces: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    """Unique undirected edges and how many faces use each."""
    e = np.asarray([(p[i], p[(i + 1) % len(p)]) for p in faces for i in range(len(p))], dtype=np.int64)
    e.sort(axis=1)
    uniq, counts = np.unique(e, axis=0, return_counts=True)
    return uniq, counts


def topology(verts: np.ndarray, faces: list[list[int]]) -> dict:
    sizes = np.asarray([len(p) for p in faces])
    edges, counts = edges_of(faces)
    used = np.unique(np.concatenate([np.asarray(p) for p in faces])) if faces else np.zeros(0, int)
    valence = np.bincount(edges.ravel(), minlength=len(verts))
    on_boundary = np.zeros(len(verts), bool)
    on_boundary[edges[counts == 1].ravel()] = True
    interior = np.zeros(len(verts), bool)
    interior[used] = True
    interior &= ~on_boundary
    n_int = int(interior.sum())
    irregular = int((valence[interior] != 4).sum())
    n_used = len(used)
    tm = trimesh.Trimesh(verts, triangulate(faces), process=False)
    comps = int(trimesh.graph.connected_components(edges, nodes=used).__len__()) if len(edges) else 0
    return {
        "faces": int(len(faces)), "quads": int((sizes == 4).sum()), "tris": int((sizes == 3).sum()),
        "ngons": int((sizes > 4).sum()),
        "quad_pct": round(100.0 * float((sizes == 4).mean()), 2) if len(faces) else 0.0,
        "verts": n_used,
        "irregular_pct": round(100.0 * irregular / n_int, 2) if n_int else 100.0,
        "boundary_edges": int((counts == 1).sum()), "nonmanifold_edges": int((counts > 2).sum()),
        "components": comps,
        "euler": int(n_used - len(edges) + len(faces)),
        "area": float(tm.area),
    }


# ---------------------------------------------------------------- element quality

def quad_quality(verts: np.ndarray, faces: list[list[int]]) -> dict:
    q = np.asarray([p for p in faces if len(p) == 4], dtype=np.int64).reshape(-1, 4)
    if len(q) == 0:
        return {"sj_mean": 0.0, "sj_bad_pct": 100.0, "edge_cv": None}
    P = verts[q]  # (n, 4, 3)
    a = np.roll(P, 1, axis=1) - P   # to previous corner
    b = np.roll(P, -1, axis=1) - P  # to next corner
    la, lb = np.linalg.norm(a, axis=2), np.linalg.norm(b, axis=2)
    cosang = np.einsum("nij,nij->ni", a, b) / np.maximum(la * lb, 1e-30)
    sin = np.sqrt(np.clip(1.0 - cosang ** 2, 0.0, 1.0))
    # A corner whose angle is >= 180 (non-convex in its own plane) is folded: score it 0. Detect it by the
    # corner normal disagreeing with the quad's average normal.
    n = np.cross(b, a)
    navg = n.sum(axis=1, keepdims=True)
    sin = np.where(np.einsum("nij,nij->ni", n, np.broadcast_to(navg, n.shape)) <= 0, 0.0, sin)
    sj = sin.min(axis=1)
    e_all = np.linalg.norm(np.roll(P, -1, axis=1) - P, axis=2).ravel()
    return {"sj_mean": round(float(sj.mean()), 3), "sj_bad_pct": round(100.0 * float((sj < 0.5).mean()), 2),
            "edge_cv": round(float(e_all.std() / max(e_all.mean(), 1e-30)), 3)}


# ---------------------------------------------------------------- distances

def _closest_on_triangles(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Closest points to p on triangles (a, b, c), all (n, 3). Ericson, Real-Time Collision Detection 5.1.5."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    denom = va + vb + vc
    denom = np.where(np.abs(denom) < 1e-300, 1e-300, denom)
    v, w = vb / denom, vc / denom
    out = a + ab * v[:, None] + ac * w[:, None]  # interior

    def put(mask, val):
        out[mask] = val[mask]

    # edge BC
    m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    t = (d4 - d3) / np.where((d4 - d3) + (d5 - d6) == 0, 1e-300, (d4 - d3) + (d5 - d6))
    put(m, b + (c - b) * t[:, None])
    # edge AC
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    t = d2 / np.where(d2 - d6 == 0, 1e-300, d2 - d6)
    put(m, a + ac * t[:, None])
    # edge AB
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    t = d1 / np.where(d1 - d3 == 0, 1e-300, d1 - d3)
    put(m, a + ab * t[:, None])
    # vertices
    put((d6 >= 0) & (d5 <= d6), c)
    put((d3 >= 0) & (d4 <= d3), b)
    put((d1 <= 0) & (d2 <= 0), a)
    return out


class Surface:
    """Point-to-surface distance: a KD-tree over dense surface samples proposes candidate triangles, then the
    exact point-triangle distance is taken over those. Upper bound on the true distance; exact whenever the
    nearest triangle is among the candidates (it is, unless the mesh is much coarser than the sampling)."""

    def __init__(self, mesh: trimesh.Trimesh, n_samples: int = 400_000, seed: int = 0):
        self.m = mesh
        pts, fid = trimesh.sample.sample_surface(mesh, n_samples, seed=seed)
        # Every triangle gets at least its centroid, so tiny triangles are never missed.
        pts = np.vstack([pts, mesh.triangles_center])
        fid = np.concatenate([fid, np.arange(len(mesh.faces))])
        self.fid = fid
        self.tree = cKDTree(pts)

    def distance(self, q: np.ndarray, k: int = 12, chunk: int = 50_000) -> tuple[np.ndarray, np.ndarray]:
        """Distances and the nearest triangle index for each query point."""
        tri = self.m.triangles
        dist = np.empty(len(q))
        best = np.empty(len(q), dtype=np.int64)
        for s in range(0, len(q), chunk):
            qq = q[s:s + chunk]
            _, idx = self.tree.query(qq, k=k)
            cand = self.fid[idx]  # (n, k)
            n = len(qq)
            rep = np.repeat(qq, k, axis=0)
            t = tri[cand.ravel()]
            cp = _closest_on_triangles(rep, t[:, 0], t[:, 1], t[:, 2])
            d = np.linalg.norm(cp - rep, axis=1).reshape(n, k)
            j = d.argmin(axis=1)
            dist[s:s + chunk] = d[np.arange(n), j]
            best[s:s + chunk] = cand[np.arange(n), j]
        return dist, best


def shape(low: trimesh.Trimesh, ref: trimesh.Trimesh, ref_surface: Surface | None = None,
          n: int = 200_000, seed: int = 0) -> dict:
    diag = float(np.linalg.norm(ref.bounds[1] - ref.bounds[0]))
    ref_surface = ref_surface or Surface(ref, seed=seed)
    low_surface = Surface(low, n_samples=n, seed=seed + 1)
    # low -> ref: samples on the remeshed surface plus its vertices
    q1, _ = trimesh.sample.sample_surface(low, n, seed=seed + 2)
    q1 = np.vstack([q1, low.vertices])
    d1, _ = ref_surface.distance(q1)
    # ref -> low: does the remesh cover every part of the original (thin parts, handles)?
    q2, _ = trimesh.sample.sample_surface(ref, n, seed=seed + 3)
    d2, _ = low_surface.distance(q2)
    # flipped faces: low face normal against the nearest reference triangle's normal
    _, near = ref_surface.distance(low.triangles_center)
    dots = (low.face_normals * ref.face_normals[near]).sum(1)
    w = low.area_faces
    d = np.concatenate([d1, d2])
    return {
        "hausdorff_pct": round(100.0 * float(max(d1.max(), d2.max())) / diag, 3),
        "dist_p99_pct": round(100.0 * float(np.percentile(d, 99)) / diag, 3),
        "dist_mean_pct": round(100.0 * float(d.mean()) / diag, 4),
        "to_ref_max_pct": round(100.0 * float(d1.max()) / diag, 3),
        "from_ref_max_pct": round(100.0 * float(d2.max()) / diag, 3),
        "flipped_pct": round(100.0 * float(w[dots < 0].sum() / max(w.sum(), 1e-30)), 2),
    }


# ---------------------------------------------------------------- all together

GATES = {"quad_pct": (">=", 98.0), "irregular_pct": ("<=", 10.0), "dist_p99_pct": ("<=", 0.75)}  # M4 gate (docs/PLAN.md)


def passes(metrics: dict) -> dict:
    out = {}
    for k, (op, lim) in GATES.items():
        v = metrics.get(k)
        out[k] = v is not None and (v >= lim if op == ">=" else v <= lim)
    return out


def score(quads: str | Path | tuple[np.ndarray, list[list[int]]], reference: str | Path | trimesh.Trimesh,
          ref_surface: Surface | None = None, ref_euler: int | None = None, n: int = 200_000) -> dict:
    """quads: a polygon OBJ path, or (vertices, polygon faces)."""
    verts, faces = quads if isinstance(quads, tuple) else read_obj(quads)
    if len(faces) == 0:
        raise ValueError("the remeshed mesh has no faces")
    ref = reference if isinstance(reference, trimesh.Trimesh) else trimesh.load(str(reference), force="mesh",
                                                                                process=False)
    low = trimesh.Trimesh(verts, triangulate(faces), process=False)
    out = topology(verts, faces)
    out.update(quad_quality(verts, faces))
    out.update(shape(low, ref, ref_surface, n=n))
    if ref_euler is None:
        ref_euler = int(len(ref.vertices) - len(ref.edges_unique) + len(ref.faces))
    out["euler_change"] = int(out["euler"] - ref_euler)
    out["gates"] = passes(out)
    return out



def tidy(verts: np.ndarray, faces: list[list[int]]) -> tuple[np.ndarray, list[list[int]], dict]:
    """Drop polygons a remesher can leave that no UV or bake tool accepts: a repeated corner, or the same
    corners as an earlier polygon (a doubled face). Then drop unused vertices. Returns the counts dropped."""
    seen, keep, rep, dup = set(), [], 0, 0
    for p in faces:
        # a repeated corner next to itself is a collapsed edge: drop the repeat; otherwise the polygon is bad
        q = [v for i, v in enumerate(p) if v != p[i - 1]]
        if len(q) < 3 or len(set(q)) != len(q):
            rep += 1
            continue
        k = frozenset(q)
        if k in seen:
            dup += 1
            continue
        seen.add(k)
        keep.append(q)
    used = np.unique(np.concatenate([np.asarray(p) for p in keep]))
    remap = np.full(len(verts), -1, np.int64)
    remap[used] = np.arange(len(used))
    return (np.asarray(verts)[used], [remap[p].tolist() for p in keep],
            {"dropped_degenerate": rep, "dropped_duplicate": dup, "dropped_verts": int(len(verts) - len(used))})
