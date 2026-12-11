"""export: write the asset as generic files any engine or 3D app can read, then check them.

Files (basename "asset"; one set per format asked for: glb, fbx, obj):
  asset.<fmt>             LOD0 with its PBR material. .glb and .fbx carry the triangles the maps were baked on,
                          with the bake's vertex normals and MikkTSpace tangents (mikk.py, as the bake); .obj carries the quads
                          (editable) with the same normals.
  asset_LOD<k>.<fmt>      the lods stage's LODs, same material (in .glb/.fbx, LOD2+ embed the textures at half
                          size per step, since they are shown smaller).
  asset_collision.<fmt>   the collision stage's convex pieces, named UCX_asset_00, _01, ... (no material).
  asset_<map>.png         basecolor, normal (OpenGL, +Y up), orm (occlusion R, roughness G, metal B: glTF's
                          packing), and roughness, metallic, ao on their own, for tools that want them apart.
.glb embeds its textures (base colour, normal, ORM). .fbx (our FBX 7.4 binary writer, fbx.py; R4, before it was
Blender) embeds base colour, roughness, metallic and normal map. .obj uses the PNGs through asset.mtl (map_Kd,
map_Pr, map_Pm, map_Bump). Nothing here needs Blender.

Check (`check`): every .glb goes through the Khronos glTF Validator's native build (gltfcheck.py; without it,
or on the fallback rung, our own checks, glbcheck.py, a subset with the same issue codes); `validator_errors`
must be 0. And every
file is read back (readback.py: our .fbx, .glb and .obj readers) and compared with what was written: size and
position (largest corner difference, % of the diagonal), polygon count, normals (corner normals against the
written ones), tangents (.glb, .fbx), winding, UVs (total UV area), and that each material input has its
texture, in the colour space the format gives it. `reimport_ok` is 1 when every file passes. Renders of the
files as read back (raybake.render) make the review sheet.

Fallback rung (R1): fbx=false, reader="trimesh": .glb and .obj only, each read back with trimesh (triangle count
and bounding box). Nothing here needs Node.js.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from .. import fbx as FBX
from .. import gltf as G
from .. import glbcheck, gltfcheck, meshio, mikk, readback
from .. import raybake as RB
from ..stage import Params, Rung, Stage, StageError, StageResult, Warn
from .collision import load_hulls

FORMATS = ("glb", "fbx", "obj")
MAPS = ("basecolor", "normal", "orm", "roughness", "metallic", "ao")
FBX_MAPS = ("basecolor", "roughness", "metallic", "normal")


class ExportParams(Params):
    basename: str = "asset"
    lods: bool = True  # write the LODs
    collision: bool = True  # write the collision pieces
    check: bool = True  # validate the .glb files and read every file back
    render: bool = True  # render the files as read back for the review sheet
    lod_texture_halving: bool = True  # LOD2+ in .glb/.fbx embed textures at 1/2, 1/4, ... size (min 256 px)
    fbx: bool = True  # False (the fallback rung): no .fbx
    reader: Literal["own", "trimesh"] = "own"  # read-back: our readers (full check), or trimesh (count + box)
    validator: Literal["khronos", "own"] = "khronos"  # .glb checks: Khronos' native validator, or glbcheck.py
    # checks
    max_offset_pct: float = 0.1  # size/position: largest bounding-box corner difference, % of the diagonal
    min_normal_dot: float = 0.98  # 1st percentile of corner normal . written normal (and tangents the same)


# ---------------------------------------------------------------- meshes as written

class Piece:
    """One mesh as it is written: vertices (glTF axes), polygons, per-corner UVs, per-vertex normals."""

    def __init__(self, name, verts, sizes, corners, uv=None, normals=None, material=True):
        self.name, self.verts, self.sizes, self.corners = name, np.asarray(verts, np.float64), sizes, corners
        self.uv, self.normals, self.material = uv, normals, material
        self.tangents = None  # per corner (x, y, z, sign), as written to .glb and .fbx

    @classmethod
    def from_npz(cls, name, path, normals=None, material=True):
        d = np.load(path)
        n = d["normals"] if "normals" in d.files else normals
        return cls(name, d["verts"], d["sizes"], d["corners"], d["uv"] if "uv" in d.files else None, n, material)

    def save(self, path):
        arrays = {"verts": self.verts, "sizes": self.sizes, "corners": self.corners}
        if self.uv is not None:
            arrays["uv"] = self.uv
        if self.normals is not None:
            arrays["normals"] = self.normals
        np.savez(path, **arrays)

    def drop_degenerate(self) -> int:
        """Drop triangles with a repeated corner or (almost) no area: a remesher or the decimation can leave a
        collapsed polygon, which gives its corners zero normals in the file and which importers delete (so the
        file no longer matches what was baked). They cover no surface, so nothing visible changes. Then give
        any vertex left with a zero normal the normal of the faces around it. Returns the triangles dropped."""
        tri = self.tris()
        P = self.verts[tri]
        area2 = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
        diag = float(np.linalg.norm(self.verts.max(0) - self.verts.min(0)))
        rep = (tri[:, 0] == tri[:, 1]) | (tri[:, 1] == tri[:, 2]) | (tri[:, 0] == tri[:, 2])
        bad = rep | (area2 <= (1e-7 * diag) ** 2)
        # a polygon folded onto another (same three corner positions, often facing the other way): the pair
        # covers no surface and its normals cancel to zero; importers drop one of the two
        q = np.round(P / max(1e-7 * diag, 1e-12)).astype(np.int64)
        key = np.sort(q.reshape(len(q), 3, 3).view([("x", np.int64), ("y", np.int64), ("z", np.int64)])
                      .reshape(len(q), 3), axis=1)
        _, inv, cnt = np.unique(key.view(np.int64).reshape(len(q), 9), axis=0, return_inverse=True,
                                return_counts=True)
        bad |= cnt[inv.ravel()] > 1
        if bad.any():
            keep = np.repeat(~bad, 3)
            self.corners = self.corners[keep]
            self.sizes = self.sizes[~bad]
            if self.uv is not None:
                self.uv = self.uv[keep]
        if self.normals is not None:
            n = np.asarray(self.normals, np.float64).copy()
            zero = np.linalg.norm(n, axis=1) < 1e-6
            if zero.any():
                tri = self.tris()
                P = self.verts[tri]
                fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
                acc = np.zeros_like(n)
                for k in range(3):
                    np.add.at(acc, tri[:, k], fn)
                fix = zero & (np.linalg.norm(acc, axis=1) > 0)
                n[fix] = acc[fix] / np.linalg.norm(acc[fix], axis=1, keepdims=True)
                n[zero & ~fix] = (0.0, 1.0, 0.0)
            # and every normal exactly unit length: glTF requires it (B1/B2 boombox LOD1: ACCESSOR_VECTOR3_NON_UNIT)
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            self.normals = n
        return int(bad.sum())

    def split_folds(self, rounds: int = 8) -> int:
        """Give folded corners their own vertex (see _split_once). One round can leave corners facing away from
        their new normal: the corners moved off a vertex, or those it keeps, can span more than 90 degrees, and an
        area-weighted sum then leans to the big faces (AI-set lantern, megaphone, blowtorch LOD3: 0.6-0.8 % of
        polygons). So it repeats on what is left; after `rounds`, each corner still left gets a vertex of its own
        with its face's normal. Returns the vertices added."""
        total = 0
        for _ in range(rounds):
            k = self._split_once()
            total += k
            if k == 0:
                return total
        bad, corner_f = self._bad_corners()
        if bad is None or not bad.any():
            return total
        idx = np.flatnonzero(bad)
        fn = corner_f[idx]
        ln = np.linalg.norm(fn, axis=1, keepdims=True)
        own = np.where(ln > 0, fn / np.where(ln > 0, ln, 1), np.asarray(self.normals, np.float64)[self.corners[idx]])
        new = len(self.verts) + np.arange(len(idx))
        self.verts = np.concatenate([self.verts, self.verts[self.corners[idx]]])
        self.normals = np.concatenate([np.asarray(self.normals, np.float32), own.astype(np.float32)])
        self.corners = self.corners.copy()
        self.corners[idx] = new
        return total + len(idx)

    def _bad_corners(self):
        """Corners whose polygon (Newell's normal, area-weighted) faces away from the corner's vertex normal,
        and that normal per corner."""
        if self.normals is None:
            return None, None
        corner_v = np.asarray(self.corners, np.int64)
        s = np.asarray(self.sizes, np.int64)
        starts = np.concatenate([[0], np.cumsum(s)[:-1]])
        P = self.verts[corner_v]
        nxt = np.arange(len(P)) + 1
        nxt[starts + s - 1] = starts
        fn = np.add.reduceat(np.cross(P, P[nxt]), starts, axis=0) / 2
        corner_f = np.repeat(fn, s, axis=0)
        return (corner_f * np.asarray(self.normals, np.float64)[corner_v]).sum(1) <= 0, corner_f

    def _split_once(self) -> int:
        """Give folded corners their own vertex. Decimating a thin wall (a can, a sheet, a rim) can join its two
        sides at one vertex, a knife edge: that vertex's one smooth normal then points away from the faces on one
        side, which render dark and face the wrong way after import. Each vertex keeps the corners whose face
        agrees with its normal; the others move to a copy of it whose normal is the sum of their faces' normals.
        The geometry and UVs don't change. Returns the vertices split."""
        # each polygon's area-weighted normal (Newell's: a quad's two halves summed), on each of its corners
        bad, corner_f = self._bad_corners()
        if bad is None or not bad.any():
            return 0
        corner_v = np.asarray(self.corners, np.int64)
        n = np.asarray(self.normals, np.float64)
        def unit(faces, fallback):
            """Normalised sum of these faces' normals; if they cancel, the largest face's; else fallback."""
            s = faces.sum(0)
            ln = np.linalg.norm(s)
            if ln > 1e-12 * max(float(np.abs(faces).max(initial=0.0)), 1e-30):
                return s / ln
            big = faces[np.argmax(np.linalg.norm(faces, axis=1))] if len(faces) else np.zeros(3)
            lb = np.linalg.norm(big)
            return big / lb if lb > 0 else fallback

        verts, normals, corners = list(self.verts), [*n], corner_v.copy()
        split = np.unique(corner_v[bad])
        for v in split:
            mine = corner_v == v
            out = mine & bad
            keep = mine & ~bad
            new = len(verts)
            verts.append(self.verts[v])
            normals.append(unit(corner_f[out], -n[v]))
            corners[out] = new
            if keep.any():
                normals[v] = unit(corner_f[keep], n[v])
        self.verts = np.asarray(verts, np.float64)
        self.normals = np.asarray(normals, np.float32)
        self.corners = corners.astype(self.corners.dtype)
        return int(len(split))

    def tris(self):
        if not (self.sizes == 3).all():
            raise ValueError("triangles only")
        return self.corners.reshape(-1, 3)


def glb_node(pc: Piece, tangents: np.ndarray | None, mat: G.Material | None) -> G.Node:
    """One glTF vertex per distinct (mesh vertex, UV, tangent) on the corners: UV seams split, everything
    else stays shared."""
    tri = pc.tris()
    cols = [tri.reshape(-1, 1).astype(np.float64)]
    if pc.uv is not None:
        cols.append(np.round(pc.uv, 7))
    if tangents is not None:
        cols.append(np.round(tangents, 4))
    _, first, inv = np.unique(np.concatenate(cols, 1), axis=0, return_index=True, return_inverse=True)
    vid = tri.ravel()[first]
    return G.Node(pc.name, pc.verts[vid], inv.reshape(-1, 3),
                  normals=pc.normals[vid] if pc.normals is not None else None,
                  tangents=tangents[first] if tangents is not None else None,
                  uv=pc.uv[first] if pc.uv is not None else None, material=mat)


def write_obj(path, pc: Piece, mtl: str | None, obj_name: str | None = None, offset: int = 0, f=None):
    """Positions, UVs and normals per corner (`v/vt/vn`), polygons as they are. With `f`, appends to it."""
    own = f is None
    if own:
        f = open(path, "w", encoding="utf-8")
    try:
        if mtl:
            f.write(f"mtllib {mtl}\n")
        if obj_name:
            f.write(f"o {obj_name}\n")
        for v in pc.verts:
            f.write(f"v {v[0]:.7g} {v[1]:.7g} {v[2]:.7g}\n")
        vt_idx = None
        if pc.uv is not None:
            uq, vt_idx = np.unique(np.round(pc.uv, 6), axis=0, return_inverse=True)
            for u in uq:
                f.write(f"vt {u[0]:.6f} {u[1]:.6f}\n")
        if pc.normals is not None:
            for n in pc.normals:
                f.write(f"vn {n[0]:.5f} {n[1]:.5f} {n[2]:.5f}\n")
        if mtl:
            f.write("usemtl asset\n")
        f.write("s 1\n")
        c = 0
        o = offset + 1
        for s in pc.sizes:
            parts = []
            for i in range(c, c + s):
                v = int(pc.corners[i]) + o
                t = f"{int(vt_idx[i]) + 1}" if vt_idx is not None else ""
                n = f"{v}" if pc.normals is not None else ""
                parts.append(f"{v}/{t}/{n}" if (t or n) else f"{v}")
            f.write("f " + " ".join(parts) + "\n")
            c += s
    finally:
        if own:
            f.close()


def reread(path: Path, fmt: str, pieces: list, p: ExportParams) -> dict:
    """The no-Blender check: read the file back with trimesh; triangles and bounding box as written."""
    import trimesh

    want_tris = int(sum((np.asarray(pc.sizes) - 2).sum() for pc in pieces))  # a quad reads back as 2 triangles
    lo = np.min([pc.verts.min(0) for pc in pieces], 0)
    hi = np.max([pc.verts.max(0) for pc in pieces], 0)
    row = {"file": path.name, "format": fmt, "problems": []}
    try:
        sc = trimesh.load(str(path), force="scene", process=False)
        geoms = list(sc.geometry.values())
        tris = int(sum(len(g.faces) for g in geoms))
        b = sc.bounds
    except Exception as e:  # noqa: BLE001  any read failure is the finding
        row.update(ok=False, offset_pct=None, problems=[f"can't be read: {type(e).__name__}: {e}"])
        return row
    diag = float(np.linalg.norm(hi - lo)) or 1.0
    off = 100 * float(np.abs(np.stack([b[0] - lo, b[1] - hi])).max()) / diag
    row.update(tris=tris, want_tris=want_tris, offset_pct=round(off, 4))
    if tris != want_tris:
        row["problems"].append(f"{tris} triangles, wrote {want_tris}")
    if off > p.max_offset_pct:
        row["problems"].append(f"bounding box off by {off:.3f} % of the diagonal")
    row["ok"] = not row["problems"]
    return row


# ---------------------------------------------------------------- the stage

class Export(Stage):
    id = "export"
    title = "Export"
    version = 17  # 17: fold split repeats until every corner agrees with its face; 16: our glTF checks, no Node.js (R4); 15: our .fbx writer and read-back, no Blender (R4); 14: tangents from mikk.py, not Blender (R4); 13: LOD0 and quads split at folds too; 12: size check on used vertices; 8: LOD vertices split at folds (M10); 9: no zero normals from it, Newell winding check; 10: unit normals; 11: no zero tangents
    Params = ExportParams
    needs = ("uv", "bake", "materials", "lods", "collision")
    gates = {"validator_errors": ("==", 0), "reimport_ok": ("==", 1)}
    rungs = (Rung(".glb and .obj only, read back with trimesh",
                  {"fbx": False, "reader": "trimesh", "render": False, "validator": "own"}),)

    def job_inputs(self, job):
        return {"formats": sorted(set(job.formats))}

    def run(self, ctx, p: ExportParams) -> StageResult:
        fmts = sorted(set(ctx.job.formats))
        for f in fmts:
            if f not in FORMATS:
                raise StageError(f"unknown format {f!r}", "use glb, fbx or obj")
        warns = []
        if not p.fbx and "fbx" in fmts:
            fmts = [f for f in fmts if f != "fbx"] or ["glb"]
            warns.append(Warn("fallback_no_fbx", "written as " + ", ".join(fmts) + " only (no .fbx)"
                              + (", files read back with trimesh" if p.reader == "trimesh" else ""),
                              "retry the export; if .fbx fails again, this is a bug in the export"))
        uvs, bake, mats = ctx.input("uv"), ctx.input("bake"), ctx.input("materials")
        lods, coll = ctx.input("lods"), ctx.input("collision")
        b = p.basename
        work = ctx.dir / "work"
        work.mkdir()
        files, metrics = {}, {}

        # ---- textures
        tex = self._textures(ctx, bake, mats, b)

        # ---- meshes
        N0 = np.load(bake.dir / "low_normals.npy")
        lod0 = Piece.from_npz(b, bake.path("low_tris"), normals=N0)
        Vq, Fq, uvq_ = meshio.load_mesh(uvs.path("uvmesh"))
        quads = Piece(b, Vq, np.asarray([len(f) for f in Fq], np.int32),
                      np.asarray([i for f in Fq for i in f], np.int64), uvq_, N0)
        levels = [(0, lod0)]
        if p.lods:
            for r in lods.data["lods"]:
                levels.append((r["k"], Piece.from_npz(f"{b}_LOD{r['k']}", lods.path(f"lod{r['k']}"))))
        dropped = {k: pc.drop_degenerate() for k, pc in levels}
        if any(dropped.values()):
            warns.append(Warn("degenerate", "dropped collapsed or folded-over triangles (they cover no surface): " + ", ".join(
                f"LOD{k}: {n}" for k, n in dropped.items() if n), "nothing to do; they cover no surface"))
        metrics["degenerate_dropped"] = int(sum(dropped.values()))
        quads.normals = lod0.normals.copy()  # same vertices; zero normals fixed above
        # LOD0 and its quads too (R1): on a fold the bake's normal faces away from the folded faces whatever the
        # normal map says, so those few corners get their own vertex (AI-set binoculars: 1 % of LOD0's faces)
        metrics["fold_vertices_split"] = int(sum(pc.split_folds() for pc in [quads] + [pc for _, pc in levels]))
        hulls = [Piece(f"UCX_{b}_{i:02d}", v, np.full(len(f), 3, np.int32), np.asarray(f).ravel(), None, None, False)
                 for i, (v, f) in enumerate(load_hulls(coll.path("hulls")))] if p.collision else []

        def fname(k, fmt):
            return f"{b}.{fmt}" if k == 0 else f"{b}_LOD{k}.{fmt}"

        def tex_for(k):
            return tex if k < 2 or not p.lod_texture_halving else self._half(tex, k, work)

        written = []  # (file, format, [pieces as written], textured)
        ctx.progress(0.05, "writing files")
        tangents = self._tangents(levels, work) if {"glb", "fbx"} & set(fmts) else {}
        if "glb" in fmts:
            for k, pc in levels:
                name = fname(k, "glb")
                t = tex_for(k)
                G.write_glb(ctx.dir / name, [glb_node(pc, tangents[k], G.Material(t["basecolor"], t["orm"],
                                                                                 t["normal"]))])
                files[name] = name
                written.append((name, "glb", [pc], True))
            if hulls:
                name = f"{b}_collision.glb"
                G.write_glb(ctx.dir / name, [glb_node(h, None, None) for h in hulls])
                files[name] = name
                written.append((name, "glb", hulls, False))
        if "obj" in fmts:
            mtl = f"{b}.mtl"
            r, m = mats.data["roughness"], mats.data["metallic"]
            (ctx.dir / mtl).write_text("\n".join([
                "newmtl asset", "Kd 1 1 1", "Ns 100", f"Pr {r:g}", f"Pm {m:g}",
                f"map_Kd {tex['basecolor'].name}", f"map_Pr {tex['roughness'].name}",
                f"map_Pm {tex['metallic'].name}", f"map_Bump -bm 1 {tex['normal'].name}"]) + "\n",
                encoding="utf-8")
            files[mtl] = mtl
            for k, pc in levels:
                name = fname(k, "obj")
                write_obj(ctx.dir / name, quads if k == 0 else pc, mtl, pc.name)
                files[name] = name
                written.append((name, "obj", [quads if k == 0 else pc], True))
            if hulls:
                name = f"{b}_collision.obj"
                with open(ctx.dir / name, "w", encoding="utf-8") as fh:
                    off = 0
                    for h in hulls:
                        write_obj(None, h, None, h.name, off, fh)
                        off += len(h.verts)
                files[name] = name
                written.append((name, "obj", hulls, False))
        if "fbx" in fmts:
            ctx.progress(0.2, "writing .fbx")
            mkw = {"metallic": float(mats.data["metallic"]), "roughness": float(mats.data["roughness"])}
            for k, pc in levels:
                t = tex_for(k)
                name = fname(k, "fbx")
                FBX.write(ctx.dir / name, [FBX.Mesh(pc.name, pc.verts, pc.sizes, pc.corners, pc.normals, pc.uv,
                                                    tangents[k], {"name": "asset", **{m: t[m] for m in FBX_MAPS}})],
                          **mkw)
                files[name] = name
                written.append((name, "fbx", [pc], True))
            if hulls:
                name = f"{b}_collision.fbx"
                FBX.write(ctx.dir / name, [FBX.Mesh(h.name, h.verts, h.sizes, h.corners) for h in hulls])
                files[name] = name
                written.append((name, "fbx", hulls, False))
        for k in MAPS:  # after the meshes, so the first file is the asset itself
            files[f"tex_{k}"] = tex[k].name
        metrics["files"] = len(written)
        for fmt in fmts:
            sz = sum((ctx.dir / n).stat().st_size for n, f_, _, _ in written if f_ == fmt)
            metrics[f"{fmt}_kb"] = round(sz / 1024, 1)
        metrics["lod0_tris"] = int(len(lod0.corners) // 3)
        metrics["lod0_quads"] = int(len(quads.sizes))

        if not p.check:
            metrics.update({"validator_errors": 0, "reimport_ok": 1, "checked": 0})
            warns.append(Warn("not_checked", "the files weren't validated or re-imported (export.check is off)",
                              "set export.check=true"))
            return StageResult(files=files, metrics=metrics, warnings=warns)

        # ---- glTF checks
        glbs = [ctx.dir / n for n, f_, _, _ in written if f_ == "glb"]
        verrs = vwarn = 0
        if glbs:
            ctx.progress(0.4, "checking .glb files")
            t0 = time.perf_counter()
            rep = None
            if p.validator == "khronos":
                try:
                    rep = gltfcheck.validate(glbs, ctx.dir / "validator.json")
                except (RuntimeError, OSError, subprocess.TimeoutExpired) as e:
                    warns.append(Warn("validator_own", f"checked the .glb files with the app's own checks ({e})",
                                      "run setup again to install the Khronos glTF Validator"))
            if rep is None:
                rep = glbcheck.validate(glbs, ctx.dir / "validator.json")
            metrics["validate_s"] = round(time.perf_counter() - t0, 2)
            metrics["validator_khronos"] = int(not str(next(iter(rep.values()))["version"]).startswith("i23d"))
            for path, r in rep.items():
                verrs += r["errors"]
                vwarn += r["warnings"]
                if r["errors"] or r["warnings"]:
                    first = "; ".join(f"{m['code']}" for m in r["messages"][:4])
                    warns.append(Warn("gltf_issues", f"{Path(path).name}: {r['errors']} errors, "
                                      f"{r['warnings']} warnings ({first})", "see validator.json"))
        metrics.update({"validator_errors": verrs, "validator_warnings": vwarn})
        if p.reader == "trimesh":
            rows = [reread(ctx.dir / n, fmt, pieces, p) for n, fmt, pieces, _ in written]
            for rw in rows:
                if not rw["ok"]:
                    warns.append(Warn("reimport", f"{rw['file']} doesn't come back as written: "
                                      f"{'; '.join(rw['problems'])}", "this is a bug in the export"))
            (ctx.dir / "reimport.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
            metrics.update({"reimport_ok": int(all(rw["ok"] for rw in rows)), "checked": len(rows),
                            "offset_pct_max": max((rw["offset_pct"] for rw in rows if rw["offset_pct"] is not None), default=None)})
            return StageResult(files=files, data={"reimport": rows}, metrics=metrics, warnings=warns)

        # ---- read every file back
        ctx.progress(0.55, "reading every file back")
        t0 = time.perf_counter()
        lo, hi = lod0.verts.min(0), lod0.verts.max(0)
        diag = float(np.linalg.norm(hi - lo))
        rows, ok_all, reads = [], 1, {}
        for n, fmt, pieces, textured in written:
            try:
                dump, rec, imgs = readback.read(ctx.dir / n)
            except Exception as e:  # noqa: BLE001  a file that can't be read is the finding
                dump, rec, imgs = None, {"error": f"{type(e).__name__}: {e}"}, {}
            row = compare(n, fmt, pieces, textured, dump, rec, diag, p)
            rows.append(row)
            reads[n] = (dump, imgs)
            if not row["ok"]:
                ok_all = 0
                warns.append(Warn("reimport", f"{n} doesn't come back as written: {'; '.join(row['problems'])}",
                                  "open the file in a 3D app and compare; this is a bug in the export"))
        (ctx.dir / "reimport.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
        metrics.update({
            "reimport_ok": ok_all, "checked": len(rows),
            "offset_pct_max": max((rw["offset_pct"] for rw in rows if rw.get("offset_pct") is not None),
                                  default=None),
            "normal_dot_p1_min": min((rw["normal_dot_p1"] for rw in rows if rw.get("normal_dot_p1") is not None),
                                     default=None),
            "tangent_dot_p1_min": min((rw["tangent_dot_p1"] for rw in rows
                                       if rw.get("tangent_dot_p1") is not None), default=None),
            "check_s": round(time.perf_counter() - t0, 2)})
        if p.render:
            ctx.progress(0.8, "rendering the files as read back")
            _preview(ctx.dir / "export_preview.png", fmts, reads, levels, hulls, lods.data["lods"], b, lo, hi)
        return StageResult(files=files, data={"reimport": rows}, metrics=metrics, warnings=warns,
                           preview="export_preview.png" if p.render else None)

    def _tangents(self, levels, work):
        """MikkTSpace tangents per corner for each level (mikk.py, the same code the bake used), from the
        vertex normals written to the file, made unit length with a sign of exactly +-1 (as .glb needs; a
        zero tangent where a decimated LOD's UVs collapse becomes any direction across the normal). The same
        tangents go to .glb and .fbx. The inputs and results stay in work/ for a cross-check."""
        out = {}
        for k, pc in levels:
            tri = pc.tris()
            t = np.array(mikk.tangents(pc.verts, tri, np.asarray(pc.uv).reshape(-1, 3, 2), pc.normals), np.float64)
            n = G.unit_rows(np.asarray(pc.normals, np.float64)[pc.corners], np.array([0.0, 1.0, 0.0]))
            t[:, :3] = G.unit_rows(t[:, :3], n)
            t[:, 3] = np.where(t[:, 3] < 0, -1.0, 1.0)
            out[k] = pc.tangents = t
            pc.save(work / f"tan_in_{k}.npz")
            np.save(work / f"tan_{k}.npy", out[k])
        return out

    def _textures(self, ctx, bake, mats, b):
        out = {}
        orm_img = Image.open(mats.path("orm")).convert("RGB")
        o = np.asarray(orm_img)
        srcs = {"basecolor": mats.path("basecolor"), "normal": bake.path("normal")}
        for k, src in srcs.items():
            out[k] = ctx.dir / f"{b}_{k}.png"
            shutil.copy2(src, out[k])
        out["orm"] = ctx.dir / f"{b}_orm.png"
        orm_img.save(out["orm"], optimize=True)
        for k, ch in (("ao", 0), ("roughness", 1), ("metallic", 2)):
            out[k] = ctx.dir / f"{b}_{k}.png"
            Image.fromarray(np.ascontiguousarray(o[..., ch]), "L").save(out[k], optimize=True)
        return out

    def _half(self, tex, k, work):
        d = work / f"tex_lod{k}"
        if d.exists():
            return {m: d / tex[m].name for m in tex}
        d.mkdir()
        out = {}
        for m, src in tex.items():
            im = Image.open(src)
            s = max(256, im.size[0] >> (k - 1))
            out[m] = d / src.name
            (im.resize((s, s), Image.LANCZOS) if s < im.size[0] else im).save(out[m])
        return out


# ---------------------------------------------------------------- the re-import comparison

class _Dump(dict):
    """A read-back dump held in memory, read like the .npz Blender's check wrote."""

    @property
    def files(self):
        return list(self.keys())


def compare(name, fmt, pieces, textured, dump, rec, diag, p: ExportParams) -> dict:
    """What came back (`dump`: a dict from readback.read, or an .npz path; `rec`: its objects and material
    inputs) against what was written."""
    row = {"file": name, "format": fmt, "problems": []}
    prob = row["problems"]
    if "error" in rec:
        prob.append(f"import failed: {rec['error']}")
        row["ok"] = False
        return row
    d = _Dump(dump) if isinstance(dump, dict) else np.load(dump)
    n = int(d["n"])
    row["objects"] = rec["objects"]
    if n != len(pieces):
        prob.append(f"{n} mesh objects, wrote {len(pieces)}")
    if not textured:
        names = sorted(o.split(".")[0] for o in rec["objects"])
        if names != sorted(pc.name for pc in pieces):
            prob.append(f"object names {names[:3]}... aren't the UCX_ names written")
    if n == 0:
        row["ok"] = False
        return row
    # only vertices that a polygon uses: dropping a degenerate sliver can leave a vertex on no polygon, which
    # .obj keeps and .glb doesn't (B4/A2 boombox: a collapsed antenna tip, 3.1 % off in every .glb)
    V = np.concatenate([d[f"v{i}"][np.unique(d[f"c{i}"])] if f"c{i}" in d.files else d[f"v{i}"] for i in range(n)])
    W = np.concatenate([pc.verts[np.unique(pc.corners)] for pc in pieces])
    off = max(np.abs(V.min(0) - W.min(0)).max(), np.abs(V.max(0) - W.max(0)).max())
    row["offset_pct"] = round(100 * float(off) / diag, 4)
    if row["offset_pct"] > p.max_offset_pct:
        prob.append(f"size or position off by {row['offset_pct']} % of the diagonal")
    polys = int(sum(len(d[f"s{i}"]) for i in range(n)))
    want = int(sum(len(pc.sizes) for pc in pieces))
    row["polygons"], row["polygons_written"] = polys, want
    if polys != want:
        prob.append(f"{polys} polygons, wrote {want}")
    if textured:
        pc = pieces[0]
        C, Nc = d["c0"], d["n0"]
        P = d["v0"][C]
        # each imported corner against the written normal of the nearest written vertex
        # (a vertex split at a fold has copies at the same place with different normals: take the closest match)
        dist, j = cKDTree(pc.verts).query(P, k=min(4, len(pc.verts)))
        dist, j = dist.reshape(len(P), -1), j.reshape(len(P), -1)
        same = dist <= dist[:, :1] + 1e-9 * diag
        dots = np.where(same, (Nc[:, None, :] * pc.normals[j]).sum(2), -2.0).max(1)
        row["normal_dot_p1"] = round(float(np.percentile(dots, 1)), 4)
        if row["normal_dot_p1"] < p.min_normal_dot:
            prob.append(f"normals differ (1st percentile dot {row['normal_dot_p1']})")
        # tangents, corner for corner (the file keeps the written triangles in order), and their sign
        tw = getattr(pc, "tangents", None)
        if "t0" in d.files and tw is not None and len(d["t0"]) == len(tw) and len(C) == len(tw):
            tr = np.asarray(d["t0"], np.float64)
            a = tr[:, :3] / np.maximum(np.linalg.norm(tr[:, :3], axis=1, keepdims=True), 1e-30)
            row["tangent_dot_p1"] = round(float(np.percentile((a * tw[:, :3]).sum(1), 1)), 4)
            if row["tangent_dot_p1"] < p.min_normal_dot:
                prob.append(f"tangents differ (1st percentile dot {row['tangent_dot_p1']})")
            if tr.shape[1] == 4:
                row["tangent_sign_ok_pct"] = round(100 * float((np.sign(tr[:, 3]) == np.sign(tw[:, 3])).mean()), 2)
                if row["tangent_sign_ok_pct"] < 99.9:
                    prob.append(f"tangent sign differs on {100 - row['tangent_sign_ok_pct']:.2f} % of corners")
        # winding: each polygon's geometric normal agrees with its corner normals. Newell's normal (sum over the
        # polygon's edges), not three corners: a non-planar quad's first three corners can face anywhere
        s = d["s0"]
        starts = np.concatenate([[0], np.cumsum(s)[:-1]])
        nxt = np.arange(len(P)) + 1
        nxt[starts + s - 1] = starts  # each corner's next corner, wrapping within its polygon
        gn = np.add.reduceat(np.cross(P, P[nxt]), starts, axis=0)
        cn = np.add.reduceat(Nc, starts, axis=0)
        row["winding_ok_pct"] = round(100 * float(((gn * cn).sum(1) > 0).mean()), 2)
        if row["winding_ok_pct"] < 99.5:
            prob.append(f"only {row['winding_ok_pct']} % of polygons face the way their normals do")
        if "uv0" in d.files and pc.uv is not None:
            row["uv_area_ratio"] = round(_uv_area(d["uv0"], s) / max(_uv_area(pc.uv, pc.sizes), 1e-12), 4)
            if abs(row["uv_area_ratio"] - 1) > 0.01:
                prob.append(f"UV area {row['uv_area_ratio']} of what was written")
        else:
            prob.append("no UVs")
        ins = {}
        for m in rec["materials"]:
            ins.update({k: v for k, v in m["inputs"].items() if "image" in v})
        row["textures"] = {k: v["size"] for k, v in ins.items()}
        missing = [k for k in ("Base Color", "Roughness", "Metallic", "Normal") if k not in ins]
        if missing:
            prob.append(f"no texture on {', '.join(missing)}")
        empty = [k for k, v in ins.items() if v["size"][0] == 0]
        if empty:
            prob.append(f"texture on {', '.join(empty)} doesn't load")
        # colour for Base Color, raw data for the rest, where the format says (an .mtl can't: None). From an .obj a
        # wrong one is reported (row["colorspace_wrong"]) but doesn't fail the file.
        wrong = sorted(k for k, v in ins.items() if v.get("colorspace") is not None
                       and (v["colorspace"] == "sRGB") != (k == "Base Color"))
        row["colorspace_wrong"] = wrong
        if wrong and fmt != "obj":
            prob.append(f"{', '.join(wrong)} read with the wrong colour space")
    row["ok"] = not prob
    return row


def _uv_area(uv, sizes):
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    tot = 0.0
    for k in range(1, int(sizes.max()) - 1):  # fan triangles (0, k, k+1) of every polygon with > k+1 corners
        m = sizes > k + 1
        a, b, c = uv[starts[m]], uv[starts[m] + k], uv[starts[m] + k + 1]
        tot += float(np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])).sum())
    return 0.5 * tot


def _corner_mesh(d, i=0):
    """Object i of a read-back dump as triangles over its corners (polygons fanned): positions, triangles,
    corner normals, UVs (t, 3, 2) and tangents (3t, 4), for raybake.render."""
    s = np.asarray(d[f"s{i}"], np.int64)
    starts = np.concatenate([[0], np.cumsum(s)[:-1]])
    T = np.concatenate([np.stack([starts[s > k + 2], starts[s > k + 2] + k + 1, starts[s > k + 2] + k + 2], 1)
                        for k in range(int(s.max(initial=3)) - 2)]) if len(s) else np.zeros((0, 3), np.int64)
    V = np.asarray(d[f"v{i}"], np.float64)[np.asarray(d[f"c{i}"], np.int64)]
    N = np.asarray(d[f"n{i}"], np.float64) if f"n{i}" in d else None
    uv = np.asarray(d[f"uv{i}"], np.float64)[T] if f"uv{i}" in d else None
    tan = None
    if uv is not None and N is not None:
        t = d.get(f"t{i}")
        if t is not None and np.asarray(t).shape[1] == 4:
            tan = np.asarray(t, np.float64)[T].reshape(-1, 4)
        else:  # .obj carries none: MikkTSpace from what was read, as an importer would
            tan = mikk.tangents(V, T, uv, N)
    return V, T, N, uv, tan


def _wire(rgba, depth, view, V, T, radius):
    """Draw the visible triangle edges over a render: an edge shows where its points lie on the rendered
    surface (depth within 1.5 % of the radius)."""
    from PIL import ImageDraw

    E = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0)
    im = Image.fromarray(rgba)
    dr = ImageDraw.Draw(im)
    res = rgba.shape[0]
    vis = np.zeros(len(E), np.int64)
    for f in (0.25, 0.5, 0.75):
        P = V[E[:, 0]] * (1 - f) + V[E[:, 1]] * f
        xy, _ = view.project(P)
        x, y = np.clip(xy[:, 0].astype(np.int64), 0, res - 1), np.clip(xy[:, 1].astype(np.int64), 0, res - 1)
        dz = depth[y, x]
        vis += (dz > 0) & (np.abs(dz - np.linalg.norm(P - view.pos, axis=1)) < 0.015 * radius)
    xy, _ = view.project(V)
    for a, c in E[vis >= 2]:
        dr.line([tuple(xy[a]), tuple(xy[c])], fill=(30, 30, 30, 255), width=1)
    return np.asarray(im)


def _preview(path, fmts, reads, levels, hulls, lod_rows, b, lo, hi):
    """Row 1: LOD0 as read back from each format, textured. Row 2: the LODs with their triangle edges (from
    .glb, else the first format). Row 3: the collision pieces. Rendered with raybake.render, front 3/4 view."""
    from PIL import ImageDraw

    t, res = 300, 384
    centre, radius = (lo + hi) / 2, float(np.linalg.norm(hi - lo)) / 2
    view = RB.View(centre, radius, 35, 20, res)

    def png(data):
        try:
            import io

            return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
        except Exception:  # noqa: BLE001  no image: render without it
            return None

    def tile(n, kind):
        dump, imgs = reads.get(n, (None, {}))
        if dump is None:
            return None
        d = _Dump(dump)
        if kind == "render":
            V, T, N, uv, tan = _corner_mesh(d)
            nmap = png(imgs.get("Normal", b"")) if tan is not None else None
            rgba, _ = RB.render(view, V, T, N if N is not None else _flat_normals(V, T), tan, uv, nmap,
                                basecolor=png(imgs.get("Base Color", b"")))
        else:  # clay with edges: all objects together
            Vs, Ts, Ns, off = [], [], [], 0
            for i in range(int(d["n"])):
                V, T, N, _, _ = _corner_mesh(d, i)
                Vs.append(V)
                Ts.append(T + off)
                Ns.append(N if N is not None else _flat_normals(V, T))
                off += len(V)
            V, T = np.concatenate(Vs), np.concatenate(Ts)
            rgba, depth = RB.render(view, V, T, np.concatenate(Ns))
            rgba = _wire(rgba, depth, view, V, T, radius)
        im = Image.fromarray(rgba, "RGBA").resize((t, t), Image.LANCZOS)
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, im).convert("RGB")

    lf = "glb" if "glb" in fmts else fmts[0]
    tris = {0: int(len(levels[0][1].corners) // 3), **{r["k"]: r["tris"] for r in lod_rows}}
    rows = [[(f"{b}.{f} as read back", f"{b}.{f}", "render") for f in fmts],
            [(f"LOD{k}: {tris.get(k, '?')} triangles", f"{b}.{lf}" if k == 0 else f"{b}_LOD{k}.{lf}", "wire")
             for k, _ in levels]]
    if hulls:
        rows.append([(f"collision: {len(hulls)} convex pieces", f"{b}_collision.{lf}", "wire")])
    cols = max(len(r) for r in rows)
    sheet = Image.new("RGB", (cols * t, len(rows) * (t + 20)), "white")
    dr = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows):
        for j, (label, n, kind) in enumerate(row):
            im = tile(n, kind)
            if im is not None:
                sheet.paste(im, (j * t, i * (t + 20) + 20))
            dr.text((j * t + 6, i * (t + 20) + 4), label, fill="black")
    sheet.save(path, optimize=True)


def _flat_normals(V, T):
    """Per-vertex normals from the faces around (for pieces read back without normals: the collision)."""
    P = V[T]
    fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    acc = np.zeros_like(V)
    for k in range(3):
        np.add.at(acc, T[:, k], fn)
    return acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-30)
