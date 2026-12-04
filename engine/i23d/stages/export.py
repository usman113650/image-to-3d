"""export: write the asset files.

  .glb  the triangles the maps were baked on, split at UV seams, with the bake's own vertex normals (so the
        importer's MikkTSpace tangents match the bake's), and a PBR material: base colour, normal, and the
        ORM texture (occlusion in R, roughness in G, metal in B, as glTF reads them).
  .obj  the quads as they are, with UVs, and an .mtl naming the maps (written next to it as PNGs), including
        the PBR extension lines (Pr/Pm, map_Pr/map_Pm) that Blender and most tools read.

.fbx (through Blender), LODs and glTF validation come in M7.
"""
from __future__ import annotations

import shutil

import numpy as np
import trimesh
from PIL import Image

from .. import blender as BL
from ..stage import Params, Stage, StageError, StageResult
from .uv import write_uv_obj

FORMATS = {"glb", "obj"}
LATER = {"fbx": "M7 (exported through Blender)"}


class ExportParams(Params):
    basename: str = "asset"


def glb_mesh(low_npz, normals_npy, normal_png, ao_png, base_png=None, orm_png=None) -> trimesh.Trimesh:
    d = np.load(low_npz)
    V, tri, uv = d["verts"], d["corners"].reshape(-1, 3), d["uv"]
    N = np.load(normals_npy) if normals_npy else None
    # one glTF vertex per (mesh vertex, UV) pair: seams split, everything else stays shared
    key = np.concatenate([tri.reshape(-1, 1).astype(np.float64), np.round(uv, 7)], axis=1)
    uniq, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    vid = tri.ravel()[first]
    if orm_png:  # one ORM image: glTF reads occlusion from R and roughness/metal from G/B of the same texture
        orm = Image.open(orm_png).convert("RGB")
        occ, mr, rf, mf = orm, orm, 1.0, 1.0
    else:
        occ, mr, rf, mf = (Image.open(ao_png) if ao_png else None), None, 0.6, 0.0
    mat = trimesh.visual.material.PBRMaterial(
        name="asset", baseColorFactor=[255, 255, 255, 255] if base_png else [160, 160, 160, 255],
        baseColorTexture=Image.open(base_png).convert("RGB") if base_png else None,
        metallicFactor=mf, roughnessFactor=rf, metallicRoughnessTexture=mr,
        normalTexture=Image.open(normal_png) if normal_png else None, occlusionTexture=occ)
    m = trimesh.Trimesh(V[vid], inv.reshape(-1, 3), process=False,
                        visual=trimesh.visual.TextureVisuals(uv=uv[first], material=mat))
    if N is not None:
        m.vertex_normals = N[vid]
    return m


class Export(Stage):
    id = "export"
    title = "Export"
    version = 4
    Params = ExportParams
    needs = ("uv", "bake", "materials")

    def job_inputs(self, job):
        return {"formats": sorted(set(job.formats))}

    def run(self, ctx, p: ExportParams) -> StageResult:
        fmts = sorted(set(ctx.job.formats))
        for f in fmts:
            if f in LATER:
                raise StageError(f".{f} export isn't built yet; it comes in {LATER[f]}", "use --format glb or obj")
            if f not in FORMATS:
                raise StageError(f"unknown format {f!r}", "use glb or obj")
        uvs, bake, mats = ctx.input("uv"), ctx.input("bake"), ctx.input("materials")
        maps = {m: bake.path(m) for m in ("normal", "ao") if m in bake.result.files}
        base, orm = mats.path("basecolor"), mats.path("orm")
        files, metrics = {}, {}
        if "glb" in fmts:
            nrm = bake.dir / "low_normals.npy"
            m = glb_mesh(bake.path("low_tris"), nrm if nrm.exists() else None, maps.get("normal"), maps.get("ao"),
                         base, orm)
            name = f"{p.basename}.glb"
            m.export(str(ctx.dir / name))
            files["glb"] = name
            metrics.update({"glb_kb": round((ctx.dir / name).stat().st_size / 1024, 1), "glb_verts": len(m.vertices),
                            "triangles": len(m.faces)})
        if "obj" in fmts:
            V, F, uv = BL.load_mesh(uvs.path("uvmesh"))
            name = f"{p.basename}.obj"
            write_uv_obj(ctx.dir / name, V, F, uv, mtl=f"{p.basename}.mtl")
            lines = ["newmtl asset", "Kd 1 1 1", "Ns 100", f"Pr {mats.data['roughness']:g}",
                     f"Pm {mats.data['metallic']:g}"]
            o = np.asarray(Image.open(orm).convert("RGB"))
            texs = {"basecolor": base, **maps}
            for k, src in texs.items():
                dst = f"{p.basename}_{k}.png"
                shutil.copy2(src, ctx.dir / dst)
                files[f"obj_{k}"] = dst
            for k, ch in (("roughness", 1), ("metallic", 2)):
                dst = f"{p.basename}_{k}.png"
                Image.fromarray(o[..., ch], "L").save(ctx.dir / dst, optimize=True)
                files[f"obj_{k}"] = dst
            lines += [f"map_Kd {p.basename}_basecolor.png", f"map_Pr {p.basename}_roughness.png",
                      f"map_Pm {p.basename}_metallic.png"]
            if "normal" in maps:
                lines.append(f"map_Bump -bm 1 {p.basename}_normal.png")
            if "ao" in maps:
                lines.append(f"map_Ka {p.basename}_ao.png")
            (ctx.dir / f"{p.basename}.mtl").write_text("\n".join(lines) + "\n", encoding="utf-8")
            files["obj"], files["mtl"] = name, f"{p.basename}.mtl"
            metrics.update({"obj_kb": round((ctx.dir / name).stat().st_size / 1024, 1), "polygons": len(F)})
        return StageResult(files=files, metrics=metrics)
