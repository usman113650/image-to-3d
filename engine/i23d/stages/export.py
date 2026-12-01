"""export: write the asset files. The quad mesh from retopo goes out as .obj with its quads kept, and as
.glb triangulated (glTF has no quads). .fbx (through Blender), textures, LODs and glTF validation come in M7."""
from __future__ import annotations

import trimesh

from .. import quality as Q
from ..stage import Params, Stage, StageError, StageResult
from . import _mesh

FORMATS = {"glb", "obj"}
LATER = {"fbx": "M7 (exported through Blender)"}


class ExportParams(Params):
    basename: str = "asset"


class Export(Stage):
    id = "export"
    title = "Export"
    version = 2
    Params = ExportParams
    needs = ("retopo",)

    def job_inputs(self, job):
        return {"formats": sorted(set(job.formats))}

    def run(self, ctx, p: ExportParams) -> StageResult:
        fmts = sorted(set(ctx.job.formats))
        for f in fmts:
            if f in LATER:
                raise StageError(f".{f} export isn't built yet; it comes in {LATER[f]}", "use --format glb or obj")
            if f not in FORMATS:
                raise StageError(f"unknown format {f!r}", "use glb or obj")
        V, F = Q.read_obj(ctx.input("retopo").path("mesh"))
        mesh = trimesh.Trimesh(V, Q.triangulate(F), process=False)
        files, metrics = {}, {}
        for f in fmts:
            name = f"{p.basename}.{f}"
            if f == "obj":
                Q.write_obj(ctx.dir / name, V, F)
            else:
                _mesh.save(mesh, ctx.dir / name)
            files[f] = name
            metrics[f"{f}_kb"] = round((ctx.dir / name).stat().st_size / 1024, 1)
        return StageResult(files=files, metrics={**metrics, **_mesh.stats(mesh), "polygons": len(F)})
