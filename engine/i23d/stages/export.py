"""export: write the asset files. M3 writes the mesh as .glb and .obj; .fbx (through Blender), textures,
LODs and glTF validation come in M7."""
from __future__ import annotations

from ..stage import Params, Stage, StageError, StageResult
from . import _mesh

FORMATS = {"glb", "obj"}
LATER = {"fbx": "M7 (exported through Blender)"}


class ExportParams(Params):
    basename: str = "asset"


class Export(Stage):
    id = "export"
    title = "Export"
    version = 1
    Params = ExportParams
    needs = ("scale",)

    def job_inputs(self, job):
        return {"formats": sorted(set(job.formats))}

    def run(self, ctx, p: ExportParams) -> StageResult:
        fmts = sorted(set(ctx.job.formats))
        for f in fmts:
            if f in LATER:
                raise StageError(f".{f} export isn't built yet; it comes in {LATER[f]}", "use --format glb or obj")
            if f not in FORMATS:
                raise StageError(f"unknown format {f!r}", "use glb or obj")
        mesh = _mesh.load(ctx.input("scale").path("mesh"))
        files, metrics = {}, {}
        for f in fmts:
            name = f"{p.basename}.{f}"
            _mesh.save(mesh, ctx.dir / name)
            files[f] = name
            metrics[f"{f}_kb"] = round((ctx.dir / name).stat().st_size / 1024, 1)
        return StageResult(files=files, metrics={**metrics, **_mesh.stats(mesh)})
