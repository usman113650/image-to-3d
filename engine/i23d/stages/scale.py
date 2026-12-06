"""scale: set the mesh's real size from the user's words, stand it on the floor and centre it.

Frame (glTF): +Y up, front towards +Z, metres. The mesh is scaled uniformly so its extent along the named
axis matches the size; the other sides follow the generated proportions.
"""
from __future__ import annotations

import numpy as np

from ..size import SizeError, parse_size
from ..stage import Params, Rung, Stage, StageError, StageResult, Warn
from . import _mesh

AXIS = {"x": 0, "y": 1, "z": 2}


class ScaleParams(Params):
    on_floor: bool = True  # lowest point at y = 0, centred in x and z
    ignore_size: bool = False  # keep the model's scale (the fallback when the given size can't be used)


class Scale(Stage):
    id = "scale"
    title = "Set real size"
    version = 1
    Params = ScaleParams
    needs = ("generate",)
    gates = {"scale_factor": (">", 0)}
    rungs = (Rung("keep the model's scale", {"ignore_size": True}),)

    def job_inputs(self, job):
        return {"size": job.size}

    def run(self, ctx, p: ScaleParams) -> StageResult:
        mesh = _mesh.load(ctx.input("generate").path("mesh"))
        warns: list[Warn] = []
        ext = mesh.bounds[1] - mesh.bounds[0]
        if ctx.job.size and p.ignore_size:
            factor = 1.0
            data = {"size": None}
            warns.append(Warn("fallback_size_ignored", f"the size {ctx.job.size!r} couldn't be used, so the mesh "
                              "keeps the model's scale", "check the size, e.g. --size \"90 cm tall\""))
        elif ctx.job.size:
            try:
                size = parse_size(ctx.job.size)
            except SizeError as e:
                raise StageError(str(e), "e.g. --size \"90 cm tall\"") from None
            i = int(np.argmax(ext)) if size.axis == "longest" else AXIS[size.axis]
            if ext[i] <= 0:
                raise StageError("the generated mesh is flat along the measured side")
            factor = size.metres / float(ext[i])
            data = {"size": size.describe(), "axis": "xyz"[i]}
        else:
            factor = 1.0
            data = {"size": None}
            warns.append(Warn("no_size", "no real size given, so the mesh keeps the model's scale and the "
                              "polygon and texture budgets can't follow the real size",
                              "give one, e.g. --size \"90 cm tall\""))
        mesh.apply_scale(factor)
        if p.on_floor:
            lo, hi = mesh.bounds
            mesh.apply_translation([-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2])
        _mesh.save(mesh, ctx.dir / "scaled.glb")
        dims = mesh.bounds[1] - mesh.bounds[0]
        return StageResult(files={"mesh": "scaled.glb"}, data={**data, "dims_m": [round(float(d), 4) for d in dims]},
                           metrics={"scale_factor": round(factor, 6), "width_m": round(float(dims[0]), 4),
                                    "height_m": round(float(dims[1]), 4), "depth_m": round(float(dims[2]), 4)},
                           warnings=warns)
