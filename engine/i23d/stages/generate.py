"""generate: images -> raw mesh, with a pretrained shape model behind one interface (generators/)."""
from __future__ import annotations

import os
import time

from PIL import Image

from .. import generators as G
from .. import resources as R
from ..stage import Params, Rung, Stage, StageError, StageResult, Warn
from . import _mesh

# After generating, drop the model unless this much RAM is still free (not a param: no cache effect). On the
# 16 GB PC the later stages ran with 3-5 GB free and paged to disk when the model stayed, so it is dropped there.
KEEP_MODEL_FREE_GB = 8.0
# Show a rough shape before the last denoising steps (the app's shape preview). Not a param: it doesn't change
# the result, so it must not change the cache key. I23D_PREVIEW=0 turns it off.
PREVIEW = os.environ.get("I23D_PREVIEW", "1") != "0"


class GenerateParams(Params):
    model: str = "auto"  # auto: hy-mv for 2-4 views, hy-mini for one image (the M2 choice)
    seed: int = 0
    steps: int | None = None
    resolution: int | None = None


class Generate(Stage):
    id = "generate"
    title = "Generate the shape"
    version = 2  # 2: the multi-view model takes 4 steps (R5)
    Params = GenerateParams
    needs = ("prepare",)
    gates = {"faces": (">", 0)}
    # the single-image model needs less memory; the placeholder (an ellipsoid of the cut-out's proportions)
    # needs no GPU and always works, so the later stages still run and the job can be retried from here
    rungs = (Rung("single-image model", {"model": "hy-mini"}), Rung("placeholder shape", {"model": "placeholder"}))

    def run(self, ctx, p: GenerateParams) -> StageResult:
        prep = ctx.input("prepare")
        names = prep.data["views"]
        key = G.choose(p.model, len(names))
        reg = G.available()
        if key not in reg:
            raise StageError(f"unknown generator {key!r}", f"use one of auto, {', '.join(sorted(reg))}")
        cls = reg[key]
        warns: list[Warn] = []
        views = [G.View(Image.open(prep.path(n)).convert("RGBA"), n) for n in names]
        if len(views) < cls.min_views:
            raise StageError(f"{cls.title} needs at least {cls.min_views} views, got {len(views)}",
                             "add images, or use model=auto")
        if len(views) > cls.max_views:
            warns.append(Warn("views_unused", f"{cls.title} takes {cls.max_views} view(s); using "
                              f"{'the front' if cls.max_views == 1 else 'the first ' + str(cls.max_views)}",
                              "use model=auto to pick the multi-view model"))
            views = sorted(views, key=lambda v: v.name != "front")[: cls.max_views]

        ctx.progress(0.0, f"loading {cls.title}")
        was_loaded = G.loaded_key() == key
        t = time.perf_counter()
        gen = G.get(key)
        load_s = 0.0 if was_loaded else time.perf_counter() - t
        hints = G.Hints(seed=p.seed, steps=p.steps, resolution=p.resolution)
        ctx.progress(0.1, f"generating with {cls.title}")
        peak = _reset_peak()
        t = time.perf_counter()
        if PREVIEW:
            hints.extra["on_preview"] = lambda m: _send_preview(ctx, m)
        mesh = gen.generate(views, hints)
        gen_s = time.perf_counter() - t
        _mesh.save(mesh, ctx.dir / "raw.glb")
        metrics = {"model": key, **_mesh.stats(mesh), "load_s": round(load_s, 1), "generate_s": round(gen_s, 1)}
        if peak:
            metrics["peak_vram_gb"] = peak()
        # Keep the model for the next run only if the later stages (Blender, CoACD) still have room; otherwise
        # Windows pages to disk and the PC hangs. The app loads it again in the background when it's needed.
        free = R.free_ram_gb()
        settings = gen.settings(hints)
        if free is not None and free < KEEP_MODEL_FREE_GB:
            del gen
            G.unload()
            metrics["model_unloaded"] = True
        if free is not None:
            metrics["free_ram_gb"] = round(free, 1)
        if key == "placeholder":
            warns.append(Warn("placeholder", "the placeholder generator makes an ellipsoid, not the object",
                              "use model=auto on a machine with the GPU set up"))
        return StageResult(files={"mesh": "raw.glb"},
                           data={"model": key, "views": [v.name for v in views], "settings": settings},
                           metrics=metrics, warnings=warns)


def _send_preview(ctx, mesh) -> None:
    """Write the rough shape where the app can fetch it (outside the stage folder) and announce it. Previews
    older than a day are removed here, so the folder stays small."""
    import uuid

    from ..job import default_home

    d = default_home() / "previews"
    d.mkdir(parents=True, exist_ok=True)
    cutoff = time.time() - 86400
    for old in d.glob("*.glb"):
        try:
            if old.stat().st_mtime < cutoff:
                old.unlink()
        except OSError:
            pass
    path = d / f"{uuid.uuid4().hex[:16]}.glb"
    _mesh.save(mesh, path)
    ctx.preview(path, "rough shape; the full one follows")


def _reset_peak():
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    def read():
        torch.cuda.synchronize()
        return round(torch.cuda.max_memory_allocated() / 2**30, 2)

    return read
