"""prepare: cut the object out of each image and centre it on a square (what the shape models expect)."""
from __future__ import annotations

from typing import Literal

from PIL import Image

from ..images import centre_on_square, find_mask
from ..stage import Params, Rung, Stage, StageResult, Warn


class PrepareParams(Params):
    mask: Literal["auto", "alpha", "rembg", "border", "none"] = "auto"  # none: whole image (fallback)
    size: int = 1024  # canvas side, px
    fill: float = 0.85  # longest side of the object as a share of the canvas (the M2 bake-off value)


class Prepare(Stage):
    id = "prepare"
    title = "Cut out the object"
    version = 1
    Params = PrepareParams
    needs = ("ingest",)
    gates = {"min_coverage": (">", 0.001)}
    rungs = (Rung("key out the background by colour", {"mask": "border"}), Rung("no cut-out", {"mask": "none"}))

    def run(self, ctx, p: PrepareParams) -> StageResult:
        ing = ctx.input("ingest")
        views = ing.data["views"]
        files, warns, methods, coverage = {}, [], {}, []
        for i, view in enumerate(views):
            ctx.check_cancelled()
            ctx.progress(i / len(views), f"cutting out {view}")
            im = Image.open(ing.path(view))
            mask, used, w = find_mask(im, p.mask)
            warns += w
            out, facts = centre_on_square(im, mask, p.size, p.fill)
            name = f"{view}.png"
            out.save(ctx.dir / name)
            files[view] = name
            methods[view] = used
            coverage.append(facts["coverage"])
            if facts["touches_edge"]:
                warns.append(Warn("cut_off", f"the {view} view's object touches the image edge, so part of it "
                                  "may be cut off", "leave a margin around the object"))
            if facts["coverage"] < 0.02:
                warns.append(Warn("small_object", f"the object fills only {facts['coverage']:.1%} of the "
                                  f"{view} image; check the cut-out", "crop closer, or check the mask"))
        # keep one warning per code: the same rough-mask note for every view is noise
        uniq = list({w.code + w.message: w for w in warns}.values())
        return StageResult(files=files, data={"views": views, "mask": methods},
                           metrics={"min_coverage": round(min(coverage), 4),
                                    "mask": ",".join(sorted(set(methods.values())))},
                           warnings=uniq)
