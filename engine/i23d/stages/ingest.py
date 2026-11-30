"""ingest: check the input images and decide which view each one is."""
from __future__ import annotations

import re
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from ..cache import file_hash
from ..generators import VIEW_NAMES
from ..stage import Params, Stage, StageError, StageResult, Warn

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
_SYNONYMS = {"front": "front", "back": "back", "rear": "back", "left": "left", "right": "right"}


def expand(paths: list[Path]) -> list[Path]:
    """Folders become the images inside them, sorted by name."""
    out: list[Path] = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            out += sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_EXT)
        else:
            out.append(p)
    return out


def view_from_name(path: Path) -> str | None:
    words = re.split(r"[^a-z]+", path.stem.lower())
    hits = {_SYNONYMS[w] for w in words if w in _SYNONYMS}
    return hits.pop() if len(hits) == 1 else None


class IngestParams(Params):
    min_side_px: int = 512  # warn below this


class Ingest(Stage):
    id = "ingest"
    title = "Check images"
    Params = IngestParams

    def job_inputs(self, job):
        return {"images": [file_hash(p) for p in expand(job.images) if p.is_file()],
                "names": [p.name for p in expand(job.images)]}

    def run(self, ctx, p: IngestParams) -> StageResult:
        paths = expand(ctx.job.images)
        warns: list[Warn] = []
        if not paths:
            raise StageError("no images given", "give 1 to 4 images of the object")
        if len(paths) > 4:
            raise StageError(f"{len(paths)} images given; at most 4 are used",
                             "give one each of front, right, back and left")
        named = [view_from_name(q) for q in paths]
        if len(paths) == 1:
            views = [named[0] or "front"]
        elif all(named) and len(set(named)) == len(named):
            views = named
        elif any(named):
            raise StageError(f"some view names are missing or repeated: {dict(zip([q.name for q in paths], named))}",
                             "put front, right, back or left in every file name, once each")
        else:
            views = list(VIEW_NAMES[: len(paths)])
            warns.append(Warn("views_by_order", f"file names don't say which view is which, so they were taken "
                              f"in name order as {', '.join(views)}",
                              "put front, right, back or left in each file name"))
        if len(paths) > 1 and "front" not in views:
            raise StageError("no front view", "one image must be the front")

        files, sides = {}, []
        for q, view in zip(paths, views):
            if not q.is_file():
                raise StageError(f"image not found: {q}")
            try:
                im = ImageOps.exif_transpose(Image.open(q))
                im.load()
            except (UnidentifiedImageError, OSError) as e:
                raise StageError(f"can't read {q.name}: {e}", "use PNG or JPEG") from None
            im = im.convert("RGBA") if im.mode in ("RGBA", "LA", "PA", "P") else im.convert("RGB")
            name = f"{view}.png"
            im.save(ctx.dir / name)
            files[view] = name
            sides.append(min(im.size))
            if min(im.size) < p.min_side_px:
                warns.append(Warn("low_resolution", f"{q.name} is {im.width}x{im.height}; the shape and texture "
                                  f"will be softer below {p.min_side_px} px", "use a larger image"))
        return StageResult(files=files, data={"views": views, "sources": [str(q) for q in paths]},
                           metrics={"images": len(paths), "min_side_px": min(sides)}, warnings=warns)
