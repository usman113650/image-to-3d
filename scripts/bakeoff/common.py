"""Shared parts of the generator bake-off: the asset list, input preparation, output paths, timing.

Every model gets exactly the same prepared images, so differences come from the model, not the
pre-processing. Methods C and D come with masks from the render. Methods A and B are "photos", so their
masks come from a background remover (rembg u2net), which is what the app would have to do too.
"""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
REG = REPO / "datasets" / "regression"
OUT = Path(os.environ.get("I23D_BAKEOFF_OUT", r"D:\i23d_out\bakeoff"))
ASSETS = ["drill", "hammer", "tv", "vase", "watering_can", "bucket", "bust", "school_chair", "armchair", "apple"]
METHODS = ["A_one_photo", "B_few_photos", "C_hero", "D_multiview"]
VIEW_NAMES = ["front", "right", "back", "left"]  # order of the B and D files


def meta(asset: str) -> dict:
    return json.loads((REG / asset / "meta.json").read_text(encoding="utf-8"))


def gt_path(asset: str) -> Path:
    return REG / asset / "gt" / "mesh.glb"


def out_dir(model: str, asset: str, method: str) -> Path:
    d = OUT / model / asset / method
    d.mkdir(parents=True, exist_ok=True)
    return d


_rembg_session = None


def _mask_for(path: Path) -> Image.Image:
    m = path.parent / "masks" / path.name
    if m.exists():
        return Image.open(m).convert("L")
    global _rembg_session
    from rembg import new_session, remove  # imported lazily: only A and B need it

    if _rembg_session is None:
        _rembg_session = new_session("u2net")
    return remove(Image.open(path).convert("RGB"), session=_rembg_session, only_mask=True).convert("L")


def prepared(path: Path, size: int = 1024, fill: float = 0.85) -> Image.Image:
    """RGBA, object cropped to its mask, centred on a square canvas, longest side = fill * size.

    Cached next to the bake-off outputs, so the background remover runs once per photo."""
    cache = OUT / "_prepared" / path.relative_to(REG).with_suffix(".png")
    if cache.exists():
        return Image.open(cache).convert("RGBA")
    rgb = Image.open(path).convert("RGB")
    mask = _mask_for(path)
    a = np.asarray(mask) > 127
    ys, xs = np.nonzero(a)
    if len(xs) == 0:
        raise ValueError(f"empty mask for {path}")
    box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    rgba = rgb.copy()
    rgba.putalpha(mask)
    crop = rgba.crop(box)
    s = fill * size / max(crop.size)
    crop = crop.resize((max(1, round(crop.width * s)), max(1, round(crop.height * s))), Image.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (255, 255, 255, 0))
    canvas.paste(crop, ((size - crop.width) // 2, (size - crop.height) // 2), crop)
    cache.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(cache)
    return canvas


def on_white(im: Image.Image) -> Image.Image:
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    bg.alpha_composite(im)
    return bg.convert("RGB")


def inputs(asset: str, method: str) -> list[Path]:
    return [REG / asset / p for p in meta(asset)["inputs"][method]]


@contextmanager
def timed(record: dict, key: str):
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    yield
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        record["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    record[key] = round(time.perf_counter() - t, 1)


def write_run(d: Path, record: dict) -> None:
    (d / "run.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


def done(d: Path) -> bool:
    return (d / "mesh.glb").exists() and (d / "run.json").exists()
