"""Image helpers: find the object's mask and put it centred on a square, the way the shape models expect.

Mask sources, in the order `auto` tries them:
  alpha   the image already has transparency (cut-outs, many AI images)
  rembg   background removal (u2net), for photos; optional dependency
  border  colour key against the median border colour; rough, only for plain backgrounds
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from .stage import StageError, Warn

_rembg = None


def has_useful_alpha(im: Image.Image) -> bool:
    if im.mode not in ("RGBA", "LA", "PA") and "transparency" not in im.info:
        return False
    a = np.asarray(im.convert("RGBA").getchannel("A"))
    return bool((a < 128).mean() > 0.01)


def rembg_available() -> bool:
    try:
        import rembg  # noqa: F401
    except ImportError:
        return False
    return True


def mask_rembg(im: Image.Image) -> Image.Image:
    global _rembg
    from rembg import new_session, remove

    if _rembg is None:
        _rembg = new_session("u2net")
    return remove(im.convert("RGB"), session=_rembg, only_mask=True).convert("L")


def mask_border(im: Image.Image, tolerance: float = 0.12) -> Image.Image:
    rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(rgb - bg, axis=-1)
    return Image.fromarray(((dist > tolerance) * 255).astype(np.uint8), "L")


def find_mask(im: Image.Image, method: str) -> tuple[Image.Image, str, list[Warn]]:
    """Returns (mask, method used, warnings)."""
    warns: list[Warn] = []
    if method in ("auto", "alpha") and has_useful_alpha(im):
        return im.convert("RGBA").getchannel("A"), "alpha", warns
    if method == "alpha":
        raise StageError("the image has no transparent background", "use mask=auto or a cut-out PNG")
    if method == "rembg" or (method == "auto" and rembg_available()):
        if not rembg_available():
            raise StageError("rembg is not installed", "pip install rembg, or use mask=border for plain backgrounds")
        return mask_rembg(im), "rembg", warns
    if method in ("auto", "border"):
        if method == "auto":
            warns.append(Warn("rough_mask", "no transparency and rembg is not installed, so the background "
                              "was keyed out by colour; this only works on plain backgrounds",
                              "install rembg, or give cut-out PNGs"))
        return mask_border(im), "border", warns
    if method == "none":  # the fallback: the whole image is the object (a plain or tight photo still works)
        warns.append(Warn("fallback_no_mask", "the object wasn't cut out: the whole image is used",
                          "give a cut-out PNG, or a photo on a plain background"))
        return Image.new("L", im.size, 255), "none", warns
    raise StageError(f"unknown mask method {method!r}", "use auto, alpha, rembg, border or none")


def centre_on_square(im: Image.Image, mask: Image.Image, size: int, fill: float) -> tuple[Image.Image, dict]:
    """RGBA: the object cropped to its mask, centred on a transparent square, longest side = fill * size.

    Same as the M2 bake-off's preparation (scripts/bakeoff/common.py), so the models see what they were
    scored on. Also returns facts about the mask for warnings."""
    a = np.asarray(mask) > 127
    ys, xs = np.nonzero(a)
    if len(xs) == 0:
        raise StageError("no object found in the image", "use a photo with the object clearly in view")
    h, w = a.shape
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    facts = {"coverage": float(a.mean()),
             "touches_edge": box[0] == 0 or box[1] == 0 or box[2] == w or box[3] == h}
    rgba = im.convert("RGB")
    rgba.putalpha(mask)
    crop = rgba.crop(box)
    s = fill * size / max(crop.size)
    crop = crop.resize((max(1, round(crop.width * s)), max(1, round(crop.height * s))), Image.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (255, 255, 255, 0))
    canvas.paste(crop, ((size - crop.width) // 2, (size - crop.height) // 2), crop)
    return canvas, facts
