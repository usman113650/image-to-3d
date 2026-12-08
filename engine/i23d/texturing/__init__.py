"""Texturing methods for inputs whose views disagree (PLAN2 R2): every method takes the same `TexInput` (the
quad mesh's baked triangles and UVs, the cut-outs, which image is the hero) and returns the base colour on the
atlas texels, in linear light, plus what it saw. The materials stage picks one (R3); scripts/r2/ compares them.

  hero.py   T1: the hero image only, projected; unseen texels by mirror, then nearest colour
  warp.py   T2: T1, plus every other image warped onto the mesh's outline and edges first, used where the
            hero is weak and where it agrees with the hero
  paint.py  T3: Hunyuan3D-Paint makes six views of this mesh from the hero image; they are projected
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .. import texture as TX
from ..project import ONE_IMAGE_YAW, Camera, fit_cameras, scaled


@dataclass
class TexInput:
    V: np.ndarray  # (n, 3) vertices of the baked low-poly triangles, engine frame (+Y up, front +Z), metres
    tris: np.ndarray  # (T, 3)
    cuv: np.ndarray  # (3T, 2) corner UVs
    N: np.ndarray  # (n, 3) vertex normals
    QV: np.ndarray  # the quads (camera fitting draws their outline)
    QF: list
    res: int  # atlas side
    ao: np.ndarray | None  # (res, res) baked AO, or None
    views: dict[str, np.ndarray]  # view name -> RGBA float 0-1 (the prepared, square cut-outs)
    hero: str  # the image taken as the truth for colour
    cams: dict[str, Camera] = field(default_factory=dict)  # fitted cameras, filled on demand
    _atlas: TX.Atlas | None = None

    @property
    def atlas(self) -> TX.Atlas:
        if self._atlas is None:
            self._atlas = TX.Atlas(self.V, self.tris, self.cuv, self.N, self.res)
        return self._atlas

    def camera(self, views: list[str], fit_res: int = 256) -> dict[str, Camera]:
        """Cameras for these views, fitted together on their own (a set of AI images agrees less than a set
        of photos, so the hero is fitted alone and the others are fitted alone each)."""
        todo = [v for v in views if v not in self.cams]
        if todo:
            masks = {v: _mask(self.views[v], fit_res) for v in todo}
            got = fit_cameras(np.asarray(self.QV), self.QF, masks,
                              yaw_range=ONE_IMAGE_YAW if len(self.views) == 1 else 25.0)
            for v in todo:
                self.cams[v] = scaled(got[v], self.views[v].shape[0] / fit_res)
        return {v: self.cams[v] for v in views}


def _mask(rgba: np.ndarray, res: int) -> np.ndarray:
    return np.asarray(Image.fromarray((rgba[..., 3] * 255).astype(np.uint8)).resize((res, res), Image.BILINEAR)) > 127


def hero_view(views: list[str]) -> str:
    """The image taken as the truth: the front one when there is one (a multi-view model is fed the front image
    as given), else the first."""
    return "front" if "front" in views else views[0]


def load_stage_dirs(prepare: Path, retopo: Path, bake: Path, hero: str | None = None) -> TexInput:
    """A TexInput from the cache folders of the prepare, retopo and bake stages (what the materials stage reads)."""
    import json

    from ..quality import read_obj

    prepare, retopo, bake = Path(prepare), Path(retopo), Path(bake)
    pres = json.loads((prepare / "result.json").read_text(encoding="utf-8"))["result"]
    names = pres["data"]["views"]
    views = {v: np.asarray(Image.open(prepare / pres["files"][v]).convert("RGBA"), np.float32) / 255 for v in names}
    bres = json.loads((bake / "result.json").read_text(encoding="utf-8"))["result"]
    d = np.load(bake / bres["files"]["low_tris"])
    V, tris, cuv = d["verts"].astype(np.float64), d["corners"].reshape(-1, 3), d["uv"]
    nf = bake / "low_normals.npy"
    N = np.load(nf) if nf.exists() else vertex_normals(V, tris)
    ao = np.asarray(Image.open(bake / bres["files"]["ao"]).convert("L"), np.float32) / 255 \
        if "ao" in bres["files"] else None
    rres = json.loads((retopo / "result.json").read_text(encoding="utf-8"))["result"]
    QV, QF = read_obj(retopo / rres["files"]["mesh"])
    return TexInput(V, tris, cuv, N, np.asarray(QV), QF, int(bres["metrics"]["res"]), ao, views,
                    hero or hero_view(names))


def vertex_normals(V, tris):
    fn = np.cross(V[tris[:, 1]] - V[tris[:, 0]], V[tris[:, 2]] - V[tris[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, tris[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def texel_ao(inp: TexInput) -> np.ndarray:
    if inp.ao is None:
        return np.ones(inp.atlas.n)
    iy, ix = np.nonzero(inp.atlas.mask)
    return TX.bilinear(inp.ao[..., None], np.stack([ix + 0.5, iy + 0.5], 1))[:, 0]


def finish(inp: TexInput, col: np.ndarray, seen_w: np.ndarray, delight: str = "soft", ao_strength: float = 0.5):
    """De-light (as the materials stage does) and write the atlas image: returns base colour sRGB (res, res, 3)
    and the lit colour sRGB."""
    a = inp.atlas
    if delight != "off":
        alb, _, _ = TX.delight(col, a.nrm, texel_ao(inp), np.minimum(seen_w, 1.0), ao_strength,
                               order=1 if delight.startswith("soft") else 2, peak_seen=delight.endswith("seen"))
    else:
        alb = col
    base = TX.dilate(a.image(TX.linear_to_srgb(alb)), a.mask)
    lit = TX.dilate(a.image(TX.linear_to_srgb(col)), a.mask)
    return base, lit
