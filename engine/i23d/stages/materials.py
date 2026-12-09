"""materials: the PBR textures (base colour, roughness, metal) for the quads, made from the input photos.

The shape models give no colour, so colour comes from the photos themselves:
1. cameras: each photo's camera is found by fitting the mesh's outline to the photo's cut-out (project.py);
2. projection: every texel of the atlas asks each photo what colour it sees there, weighted by how squarely
   the photo sees it and how far inside the cut-out it lies; hidden texels get nothing from that photo;
3. blend: highlights that move with the camera turned down (exposure levelling is there for real photos but
   off by default: on the regression renders it made the colour worse);
4. fill: texels no photo saw take the colour of the nearest seen surface;
5. de-light: the light baked into the photos (soft light from above, darker undersides, AO) is divided out;
6. roughness and metal: one value each, from a preset or settings, packed with the bake's AO into an ORM
   texture (occlusion R, roughness G, metal B).

Which colour method (R2, method "auto"): photos or AI views of 2-4 sides are projected and blended as above.
One image can't be blended: it is projected alone, the unseen half takes the colour of its mirror image across
the object's left-right and front-back planes where the shape is symmetric, and the light is left in (de-light
must guess the light on sides it can't see and brightened them). Method "paint" (optional, slow, the whole
8 GB card): Hunyuan3D-Paint draws six consistent views from the front image; the front image wins where it
sees the surface well.

Check: `colour_err` re-renders the projected colour (before de-lighting) from each photo's camera and compares
it with the photo (mean absolute difference, sRGB 0-1). It measures alignment, blur and seams; how well the
light was removed is measured against the regression set's true textures (scripts/materials/).
"""
from __future__ import annotations

import json
from typing import Literal

import numpy as np
from PIL import Image

from .. import texture as TX
from ..project import fit_cameras, fit_kw, scaled
from ..quality import read_obj
from ..regions import PALETTE, regions
from ..stage import Params, Rung, Stage, StageResult, Warn


# typical values for common surfaces (roughness, metal), for objects that are mostly one material
PRESETS = {"plastic": (0.45, 0.0), "painted": (0.5, 0.0), "metal": (0.35, 1.0), "wood": (0.65, 0.0),
           "ceramic": (0.15, 0.0), "stone": (0.6, 0.0), "fabric": (0.9, 0.0), "rubber": (0.8, 0.0),
           "organic": (0.4, 0.0)}


class MaterialsParams(Params):
    fit_res: int = 256  # cameras are fitted on masks this size
    view_power: float = 3.0  # weight = cos(angle to the camera) ** power
    edge_px: float = 6.0  # weight ramps up over this many pixels inside the cut-out's edge
    level: bool = False  # match the photos' exposure (for photos taken with auto exposure)
    spec_k: float = 2.0  # how hard view-dependent highlights are turned down (0 = off)
    delight: Literal["off", "soft", "full"] = "soft"  # soft: light = ambient + one direction; full: order 2
    ao_strength: float = 0.5  # how much of the bake's AO is divided out of the colour (0-1)
    light_ref: float | None = 90.0  # the light's percentile (over seen texels) that counts as "fully lit"; None: peak
    # Roughness and metal can't be read from a few photos (on the regression set, how much a texel's brightness
    # changes between photos says nothing about its true roughness), so they come from a preset for the whole
    # object, or from the two numbers below when preset is None.
    preset: Literal["plastic", "painted", "metal", "wood", "ceramic", "stone", "fabric", "rubber", "organic"] | None \
        = None
    roughness: float = 0.5
    metallic: float = 0.0
    # Per part (R3): the texture is split into colour regions (regions.py, largest first, shown in the review);
    # each may take its own preset, e.g. ["wood", "metal"] for a hammer. None, or a None entry: the object's own.
    region_presets: list[str | None] | None = None
    min_iou: float = 0.8  # a photo whose camera fits worse than this is left out
    # auto: "mirror" for one image, else "project". flat: one colour, the cut-out's average (the last fallback)
    method: Literal["auto", "project", "mirror", "paint", "flat"] = "auto"


class Materials(Stage):
    id = "materials"
    title = "Colour and PBR textures"
    version = 4
    Params = MaterialsParams
    needs = ("prepare", "retopo", "bake")
    gates = {"colour_err": ("<=", 0.05)}
    rungs = (Rung("project the photos", {"method": "project"}), Rung("one flat colour", {"method": "flat"}))

    def run(self, ctx, p: MaterialsParams) -> StageResult:
        prep, rt, bake = ctx.input("prepare"), ctx.input("retopo"), ctx.input("bake")
        d = np.load(bake.path("low_tris"))
        V, tris, cuv = d["verts"].astype(np.float64), d["corners"].reshape(-1, 3), d["uv"]
        nrm_path = bake.dir / "low_normals.npy"
        N = np.load(nrm_path) if nrm_path.exists() else _vertex_normals(V, tris)
        ao_img = np.asarray(Image.open(bake.path("ao")).convert("L"), np.float32) / 255 if "ao" in bake.result.files \
            else None
        res = int(bake.result.metrics["res"])
        QV, QF = read_obj(rt.path("mesh"))
        if p.method == "flat":
            return _flat(ctx, p, prep, ao_img, res)

        views = prep.data["views"]
        method = p.method if p.method != "auto" else ("mirror" if len(views) == 1 else "project")
        ctx.progress(0.05, "fitting a camera to each photo")
        imgs, masks, warns = {}, {}, []
        for v in views:
            rgba = np.asarray(Image.open(prep.path(v)).convert("RGBA"), np.float32) / 255
            imgs[v] = rgba
            masks[v] = np.asarray(Image.fromarray((rgba[..., 3] * 255).astype(np.uint8)).resize(
                (p.fit_res, p.fit_res), Image.BILINEAR)) > 127
        cams = {v: scaled(c, imgs[v].shape[0] / p.fit_res) for v, c in fit_cameras(
            np.asarray(QV), QF, masks, **fit_kw(len(views))).items()}
        ctx.check_cancelled()
        used = [v for v in views if cams[v].iou >= p.min_iou]
        for v in views:
            if v not in used:
                warns.append(Warn("camera_fit", f"the {v} photo doesn't line up with the shape (outline overlap "
                                  f"{cams[v].iou:.2f}), so its colour isn't used", "check the photo's view name"))
        if not used:
            used = [max(views, key=lambda v: cams[v].iou)]

        atlas = TX.Atlas(V, tris, cuv, N, res)
        delight = p.delight
        if method in ("mirror", "paint"):
            from ..texturing import TexInput, hero_view

            hero = hero_view(views) if hero_view(views) in used else used[0]
            inp = TexInput(V, tris, cuv, N, np.asarray(QV), QF, res, ao_img, imgs, hero, {hero: cams[hero]}, atlas)
            if method == "mirror":
                from ..texturing.hero import hero_only

                ctx.progress(0.3, "projecting the image, mirroring it onto the sides it can't see")
                col, tot, _ = hero_only(inp, front_back=True, edge_px=p.edge_px, power=p.view_power)
            else:
                col, tot = _paint(ctx, inp)
            used, gains, delight = [hero], np.ones(3), "off"  # AI images come evenly lit (see above)
            seen = tot > 1e-3
        else:
            ctx.progress(0.3, "projecting the photos onto the texture")
            cols, wgts = [], []
            for v in used:
                c, w = TX.view_samples(atlas, cams[v], imgs[v], V, tris, p.edge_px, p.view_power)
                cols.append(c)
                wgts.append(w)
            col, tot, gains = TX.blend(cols, wgts, p.level, p.spec_k)
            seen = tot > 1e-3
            col = TX.fill_unseen(atlas, col, seen)

        ctx.progress(0.7, "taking the light out")
        ao = TX.bilinear(ao_img[..., None], _texel_xy(atlas))[:, 0] if ao_img is not None else np.ones(atlas.n)
        if delight != "off":
            alb, light, coef = TX.delight(col, atlas.nrm, ao, np.where(seen, np.minimum(tot, 1.0), 0),
                                          p.ao_strength, order=1 if delight == "soft" else 2, ref_q=p.light_ref)
        else:
            alb, light, coef = col, np.ones(atlas.n), np.zeros(1)

        ctx.progress(0.8, "writing textures")
        lit_img = TX.dilate(atlas.image(TX.linear_to_srgb(col)), atlas.mask)
        base_img = TX.dilate(atlas.image(TX.linear_to_srgb(alb)), atlas.mask)
        _save_rgb(ctx.dir / "basecolor.png", base_img)
        _save_rgb(ctx.dir / "lit.png", lit_img)
        orm = np.zeros((res, res, 3), np.float32)
        orm[..., 0] = ao_img if ao_img is not None else 1.0
        rough, metal = PRESETS[p.preset] if p.preset else (p.roughness, p.metallic)
        ctx.progress(0.85, "finding the parts by colour")
        lab, reg = _regions(atlas, TX.linear_to_srgb(alb), seen)
        rr = np.full(atlas.n, rough, np.float32)
        mm = np.full(atlas.n, metal, np.float32)
        for i, r in enumerate(reg):
            pr = (p.region_presets or [])[i] if i < len(p.region_presets or []) else None
            if pr:
                if pr not in PRESETS:
                    raise ValueError(f"unknown preset {pr!r} for region {i + 1}")
                rr[lab == i], mm[lab == i] = PRESETS[pr]
            r["preset"] = pr
        orm[..., 1] = TX.dilate(atlas.image(rr[:, None].repeat(3, 1)), atlas.mask)[..., 0]
        orm[..., 2] = TX.dilate(atlas.image(mm[:, None].repeat(3, 1)), atlas.mask)[..., 0]
        rough, metal = round(float(rr.mean()), 3), round(float(mm.mean()), 3)
        _save_rgb(ctx.dir / "orm.png", orm)
        pal = np.array(PALETTE, np.float32)
        _save_rgb(ctx.dir / "regions.png", TX.dilate(atlas.image(pal[lab % len(pal)]), atlas.mask))
        _save_rgb(ctx.dir / "seen.png", TX.dilate(atlas.image(np.repeat(seen[:, None].astype(np.float32), 3, 1)),
                                                  atlas.mask))

        ctx.progress(0.9, "checking against the photos")
        errs, sheet = [], []
        for v in used:
            size = 512
            ren, m = TX.render_texture(cams[v], V, tris, cuv, lit_img, size, imgs[v].shape[0])
            ph = np.asarray(Image.fromarray((imgs[v] * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR),
                            np.float32) / 255
            both = m & (ph[..., 3] > 0.99)
            errs.append(float(np.abs(ren[both] - ph[..., :3][both]).mean()) if both.any() else 1.0)
            sheet.append((v, ph, ren, m))
        _preview(ctx.dir / "materials_preview.png", sheet, base_img, res)
        (ctx.dir / "cameras.json").write_text(json.dumps({v: cams[v].to_json() for v in views}, indent=1))

        seen_pct = 100 * float(seen.mean())
        if seen_pct < 60:
            warns.append(Warn("little_seen", f"the photos see only {seen_pct:.0f} % of the surface; the rest is "
                              "filled from its neighbours", "add photos of the sides you haven't shown"))
        metrics = {
            "colour_err": round(float(np.mean(errs)), 4), "colour_err_max": round(float(np.max(errs)), 4),
            "seen_pct": round(seen_pct, 1), "views_used": len(used), "method": method,
            "cam_iou_min": round(min(cams[v].iou for v in views), 3),
            "pitch_deg": round(float(np.mean([cams[v].pitch for v in used])), 1),
            "light_range": round(float(np.percentile(light, 95) / max(np.percentile(light, 5), 1e-3)), 2),
            "gain_spread": round(float(gains.max() / gains.min()), 3), "res": res, "regions": len(reg),
        }
        return StageResult(files={"basecolor": "basecolor.png", "orm": "orm.png", "lit": "lit.png",
                                  "seen": "seen.png", "cameras": "cameras.json", "regions": "regions.png"},
                           data={"roughness": rough, "metallic": metal, "sh": coef.tolist(), "regions": reg},
                           metrics=metrics, warnings=warns, preview="materials_preview.png")


def _paint(ctx, inp):
    """Hunyuan3D-Paint's six views, back-projected; the front image wins where it sees well. Frees the GPU after."""
    from ..texturing.paint import Painter, hero_merge, paint_texture
    from .. import texture as TX

    ctx.progress(0.2, "painting six views (slow: about 1-10 minutes)")
    painter = Painter()
    try:
        col, tot, _ = paint_texture(inp, painter)
    finally:
        painter.unload()
    col, tot, _ = hero_merge(inp, col, tot, hero_first=True)
    col = TX.fill_unseen(inp.atlas, col, tot > 1e-6)
    return col, tot


def _flat(ctx, p: MaterialsParams, prep, ao_img, res: int) -> StageResult:
    """The fallback: the whole texture one colour, the average of the front cut-out's pixels (median per
    channel, so a highlight or a shadow doesn't tint it)."""
    views = prep.data["views"]
    v = "front" if "front" in views else views[0]
    rgba = np.asarray(Image.open(prep.path(v)).convert("RGBA"), np.float32) / 255
    inside = rgba[..., 3] > 0.5
    colour = np.median(rgba[..., :3][inside], 0) if inside.any() else np.full(3, 0.5, np.float32)
    base = np.broadcast_to(colour, (res, res, 3)).astype(np.float32)
    _save_rgb(ctx.dir / "basecolor.png", base)
    _save_rgb(ctx.dir / "lit.png", base)
    _save_rgb(ctx.dir / "seen.png", np.zeros((res, res, 3), np.float32))
    orm = np.zeros((res, res, 3), np.float32)
    orm[..., 0] = ao_img if ao_img is not None else 1.0
    rough, metal = PRESETS[p.preset] if p.preset else (p.roughness, p.metallic)
    orm[..., 1], orm[..., 2] = rough, metal
    _save_rgb(ctx.dir / "orm.png", orm)
    (ctx.dir / "cameras.json").write_text("{}")
    Image.fromarray((base[:256, :256] * 255).astype(np.uint8)).save(ctx.dir / "materials_preview.png")
    warn = Warn("fallback_flat_colour", f"the photos weren't projected: the texture is one colour, the {v} "
                "photo's average", "retry the materials; check the photos' view names")
    hexc = "#" + "".join(f"{int(round(c * 255)):02x}" for c in colour)
    return StageResult(files={"basecolor": "basecolor.png", "orm": "orm.png", "lit": "lit.png", "seen": "seen.png",
                              "cameras": "cameras.json"},
                       data={"roughness": rough, "metallic": metal, "sh": [], "colour": hexc},
                       metrics={"res": res, "method": "flat", "seen_pct": 0.0}, warnings=[warn],
                       preview="materials_preview.png")


def _regions(atlas, base_srgb: np.ndarray, seen: np.ndarray):
    """Colour regions, largest first: a label per texel and, per region, its share, colour (hex) and palette
    colour (how regions.png and the review show it)."""
    lab, info = regions(base_srgb, atlas.pos, seen)
    order = np.argsort([-r["share"] for r in info])
    remap = np.empty(len(order), np.int64)
    remap[order] = np.arange(len(order))
    lab = remap[lab]
    out = []
    for k, i in enumerate(order):
        rgb = info[i]["rgb"]
        out.append({"share": info[i]["share"], "colour": "#" + "".join(f"{int(round(c * 255)):02x}" for c in rgb),
                    "swatch": "#" + "".join(f"{int(round(c * 255)):02x}" for c in PALETTE[k % len(PALETTE)])})
    return lab, out


def _texel_xy(atlas):
    iy, ix = np.nonzero(atlas.mask)
    return np.stack([ix + 0.5, iy + 0.5], 1)


def _vertex_normals(V, tris):
    fn = np.cross(V[tris[:, 1]] - V[tris[:, 0]], V[tris[:, 2]] - V[tris[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, tris[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def _save_rgb(path, img):
    Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8), "RGB").save(path)


def _preview(path, sheet, base_img, res):
    """Per photo: the photo | the projected colour re-rendered from its camera. Then the base colour texture."""
    t = 256
    rows = len(sheet) + 1
    im = Image.new("RGB", (2 * t, rows * t), "white")
    for i, (v, ph, ren, m) in enumerate(sheet):
        a = ph[..., :3] * ph[..., 3:] + (1 - ph[..., 3:])
        b = np.where(m[..., None], ren, 1.0)
        for j, x in enumerate((a, b)):
            im.paste(Image.fromarray((np.clip(x, 0, 1) * 255).astype(np.uint8)).resize((t, t)), (j * t, i * t))
    im.paste(Image.fromarray((np.clip(base_img, 0, 1) * 255).astype(np.uint8)).resize((t, t)), (0, len(sheet) * t))
    im.save(path, optimize=True)
