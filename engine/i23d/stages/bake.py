"""bake: carry the high-poly's surface detail onto the quad mesh as texture maps, with Cycles in Blender.

Maps: tangent-space normal (OpenGL / glTF convention) and ambient occlusion. Colour, roughness and metal come
with the materials stage (M6). The quads are split into triangles here, once, so the normal map is baked on
exactly the triangles that are exported (a different split would bend the shading).

Check: the high-poly, the low-poly, and the low-poly with the normal map are rendered from the same cameras
under the same light. `shading_err` is the mean grey-level difference between the low-poly-with-map and the
high-poly renders (% of full white), `shading_err_nomap` the same without the map; the map must close part
of that gap.

Fallback rungs (R1): Cycles on the CPU; then method "flat", no Blender: a flat normal map and a white AO map
(the asset keeps its shape and colour but loses the high-poly's fine detail), and no render check.
"""
from __future__ import annotations

from typing import Literal

import numpy as np
import trimesh

from .. import blender as BL
from .. import uvq
from ..stage import Params, Rung, Stage, StageError, StageResult, Warn

VIEWS = [[35, 20], [215, 20], [125, 60]]


class BakeParams(Params):
    maps: tuple[Literal["normal", "ao"], ...] = ("normal", "ao")
    ao_samples: int = 64
    normal_samples: int = 4  # anti-aliasing of the normal bake
    extrusion_k: float = 2.0  # rays start this many times the 99th-percentile low/high distance outside
    device: Literal["auto", "cpu"] = "auto"
    view_res: int = 384
    method: Literal["cycles", "flat"] = "cycles"  # flat: no bake (the no-Blender fallback)


# A pixel counts in the shading comparison only where both renders see the same surface: depths within this
# share of the diagonal, and not on the first pixel next to an outline or an occlusion edge (anti-aliasing there
# mixes in what is behind). Where the outlines differ, the quads miss the high-poly: that is the retopo fit,
# measured and gated there, not something a normal map can fix. Thin parts (a lantern's frame, a stool's legs)
# are mostly outline, so counting it made them fail the bake check with a correct bake (M10).
SAME_SURFACE_PCT = 0.5


def _same_surface(d, i, mask, tol):
    from scipy.ndimage import binary_erosion

    fh, fl = d / f"depth_{i}_high.npy", d / f"depth_{i}_low.npy"
    if not (fh.exists() and fl.exists()):
        return mask
    dh, dl = np.load(fh), np.load(fl)
    ok = mask & (dh > 0) & (dl > 0) & (np.abs(dh - dl) <= tol)
    # drop pixels next to a depth jump in either render (edges inside the object: a bar in front of glass)
    jump = np.zeros_like(ok)
    for dd in (dh, dl):
        gy = np.abs(np.diff(dd, axis=0, prepend=dd[:1])) > tol
        gx = np.abs(np.diff(dd, axis=1, prepend=dd[:, :1])) > tol
        jump |= gy | gx
    return binary_erosion(ok & ~jump, iterations=1)


def _grey(path):
    from PIL import Image

    a = np.asarray(Image.open(path).convert("RGBA"), np.float32) / 255
    return a[..., :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32), a[..., 3] > 0.5


class Bake(Stage):
    id = "bake"
    title = "Bake maps"
    version = 2  # 2: shading compared only where both renders see the same surface (M10)
    Params = BakeParams
    needs = ("retopo", "uv")
    # The map must not make the shading worse (on a low-poly that already matches, it can't make it better),
    # and what is left of the difference must be small.
    gates = {"map_ok": ("==", 1), "shading_err": ("<=", 3.0)}
    rungs = (Rung("bake on the CPU", {"device": "cpu"}), Rung("flat maps, no Blender", {"method": "flat"}))

    def run(self, ctx, p: BakeParams) -> StageResult:
        if p.method == "cycles" and BL.find_blender() is None:
            raise StageError("Blender isn't installed", "install Blender 4.5 LTS, or set I23D_BLENDER to its exe")
        rt, uvs = ctx.input("retopo"), ctx.input("uv")
        V, F, uv = BL.load_mesh(uvs.path("uvmesh"))
        tv, tc, _ = uvq.split(F, uv, V)
        np.savez(ctx.dir / "low.npz", verts=V, sizes=np.full(len(tv), 3, np.int32),
                 corners=tv.ravel().astype(np.int32), uv=uv[tc.ravel()])
        np.save(ctx.dir / "tri_uv_corners.npy", tc)
        if p.method == "flat":
            return _flat(ctx, p, V, tv, int(uvs.data["res"]))
        hp = trimesh.load(str(rt.path("highpoly")), force="mesh", process=False)
        np.savez(ctx.dir / "high.npz", verts=np.asarray(hp.vertices, np.float32),
                 sizes=np.full(len(hp.faces), 3, np.int32), corners=np.asarray(hp.faces, np.int32).ravel())
        diag = float(np.linalg.norm(hp.bounds[1] - hp.bounds[0]))
        p99 = rt.result.metrics.get("dist_p99_pct", 0.5) / 100 * diag
        extrusion = max(p.extrusion_k * p99, 0.002 * diag)
        res, margin = int(uvs.data["res"]), int(uvs.data["margin_px"])
        ctx.progress(0.1, f"baking {', '.join(p.maps)} at {res} px (Blender, Cycles)")
        try:
            r = BL.run("bake.py", {"low": str(ctx.dir / "low.npz"), "high": str(ctx.dir / "high.npz"),
                                   "res": res, "margin": max(4, 2 * margin), "extrusion": extrusion,
                                   "max_ray": 2 * extrusion, "maps": list(p.maps), "out_dir": str(ctx.dir),
                                   "samples": {"normal": p.normal_samples, "ao": p.ao_samples},
                                   "device": p.device, "views": VIEWS, "view_res": p.view_res},
                       ctx.dir / "blender")
        except BL.BlenderError as e:
            raise StageError(str(e), "see blender/bake_log.txt in the stage folder") from None
        (ctx.dir / "high.npz").unlink()  # a copy of the retopo stage's high-poly; no need to keep it
        ctx.progress(0.9, "comparing renders")
        errs, errs0, errs_all, same = [], [], [], []
        diag = float(np.linalg.norm(V.max(0) - V.min(0)))
        for i in range(len(VIEWS)):
            gh, mh = _grey(ctx.dir / f"render_{i}_high.png")
            gl, ml = _grey(ctx.dir / f"render_{i}_low.png")
            gm, _ = _grey(ctx.dir / f"render_{i}_lowmap.png")
            m = mh & ml
            errs_all.append(float(np.abs(gm - gh)[m].mean()))
            m = _same_surface(ctx.dir, i, m, SAME_SURFACE_PCT / 100 * diag)
            same.append(float(m.sum()) / max(float((mh | ml).sum()), 1.0))
            errs.append(float(np.abs(gm - gh)[m].mean()))
            errs0.append(float(np.abs(gl - gh)[m].mean()))
        err, err0 = 100 * float(np.mean(errs)), 100 * float(np.mean(errs0))
        _preview(ctx.dir, len(VIEWS))
        metrics = {"res": res, "shading_err": round(err, 2), "shading_err_nomap": round(err0, 2),
                   "shading_err_all_px": round(100 * float(np.mean(errs_all)), 2),
                   "same_surface_share": round(float(np.mean(same)), 3),
                   "gap_closed_pct": round(100 * (1 - err / max(err0, 1e-9)), 1), "map_ok": int(err <= err0 + 0.25),
                   "extrusion_mm": round(1000 * extrusion, 2), "device": r.get("device"),
                   **{k: v for k, v in r.items() if k.endswith("_s")}}
        warns = []
        if not str(r.get("device", "")).startswith(("CUDA", "OPTIX")):
            warns.append(Warn("cpu_bake", f"baked on the CPU ({r.get('device')}), which is slow",
                              "check that Blender sees the GPU (Preferences > System > Cycles)"))
        files = {m: f"{m}.png" for m in p.maps}
        files["low_tris"] = "low.npz"
        return StageResult(files=files, data={"extrusion_m": extrusion, "blender": r}, metrics=metrics,
                           warnings=warns, preview="bake_preview.png")


def _flat(ctx, p: BakeParams, V, tv, res: int) -> StageResult:
    """No bake: a flat normal map (every texel the surface normal) and a white AO map, the vertex normals the
    export carries computed here (area-weighted), and no render check."""
    from PIL import Image

    fn = np.cross(V[tv[:, 1]] - V[tv[:, 0]], V[tv[:, 2]] - V[tv[:, 0]])
    N = np.zeros_like(V, dtype=np.float64)
    for k in range(3):
        np.add.at(N, tv[:, k], fn)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    N[np.linalg.norm(N, axis=1) < 0.5] = (0, 1, 0)  # an unused or collapsed vertex: any unit normal
    np.save(ctx.dir / "low_normals.npy", N.astype(np.float32))
    files = {}
    for m in p.maps:
        colour = (128, 128, 255) if m == "normal" else (255, 255, 255)
        Image.new("RGB", (res, res), colour).save(ctx.dir / f"{m}.png", optimize=True)
        files[m] = f"{m}.png"
    files["low_tris"] = "low.npz"
    sheet = Image.new("RGB", (640, 320), "white")
    for j, m in enumerate(p.maps):
        sheet.paste(Image.open(ctx.dir / f"{m}.png").convert("RGB").resize((320, 320)), (320 * j, 0))
    sheet.save(ctx.dir / "bake_preview.png")
    warn = Warn("fallback_flat_maps", "nothing was baked: the normal map is flat and the AO white, so the high-poly's "
                "fine detail is missing", "retry the bake once Blender works")
    return StageResult(files=files, data={"method": "flat"}, metrics={"res": res, "method": "flat"},
                       warnings=[warn], preview="bake_preview.png")


def _preview(d, n_views):
    """One sheet: per view, high-poly | low-poly | low-poly + normal map; then the maps."""
    from PIL import Image, ImageDraw

    t = 320
    sheet = Image.new("RGB", (3 * t, (n_views + 1) * t), "white")
    for i in range(n_views):
        for j, tag in enumerate(("high", "low", "lowmap")):
            im = Image.open(d / f"render_{i}_{tag}.png").convert("RGBA").resize((t, t))
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            sheet.paste(Image.alpha_composite(bg, im).convert("RGB"), (j * t, i * t))
    for j, m in enumerate(("normal", "ao")):
        if (d / f"{m}.png").exists():
            sheet.paste(Image.open(d / f"{m}.png").convert("RGB").resize((t, t)), (j * t, n_views * t))
    dr = ImageDraw.Draw(sheet)
    for j, s in enumerate(("high-poly", "quads", "quads + normal map")):
        dr.text((j * t + 6, 4), s, fill="black")
    sheet.save(d / "bake_preview.png", optimize=True)
