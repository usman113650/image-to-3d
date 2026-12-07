"""uv: cut the quad mesh into charts, flatten them, and pack them into a texture whose size follows the
object's real size (texel density, i23d.texel).

Charts and flattening run in Blender (blender/uv.py: Smart UV Project's charts, small ones merged, ABF++
flattening, bad or badly packing charts cut and redone). Packing is ours (uvpack.py), because Blender's
packer left 40 % of the square empty. The layout is measured by uvq.py.

Fallback rung (R1): method "box" needs no Blender. Every polygon is projected along the axis its normal is
closest to; connected polygons with the same axis make a chart. More seams and stretch on slanted faces, but
it always gives a layout.
"""
from __future__ import annotations

import math
from typing import Literal

import numpy as np

from .. import blender as BL
from .. import texel
from .. import uvq
from ..quality import read_obj, tidy
from ..stage import Params, Rung, Stage, StageError, StageResult, Warn
from ..uvpack import pack


class UVParams(Params):
    platform: Literal["mobile", "pc", "hero"] | None = None  # None: the retopo stage's platform
    px_per_m: int | None = None  # texel density target; None: by platform (256 / 512 / 1024)
    angle_limit: float = 66.0  # Smart UV Project's chart angle, degrees
    max_aspect: float = 2.5  # charts longer than this (length / width) are cut across
    min_solidity: float = 0.6  # charts filling less of their convex hull are cut in two
    min_chart_faces: int = 6  # smaller charts are merged into a neighbour
    packer: Literal["best", "i23d", "blender"] = "best"  # best: both, keep the fuller one
    method: Literal["charts", "box"] = "charts"  # box: the no-Blender fallback (axis projection)


def write_uv_obj(path, verts, faces, uv, mtl: str | None = None) -> None:
    keys, vt_index, vts = {}, [], []
    for u in np.round(uv, 6):
        k = (float(u[0]), float(u[1]))
        if k not in keys:
            keys[k] = len(vts)
            vts.append(k)
        vt_index.append(keys[k])
    with open(path, "w", encoding="utf-8") as f:
        if mtl:
            f.write(f"mtllib {mtl}\nusemtl asset\n")
        for v in verts:
            f.write(f"v {v[0]:.7g} {v[1]:.7g} {v[2]:.7g}\n")
        for u in vts:
            f.write(f"vt {u[0]:.6f} {u[1]:.6f}\n")
        c = 0
        for p in faces:
            f.write("f " + " ".join(f"{int(v) + 1}/{vt_index[c + i] + 1}" for i, v in enumerate(p)) + "\n")
            c += len(p)


RETRY_ASPECT = 1.2  # on a retry, charts 1.8 times longer than wide or more are cut (blender/uv.py rounds)


class UV(Stage):
    id = "uv"
    title = "UV unwrap and pack"
    version = 4  # 4: bad polygons set apart, one density for all charts, box fallback (R1); 3: retry shorter charts (M10)
    Params = UVParams
    needs = ("retopo",)
    gates = {"flipped": ("==", 0), "overlap_px": ("==", 0), "outside": ("==", 0), "coverage": (">=", 0.55),
             "density_ok": ("==", 1)}
    rungs = (Rung("box projection, no Blender", {"method": "box", "packer": "i23d"}),)

    def _pack(self, p, F, V, corners, flat, tex):
        """Pack with our packer and/or take Blender's packing; keep the one that fills more of the square.
        Safety net for ours: a polygon that still covers another one at the texture's own resolution (a quad
        folded in 3D that the chart check, on a coarser grid, missed) gets a chart of its own and the charts
        are packed again. Blender's packing is only kept if it has no overlap at all."""
        cands = []
        if p.packer in ("best", "i23d"):
            chart, base = flat["chart"].copy(), flat["uv"].copy()
            uv, info = pack(chart, base, corners, tex.margin_px, tex.res)
            isolated: list[int] = []
            for _ in range(3):
                ov = uvq.overlapping_polygons(F, uv, tex.res)
                if not len(ov):
                    break
                isolated += ov.tolist()
                nxt = int(chart.max()) + 1
                for j, i in enumerate(ov):
                    chart[corners[i]] = nxt + j
                    base[corners[i]] = _regular(V[F[i]], base[corners[i]])
                uv, info = pack(chart, base, corners, tex.margin_px, tex.res)
            cands.append((_cov(F, uv, tex.res), uv, {**info, "packer": "i23d"}, isolated))
        if p.packer in ("best", "blender") and "uv_blender" in flat:
            ub = flat["uv_blender"]
            if p.packer == "blender" or not len(uvq.overlapping_polygons(F, ub, tex.res)):
                cands.append((_cov(F, ub, tex.res), ub, {"packer": "blender"}, []))
        if not cands:
            raise StageError("no packing without overlaps", "set uv.packer=i23d")
        cov, uv, info, isolated = max(cands, key=lambda c: c[0])
        info["coverage_by_packer"] = {c[2]["packer"]: round(c[0], 4) for c in cands}
        return uv, info, isolated

    def run(self, ctx, p: UVParams) -> StageResult:
        if p.method == "charts" and BL.find_blender() is None:
            raise StageError("Blender isn't installed", "install Blender 4.5 LTS, or set I23D_BLENDER to its exe")
        rt = ctx.input("retopo")
        platform = p.platform or rt.data.get("budget", {}).get("platform", "pc")
        V, F, fixed = tidy(*read_obj(rt.path("mesh")))
        BL.save_mesh(ctx.dir / "in.npz", V, F)
        starts = np.concatenate([[0], np.cumsum([len(f) for f in F])[:-1]])
        corners = [np.arange(s, s + len(f)) for s, f in zip(starts, F)]
        area = texel.surface_area(V, F)
        # Long charts are cut at max_aspect. A wide band (a barrel's side, about 2:1) still fills a square badly
        # next to round caps, so if the fill misses the gate, the charts are cut shorter once and packed again;
        # the better layout is kept.
        best = None
        aspects = [None] if p.method == "box" else list(dict.fromkeys([p.max_aspect, min(p.max_aspect, RETRY_ASPECT)]))
        for aspect in aspects:
            if p.method == "box":
                ctx.progress(0.05, "projecting along the axes")
                r = {}
                np.savez(ctx.dir / "flat.npz", **box_flat(V, F, corners))
            else:
                ctx.progress(0.05, "cutting and flattening charts (Blender)")
                try:
                    r = BL.run("uv.py", {"mesh": str(ctx.dir / "in.npz"), "out": str(ctx.dir / "flat.npz"),
                                         "method": "charts", "angle_limit": p.angle_limit, "max_aspect": aspect,
                                         "min_solidity": p.min_solidity, "min_chart_faces": p.min_chart_faces,
                                         "pack": "both" if p.packer == "best" else "none" if p.packer == "i23d" else "blender",
                                         "margin": 1 / 256}, ctx.dir / "blender")
                except BL.BlenderError as e:
                    raise StageError(str(e), "see blender/uv_log.txt in the stage folder") from None
            ctx.check_cancelled()
            flat = dict(np.load(ctx.dir / "flat.npz"))
            flat["uv"] = flat["uv"].copy()
            flat["chart"] = flat["chart"].copy()
            set_apart = isolate_bad(F, V, flat["uv"], flat["chart"], corners)
            rescaled = even_density(F, V, flat["uv"], flat["chart"], corners)
            # Texture size: the target density over the surface the charts will cover. Coverage is only known
            # after packing, so pack at a first guess, then once more if the measured coverage needs another size.
            tex = texel.texture_size(V, F, platform, p.px_per_m)
            info: dict = {}
            isolated: list[int] = []
            for _ in range(2):
                ctx.progress(0.5, f"packing charts for a {tex.res} px texture")
                uv, info, isolated = self._pack(p, F, V, corners, flat, tex)
                need = math.sqrt(area / max(_cov(F, uv, tex.res), 0.05)) * tex.px_per_m
                res = min(max(1 << math.ceil(math.log2(max(need, 1))), texel.MIN_RES), texel.MAX_RES)
                if res == tex.res:
                    break
                tex = texel.Texel(res=res, px_per_m=tex.px_per_m, margin_px=max(2, res // 256),
                                  capped=need > texel.MAX_RES)
            cov = _cov(F, uv, tex.res)
            info["max_aspect"] = aspect
            if best is None or cov > best[0]:
                best = (cov, r, tex, uv, {**info, "rescaled": rescaled, "set_apart": set_apart}, isolated)
            if cov >= self.gates["coverage"][1]:
                break
        _, r, tex, uv, info, isolated = best
        ctx.progress(0.8, "measuring the layout")
        m = uvq.uv_metrics(V, F, uv, tex.res)
        m["density_ok"] = int(m["px_per_m"] >= tex.px_per_m * 0.98 or tex.capped)
        BL.save_mesh(ctx.dir / "uvmesh.npz", V, F, uv)
        write_uv_obj(ctx.dir / "uv.obj", V, F, uv)
        _layout(F, uv, ctx.dir / "uv_layout.png")
        warns = []
        if p.method == "box":
            warns.append(Warn("fallback_box_uv", "the UVs are a box projection (more seams, some stretch on slanted "
                              "faces)", "retry with the normal method once Blender works"))
        if fixed["dropped_duplicate"] or fixed["dropped_degenerate"]:
            warns.append(Warn("mesh_fixed", f"dropped {fixed['dropped_duplicate']} doubled and "
                              f"{fixed['dropped_degenerate']} collapsed polygons the remesher left",
                              "nothing to do; check the area in Blender if a hole shows"))
        if tex.capped:
            warns.append(Warn("texture_capped", f"{tex.px_per_m} px/m needs more than {texel.MAX_RES} px; got "
                              f"{m['px_per_m']:.0f} px/m", "use a lower platform, or split the object"))
        if r.get("still_broken"):
            warns.append(Warn("charts_unfixed", f"{r['still_broken']} charts still fold after the cuts",
                              "check the UV layout; the polygons there may be folded in 3D"))
        if m["stretch"] > 1.1:
            warns.append(Warn("stretch", f"textures stretch {100 * (m['stretch'] - 1):.0f} % on average",
                              "lower uv.angle_limit for smaller, flatter charts"))
        if isolated:
            warns.append(Warn("folded_polygons", f"{len(isolated)} polygons folded in 3D got charts of their own",
                              "nothing to do; their texture is a little distorted"))
        metrics = {**m, "target_px_per_m": tex.px_per_m, "isolated": len(isolated) + r.get("isolated", 0), "seconds_blender": r.get("total_s"),
                   "merged": r.get("merged"), "cuts": sum(r.get("cuts", {}).values())}
        data = {"res": tex.res, "px_per_m": tex.px_per_m, "margin_px": tex.margin_px, "platform": platform,
                "blender": r, "pack": info, "fixed": fixed}
        return StageResult(files={"mesh": "uv.obj", "uvmesh": "uvmesh.npz"}, data=data, metrics=metrics,
                           warnings=warns, preview="uv_layout.png")


_AXES = {  # normal axis -> (u, v) directions with u x v = the axis, so projected polygons keep their winding
    (0, 1): ((0, 1, 0), (0, 0, 1)), (0, -1): ((0, 0, 1), (0, 1, 0)),
    (1, 1): ((0, 0, 1), (1, 0, 0)), (1, -1): ((1, 0, 0), (0, 0, 1)),
    (2, 1): ((1, 0, 0), (0, 1, 0)), (2, -1): ((0, 1, 0), (1, 0, 0)),
}


def box_flat(V, F, corners) -> dict:
    """Box projection: each polygon along the axis nearest its normal (Newell normal); polygons sharing an
    edge and an axis make one chart. Returns {"uv", "chart"} per corner, at 1 UV unit per metre."""
    n = len(F)
    nrm = np.zeros((n, 3))
    for i, f in enumerate(F):
        q = V[f]
        nrm[i] = np.cross(q, np.roll(q, -1, 0)).sum(0)
    ax = np.abs(nrm).argmax(1)
    sg = np.where(nrm[np.arange(n), ax] >= 0, 1, -1)
    group = ax * 2 + (sg < 0)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    edge: dict[tuple[int, int], int] = {}
    for i, f in enumerate(F):
        for a, b in zip(f, list(f[1:]) + [f[0]]):
            k = (min(a, b), max(a, b))
            j = edge.setdefault(k, i)
            if j != i and group[j] == group[i]:
                parent[find(i)] = find(j)
    total = sum(len(f) for f in F)
    uv = np.zeros((total, 2))
    chart = np.zeros(total, np.int64)
    ids: dict[int, int] = {}
    for i, f in enumerate(F):
        u, v = _AXES[(int(ax[i]), int(sg[i]))]
        uv[corners[i]] = np.stack([V[f] @ np.array(u, float), V[f] @ np.array(v, float)], 1)
        chart[corners[i]] = ids.setdefault(find(i), len(ids))
    return {"uv": uv, "chart": chart}


def isolate_bad(F, V, uv, chart, corners) -> int:
    """Polygons the flattening left collapsed, mirrored or folded in UV each get a chart of their own, laid out
    as a regular polygon of their 3D area (even_density then scales it); in place, returns how many.

    The general failure it handles: the flattening squeezes one polygon of a large chart to a point (seen on
    the AI-set tv), Blender's own clean-up rounds run out, and the flip gate stops the job."""
    from ..uvq import bad_polygons

    bad = bad_polygons(F, uv)
    nxt = int(chart.max()) + 1
    for j, i in enumerate(bad):
        chart[corners[i]] = nxt + j
        uv[corners[i]] = _regular(V[F[i]], None)  # at 1 UV unit per metre; even_density scales it
    return len(bad)


def even_density(F, V, uv, chart, corners, tol: float = 0.05):
    """Bring every chart to the same texel density (UV area per 3D area), in place; returns how many charts
    were changed.

    The general failure it handles: a sliver polygon (nearly zero width in 3D) left as a chart of its own is
    flattened to the unit square with almost no area, and Blender's island scaling skips charts with no area,
    so it stays a unit long and no packing scale fits it ("the charts don't fit the square"). Charts whose
    flattening collapsed or mirrored get a regular polygon of their 3D area (single polygons) first. Charts
    already at the common density are left exactly as they are."""
    from ..quality import triangulate

    def area2(q):
        return 0.5 * float((np.roll(q, 1, 0)[:, 0] * q[:, 1] - q[:, 0] * np.roll(q, 1, 0)[:, 1]).sum())

    def area3(pts):
        t = pts[triangulate([list(range(len(pts)))])]
        return float(0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum())

    by: dict[int, list[int]] = {}
    for i, c in enumerate(corners):
        by.setdefault(int(chart[c[0]]), []).append(i)
    a3 = np.array([area3(V[F[i]]) for i in range(len(F))])
    diag = float(np.linalg.norm(np.ptp(V, 0))) or 1.0
    floor3 = (1e-4 * diag) ** 2  # a sliver's area is floored here, so it still gets a few texels
    stats = {}
    for c, fs in by.items():
        A3 = max(float(a3[fs].sum()), floor3)
        Auv = sum(area2(uv[corners[i]]) for i in fs)
        stats[c] = (A3, Auv)
    healthy = [(math.sqrt(Auv / A3), A3) for A3, Auv in stats.values() if Auv > 1e-12 and A3 > floor3]
    if not healthy:
        return 0
    r = np.array([h[0] for h in healthy])
    k = _wmedian(r, np.array([h[1] for h in healthy]))
    changed = 0
    for c, fs in by.items():
        A3, Auv = stats[c]
        q = uv[corners[fs[0]]]
        if len(fs) == 1 and (Auv <= 1e-12 or float(np.ptp(q, 0).max()) ** 2 > 50 * Auv):
            # a single polygon collapsed, mirrored or flattened to a sliver: a regular polygon of its 3D area
            i = fs[0]
            n = len(F[i])
            rad = math.sqrt(A3 / (0.5 * n * math.sin(2 * math.pi / n))) * k
            ang = np.pi / 4 + 2 * np.pi * np.arange(n) / n
            uv[corners[i]] = uv[corners[i]].mean(0) + np.stack([np.cos(ang), np.sin(ang)], 1) * rad
            changed += 1
            continue
        if Auv <= 0:
            continue  # a whole chart mirrored: the flip check and the fallbacks deal with it
        s = k / math.sqrt(Auv / A3)
        if abs(s - 1) > tol:
            idx = np.concatenate([corners[i] for i in fs])
            mid = uv[idx].mean(0)
            uv[idx] = mid + (uv[idx] - mid) * s
            changed += 1
    return changed


def _wmedian(x, w):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][min(np.searchsorted(cw, 0.5 * cw[-1]), len(x) - 1)])


def _cov(F, uv, res):
    return float((uvq.rasterise(uv[uvq.split(F, uv)[1]], min(res, 1024)) > 0).mean())


def _regular(pts3, uv_now):
    """A regular polygon with the polygon's 3D area, at the scale of the charts (from its current UVs)."""
    from ..quality import triangulate

    n = len(pts3)
    t = pts3[triangulate([list(range(n))])]
    area3 = float(0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum())
    # UV units per metre: from the polygon's current edge lengths (None: 1)
    e3 = np.linalg.norm(np.roll(pts3, -1, 0) - pts3, axis=1).sum()
    e2 = e3 if uv_now is None else np.linalg.norm(np.roll(uv_now, -1, 0) - uv_now, axis=1).sum()
    k = e2 / max(e3, 1e-12)
    r = math.sqrt(max(area3, 1e-12) / (0.5 * n * math.sin(2 * math.pi / n))) * k
    ang = np.pi / 4 + 2 * np.pi * np.arange(n) / n
    return np.stack([np.cos(ang), np.sin(ang)], 1) * r


def _layout(F, uv, path, size=1024):
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (size, size), (248, 248, 248))
    dr = ImageDraw.Draw(im)
    k = 0
    for i, p in enumerate(F):
        pts = [(float(x) * size, (1 - float(y)) * size) for x, y in uv[k:k + len(p)]]
        k += len(p)
        dr.polygon(pts, fill=(200, 216, 236), outline=(90, 100, 120))
    im.save(path, optimize=True)
