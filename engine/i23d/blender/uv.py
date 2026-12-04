"""Blender script: unwrap and pack a polygon mesh. Run through i23d.blender.run("uv.py", job).

job: {"mesh": in.npz, "out": out.npz, "result": result.json, "method": "smart" | "charts",
      "margin": fraction of the texture, plus the optional knobs read in main()}

  smart    Blender's Smart UV Project: charts by face angle, each projected flat. The baseline.
  charts   Smart UV Project's charts as a start, then:
           1. charts under `min_chart_faces` polygons or `min_chart_area` of the surface are merged into the
              neighbour they share most border with (fewer, longer seams);
           2. every chart is unwrapped by angle-based flattening (ABF++), which keeps shapes;
           3. charts the flattening got wrong (collapsed, folded, mirrored or overlapping themselves) are cut in
              two across their longest 3D axis, and charts that pack badly (much longer than wide, or
              sprawling L/V shapes) are cut across their UV length; then 2 again, up to `rounds` times.

Then every chart is scaled to the same texel density and packed (any rotation, exact shapes).
"""
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from i23d.uvq import bad_polygons, overlapping_polygons, rasterise  # noqa: E402  (numpy only)


def mesh_from(path):
    d = np.load(path)
    V, sizes, corners = d["verts"], d["sizes"], d["corners"]
    me = bpy.data.meshes.new("low")
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(len(corners))
    me.loops.foreach_set("vertex_index", corners)
    me.polygons.add(len(sizes))
    me.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32))
    me.update(calc_edges=True)
    if me.validate(verbose=False) or len(me.polygons) != len(sizes) or len(me.loops) != len(corners):
        raise RuntimeError("the mesh has polygons Blender rejects (run i23d.quality.tidy first)")
    return me


class Topo:
    """Polygon/corner/edge tables of the mesh, read once."""

    def __init__(self, me):
        nl, nf = len(me.loops), len(me.polygons)
        self.starts = np.empty(nf, np.int32)
        self.tot = np.empty(nf, np.int32)
        me.polygons.foreach_get("loop_start", self.starts)
        me.polygons.foreach_get("loop_total", self.tot)
        self.ledge = np.empty(nl, np.int32)
        me.loops.foreach_get("edge_index", self.ledge)
        self.owner = np.repeat(np.arange(nf), self.tot)
        self.nxt = np.arange(nl) + 1
        self.nxt[self.starts + self.tot - 1] = self.starts
        self.uses = {}
        for l in range(nl):
            self.uses.setdefault(int(self.ledge[l]), []).append(l)
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        lv = np.empty(nl, np.int32)
        me.loops.foreach_get("vertex_index", lv)
        self.lco = co.reshape(-1, 3).astype(np.float64)[lv]
        self.centre = np.add.reduceat(self.lco, self.starts) / self.tot[:, None]
        self.area = np.empty(nf, np.float32)
        me.polygons.foreach_get("area", self.area)
        ev = np.empty(len(me.edges) * 2, np.int32)
        me.edges.foreach_get("vertices", ev)
        ev = ev.reshape(-1, 2)
        V = co.reshape(-1, 3)
        self.elen = np.linalg.norm(V[ev[:, 0]] - V[ev[:, 1]], axis=1)

    def polys(self, f, uv):
        return [uv[self.starts[i]:self.starts[i] + self.tot[i]] for i in f]


def read_uv(me):
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers.active.data.foreach_get("uv", uv)
    return uv.reshape(-1, 2).astype(np.float64)


def charts_from_uv(T, uv):
    """Chart id per polygon: neighbours share a chart when their common edge has the same UVs on both sides."""
    parent = list(range(len(T.starts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for e, ls in T.uses.items():
        if len(ls) == 2:
            a, b = ls  # opposite directions: a's start is b's end
            if np.abs(uv[a] - uv[T.nxt[b]]).max() < 1e-6 and np.abs(uv[T.nxt[a]] - uv[b]).max() < 1e-6:
                parent[find(T.owner[a])] = find(T.owner[b])
    return np.array([find(i) for i in range(len(T.starts))])


def set_seams(me, T, chart):
    seam = np.zeros(len(me.edges), bool)
    for e, ls in T.uses.items():
        seam[e] = len(ls) != 2 or chart[T.owner[ls[0]]] != chart[T.owner[ls[1]]]
    me.edges.foreach_set("use_seam", seam)


def merge_small(T, chart, min_faces, min_area_frac):
    """Merge charts under `min_faces` polygons or `min_area_frac` of the surface into the neighbour they share
    the longest border with, smallest first. Returns how many were merged."""
    merged = 0
    total = float(T.area.sum())
    while True:
        ids, inv = np.unique(chart, return_inverse=True)
        if len(ids) == 1:
            return merged
        n_f = np.bincount(inv)
        a_f = np.bincount(inv, weights=T.area)
        small = ids[(n_f < min_faces) | (a_f < min_area_frac * total)]
        if not len(small):
            return merged
        c = small[np.argmin(a_f[np.searchsorted(ids, small)])]
        border = {}
        for e, ls in T.uses.items():
            if len(ls) == 2:
                ca, cb = chart[T.owner[ls[0]]], chart[T.owner[ls[1]]]
                if ca != cb and c in (ca, cb):
                    o = cb if ca == c else ca
                    border[o] = border.get(o, 0.0) + T.elen[e]
        if not border:  # an isolated piece: nothing to merge into
            min_faces, min_area_frac = 0, 0.0
            continue
        chart[chart == c] = max(border, key=border.get)
        merged += 1


def chart_defects(T, chart, uv):
    """Charts the flattening got wrong: a polygon collapsed, mirrored or folded, or the chart covers itself."""
    bad = set()
    tris = {}
    for i, (s, n) in enumerate(zip(T.starts, T.tot)):
        tris.setdefault(chart[i], []).extend((s, s + j, s + j + 1) for j in range(1, n - 1))
    # bad polygons: from the corner UVs of each polygon
    faces = [list(range(s, s + n)) for s, n in zip(T.starts, T.tot)]
    for f in bad_polygons(faces, uv):
        bad.add(int(chart[f]))
    for c, t in tris.items():
        if c in bad:
            continue
        P = uv[np.asarray(t)]
        lo, hi = P.reshape(-1, 2).min(0), P.reshape(-1, 2).max(0)
        span = max(float((hi - lo).max()), 1e-12)
        grid = int(min(max(10 * math.sqrt(len(t)), 64), 1024))  # several texels across each polygon
        cover = rasterise((P - lo) / span * 0.98 + 0.01, grid)
        if (cover > 1).sum() > 0:
            bad.add(int(c))
    return bad


def defective_polygons(T, chart, uv):
    """The polygons themselves (not just their charts) that are mirrored, folded or cover their own chart."""
    faces = [list(range(s, s + n)) for s, n in zip(T.starts, T.tot)]
    bad = set(bad_polygons(faces, uv).tolist())
    for c in np.unique(chart):
        f = np.flatnonzero(chart == c)
        sub = [faces[i] for i in f]
        P = np.concatenate([uv[q] for q in sub])
        lo, span = P.min(0), max(float(np.ptp(P, 0).max()), 1e-12)
        grid = int(min(max(10 * math.sqrt(len(f)), 64), 1024))
        local = [list(range(k, k + len(q))) for k, q in zip(np.cumsum([0] + [len(q) for q in sub[:-1]]), sub)]
        for j in overlapping_polygons(local, (P - lo) / span * 0.98 + 0.01, grid):
            bad.add(int(f[j]))
    return sorted(bad)


def isolate(me, T, chart, polys, job):
    """Give each polygon that can't be flattened (folded in 3D, so any flattening of its chart folds) a chart of
    its own, laid out as a regular polygon of the same area: its texture is slightly distorted, nothing
    overlaps. Then re-flatten the charts they came from."""
    nxt = int(chart.max()) + 1
    for i in polys:
        chart[i] = nxt
        nxt += 1
    set_seams(me, T, chart)
    unwrap(job)
    uv = read_uv(me)
    for i in polys:
        n = int(T.tot[i])
        r = math.sqrt(max(float(T.area[i]), 1e-12) / (0.5 * n * math.sin(2 * math.pi / n)))
        ang = np.pi / 4 + 2 * np.pi * np.arange(n) / n
        uv[T.starts[i]:T.starts[i] + n] = np.stack([np.cos(ang), np.sin(ang)], 1) * r
    me.uv_layers.active.data.foreach_set("uv", uv.astype(np.float32).ravel())
    return uv


def solidity(pts):
    from mathutils import Vector
    from mathutils.geometry import convex_hull_2d

    hull = convex_hull_2d([Vector(p) for p in pts])
    if len(hull) < 3:
        return 1.0
    h = pts[hull]
    return 0.5 * abs(float((np.roll(h, 1, 0)[:, 0] * h[:, 1] - h[:, 0] * np.roll(h, 1, 0)[:, 1]).sum()))


def split(T, chart, uv, broken, max_aspect, min_solidity, min_faces):
    """Cut broken charts in two across their longest 3D axis; cut long charts into pieces about `max_aspect`
    long and sprawling ones in two, across their UV length. Returns the new chart ids and the cuts made."""
    new = chart.copy()
    nxt = int(chart.max()) + 1
    cuts = {"broken": 0, "long": 0, "sprawling": 0}
    for c in np.unique(chart):
        f = np.flatnonzero(chart == c)
        if len(f) < 2:
            continue
        if c in broken:
            x = T.centre[f] - T.centre[f].mean(0)
            ax = np.linalg.eigh(np.cov(x.T))[1][:, -1]
            t = x @ ax
            new[f[t > np.median(t)]] = nxt
            nxt += 1
            cuts["broken"] += 1
            continue
        if len(f) < 2 * min_faces:
            continue
        pts = np.concatenate(T.polys(f, uv))
        mu = pts.mean(0)
        vec = np.linalg.eigh(np.cov((pts - mu).T))[1]
        along = (pts - mu) @ vec[:, 1]
        length, width = np.ptp(along), max(np.ptp((pts - mu) @ vec[:, 0]), 1e-9)
        t = ((np.add.reduceat(uv, T.starts)[f] / T.tot[f, None] - mu) @ vec[:, 1] - along.min()) / max(length, 1e-9)
        k = int(length / width / max_aspect + 0.5)
        if k >= 2:
            piece = np.minimum((t * k).astype(np.int64), k - 1)
            for j in range(1, k):
                new[f[piece == j]] = nxt
                nxt += 1
            cuts["long"] += k - 1
            continue
        area = sum(abs(0.5 * float((np.roll(q, 1, 0)[:, 0] * q[:, 1] - q[:, 0] * np.roll(q, 1, 0)[:, 1]).sum()))
                   for q in T.polys(f, uv))
        hull = solidity(pts)
        if hull > 0 and area / hull < min_solidity:
            new[f[t > np.median(t)]] = nxt
            nxt += 1
            cuts["sprawling"] += 1
    return new, cuts


def unwrap(job):
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.unwrap(method=job.get("unwrap", "ANGLE_BASED"), fill_holes=True, correct_aspect=True, margin=0.0)
    bpy.ops.object.mode_set(mode="OBJECT")


def main():
    job = json.loads(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8").read())
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    me = mesh_from(job["mesh"])
    ob = bpy.data.objects.new("low", me)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    me.uv_layers.new(name="UVMap")
    T = Topo(me)
    t0 = time.perf_counter()
    method = job.get("method", "charts")
    info = {"merged": 0, "rounds": 0, "cuts": {"broken": 0, "long": 0, "sprawling": 0}, "still_broken": 0}

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(job.get("angle_limit", 66.0)), island_margin=0.0,
                             area_weight=0.0, correct_aspect=True, scale_to_bounds=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    if method == "charts":
        chart = charts_from_uv(T, read_uv(me))
        info["merged"] = merge_small(T, chart, int(job.get("min_chart_faces", 6)), job.get("min_chart_area", 0.004))
        for r in range(int(job.get("rounds", 6))):
            set_seams(me, T, chart)
            unwrap(job)
            uv = read_uv(me)
            chart = charts_from_uv(T, uv)  # seams can leave a chart in two pieces: take what the UVs say
            broken = chart_defects(T, chart, uv)
            info["still_broken"] = len(broken)
            info["rounds"] = r + 1
            chart, cuts = split(T, chart, uv, broken, job.get("max_aspect", 2.5), job.get("min_solidity", 0.6),
                                int(job.get("min_chart_faces", 6)))
            for k in cuts:
                info["cuts"][k] += cuts[k]
            if not sum(cuts.values()):
                break
        else:  # the last round's cuts still need an unwrap
            set_seams(me, T, chart)
            unwrap(job)
        isolated = set()
        for _ in range(3):  # what the cuts couldn't fix: polygons folded in 3D, set apart one by one
            uv = read_uv(me)
            chart = charts_from_uv(T, uv)
            bad = [i for i in defective_polygons(T, chart, uv) if i not in isolated]
            if not bad:
                break
            isolated.update(bad)
            isolate(me, T, chart, sorted(isolated), job)
        info["isolated"] = len(isolated)
        info["still_broken"] = len(defective_polygons(T, charts_from_uv(T, read_uv(me)), read_uv(me)))
    t_unwrap = time.perf_counter() - t0

    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.average_islands_scale()
    bpy.ops.object.mode_set(mode="OBJECT")
    flat = read_uv(me)
    arrays = {"uv": flat, "chart": charts_from_uv(T, flat)[T.owner]}
    if job.get("pack", "blender") in ("blender", "both"):
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.uv.pack_islands(udim_source="CLOSEST_UDIM", rotate=True, rotate_method=job.get("rotate", "ANY"),
                                scale=True, merge_overlap=False, margin_method="FRACTION",
                                margin=float(job.get("margin", 1 / 256)), pin=False,
                                shape_method=job.get("shape", "CONCAVE"))
        bpy.ops.object.mode_set(mode="OBJECT")
        arrays["uv_blender"] = read_uv(me)
    np.savez(job["out"], **arrays)
    with open(job["result"], "w", encoding="utf-8") as f:
        json.dump({**info, "unwrap_s": round(t_unwrap, 2), "total_s": round(time.perf_counter() - t0, 2),
                   "blender": bpy.app.version_string}, f)


main()
