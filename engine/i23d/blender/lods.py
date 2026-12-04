"""Blender script: lower-detail copies (LODs) of the exported triangles, with Blender's Decimate (collapse).
Run through i23d.blender.run("lods.py", job).

job: {"low": low.npz (triangles + per-corner UVs, glTF axes), "ratios": [0.5, 0.25, ...],
      "out_dir": dir, "result": json}

Each LOD is decimated from LOD0 (not from the LOD before it), so errors don't add up. Collapse keeps the UVs
by interpolating them, and Blender weights UV seams so they move little. Writes <out_dir>/lod<k>.npz
(verts, sizes, corners, uv per corner, normals per vertex; glTF axes) for k = 1, 2, ...
"""
import json
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix

Y2Z = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))  # glTF axes -> Blender axes


def build(path):
    d = np.load(path)
    V, sizes, corners = d["verts"], d["sizes"], d["corners"]
    me = bpy.data.meshes.new("lod0")
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(len(corners))
    me.loops.foreach_set("vertex_index", corners.astype(np.int32))
    me.polygons.add(len(sizes))
    me.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32))
    me.update(calc_edges=True)
    layer = me.uv_layers.new(name="UVMap")
    layer.data.foreach_set("uv", d["uv"].astype(np.float32).ravel())
    me.transform(Y2Z)
    me.shade_smooth()
    ob = bpy.data.objects.new("lod0", me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def dump(ob, path):
    me = ob.data
    nv, nl, npl = len(me.vertices), len(me.loops), len(me.polygons)
    co = np.empty(nv * 3, np.float32)
    me.vertices.foreach_get("co", co)
    nrm = np.empty(nv * 3, np.float32)
    me.vertices.foreach_get("normal", nrm)
    corners = np.empty(nl, np.int32)
    me.loops.foreach_get("vertex_index", corners)
    sizes = np.empty(npl, np.int32)
    me.polygons.foreach_get("loop_total", sizes)
    uv = np.empty(nl * 2, np.float32)
    me.uv_layers[0].data.foreach_get("uv", uv)
    R = np.asarray(Y2Z.to_3x3())  # rows: v_b = R v_g, so v_g = v_b R
    np.savez(path, verts=(co.reshape(-1, 3) @ R).astype(np.float64), sizes=sizes, corners=corners,
             uv=uv.reshape(-1, 2).astype(np.float64), normals=(nrm.reshape(-1, 3) @ R).astype(np.float32))
    return npl


def main():
    job = json.loads(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8").read())
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    t0 = time.perf_counter()
    lod0 = build(job["low"])
    out = {"lods": []}
    for k, ratio in enumerate(job["ratios"], start=1):
        ob = lod0.copy()
        ob.data = lod0.data.copy()
        ob.name = f"lod{k}"
        bpy.context.scene.collection.objects.link(ob)
        mod = ob.modifiers.new("decimate", "DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = float(ratio)
        mod.use_collapse_triangulate = True
        tri = ob.modifiers.new("triangulate", "TRIANGULATE")  # collapse can leave quads where it merged two
        tri.min_vertices = 4
        dg = bpy.context.evaluated_depsgraph_get()
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
        ob.modifiers.clear()
        ob.data = me
        n = dump(ob, f"{job['out_dir']}/lod{k}.npz")
        out["lods"].append({"k": k, "ratio": ratio, "triangles": n})
    out["total_s"] = round(time.perf_counter() - t0, 2)
    with open(job["result"], "w", encoding="utf-8") as f:
        json.dump(out, f)


main()
