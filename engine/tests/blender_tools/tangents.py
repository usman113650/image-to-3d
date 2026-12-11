"""Blender script: MikkTSpace tangents for triangle meshes, the same ones Blender's bake used, so a viewer that
reads them from the file shades the normal map exactly as baked. Run through blender_tools.run("tangents.py", job).

job: {"meshes": [{"mesh": .npz (verts, sizes, corners, uv, normals per vertex; glTF axes), "out": .npy}],
      "result": json}
Writes per corner (tangent x, y, z in glTF axes, bitangent sign), as Blender's glTF exporter does.
"""
import json
import sys

import bpy
import numpy as np
from mathutils import Matrix

Y2Z = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))  # glTF axes -> Blender axes


def main():
    job = json.loads(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8").read())
    R = np.asarray(Y2Z.to_3x3())
    out = []
    for spec in job["meshes"]:
        d = np.load(spec["mesh"])
        V, sizes, corners = d["verts"], d["sizes"], d["corners"]
        me = bpy.data.meshes.new("t")
        me.vertices.add(len(V))
        me.vertices.foreach_set("co", V.astype(np.float32).ravel())
        me.loops.add(len(corners))
        me.loops.foreach_set("vertex_index", corners.astype(np.int32))
        me.polygons.add(len(sizes))
        me.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32))
        me.update(calc_edges=True)
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", d["uv"].astype(np.float32).ravel())
        me.transform(Y2Z)
        me.shade_smooth()
        n = d["normals"].astype(np.float64) @ R.T
        me.normals_split_custom_set_from_vertices([tuple(v) for v in n])
        me.calc_tangents(uvmap="UVMap")
        nl = len(me.loops)
        t = np.empty(nl * 3, np.float32)
        me.loops.foreach_get("tangent", t)
        s = np.empty(nl, np.float32)
        me.loops.foreach_get("bitangent_sign", s)
        tg = t.reshape(-1, 3).astype(np.float64) @ R  # Blender -> glTF axes (rotation: the sign stays)
        np.save(spec["out"], np.concatenate([tg, s[:, None]], 1).astype(np.float32))
        out.append(nl)
        bpy.data.meshes.remove(me)
    with open(job["result"], "w", encoding="utf-8") as f:
        json.dump({"corners": out}, f)


main()
