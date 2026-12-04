"""Blender script: write .fbx files from meshes in the engine's exchange format. Run through
i23d.blender.run("fbx.py", job).

job: {"files": [{"path": out.fbx, "objects": [{"name": str, "mesh": .npz, "material": null |
         {"name": str, "basecolor": png, "roughness": png, "metallic": png, "normal": png}}]}], "result": json}

A mesh .npz holds verts, sizes, corners (glTF axes, metres), and optionally uv (per corner) and normals (per
vertex; written as custom normals, so the file carries exactly the normals the maps were baked with). The
material is a Principled BSDF with one image per input, the layout Blender's FBX exporter turns into FBX
texture links (diffuse, roughness, metallic, normal map), and the images are embedded in the file.

Axes: meshes are built in Blender's axes (Z up, front -Y) and written with -Z forward, Y up, and unit
scaling on, so a tool reading the FBX's axis and unit settings gets Y up, front +Z, metres.
"""
import json
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix

Y2Z = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))  # glTF axes -> Blender axes


def build(spec, images):
    d = np.load(spec["mesh"])
    V, sizes, corners = d["verts"], d["sizes"], d["corners"]
    me = bpy.data.meshes.new(spec["name"])
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(len(corners))
    me.loops.foreach_set("vertex_index", corners.astype(np.int32))
    me.polygons.add(len(sizes))
    me.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32))
    me.update(calc_edges=True)
    if "uv" in d.files:
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", d["uv"].astype(np.float32).ravel())
    me.transform(Y2Z)
    me.shade_smooth()
    if "normals" in d.files:
        n = d["normals"].astype(np.float64) @ np.asarray(Y2Z.to_3x3()).T  # glTF -> Blender axes
        me.normals_split_custom_set_from_vertices([tuple(v) for v in n])
    ob = bpy.data.objects.new(spec["name"], me)
    bpy.context.scene.collection.objects.link(ob)
    if spec.get("material"):
        me.materials.append(material(spec["material"], images))
    return ob


def image(path, colour, images):
    key = (path, colour)
    if key not in images:
        img = bpy.data.images.load(path, check_existing=False)
        img.colorspace_settings.name = "sRGB" if colour else "Non-Color"
        images[key] = img
    return images[key]


def material(spec, images):
    mat = bpy.data.materials.get(spec["name"])
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(spec["name"])
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    x = -700
    for key, socket, colour in (("basecolor", "Base Color", True), ("roughness", "Roughness", False),
                                ("metallic", "Metallic", False), ("normal", None, False)):
        if not spec.get(key):
            continue
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = image(spec[key], colour, images)
        tex.location = (x, 300 - 280 * len(nt.nodes))
        if socket:
            nt.links.new(tex.outputs["Color"], bsdf.inputs[socket])
        else:
            nm = nt.nodes.new("ShaderNodeNormalMap")
            nm.location = (x + 300, -600)
            nt.links.new(tex.outputs["Color"], nm.inputs["Color"])
            nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def main():
    job = json.loads(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8").read())
    t0 = time.perf_counter()
    out = {"files": []}
    for f in job["files"]:
        for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.images):
            for x in list(coll):
                coll.remove(x)
        images = {}
        obs = [build(s, images) for s in f["objects"]]
        bpy.ops.object.select_all(action="DESELECT")
        for ob in obs:
            ob.select_set(True)
        bpy.context.view_layer.objects.active = obs[0]
        bpy.ops.export_scene.fbx(filepath=f["path"], use_selection=True, object_types={"MESH"},
                                 apply_unit_scale=True, apply_scale_options="FBX_SCALE_UNITS",
                                 axis_forward="-Z", axis_up="Y", bake_space_transform=False,
                                 mesh_smooth_type="OFF", use_tspace=True, use_mesh_modifiers=False,
                                 add_leaf_bones=False, bake_anim=False, path_mode="COPY", embed_textures=True)
        out["files"].append({"path": f["path"], "objects": len(obs)})
    out["total_s"] = round(time.perf_counter() - t0, 2)
    with open(job["result"], "w", encoding="utf-8") as fh:
        json.dump(out, fh)


main()
