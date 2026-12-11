"""Blender script: import exported files the way a user would, and report what Blender sees. Run through
blender_tools.run("check.py", job).

job: {"files": [{"path": file, "dump": out.npz, "render": png or null}], "render_res": px,
      "device": "auto" | "cpu", "result": json}

Each file is imported into an empty scene with Blender's own importer (glTF, FBX or OBJ, default settings).
For each file the result lists its mesh objects and, per material, which image feeds each Principled BSDF
input (Base Color, Roughness, Metallic, Normal) and that image's size. The meshes are dumped to `dump`
in world space and glTF axes (Y up, front +Z, metres): per object the vertices, polygon sizes and corners,
corner normals and corner UVs, so the engine can compare them with what it wrote. With `render`, the file is
rendered with Cycles from a front 3/4 view, with its materials (pieces without one get a flat colour each).
"""
import json
import math
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

Z2Y = np.array(((1, 0, 0), (0, 0, 1), (0, -1, 0)), np.float64)  # Blender axes -> glTF axes (rows)
INPUTS = ("Base Color", "Roughness", "Metallic", "Normal")


def clear():
    for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.cameras,
                 bpy.data.lights, bpy.data.node_groups):
        for x in list(coll):
            coll.remove(x)


def import_file(path):
    ext = path.lower().rsplit(".", 1)[-1]
    if ext in ("glb", "gltf"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif ext == "fbx":
        bpy.ops.import_scene.fbx(filepath=path)
    elif ext == "obj":
        bpy.ops.wm.obj_import(filepath=path)
    else:
        raise ValueError(f"can't import {path}")


def upstream_image(socket, depth=0):
    """The image texture feeding a socket, through Normal Map, Separate Color, Mix and similar nodes."""
    if depth > 6 or not socket.is_linked:
        return None
    node = socket.links[0].from_node
    if node.type == "TEX_IMAGE":
        return node.image
    for inp in node.inputs:
        if inp.is_linked:
            img = upstream_image(inp, depth + 1)
            if img is not None:
                return img
    return None


def material_info(mat):
    info = {"name": mat.name, "inputs": {}}
    if not mat.use_nodes:
        return info
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return info
    for name in INPUTS:
        img = upstream_image(bsdf.inputs[name])
        if img is not None:
            w, h = img.size[:]
            info["inputs"][name] = {"image": img.name, "size": [int(w), int(h)],
                                    "colorspace": img.colorspace_settings.name}
        else:
            v = bsdf.inputs[name].default_value
            info["inputs"][name] = {"value": [round(float(x), 4) for x in v] if hasattr(v, "__len__")
                                    else round(float(v), 4)}
    return info


def dump(obs, path):
    arrays, names = {}, []
    for i, ob in enumerate(obs):
        me = ob.data
        M = np.asarray(ob.matrix_world, np.float64)
        nv, nl, npl = len(me.vertices), len(me.loops), len(me.polygons)
        co = np.empty(nv * 3, np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3).astype(np.float64) @ M[:3, :3].T + M[:3, 3]
        corners = np.empty(nl, np.int32)
        me.loops.foreach_get("vertex_index", corners)
        sizes = np.empty(npl, np.int32)
        me.polygons.foreach_get("loop_total", sizes)
        cn = np.empty(nl * 3, np.float32)
        me.corner_normals.foreach_get("vector", cn)
        Nm = np.linalg.inv(M[:3, :3]).T
        cn = cn.reshape(-1, 3).astype(np.float64) @ Nm.T
        cn /= np.maximum(np.linalg.norm(cn, axis=1, keepdims=True), 1e-12)
        if me.uv_layers:
            uv = np.empty(nl * 2, np.float32)
            me.uv_layers[0].data.foreach_get("uv", uv)
            arrays[f"uv{i}"] = uv.reshape(-1, 2)
        arrays[f"v{i}"] = co @ Z2Y.T
        arrays[f"n{i}"] = cn @ Z2Y.T
        arrays[f"s{i}"] = sizes
        arrays[f"c{i}"] = corners
        names.append(ob.name)
    np.savez(path, n=len(obs), **arrays)
    return names


def setup_render(job):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    if job.get("device", "auto") != "cpu":
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            for kind in ("OPTIX", "CUDA"):
                try:
                    prefs.compute_device_type = kind
                except TypeError:
                    continue
                prefs.get_devices()
                if any(d.type == kind for d in prefs.devices):
                    for d in prefs.devices:
                        d.use = d.type == kind
                    sc.cycles.device = "GPU"
                    break
        except Exception:
            pass
    sc.cycles.samples = 24
    sc.cycles.use_denoising = False
    sc.render.film_transparent = True
    sc.view_settings.view_transform = "Standard"
    res = int(job.get("render_res", 384))
    sc.render.resolution_x = sc.render.resolution_y = res
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"


def render(obs, path, frame):
    sc = bpy.context.scene
    for i, ob in enumerate(obs):  # collision pieces and other bare meshes: one flat colour each
        if not ob.data.materials:
            m = bpy.data.materials.new(f"_flat{i}")
            m.use_nodes = True
            b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
            hue = (i * 0.618) % 1.0
            import colorsys
            b.inputs["Base Color"].default_value = (*colorsys.hsv_to_rgb(hue, 0.55, 0.9), 1)
            ob.data.materials.append(m)
    lo, hi = Vector(frame[0]), Vector(frame[1])
    c, r = (lo + hi) / 2, max((hi - lo).length / 2, 1e-6)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    sc.collection.objects.link(cam)
    cam.data.lens = 50
    az, el = math.radians(35), math.radians(20)
    d = r / math.sin(math.radians(18)) * 1.05
    cam.location = c + Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el))) * d
    cam.rotation_euler = (c - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 3.0
    sun.rotation_euler = (math.radians(45), 0, math.radians(30))
    sc.collection.objects.link(sun)
    if sc.world is None:
        sc.world = bpy.data.worlds.new("w")
    sc.world.use_nodes = True
    sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)


def add_wire(obs):
    """Draw the triangle edges: every material mixes to black along a 1-pixel wireframe."""
    done = set()
    for ob in obs:
        for m in ob.data.materials:
            if m is None or m.name in done or not m.use_nodes:
                continue
            done.add(m.name)
            nt = m.node_tree
            outn = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output)
            surf = outn.inputs["Surface"].links[0].from_socket if outn.inputs["Surface"].is_linked else None
            if surf is None:
                continue
            wire = nt.nodes.new("ShaderNodeWireframe")
            wire.use_pixel_size = True
            wire.inputs["Size"].default_value = 1.0
            black = nt.nodes.new("ShaderNodeEmission")
            black.inputs["Color"].default_value = (0.02, 0.02, 0.02, 1)
            mix = nt.nodes.new("ShaderNodeMixShader")
            nt.links.new(wire.outputs["Fac"], mix.inputs["Fac"])
            nt.links.new(surf, mix.inputs[1])
            nt.links.new(black.outputs["Emission"], mix.inputs[2])
            nt.links.new(mix.outputs["Shader"], outn.inputs["Surface"])


def main():
    job = json.loads(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8").read())
    out = {"files": []}
    t0 = time.perf_counter()
    for f in job["files"]:
        clear()
        rec = {"path": f["path"]}
        try:
            import_file(f["path"])
        except Exception as e:  # report, don't stop: a file that doesn't import is the finding
            rec["error"] = f"{type(e).__name__}: {e}"
            out["files"].append(rec)
            continue
        obs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
        rec["objects"] = dump(obs, f["dump"])
        rec["other_objects"] = sorted(o.type for o in bpy.context.scene.objects if o.type != "MESH")
        mats = {}
        for ob in obs:
            for m in ob.data.materials:
                if m is not None and m.name not in mats:
                    mats[m.name] = material_info(m)
        rec["materials"] = list(mats.values())
        if f.get("render"):
            setup_render(job)
            # frame on the size given (same for every file of one asset), else on the objects
            frame = f.get("frame_blender")
            if frame is None:
                pts = np.concatenate([np.asarray([ob.matrix_world @ Vector(b) for b in ob.bound_box]) for ob in obs])
                frame = [pts.min(0).tolist(), pts.max(0).tolist()]
            render(obs, f["render"], frame)
            if f.get("render_wire"):
                add_wire(obs)
                bpy.context.scene.render.filepath = f["render_wire"]
                bpy.ops.render.render(write_still=True)
        out["files"].append(rec)
    out["total_s"] = round(time.perf_counter() - t0, 2)
    with open(job["result"], "w", encoding="utf-8") as fh:
        json.dump(out, fh)


main()
