"""Blender script: bake maps from the high-poly onto the low-poly's UVs with Cycles, then render both for the
bake check. Run through i23d.blender.run("bake.py", job).

job: {"low": low.npz (triangles + UVs), "high": high.npz, "res": px, "margin": px, "extrusion": m,
      "max_ray": m, "maps": ["normal", "ao"], "out_dir": dir, "samples": {"normal": 4, "ao": 64},
      "device": "auto" | "cpu", "views": [[azimuth, elevation], ...], "view_res": px, "result": json}

Writes <out_dir>/normal.png (tangent space, OpenGL / glTF: green is +Y), ao.png, and for each view
render_<i>_{high,low,lowmap}.png: the high-poly, the low-poly without and with the normal map, grey clay
under one sun and soft sky light, all from the same camera.
"""
import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

Y2Z = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))  # glTF axes -> Blender axes


def build(name, path):
    d = np.load(path)
    V, sizes, corners = d["verts"], d["sizes"], d["corners"]
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(len(corners))
    me.loops.foreach_set("vertex_index", corners.astype(np.int32))
    me.polygons.add(len(sizes))
    me.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32))
    me.update(calc_edges=True)
    if "uv" not in d.files:
        me.validate(verbose=False)  # the low-poly is kept as given (its triangles must match the export)
    else:
        layer = me.uv_layers.new(name="UVMap")
        layer.data.foreach_set("uv", d["uv"].astype(np.float32).ravel())
    me.transform(Y2Z)
    me.shade_smooth()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def setup_cycles(job):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    used = "CPU"
    if job.get("device", "auto") != "cpu":
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            for kind in ("OPTIX", "CUDA"):
                try:
                    prefs.compute_device_type = kind
                except TypeError:
                    continue
                prefs.get_devices()
                gpus = [d for d in prefs.devices if d.type == kind]
                if gpus:
                    for d in prefs.devices:
                        d.use = d.type == kind
                    sc.cycles.device = "GPU"
                    used = f"{kind}: {gpus[0].name}"
                    break
        except Exception as e:  # no GPU support in this build: stay on the CPU
            used = f"CPU ({e})"
    sc.cycles.use_denoising = False
    return used


def bake_image(low, name, res, colorspace):
    img = bpy.data.images.new(name, res, res, alpha=False, float_buffer=False)
    img.colorspace_settings.name = colorspace
    mat = low.data.materials[0]
    nodes = mat.node_tree.nodes
    for n in nodes:
        n.select = False
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.select = True
    nodes.active = tex
    return img, tex


def main():
    job = json.loads(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8").read())
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    t0 = time.perf_counter()
    device = setup_cycles(job)
    sc = bpy.context.scene
    low = build("low", job["low"])
    high = build("high", job["high"])
    # the vertex normals the bake uses, back in glTF axes: the export must carry exactly these
    nrm = np.empty(len(low.data.vertices) * 3, np.float32)
    low.data.vertices.foreach_get("normal", nrm)
    nrm = nrm.reshape(-1, 3) @ np.asarray(Y2Z.to_3x3()).astype(np.float32)  # rows: n_b = R n_g, so n_g = n_b R
    np.save(f"{job['out_dir']}/low_normals.npy", nrm)
    mat = bpy.data.materials.new("bake")
    mat.use_nodes = True
    low.data.materials.append(mat)
    out = job["out_dir"]
    res, timing = int(job["res"]), {}

    bpy.ops.object.select_all(action="DESELECT")
    high.select_set(True)
    low.select_set(True)
    bpy.context.view_layer.objects.active = low
    bk = sc.render.bake
    bk.use_selected_to_active = True
    bk.use_cage = False
    bk.cage_extrusion = float(job["extrusion"])
    bk.max_ray_distance = float(job["max_ray"])
    bk.margin = int(job["margin"])
    bk.margin_type = "EXTEND"
    bk.use_clear = True
    samples = job.get("samples", {})
    for m in job.get("maps", ["normal", "ao"]):
        t = time.perf_counter()
        img, node = bake_image(low, m, res, "Non-Color")
        sc.cycles.samples = int(samples.get(m, 4 if m == "normal" else 64))
        if m == "normal":
            bk.normal_space = "TANGENT"
            bk.normal_r, bk.normal_g, bk.normal_b = "POS_X", "POS_Y", "POS_Z"  # OpenGL, as glTF wants
            bpy.ops.object.bake(type="NORMAL")
        elif m == "ao":
            img.colorspace_settings.name = "Non-Color"
            bpy.ops.object.bake(type="AO")
        else:
            raise ValueError(f"unknown map {m!r}")
        img.filepath_raw = f"{out}/{m}.png"
        img.file_format = "PNG"
        img.save()
        mat.node_tree.nodes.remove(node)
        timing[f"bake_{m}_s"] = round(time.perf_counter() - t, 2)

    # ---- renders for the bake check: same camera and light for high, low, low + normal map
    t = time.perf_counter()
    renders = render_views(job, low, high, f"{out}/normal.png")
    timing["render_s"] = round(time.perf_counter() - t, 2)
    with open(job["result"], "w", encoding="utf-8") as f:
        json.dump({"device": device, **timing, "total_s": round(time.perf_counter() - t0, 2),
                   "renders": renders, "blender": bpy.app.version_string}, f)


def clay(name, normal_map=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.6, 0.6, 0.6, 1)
    bsdf.inputs["Roughness"].default_value = 0.6
    if normal_map:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(normal_map, check_existing=True)
        tex.image.colorspace_settings.name = "Non-Color"
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.space = "TANGENT"
        nt.links.new(tex.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def render_views(job, low, high, normal_png):
    sc = bpy.context.scene
    sc.cycles.samples = int(job.get("render_samples", 16))
    sc.render.resolution_x = sc.render.resolution_y = int(job.get("view_res", 384))
    sc.render.film_transparent = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.view_settings.view_transform = "Standard"
    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.25
    sc.world = world
    sun_data = bpy.data.lights.new("sun", "SUN")
    sun_data.energy = 3.0
    sun = bpy.data.objects.new("sun", sun_data)
    sc.collection.objects.link(sun)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    lo = np.array([min(v.co[i] for v in high.data.vertices) for i in range(3)])
    hi = np.array([max(v.co[i] for v in high.data.vertices) for i in range(3)])
    centre, radius = Vector((lo + hi) / 2), float(np.linalg.norm(hi - lo)) / 2
    cam.data.lens = 50
    dist = radius / math.sin(math.atan(18 / 50)) * 1.05
    plain, mapped = clay("clay"), clay("clay_map", normal_png)
    out = []
    for i, (az, el) in enumerate(job.get("views", [[35, 20], [215, 20]])):
        a, e = math.radians(az), math.radians(el)
        d = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
        cam.location = centre + d * dist
        cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
        # light from the upper left of the camera, so relief shows
        ld = (d + Vector((-math.cos(a), -math.sin(a), 0)) * 0.8 + Vector((0, 0, 1.0))).normalized()
        sun.rotation_euler = (-ld).to_track_quat("-Z", "Y").to_euler()
        for tag, ob, m in (("high", high, plain), ("low", low, plain), ("lowmap", low, mapped)):
            for o in (high, low):
                o.hide_render = o is not ob
            ob.data.materials.clear()
            ob.data.materials.append(m)
            path = f"{job['out_dir']}/render_{i}_{tag}.png"
            sc.render.filepath = path
            bpy.ops.render.render(write_still=True)
            out.append(path)
        for tag, ob in (("high", high), ("low", low)):
            depth_view(sc, ob, (high, low), f"{job['out_dir']}/depth_{i}_{tag}")
    return out


def depth_view(sc, ob, both, stem):
    """Distance from the camera to the surface seen at each pixel centre (no anti-aliasing), saved as
    <stem>.npy (float32; 0 where nothing is hit). Lets the check compare shading only where both meshes show
    the same surface, so outline and occlusion differences (the retopo fit) don't count as bake error."""
    keep = (sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.filter_width, sc.view_settings.view_transform,
            sc.render.image_settings.file_format, sc.render.image_settings.color_mode,
            sc.render.image_settings.color_depth, list(ob.data.materials))
    m = bpy.data.materials.get("depth_emit") or bpy.data.materials.new("depth_emit")
    if not m.use_nodes or "Emission" not in m.node_tree.nodes:
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        cam = nt.nodes.new("ShaderNodeCameraData")
        em = nt.nodes.new("ShaderNodeEmission")
        em.name = "Emission"
        outn = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(cam.outputs["View Distance"], em.inputs["Color"])
        nt.links.new(em.outputs["Emission"], outn.inputs["Surface"])
    for o in both:
        o.hide_render = o is not ob
    ob.data.materials.clear()
    ob.data.materials.append(m)
    sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.filter_width = 1, False, 0.01
    sc.view_settings.view_transform = "Raw"
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.image_settings.color_depth = "32"
    sc.render.filepath = stem + ".exr"
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(stem + ".exr")
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)[::-1]  # Blender stores rows bottom-up
    np.save(stem + ".npy", np.where(px[..., 3] > 0.5, px[..., 0], 0).astype(np.float32))
    bpy.data.images.remove(img)
    os.remove(stem + ".exr")
    (sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.filter_width, sc.view_settings.view_transform,
     sc.render.image_settings.file_format, sc.render.image_settings.color_mode,
     sc.render.image_settings.color_depth, mats) = keep
    ob.data.materials.clear()
    for mm in mats:
        ob.data.materials.append(mm)


main()
