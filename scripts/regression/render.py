"""Blender script: make one regression object's ground truth and input images.

  blender -b --factory-startup --python scripts/regression/render.py -- <object_id> [--samples N] [--only A,B,C,D,GT]

Reads datasets/regression/raw/<id>/ (from fetch.py) and writes datasets/regression/<id>/:
  gt/mesh.glb          geometry only, metres, object standing on z=0, centred in x/y, front = -Y
  inputs/A_one_photo/  one realistic 3/4 "photo": room HDRI light, plain floor, perspective 50 mm
  inputs/B_few_photos/ the same set-up from front, right, back and left
  inputs/C_hero/       one flat-lit 3/4 view on white (RGBA here; build.py flattens it on white)
  inputs/D_multiview/  flat-lit orthographic front, right, back and left (the ideal "AI multi-view")
  render_info.json     cameras (matrix_world, lens / ortho scale), measured size, mesh stats
Every setting is the same for every object; the camera only fits itself to the object's bounds.
"""
import json
import math
import os
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

REPO = Path(__file__).resolve().parents[2]
REG = REPO / "datasets" / os.environ.get("I23D_SET", "regression")

RES = 1024
PHOTO_ELEV, HERO_ELEV, HERO_AZ = 28.0, 20.0, 35.0   # degrees; azimuth 0 = front (-Y), +90 = right (+X)
FILL = {"A": 0.75, "B": 0.75, "C": 0.85, "D": 0.85}  # how much of the frame the object spans
FLOOR_ALBEDO = 0.62
EXPOSURE_PHOTO = 0.0
FLAT_FILL, FLAT_KEY = 0.9, 2.0   # world strength, sun strength (W/m2) for C and D
EXPOSURE_FLAT = 0.4              # so light albedo reads as near-white, like a clean product image
VIEWS = [("front", 0.0), ("right", 90.0), ("back", 180.0), ("left", 270.0)]


def args():
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {"id": a[0], "samples": 128, "only": {"A", "B", "C", "D", "GT"}}
    for i, x in enumerate(a):
        if x == "--samples":
            out["samples"] = int(a[i + 1])
        if x == "--only":
            out["only"] = set(a[i + 1].split(","))
    return out


def setup_gpu(scene):
    scene.render.engine = "CYCLES"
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
            scene.cycles.device = "GPU"
            return f"{kind}: {', '.join(d.name for d in gpus)}"
    scene.cycles.device = "CPU"
    return "CPU"


def load_object(oid, yaw_deg):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    gltf = next((REG / "raw" / oid).glob("*.gltf"))
    bpy.ops.import_scene.gltf(filepath=str(gltf))
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    roots = [o for o in bpy.context.scene.objects if o.parent is None]
    rot = Matrix.Rotation(math.radians(yaw_deg), 4, "Z")
    for r in roots:
        r.matrix_world = rot @ r.matrix_world
    bpy.context.view_layer.update()
    pts = [o.matrix_world @ v.co for o in meshes for v in o.data.vertices]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    shift = Matrix.Translation(Vector((-(lo.x + hi.x) / 2, -(lo.y + hi.y) / 2, -lo.z)))
    for r in roots:
        r.matrix_world = shift @ r.matrix_world
    bpy.context.view_layer.update()
    pts = [shift @ p for p in pts]
    size = hi - lo
    tris = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in meshes)
    stats = {"mesh_objects": [o.name for o in meshes], "verts": len(pts), "tris": tris,
             "size_m": [round(size.x, 4), round(size.y, 4), round(size.z, 4)]}
    return meshes, pts, stats


def export_gt(meshes, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(out), export_format="GLB", use_selection=True,
                              export_materials="NONE", export_texcoords=False, export_normals=True,
                              export_apply=True, export_animations=False)


def direction(az_deg, elev_deg):
    az, el = math.radians(az_deg), math.radians(elev_deg)
    # unit vector from object centre towards camera; az 0 => camera on -Y looking +Y
    return Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))


def place_camera(cam, pts, az, elev, fill, ortho):
    centre = sum(pts, Vector()) / len(pts)
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    centre = (lo + hi) / 2
    back = direction(az, elev)
    right = Vector((0, 0, 1)).cross(back).normalized() if abs(back.z) < 0.999 else Vector((1, 0, 0))
    up = back.cross(right).normalized()
    rel = [p - centre for p in pts]
    if ortho:
        ext = max(max(abs(v.dot(right)), abs(v.dot(up))) for v in rel)
        cam.data.type = "ORTHO"
        cam.data.ortho_scale = 2 * ext / fill
        dist = max(v.length for v in rel) * 3 + 1.0
    else:
        cam.data.type = "PERSP"
        cam.data.lens, cam.data.sensor_width, cam.data.sensor_fit = 50.0, 36.0, "HORIZONTAL"
        t = math.tan(cam.data.angle / 2) * fill
        dist = max(max(abs(v.dot(right)), abs(v.dot(up))) / t + v.dot(back) for v in rel)
    cam.data.clip_start, cam.data.clip_end = dist * 0.01, dist * 100
    rotm = Matrix((right, up, back)).transposed().to_4x4()
    cam.matrix_world = Matrix.Translation(centre + back * dist) @ rotm
    bpy.context.view_layer.update()
    d = cam.data
    return {"az_deg": az, "elev_deg": elev, "type": d.type, "lens_mm": d.lens if d.type == "PERSP" else None,
            "sensor_mm": d.sensor_width, "ortho_scale": d.ortho_scale if d.type == "ORTHO" else None,
            "resolution": [RES, RES], "matrix_world": [list(r) for r in cam.matrix_world]}


def world_hdri(scene, hdri):
    w = bpy.data.worlds.new("hdri")
    w.use_nodes = True
    nt = w.node_tree
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str(hdri))
    nt.links.new(env.outputs["Color"], nt.nodes["Background"].inputs["Color"])
    scene.world = w


def world_flat(scene):
    """Soft studio light like a clean AI product image: even fill plus one very soft key, so shape
    reads but there are no hard shadows to bake in."""
    w = bpy.data.worlds.new("flat")
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (1, 1, 1, 1)
    bg.inputs["Strength"].default_value = FLAT_FILL
    scene.world = w
    sun = bpy.data.objects.new("_key", bpy.data.lights.new("_key", "SUN"))
    sun.data.energy = FLAT_KEY
    sun.data.angle = math.radians(40)
    sun.rotation_euler = direction(-45.0, 50.0).to_track_quat("Z", "Y").to_euler()
    scene.collection.objects.link(sun)
    return sun


def add_floor(size):
    bpy.ops.mesh.primitive_plane_add(size=size, location=(0, 0, 0))
    floor = bpy.context.active_object
    floor.name = "_floor"
    m = bpy.data.materials.new("_floor")
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (FLOOR_ALBEDO, FLOOR_ALBEDO * 0.98, FLOOR_ALBEDO * 0.95, 1)
    p.inputs["Roughness"].default_value = 0.8
    floor.data.materials.append(m)
    return floor


def render(scene, cam, path):
    scene.camera = cam
    path.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def main():
    a = args()
    src = json.loads((REG / "sources.json").read_text(encoding="utf-8"))
    obj = next(o for o in src["objects"] if o["id"] == a["id"])
    out = REG / obj["id"]
    meshes, pts, stats = load_object(obj["id"], obj.get("front_yaw_deg", 0))
    info = {"id": obj["id"], "blender": bpy.app.version_string, **stats, "cameras": {}}
    if "GT" in a["only"]:
        export_gt(meshes, out / "gt" / "mesh.glb")

    scene = bpy.context.scene
    info["device"] = setup_gpu(scene)
    r = scene.render
    r.resolution_x = r.resolution_y = RES
    r.resolution_percentage = 100
    r.image_settings.file_format = "PNG"
    r.image_settings.compression = 90
    scene.cycles.samples = a["samples"]
    scene.cycles.use_denoising = True
    scene.cycles.seed = 0
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)

    # A and B: realistic photo set-up
    if {"A", "B"} & a["only"]:
        hdri = next((REG / "raw" / "_env").glob("*.hdr"))
        world_hdri(scene, hdri)
        floor = add_floor(max(stats["size_m"]) * 400)
        r.film_transparent = False
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.exposure = EXPOSURE_PHOTO
        r.image_settings.color_mode = "RGB"
        if "A" in a["only"]:
            info["cameras"]["A_one_photo/00.png"] = place_camera(cam, pts, HERO_AZ, PHOTO_ELEV, FILL["A"], False)
            render(scene, cam, out / "inputs" / "A_one_photo" / "00.png")
        if "B" in a["only"]:
            for i, (name, az) in enumerate(VIEWS):
                key = f"B_few_photos/{i:02d}_{name}.png"
                info["cameras"][key] = place_camera(cam, pts, az, PHOTO_ELEV, FILL["B"], False)
                render(scene, cam, out / "inputs" / key)
        bpy.data.objects.remove(floor)

    # C and D: flat, shadow-free light on a transparent background
    if {"C", "D"} & a["only"]:
        world_flat(scene)
        r.film_transparent = True
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.exposure = EXPOSURE_FLAT
        r.image_settings.color_mode = "RGBA"
        if "C" in a["only"]:
            info["cameras"]["C_hero/00.png"] = place_camera(cam, pts, HERO_AZ, HERO_ELEV, FILL["C"], False)
            render(scene, cam, out / "inputs" / "C_hero" / "00.png")
        if "D" in a["only"]:
            for i, (name, az) in enumerate(VIEWS):
                key = f"D_multiview/{i:02d}_{name}.png"
                info["cameras"][key] = place_camera(cam, pts, az, 0.0, FILL["D"], True)
                render(scene, cam, out / "inputs" / key)

    info_path = out / "render_info.json"
    old = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    old.update({k: v for k, v in info.items() if k != "cameras"})
    old.setdefault("cameras", {}).update(info["cameras"])
    info_path.write_text(json.dumps(old, indent=1) + "\n", encoding="utf-8")
    print("DONE", obj["id"], stats)


main()
