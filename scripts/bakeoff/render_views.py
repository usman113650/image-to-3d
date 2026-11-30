"""Blender script: render meshes in grey clay from fixed views, for the side-by-side sheet.

  blender -b --factory-startup --python scripts/bakeoff/render_views.py -- jobs.json

jobs.json: [{"mesh": path.glb, "transform": 4x4 (glTF/Y-up space, optional), "out": prefix, "gt": path.glb}]
Each job writes <prefix>_front.png (3/4 front, like input A) and <prefix>_back.png (3/4 back, the unseen side).
The camera is framed on the GT, so a wrong size or a missing part shows as such.
"""
import json
import math
import sys

import bpy
from mathutils import Matrix, Vector

RES = 384
VIEWS = {"front": (35.0, 20.0), "back": (215.0, 20.0)}
# glTF is Y-up; Blender's importer turns it to Z-up. A transform found in glTF space is conjugated by this.
Y2Z = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))


def clear():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for m in list(bpy.data.meshes):
        bpy.data.meshes.remove(m)


def load(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    objs = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    for o in objs:
        o.data.materials.clear()
    return objs


def bounds(objs):
    pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    lo = Vector((min(p[i] for p in pts) for i in range(3)))
    hi = Vector((max(p[i] for p in pts) for i in range(3)))
    return lo, hi


def setup():
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.display.shading.light = "STUDIO"
    sc.display.shading.color_type = "SINGLE"
    sc.display.shading.single_color = (0.72, 0.72, 0.72)
    sc.display.shading.show_cavity = True
    sc.display.shading.cavity_type = "WORLD"
    sc.render.resolution_x = sc.render.resolution_y = RES
    sc.render.film_transparent = False
    sc.world = bpy.data.worlds.new("w")
    sc.world.color = (1, 1, 1)
    sc.view_settings.view_transform = "Standard"
    return sc


def main():
    jobs = json.load(open(sys.argv[sys.argv.index("--") + 1]))
    sc = setup()
    for job in jobs:
        clear()
        gt = load(job["gt"])
        lo, hi = bounds(gt)
        for o in gt:
            bpy.data.objects.remove(o, do_unlink=True)
        centre, radius = (lo + hi) / 2, (hi - lo).length / 2
        objs = load(job["mesh"])
        if job.get("transform"):
            t = Y2Z @ Matrix(job["transform"]) @ Y2Z.inverted()
            for o in objs:
                o.matrix_world = t @ o.matrix_world
        cam_data = bpy.data.cameras.new("cam")
        cam_data.lens = 50
        cam = bpy.data.objects.new("cam", cam_data)
        sc.collection.objects.link(cam)
        sc.camera = cam
        dist = radius / math.sin(math.atan(18 / 50)) * 1.08
        for name, (az, el) in VIEWS.items():
            a, e = math.radians(az), math.radians(el)
            # azimuth 0 = in front of the object (-Y), counter-clockwise seen from above, like the inputs
            d = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
            cam.location = centre + d * dist
            cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
            sc.render.filepath = f"{job['out']}_{name}.png"
            bpy.ops.render.render(write_still=True)
        bpy.data.objects.remove(cam, do_unlink=True)


main()
