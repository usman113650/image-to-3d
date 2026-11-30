"""Blender script: render meshes as grey clay with their edges drawn on, for the remesher comparison.

  blender -b --factory-startup --python scripts/retopo/render_wire.py -- jobs.json

jobs.json: [{"mesh": path.obj|.ply, "out": prefix, "wire": true|false, "frame": [lo xyz, hi xyz] (glTF axes)}]
Each job writes <prefix>_front.png (3/4 front) and <prefix>_back.png (3/4 back). Inputs are in glTF axes
(Y up, front +Z); they are turned to Blender's Z up, front -Y. All meshes of one asset share the frame of
its reference, so they line up in the sheet. The wire is a Wireframe modifier (Workbench can't render
overlays), with its thickness set from the mesh's mean edge length.
"""
import json
import math
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

RES = 640
VIEWS = {"front": (35.0, 20.0), "back": (215.0, 20.0)}
Y2Z = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))


def clear():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for m in list(bpy.data.meshes):
        bpy.data.meshes.remove(m)


def load(path):
    before = set(bpy.data.objects)
    if path.lower().endswith(".ply"):
        bpy.ops.wm.ply_import(filepath=path, forward_axis="Y", up_axis="Z")
    else:
        bpy.ops.wm.obj_import(filepath=path, forward_axis="Y", up_axis="Z")
    objs = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    for o in objs:
        o.data.materials.clear()
        o.data.transform(Y2Z)
    return objs


def mat(name, rgb):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.diffuse_color = (*rgb, 1.0)
    return m


def add_wire(o):
    bm = bmesh.new()
    bm.from_mesh(o.data)
    lens = [e.calc_length() for e in bm.edges]
    bm.free()
    mean = sum(lens) / max(len(lens), 1)
    o.data.materials.append(mat("clay", (0.75, 0.75, 0.75)))
    o.data.materials.append(mat("wire", (0.05, 0.12, 0.35)))
    w = o.modifiers.new("wire", "WIREFRAME")
    w.thickness = mean * 0.06
    w.use_replace = False
    w.use_even_offset = False
    w.material_offset = 1
    w.offset = 0.0


def setup():
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.display.shading.light = "STUDIO"
    sc.display.shading.color_type = "MATERIAL"
    sc.display.shading.show_cavity = False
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
        objs = load(job["mesh"])
        for o in objs:
            if job.get("wire", True):
                add_wire(o)
            else:
                o.data.materials.append(mat("clay", (0.75, 0.75, 0.75)))
        lo, hi = Vector(job["frame"][0]), Vector(job["frame"][1])
        lo, hi = Vector((lo.x, -hi.z, lo.y)), Vector((hi.x, -lo.z, hi.y))  # glTF box -> Blender box
        centre, radius = (lo + hi) / 2, (hi - lo).length / 2
        cam_data = bpy.data.cameras.new("cam")
        cam_data.lens = 50
        cam = bpy.data.objects.new("cam", cam_data)
        sc.collection.objects.link(cam)
        sc.camera = cam
        dist = radius / math.sin(math.atan(18 / 50)) * 1.05
        for name, (az, el) in VIEWS.items():
            a, e = math.radians(az), math.radians(el)
            d = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
            cam.location = centre + d * dist
            cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
            sc.render.filepath = f"{job['out']}_{name}.png"
            bpy.ops.render.render(write_still=True)
        bpy.data.objects.remove(cam, do_unlink=True)


main()
