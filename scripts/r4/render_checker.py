"""Blender script (test tool): render a UV'd OBJ with a checker texture, 3/4 front, for the R4 UV comparison.

  blender -b --factory-startup --python scripts/r4/render_checker.py -- jobs.json

jobs.json: [{"obj": uv.obj (glTF axes), "tex": checker.png, "out": prefix}] -> <prefix>_front.png
"""
import json
import math
import sys

import bpy
from mathutils import Matrix, Vector

RES = 640
Y2Z = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))


def main():
    jobs = json.load(open(sys.argv[sys.argv.index("--") + 1]))
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.display.shading.light = "STUDIO"
    sc.display.shading.color_type = "TEXTURE"
    sc.render.resolution_x = sc.render.resolution_y = RES
    sc.world = bpy.data.worlds.new("w")
    sc.world.color = (1, 1, 1)
    sc.view_settings.view_transform = "Standard"
    for job in jobs:
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o, do_unlink=True)
        bpy.ops.wm.obj_import(filepath=job["obj"], forward_axis="Y", up_axis="Z")
        objs = [o for o in bpy.data.objects if o.type == "MESH"]
        mat = bpy.data.materials.new("chk")
        mat.use_nodes = True
        tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(job["tex"], check_existing=True)
        tex.interpolation = "Closest"
        bsdf = mat.node_tree.nodes["Principled BSDF"]
        mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        lo, hi = Vector((1e9,) * 3), Vector((-1e9,) * 3)
        for o in objs:
            o.data.materials.clear()
            o.data.materials.append(mat)
            o.data.transform(Y2Z)
            for v in o.data.vertices:
                lo = Vector(map(min, lo, v.co))
                hi = Vector(map(max, hi, v.co))
        centre, radius = (lo + hi) / 2, (hi - lo).length / 2
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        sc.collection.objects.link(cam)
        sc.camera = cam
        dist = radius / math.sin(math.atan(18 / 50)) * 1.05
        a, e = math.radians(35.0), math.radians(20.0)
        d = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
        cam.location = centre + d * dist
        cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = f"{job['out']}_front.png"
        bpy.ops.render.render(write_still=True)


main()
