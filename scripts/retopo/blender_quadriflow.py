"""Blender script: QuadriFlow remesh of one OBJ, coordinates kept as they are.

  blender -b --factory-startup --python scripts/retopo/blender_quadriflow.py -- in.obj out.obj target_faces
"""
import sys
import time

import bpy

src, dst, target = sys.argv[sys.argv.index("--") + 1:][:3]
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
# forward Y / up Z is Blender's own frame, so the importer leaves the coordinates alone
bpy.ops.wm.obj_import(filepath=src, forward_axis="Y", up_axis="Z")
obj = [o for o in bpy.context.scene.objects if o.type == "MESH"][0]
bpy.context.view_layer.objects.active = obj
obj.select_set(True)
t = time.perf_counter()
res = bpy.ops.object.quadriflow_remesh(use_mesh_symmetry=False, use_preserve_sharp=False,
                                       use_preserve_boundary=False, preserve_attributes=False,
                                       smooth_normals=False, mode="FACES", target_faces=int(target), seed=0)
print(f"quadriflow: {res} in {time.perf_counter() - t:.1f} s, {len(obj.data.polygons)} faces", flush=True)
if "FINISHED" not in res or len(obj.data.polygons) == 0:
    sys.exit(2)
bpy.ops.wm.obj_export(filepath=dst, export_selected_objects=True, forward_axis="Y", up_axis="Z",
                      export_uv=False, export_normals=False, export_materials=False,
                      export_triangulated_mesh=False, apply_modifiers=True)
