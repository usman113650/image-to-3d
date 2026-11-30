"""Blender script: QuadriFlow remesh of one OBJ, coordinates kept as they are.

  blender -b --factory-startup --python scripts/retopo/blender_quadriflow.py -- in.obj out.obj target_faces
"""
import sys
import time

import bmesh
import bpy
from mathutils import Vector

src, dst, target = sys.argv[sys.argv.index("--") + 1:][:3]
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
# forward Y / up Z is Blender's own frame, so the importer leaves the coordinates alone
bpy.ops.wm.obj_import(filepath=src, forward_axis="Y", up_axis="Z")
obj = [o for o in bpy.context.scene.objects if o.type == "MESH"][0]
bpy.context.view_layer.objects.active = obj
obj.select_set(True)
# Blender's pre-check (mesh_is_manifold_consistent) also rejects any edge whose ends are within an absolute 1e-4
# on every axis, with the same "needs to be manifold" message. Fine marching-cubes meshes always have such
# slivers, so weld coincident vertices, scale up until the shortest edge is 1e-3, and scale back afterwards.
# QuadriFlow's face-count mode doesn't depend on scale, so this only gets the mesh past the check.
bm = bmesh.new()
bm.from_mesh(obj.data)
lo = Vector((min(v.co[i] for v in bm.verts) for i in range(3)))
hi = Vector((max(v.co[i] for v in bm.verts) for i in range(3)))
bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6 * (hi - lo).length)
shortest = min(e.calc_length() for e in bm.edges)
up = max(1.0, 1e-3 / max(shortest, 1e-12))
bmesh.ops.scale(bm, vec=(up, up, up), verts=bm.verts)
bm.to_mesh(obj.data)
bm.free()
print(f"quadriflow prep: shortest edge {shortest:.2e}, scaled x{up:.3g} for the check", flush=True)
t = time.perf_counter()
res = bpy.ops.object.quadriflow_remesh(use_mesh_symmetry=False, use_preserve_sharp=False,
                                       use_preserve_boundary=False, preserve_attributes=False,
                                       smooth_normals=False, mode="FACES", target_faces=int(target), seed=0)
print(f"quadriflow: {res} in {time.perf_counter() - t:.1f} s, {len(obj.data.polygons)} faces", flush=True)
if "FINISHED" not in res or len(obj.data.polygons) == 0:
    sys.exit(2)
obj = bpy.context.view_layer.objects.active
for v in obj.data.vertices:
    v.co /= up
bpy.ops.wm.obj_export(filepath=dst, export_selected_objects=True, forward_axis="Y", up_axis="Z",
                      export_uv=False, export_normals=False, export_materials=False,
                      export_triangulated_mesh=False, apply_modifiers=True)
