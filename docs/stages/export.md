# Stage: export

**What.** Writes the asset as generic files, in each format asked for (`--format glb,fbx,obj`):
`asset.<fmt>` (LOD0 with its PBR material), `asset_LOD1..3.<fmt>` ([lods](lods.md)), `asset_collision.<fmt>`
(convex pieces named `UCX_asset_NN`, [collision](collision.md)), and the textures as PNGs: basecolor, normal
(OpenGL, +Y up), orm (occlusion R, roughness G, metal B), and roughness, metallic, ao on their own.

* `.glb`: our own writer (`engine/i23d/gltf.py`), the baked triangles with the bake's normals and MikkTSpace
  tangents from Blender (so every viewer reads the normal map as baked), textures embedded.
* `.fbx`: written by Blender (`blender/fbx.py`), same triangles, normals as custom normals, textures embedded,
  -Z forward / Y up with unit scaling.
* `.obj` + `.mtl`: LOD0 as the editable quads, with normals; LODs as triangles; `map_Kd/Pr/Pm/Bump`.

Collapsed or folded-over triangles (a pair on the same three corners, seen on the drill) are dropped before
writing: they cover no surface, give zero normals, and importers delete them. In LOD1 and lower, a vertex
where decimation joined the two sides of a thin wall (a knife edge, seen on a tin can) gets a second copy, so
each side keeps a normal that faces its own way (M10; before, the can's LOD2/LOD3 failed the winding check).
Since R1 LOD0 and its quads get the same split: where the mesh folds, the bake's normal faces away from the
folded faces whatever the normal map says (AI-set binoculars on the quad-dominant fallback: 1 % of LOD0 failed
the winding check).

**Check.** Every `.glb` through the Khronos glTF Validator (vendored, needs Node.js): gate 0 errors. Every
file imported back into Blender with its default importer and compared with what was written: bounding box
(≤ 0.1 % of the diagonal), polygon count, corner normals (1st percentile dot ≥ 0.98), winding, UV area,
and a texture with the right colour space on Base Color, Roughness, Metallic and Normal. Gate: all files
pass. The review sheet renders the re-imported files: LOD0 per format, the LODs with edges, the collision.

**Current number** (2026-12-04, PC, Blender 4.5.10, 10 objects × 15 files): 0 validator errors and 0
warnings, all 150 files re-import, worst bounding-box offset 0.0 %, normal dot 1.0. Export takes about 10 s
per object.

**Limits.** Blender's OBJ importer reads the normal, roughness and metal maps as colour (an `.mtl` can't say
otherwise), so a `.obj` looks wrong in Blender until those nodes are set to Non-Color: a warning, not a
failure. Only Blender was tested as the importer; Unity, Unreal and Godot are not checked yet. LODs are
separate files; engines that want one file with LOD groups need a combined export (not built).

**Fallbacks (R1).** If the stage fails it runs again on its next rung: .glb and .obj without Blender: no .fbx, tangents left to the engine (MikkTSpace, as the bake used), files read back with trimesh, validator only if Node.js is there. A missed gate no longer stops the job; it becomes a quality flag in `quality.md`, with the next rung offered as a retry.
