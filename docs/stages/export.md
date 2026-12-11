# Stage: export

**What.** Writes the asset as generic files, in each format asked for (`--format glb,fbx,obj`):
`asset.<fmt>` (LOD0 with its PBR material), `asset_LOD1..3.<fmt>` ([lods](lods.md)), `asset_collision.<fmt>`
(convex pieces named `UCX_asset_NN`, [collision](collision.md)), and the textures as PNGs: basecolor, normal
(OpenGL, +Y up), orm (occlusion R, roughness G, metal B), and roughness, metallic, ao on their own.

* `.glb`: our own writer (`engine/i23d/gltf.py`), the baked triangles with the bake's normals and MikkTSpace
  tangents (`mikk.py`, the code the bake used, so every viewer reads the normal map as baked), textures embedded.
* `.fbx`: our FBX 7.4 binary writer (`engine/i23d/fbx.py`, R4; before, Blender wrote it), same triangles,
  normals per corner, the same MikkTSpace tangents and binormals as the `.glb`, base colour, roughness, metal
  and normal map embedded and linked to the material's Phong slots the way Blender's exporter does
  (DiffuseColor, ShininessExponent, ReflectionFactor, NormalMap). Axes and units as `.glb`: Y up, front +Z,
  1 unit = 1 m, said in the file's GlobalSettings, so no object carries a rotation.
* `.obj` + `.mtl`: LOD0 as the editable quads, with normals; LODs as triangles; `map_Kd/Pr/Pm/Bump`.

Collapsed or folded-over triangles (a pair on the same three corners, seen on the drill) are dropped before
writing: they cover no surface, give zero normals, and importers delete them. In LOD1 and lower, a vertex
where decimation joined the two sides of a thin wall (a knife edge, seen on a tin can) gets a second copy, so
each side keeps a normal that faces its own way (M10; before, the can's LOD2/LOD3 failed the winding check).
Since R1 LOD0 and its quads get the same split: where the mesh folds, the bake's normal faces away from the
folded faces whatever the normal map says (AI-set binoculars on the quad-dominant fallback: 1 % of LOD0 failed
the winding check). Since R4 (v17) the split repeats until every corner agrees with its face, and a corner still
left after 8 rounds gets a vertex of its own: one round could leave 0.6–1.2 % of LOD1–3 wrong where meshoptimizer
folds a layer over another (AI-set lantern, megaphone, blowtorch, binoculars).

**Check.** Every `.glb` through the Khronos glTF Validator's native Windows build (`gltf_validator.exe`,
Apache-2.0, 5.5 MB, downloaded by `setup.ps1` to `C:\i23d\tools\gltf_validator`; `engine/i23d/gltfcheck.py`;
R4, before it ran under Node.js). Gate: 0 errors. If the program is missing or fails, the stage says so
(`validator_own`) and uses our own checks instead (`engine/i23d/glbcheck.py`, also the fallback rung):
container, references, buffer and accessor bounds, formats, min/max, finite floats, unit normals and tangents,
tangent w = ±1, index range, texture coordinate sets, material ranges, image types, node transforms and loops,
with the Khronos issue codes. They are a subset of Khronos' checks; the tests run all three (native, Node,
ours) on our files and on 22 kinds of deliberately broken file and require the same error codes. Every file read back with our own readers (`engine/i23d/readback.py`: `.fbx` through `fbx.py`'s parser,
`.glb`, `.obj` + `.mtl`) and compared with what was written: bounding box (≤ 0.1 % of the diagonal), polygon
count, corner normals and tangents (1st percentile dot ≥ 0.98, same bitangent sign), winding, UV area, and a
texture on Base Color, Roughness, Metallic and Normal in the colour space the format gives it. Gate: all files
pass. The review sheet renders the files as read back (`raybake.render`, textured with the normal map): LOD0
per format, the LODs with edges, the collision. No Blender or Node.js: they are used only in tests and
`scripts/r4/` (Blender and ufbx import every `.fbx`; Node runs the Khronos validator) as independent checks.

**Current number** (2026-12-10, PC, 10 objects × 15 files): all 150 files read back as written (offset 0 %,
normal and tangent p1 dot 1.0, 0 validator errors and warnings); Blender's importer and ufbx read all 50 `.fbx` with the same polygon and vertex
counts and the same 4 texture slots as Blender's own writer. Stage time 102 s → 37 s for the 10 objects (the
read-back check 53 s → 5 s); `.fbx` files are 1–18 % larger, collision files 25–33 % smaller. The 50 `.glb`: same error codes from
the native validator, Node's and ours on all 50 and on 220 broken files (10 objects × 22 breaks, all caught by
each); checking them takes 0.6 s native, 0.1 s ours, 1.7 s with Node.

R4 acceptance (2026-12-10, `out/r4/final/`, Blender and Node made unreachable to the app): regression set
10/10, AI-like set 35/35 with 4 views and 35/35 with one image exported and read back, 0 glTF errors.

**Limits.** The roughness and metal maps ride on Phong slots (ShininessExponent, ReflectionFactor) as Blender's
FBX exporter does; Blender reads them back as roughness and metal, other apps may not (FBX has no PBR slots
every app agrees on: use the `.glb` for PBR). An `.mtl` can't say a map is data, so some importers (Blender's
OBJ importer) read the normal, roughness and metal maps as colour. Only Blender and ufbx were tested as
importers; Unity, Unreal and Godot (Autodesk's FBX SDK) are not checked yet. LODs are separate files; engines
that want one file with LOD groups need a combined export (not built).

**Fallbacks (R1).** If the stage fails it runs again on its next rung: .glb and .obj only (no .fbx), files read back with trimesh. A missed gate no longer stops the job; it becomes a quality flag in `quality.md`, with the next rung offered as a retry.
