# Release notes

## 0.2.0 (2026-12-11), PLAN2 R0–R5

Compared with 0.1.0 (v1, M10). Numbers are from the commits and `docs/stages/`, on the GTX 1070 PC.

* **AI-like test set (R0).** `datasets/ai`: the 35 objects (10 regression + 25 bulk) re-rendered to copy AI
  images' faults (lighting, inconsistent views), one image and 4 views, with ground truth. Runs now report
  success (an asset exported) apart from accuracy.
* **Errors no longer stop the asset (R1).** Each stage has a ladder of fallbacks; a missed gate becomes a quality
  flag (`quality.md`, shown in the app) with a retry, and the asset still exports. Fault injection: 11 of 11
  jobs exported with every stage failing all but its last rung.
* **Texturing ladder (R2, R3).** One image: the image is projected and mirrored across the shape's symmetry
  planes, no de-lighting (colour error 0.163 → 0.128 on the AI set); the camera turn is searched all the way
  round. 2–4 images: projection with soft de-lighting. Optional HQ tier: Hunyuan3D-Paint v2.0 turbo (about
  1 min, 5 GB of the card). Colour parts with a material preset each (Parts panel).
* **No Blender or Node in the app (R4).** Own UV unwrap (libigl LSCM/SLIM) and packer, ray-cast bake,
  MikkTSpace tangents, FBX 7.4 writer and read-back check, Khronos glTF Validator as a native program (own
  checks if it is missing). The regression set ran end to end with both removed: 207 s mean per asset.
* **Speed (R5).** 6-object subset: 264 → 158 s per object (stages overlap, UV packer 2× faster, generate
  73 → 55 s, retopo 28 → 19 s). Collision and LODs were removed from the app (user): export writes one asset
  per format.
* **Installer.** Ships a prebuilt meshoptimizer wheel, so setup needs no C++ compiler. An update replaces the
  old engine files.

**Known limits.**
* One photo: shape and back are guessed. Accurate (within the bar) on 19 of 35 AI-like objects (R3); no limit is
  set for one image.
* Armchair (regression, 4 photos) misses the retopo shape gate: 1.55 % vs 1.5 %. It exports with a quality flag.
* Import into Unity, Unreal and Godot is untested (files are checked with Khronos, our readers, and in tests
  Blender and ufbx).
* `test_worker_ends_when_its_parent_dies` fails on main (since 2026-12-09): a worker can outlive a killed app.
* The bulk test (R6: 25 objects × inputs) was skipped for this release (user, 2026-12-11).
* The fresh-PC path of `setup.ps1` (all downloads) has not been run end to end.
