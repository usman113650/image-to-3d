# Image to 3D App — refinement plan (v2.1)

Status: draft 2, 2026-12-06 (your answers to §9 are in). v1 (`docs/PLAN.md`, M0–M10) is done and released. This plan covers your six new
requirements. Decisions are in §9; **[verify]** marks facts not yet checked on the PC.

---

## 1. The six requirements and what each one means in practice

| # | You asked for | What it means for the app | How we measure it |
|-|-|-|-|
| 1 | When the app gives an error, let the user continue where possible | A failed check becomes a **warning with a choice** (continue, retry another way, change a setting), not a stop. Every stage gets a fallback (§3). | Fault-injection test: force each stage to fail; the job still reaches Export |
| 2 | No dependence on external software like Blender | Replace every Blender call (UV, bake, LODs, tangents, FBX, re-import check) and Node (glTF validator) with Python libraries or our own code, shipped inside the app. Blender stays only as **our test tool**, never something the user installs. | `setup.ps1` installs no Blender or Node; full run works with both uninstalled (renamed) |
| 3 | Texturing must work with AI-generated images whose views disagree in shape and camera | Stop trusting that every image is a true photo of the same object from a known angle. Use **one hero image** as the truth for colour, and either fill the rest by *generating* it to match the mesh (Hunyuan3D-Paint) or by *warping* the other images onto the mesh before projecting them (§4). | New AI-image test set (R0): colour match to the hero image, ghosting/seam score, your visual rating |
| 4 | As fast as possible | Remove Blender start-ups, cap the slow stages, speed up UV packing and collision, overlap work (§5). | Seconds per stage on the PC, same table as M9 |
| 5 | Everything on the PC, no cloud | All threads run in a Remote Control session in `D:\Image to 3D App`. Code, tests, GPU runs and PRs from the PC. `CLAUDE.md` updated. | — |
| 6 | 100 % generation success, accuracy can drop to about 80 % | **Success** = every run ends with an exported asset that opens. **Accuracy** = the run also passes the quality bar (M10's bar plus a texture bar). Fallbacks trade quality for success; they never trade success. | Bulk set: success 100 % for every input; accuracy ≥ 80 % with 2–4 views (one image: no accuracy limit, you, 2026-12-06) |

Where we start (end of M10, PC): with 2–4 photos 22/25 bulk objects passed (88 %), with one photo 17/25
(68 %); a failed gate stops the job, so "success" today equals "accuracy". Mean time 233–264 s per asset.
Texturing assumes the input images are true photos from front/right/back/left, which AI images aren't.

## 2. What stays

Everything that already works keeps its numbers: the shape models (Hunyuan3D-2mv / 2mini), the stage
contract, the cache, the worker, the UI flow, the size/budget formulas, retopo (AutoRemesher), the UV
gates, collision (CoACD), the glTF writer, the installer. The regression table (`datasets/regression/`) is
still reported before and after every change, and no regression asset is deleted.

## 3. Requirement 1 + 6: never stop, always deliver

Each stage gets a **ladder**: the normal method first, then cheaper methods that always work. A gate that
fails no longer stops the job: the stage either climbs down the ladder by itself, or (where the choice is
the user's) shows the warning with buttons. The final asset carries a **quality report** listing every
fallback taken, so a lower-quality asset is never silent.

| Stage | Normal | Fallback(s) | Last resort (always works) |
|-|-|-|-|
| prepare (cut-out) | rembg u2net | threshold on the border colour | whole image, warn |
| generate | 2mv with 2–4 views | 2mini on the hero image; lower octree resolution; CPU-offloaded retry after an out-of-memory | the rough preview shape if it exists |
| scale | your size | size from the image's proportions | unit box size, warn |
| retopo | AutoRemesher, raised until p99 ≤ 0.75 % | best round so far; Instant Meshes-style field remesh **[verify]** | decimated triangles paired into quads (quad-dominant) |
| uv | own charts + packer | xatlas (MIT) | one chart per face group, box-projected |
| bake | normal + AO | AO only | flat normal map |
| texture | chosen in R2 (§4) | the next method down the texture ladder | average colour of the hero image's cut-out |
| ~~lods~~ | removed from the app in R5 (user, 2026-12-11) | | |
| ~~collision~~ | removed from the app in R5 (user, 2026-12-11) | | |
| export | .glb + .fbx + .obj, validated | the formats that wrote | .glb only |

Buttons the UI offers on a warning: **Continue anyway**, **Retry with …** (the next rung, named in plain
words), **Change setting** (e.g. size, polycount). Hard stops remain only where no asset can exist: no
readable image, or the user cancels.

## 4. Requirement 3: texturing that tolerates AI images

**Why the current method fails.** `materials` fits a camera to each image from its outline, then projects
all images onto the mesh and blends them. AI views of one object don't agree: proportions differ, details
move, angles aren't exactly 0/90/180/270°, lighting changes. Blending them gives doubled edges, smears and
seams. The shape model copes (it learns a consensus), the projection can't.

**Candidates for the R2 bake-off** (all local, academic-use licences):

| Key | Method | Uses | GPU / time on the GTX 1070 | Download |
|-|-|-|-|-|
| T1 | **Hero-only projection.** Fit the camera for the single best image only, project it, fill the unseen side by mirror (when the shape is symmetric) and nearest-colour fill | numpy, existing code | CPU, ~10–30 s | none |
| T2 | **Warped multi-view.** T1, plus each other image is first warped in 2D onto a render of the mesh from its view (outline + edge matching, thin-plate spline), so it fits the shape before it is projected; blended only where it agrees with the hero | numpy / OpenCV | CPU, ~30–60 s **[verify]** | none |
| T3 | **Hunyuan3D-Paint v2.0 turbo.** Takes the hero image and the mesh's normal/position renders, generates 6 consistent views of *this* mesh, which we back-project and fill. It never needs the other images to agree | PyTorch, fp32, loaded alone after the shape model is dropped | fits 8 GB in fp32 by our estimate (UNet 3.7 GB) **[verify]**; 1–3 min **[verify]** | about **6.7 GB** (only the files it needs) |
| T3+ | T3 plus Hunyuan's **de-light** model on the hero image first (removes baked light and shadows) | as T3 | +20–40 s **[verify]** | +4.3 GB |
| T4 (reserve) | SD 1.5 + depth ControlNet + IP-Adapter, view by view with inpainting (TEXTure-style) | PyTorch | fits; slower, less consistent | ~3 GB; only if T3 does not fit or fails |

Hunyuan's own texture code needs compiled CUDA rasterizer kernels; we use only its diffusion model and do
the rendering and back-projection with our own rasterizer (already in `raster.py`), so no CUDA toolkit or
compile is needed. Same licence as the shape models (Tencent community, academic use is fine).

**Expected outcome (not yet tested):** T3 gives the best-looking full texture from AI images; T2 is the best
no-download, fast option; T1 is the guaranteed floor. The default becomes a ladder T3 → T2 → T1 → flat
colour, chosen by the R2 numbers and your eye.

**PBR from the texture.** Roughness/metal stay presets per material, now with **per-region** presets
(regions from colour clusters on the texture), which fixes the hammer case (metal head, wooden handle).

## 5. Requirement 2 + 4: Blender-free and faster

**Replacing Blender** (each part its own PR, regression table before and after):

| Blender does today | Replacement | Licence | Note |
|-|-|-|-|
| UV: Smart UV charts + ABF++ flattening | Own chart cutting (kept) on **LSCM/ARAP from libigl** or **xatlas**' parameterizer; own packer (kept) | MPL-2 / MIT | xatlas also serves as the UV fallback |
| Bake: Cycles normal + AO | Ray casting with **Embree** (`embreex`, cp312 Windows wheels on PyPI **[verify]**) on the CPU, or a PyTorch CUDA ray caster | Apache-2 | normal map needs 1 ray per texel; AO 32–64 |
| Bake check renders | Our own rasterizer (`raster.py`) | — | |
| LODs: Decimate | **meshoptimizer** simplify with attribute weights (UV seams locked) | MIT | Python bindings **[verify]**; else fast-quadric with seams locked |
| MikkTSpace tangents | MikkTSpace (pymikktspace, or our own port of the reference C) | MIT / zlib | |
| FBX writing | **Our own FBX 7.4 binary writer** (format spec is public) | — | no maintained Python writer exists; checked by reading back with ufbx (MIT) and, in tests only, Blender |
| Re-import check | Read back with our own glTF reader and ufbx | MIT | Blender import stays in our test scripts only |
| glTF validator (Node) | Khronos' validator as a bundled native exe, else our own structural checks in the app and Node only in tests **[verify]** | Apache-2 | |

**AutoRemesher** is a separate program today too, but it is shipped and run by the app itself (53 MB in
`C:\i23d\tools`), not something the user installs. It stays (you, 2026-12-06).

**Speed** (current mean with photos, `docs/speed/final`): generate 88 s, UV 54 s, collision 35 s, retopo 28 s,
materials 20 s, bake 12 s, export 11 s, rest 8 s = 264 s.

| Change | Expected saving **[verify]** |
|-|-|
| No Blender processes (each costs start-up + scene build): UV, bake, LODs, tangents, export | 20–40 s |
| UV: faster flattening and packing (school chair 132 s is the worst case) | 30–40 s |
| Collision capped at ~15 s with the convex-hull fallback; run it in parallel with texturing | 20–30 s |
| Retopo: start nearer the final budget so fewer raise rounds are needed | 5–15 s |
| Generate: keep the model warm between runs; test octree 256 vs 380 for accuracy | 0–20 s |
| Overlap CPU stages (collision, LODs) with GPU texturing | 10–20 s |

**Target:** as fast as we can push it (you, 2026-12-06). There is no fixed limit: R5 keeps cutting the
slowest stage until no change saves more than a few seconds. Working goal ≤ 150 s mean with photos before
the generative texture, which follows (1–3 min expected for T3). The UI shows the untextured asset first,
then the texture when it lands, so it feels fast even while the texture runs.

## 6. How the work runs (requirement 5)

* All threads work in a Remote Control session on your PC in `D:\Image to 3D App`, on a branch, and open PRs
  from there. No cloud sessions. `CLAUDE.md` says so (updated in this PR).
* GPU-heavy runs only when you say the PC is free; they run below normal priority as in M9.
* Same rules as v1: one milestone per thread, one PR per change, you merge, regression table every time,
  images not just numbers, your approval before the next stage, ask before downloads over ~500 MB.

## 7. Milestones

| # | Milestone | Done when (gate) | Size |
|-|-|-|-|
| R0 | **AI-like test set + success harness.** Real AI images have no ground truth, so we make renders that copy AI images' inconsistencies (you, 2026-12-06), from the 10 regression objects and the 25 bulk objects, all with true meshes and textures. Per view: off-angle turn (±15°) and tilt, a different lens, a small non-rigid shape change (3–8 %: proportions, a moved handle, a thicker part), detail that appears in one view and not another, different light direction and colour, softer or sharper texture. Strength is set by eye against a few real AI image sets, which are used only for that, never scored. A bulk runner reports success and accuracy separately | Set frozen in `datasets/ai/`; sheet of the AI-like views next to real AI examples, you agree they look alike; baseline table + images (expected: textures fail) | 1 thread |
| R1 | **Never stop (req 1, 6).** Ladders of §3, gates → quality flags, "continue / retry / change" in the UI, quality report in the export | Fault injection on every stage: 100 % of jobs export; regression table unchanged when nothing fails; screenshots of the warning UI | 1–2 threads |
| R2 | **Texture bake-off (req 3).** T1, T2, T3 (+T3+) on the R0 set and the regression set | Side-by-side sheets (hero image, each method from 4 turns, UV texture), colour error to the hero image, ghosting score, seconds, peak VRAM; you pick the default ladder | 2 threads |
| R3 | **Texture integration.** The chosen ladder in the `materials` stage, per-region roughness/metal, de-light if chosen | AI set: no doubled edges on your review, colour error to the hero ≤ 0.05; regression set albedo error no worse than 0.067 mean | 1–2 threads |
| R4 | **Blender-free (req 2).** §5 replacements, one PR each: bake, LODs + tangents, UV, FBX + re-import, validator | Every format re-imports cleanly (checked with Blender in tests); regression numbers within noise of today (UV fill ≥ 0.55, bake err ≤ 3 %, 0 glTF errors); full run with Blender and Node renamed away | 2–3 threads |
| R5 | **Speed (req 4).** §5 speed list, measured stage by stage; LODs and collision removed (user, 2026-12-11) | Target from §5 met on the regression set; no stage slower; PC stays usable (M9 checks) | 1 thread |
| R6 | **Bulk test + release.** 25 bulk objects + R0 AI-like set, with 2–4 views and with one image; installer without Blender/Node | Success 100 % on every input; accuracy ≥ 80 % with 2–4 views (one image: reported, no limit); installer test on the PC | 1–2 threads |

Order rationale: R0 first so every later change is measured on AI images; R1 early because it changes how
every stage reports; R2 before R4 so the texture choice is made on the current, working pipeline; R4 after
it because the new texture path must also be Blender-free; speed last, when the stages are final.

## 8. Risks

* **T3 may not fit 8 GB in fp32**, or be too slow on Pascal. Mitigation: load parts one at a time, 512 px
  views, CPU offload of the image encoder; T2 is the no-download fallback and T4 the reserve.
* **Hero-only colour means invented backs.** Hidden sides are generated or mirrored, not "true". That is the
  accepted trade in requirement 6.
* **Our own FBX writer** is the riskiest replacement: engines read FBX loosely, so we test import in Blender
  (tests only) and, if you can, in one engine.
* **UV quality without Blender's ABF++.** LSCM/ARAP stretch differently; the UV gates catch it, xatlas is the
  fallback.
* **AI-like renders are not real AI images.** R0 tunes them by eye against real AI examples; R6 also runs a
  few real AI sets for your visual check (no score, since they have no ground truth).
* **Slow downloads** (~2 MB/s): T3 + T3+ are 11 GB, about 1.5 hours. Approved and started 2026-12-06.

## 9. Decisions (2026-12-06)

1. Blender and Node are removed from the app; AutoRemesher stays, shipped inside it.
2. Texture models: Hunyuan3D-Paint v2.0 turbo and the de-light model may be downloaded (11 GB, started).
3. Testing: AI-like renders with ground truth that copy AI images' inconsistencies; real AI images only to
   tune them and for a visual check.
4. Accuracy ≥ 80 % applies to 2–4 views only; one image has no limit (success must still be 100 %).
5. Speed: as fast as possible, no fixed limit; the untextured asset shows first.
