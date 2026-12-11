# Speed and a usable PC (M9)

**What.** A run on the GTX 1070 PC should be quick and must never make the PC hang. M9 measured where the time
and memory went (`scripts/speed/`), then fixed the general causes.

**Why the PC hung.** Loading the shape model held the fp16 checkpoint plus fp32 copies of every part (the
worker reached 22.5 GB private), so 16 GB of RAM ran out and Windows paged to the HDD (pagefile on D:). The
worker then kept that memory through every later stage. A worker orphaned by a killed app held 14.7 GB for
hours. Measured traces: `docs/speed/base/mem1..3`.

**What changed.**
* Lean model load (`generators/hunyuan.py`): weights memory-mapped and assigned in place on the meta device,
  kept in fp16 in RAM and cast to fp32 only on the GPU (exact; same mesh, byte for byte), no unused VAE.
* After generate the model is dropped unless 8 GB of RAM is still free (`stages/generate.py`).
* `resources.py`: worker and the programs it starts run below normal priority; numeric libraries
  use all but 4 hardware threads (`I23D_THREADS`, `I23D_PRIORITY`).
* The worker exits when its parent is gone. The app preloads the model when it opens and when images are added.
* Collision: lighter CoACD search (82 → 35 s mean, still 100 % covered). UV packer: one FFT of the grid per
  chart, threaded, coarser scale search. Camera fitting: Pillow's fill called directly.
* Generate page shows the shape as soon as it exists (about 1.5 min), so a wrong one can be cancelled.

**Current number** (PC, 2026-12-05, a fresh worker per asset, 2–4 photos, `docs/speed/final/`): **264 s mean**
per asset (164–366 s), was about 450 s; model load 12 s, was 52–107 s. Lowest free RAM 2.7 GB, slowest
desktop response 185 ms, no crashes. One photo: 179–446 s (before the last round). Regression: shape, scale,
retopo, bake, LOD and export numbers unchanged; UV fill 0.654 → 0.667.

**Open.** UV packing is the slowest finishing stage (school chair 132 s). Disk paging peaks during the model
read (~80 k pages/s for a few seconds) [unverified cause: the memory-mapped weight file]. No installer yet.

**R4, no Blender or Node** (PC, 2026-12-10, regression set, fresh cache, `out/r4/final/table.md`): uv 55.7 →
19.7 s mean, bake 17.6 → 9.4 s, lods 5.8 → 3.8 s, export 10.2 → 3.8 s (pre-R4 = each R4 PR's run with
Blender); the four stages together about 89 → 37 s per asset. Whole run 207 s mean (132–292 s).
Collision (30 s) and generate (86 s) are now the slowest stages.

**R5** (PC, 2026-12-11, 6-object subset: school chair, armchair, drill, bust + AI rocking chair, apple;
`scripts/r5/bench.sh`, tables in `out/r5/`). Baseline 264 s mean (generate 89, UV 78, collision 38, retopo 30,
materials 26). Stages overlap: each starts once its inputs are done; collision runs from the quads beside
UV/bake/texture/LODs: after-retopo time 140 → 119 s. UV packer: exact touch count summed directly when
small, the four turns' overlap FFTs in parallel threads (one 2-D FFT uses one core): UV 75 → 39 s mean
(rocking chair 337 → 154 s), same layouts; after-retopo 119 → 84 s. Generate: 4 steps and GPU-side weight
casts, model time 73 → 55 s, shape within seed noise. Retopo: meshoptimizer cuts the remesher's
input (was MeshLab, 8–21 s): 28 → 19 s. LODs and collision removed from the app (user, 2026-12-11): collision was the
slowest stage after retopo (38 s mean, apple 195 s).
