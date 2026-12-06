# CLAUDE.md

Rules for every Claude Code session working on this repo. The current plan is `docs/PLAN2.md` (refinement, milestones R0–R6; v1 was
`docs/PLAN.md`, done through M10); read it before starting a milestone.

## What this is
Images of an object → a production-ready asset (quads, real-size budget, clean UVs, baked maps, PBR),
exported as `.glb` / `.fbx` / `.obj`. Front half: a pretrained shape generator behind one
`generate(images, hints) → raw_mesh` interface. Back half: deterministic finishing (scale, repair,
retopo, UV, bake, materials, LODs, export). v1 used headless Blender for UV, bake, LODs and FBX; PLAN2 (R4)
removes it, so the app must not need Blender or Node. Blender stays a test tool only.

## Target machine (the only one that matters)
GTX 1070 8 GB (Pascal, sm_61), Ryzen 5 2600, 16 GB RAM, Windows 11.
* PyTorch must be a CUDA 12.6 build (cu126), the last line that supports Pascal; it ends at 2.14. Pin it.
* fp32 on GPU (Pascal fp16 is very slow). One model loaded at a time.
* No flash-attention or bf16-only code paths.
* Python env and model weights live on C: (SSD). Code, projects and outputs live on D: (HDD).
* All work runs on the user's PC in a Remote Control session (user, 2026-12-06): no cloud sessions.
  GPU-heavy runs only when the user says the PC is free.

## How we work
1. One milestone per thread, one PR per change. The user merges.
2. Every change that touches a stage reports the regression table (one row per asset in
   `datasets/regression/`, one number per stage) before and after. Never delete regression assets.
3. A fix must name the general failure it handles. No tuning to a single asset.
4. Show results as images (turntable, wireframe, UV layout, maps), not just numbers.
5. Show each stage's results and get the user's approval before moving to the next stage. Never run
   the whole pipeline to judge one stage.
6. Ask before any download over about 500 MB, and before deleting anything. Downloads can be slow.
7. No paid or online services in the app. Licences must allow at least academic use.
8. Docs stay short: one page per stage in `docs/stages/` (what, why, current number). History goes in
   commit messages.
9. Say plainly what is unverified.

## Layout (grows as milestones land)
* `docs/PLAN2.md`: the current plan and milestones (`docs/PLAN.md`: v1, done)
* `scripts/doctor.py`: machine check (stdlib only)
* `engine/`: Python pipeline (stages, cache, worker, CLI) from M3
* `ui/`: React + three.js web UI from M8
* `datasets/regression/`: frozen regression set from M1 (built by `scripts/regression/`)
