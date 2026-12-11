# Handoff (2026-11-30)

Start here in a new session. Read `CLAUDE.md` (rules) and `docs/PLAN.md` (plan) first; this page only says
where things stand and where they live.

## Where the milestones are

| # | State |
|-|-|
| M0 setup | Done (PR 1). `scripts/doctor.py` checks the machine. |
| M1 regression set | Done (PR 2). 10 CC0 objects in `datasets/regression/` with GT meshes and inputs A–D. Never delete or re-render. |
| M2 generator bake-off | Done (PRs 3, 4). 80/80 runs scored. Default: Hunyuan3D-2mv + 2–4 photos; one-image fallback Hunyuan3D-2mini. See `docs/stages/generate.md`. |
| M3 engine skeleton | Done (PR 5). `engine/i23d/`: stage contract, cache, worker, `i23d run` CLI, stages ingest → prepare → generate → scale → export. See `docs/engine.md`. Gate passed on the PC on 2026-11-30: `i23d run` with hy-mv exported the vase to `.glb`, and all 20 regression runs (B and A) were ok. Renders and tables are in `D:\i23d_out\m3\`; the meshes are in `D:\i23d_out\runs\regression_<asset>_<method>\asset.glb`. |
| M4 retopo | Step 1 (remesher comparison) done on the PC 2026-12-01, `scripts/retopo/`, results in `docs/stages/retopo.md`. The user picked AutoRemesher; step 2 put it in the engine as the `retopo` stage (real-size budget, raised until p99 ≤ 0.75 %). All 10 regression assets pass, mean p99 0.33 %. The user checked the quads in Blender ("looks good for now") and changed the gate to p99 ≤ 0.75 % on 2026-12-04. Next: M5 (UV + bake). |
| M5 UV + bake | Built 2026-12-04 (branch claude/project-thread-yzt1bk): `uv` stage (own chart cutting on Blender ABF, own packer, texture size from px/m) and `bake` stage (Cycles normal + AO on the GPU, render check). All 10 pass on the PC: 0 flips/overlaps, stretch ≤ 1.024, fill 0.59–0.74 (mean 0.65), shading error 1.15 % mean (2.0 % without the map). The user set the fill gate to 0.55 on 2026-12-04 (was 0.70). Waits on merging PR 8. See `docs/stages/uv.md`, `docs/stages/bake.md`. |
| M6–M7 | Done (PRs 9, 10): materials, then export with LODs, collision and the glTF validator (LODs and collision removed in R5). See `docs/stages/`. |
| M8 app UI | Part 1 built 2026-12-04 (branch claude/project-thread-t1s42f): `i23d app` = local server (`engine/i23d/server.py`) + React/three.js UI (`ui/`), the whole guided flow. See `docs/app.md`. |

## M2: what is ready and what is next

Harness in `scripts/bakeoff/`:

| File | What it does |
|-|-|
| `download.py` | Fetches only the safetensors the bake-off needs to `C:\i23d\models\<org>\<repo>`, with retry/resume |
| `common.py` | Asset list, input prep (crop + centre on a square; masks from the render for C/D, rembg u2net for photos A/B, cached in `D:\i23d_out\bakeoff\_prepared`) |
| `run.py <model>` | One model per process, fp32, seed 0, parks idle sub-networks in RAM so it fits 8 GB. Writes `mesh.glb` + `run.json` (seconds, peak VRAM) per asset/method |
| `score.py` | Aligns the generated mesh to GT (24 axis rotations × 24 yaw steps, bbox scale, then similarity ICP) and reports Chamfer (% of GT diagonal) and F-score at 1 % / 2 % |
| `render_views.py` | Blender Workbench, grey clay, front-3/4 and back-3/4 views framed on the GT |
| `report.py` | Scores everything, renders aligned views, writes `results.json` and one comparison sheet per asset |
| `requirements.lock.txt` | Exact packages in the venv when this was written |

Model adapters in `run.py` and which inputs each gets:

| Key | Model | Inputs | Notes |
|-|-|-|-|
| `hy-mini` | Hunyuan3D-2mini turbo, 5 steps, FlashVDM | A, C | |
| `hy-mv` | Hunyuan3D-2mv turbo, 5 steps | B, D | Hunyuan's "left" view = our `01_right` file (object faces image-left). Swap test inconclusive (<7%, mixed); kept |
| `triposg` | TripoSG, 50 steps | A, C | Uses its marching-cubes decoder, so the `diso` CUDA kernels aren't needed |
| `sf3d` | Stable Fast 3D | A, C | Shape only: stops at its marching-tetrahedra mesh, before UV unwrap and texture bake, so its compiled extensions are stubbed. fp32, no bf16. DINOv2 built from config (weights are in SF3D's file), so no extra 1.2 GB download |

Verified so far: the scorer recovers a known rotation + scale exactly on GT copies; renders work; background
removal on A/B looks clean on all 10 objects. All four adapters run within 6.2 GB. Working pins: transformers 4.57.6, diffusers 0.35.2, huggingface_hub 0.36.2 (transformers 5 breaks Hunyuan's DINOv2 keys).

Next after M3: M4 (retopo) per `docs/PLAN.md`.

Known limits to say when reporting: inputs are renders, not real photos; GT meshes lack normal-map detail; the
apple is nearly a sphere, so it separates models poorly (a plain sphere scores 1.3 % Chamfer on it).

Deliberately left out (say why if asked): TRELLIS v1 (sparse-conv kernels unlikely to build on Pascal/Windows),
SPAR3D (7.3 GB, overlaps SF3D), the AI-made multi-view for method D (5.6 GB view model; only worth it if the
ideal rendered D beats C).

## Where things live on the PC

| What | Path |
|-|-|
| Repo | `D:\Image to 3D App` (GitHub `usman113650/image-to-3d`) |
| Python venv (3.12, PyTorch 2.14.1 cu126, pinned) | `C:\i23d\venv`; install with `uv pip install -c C:\i23d\constraints.txt ...` so torch never changes |
| Model weights (~21.6 GB) | `C:\i23d\models\` (tencent/Hunyuan3D-2mini, tencent/Hunyuan3D-2mv, tencent/Hunyuan3D-2 turbo VAE, VAST-AI/TripoSG, stabilityai/stable-fast-3d) |
| rembg u2net | `C:\Users\usman\.rembg\models\u2net\` |
| Model code (not in repo) | `C:\i23d\third_party\` Hunyuan3D-2 @ f8db630, TripoSG @ fc5c409, stable-fast-3d @ ff21fc4 |
| Bake-off outputs (not committed) | `D:\i23d_out\bakeoff\` |
| Engine (editable, `--no-deps`) | `uv pip install --python C:\i23d\venv\Scripts\python.exe -c C:\i23d\constraints.txt --no-deps -e engine`; runs in `D:\i23d_out\runs\`, cache in `D:\i23d_out\cache\` |
| Blender | `C:\Program Files\Blender Foundation\Blender 4.5\blender.exe` |
| Remeshers (M4) | `C:\i23d\tools\`: instant-meshes, qremeshify (QuadWild Bi-MDF DLLs), autoremesher 1.2, quadwild-bimdf v0.0.2; zips in `_downloads\`. Running them needs the allow rules for `python.exe scripts/retopo/run.py` in `C:\Users\usman\.claude\settings.json` (added by the user 2026-12-01) |
| Retopo outputs (not committed) | `D:\i23d_out\retopo\` |

Hugging Face: the user is logged in on the PC (needed for gated Stable Fast 3D). `hf.exe` fails in an
Administrator PowerShell; use `C:\i23d\venv\Scripts\python.exe -m huggingface_hub.cli.hf ...` from a normal one.
Never ask for tokens in chat. Downloads run at about 2 MB/s.

## How the user wants to work

* Cloud sessions for code; the PC only for GPU / Blender work, and only when the user says it is free.
* No paid or online services. Academic-use licences are fine.
* Ask before any download over about 500 MB and before deleting anything.
* One milestone per thread, one PR per change, the user merges. Show results as images. Get approval for each
  stage before moving on.
* `PLAN.md` in the repo root is an old untracked draft; `docs/PLAN.md` is the real plan.
