# Image to 3D App — v2 execution plan

Status: draft 2, 2026-11-30 (updated with your hardware and answers). Nothing is built yet. Items marked **[decide]** need your answer;
items marked **[verify]** are facts I have not yet checked on your machine.

---

## 1. What we are building

A Windows desktop app: drop in 1 to 4 images of an object (photos or AI-generated), state its real
size in plain words ("about 90 cm tall"), and get a production-ready asset:

| Requirement | How v2 meets it | How we measure it |
|-|-|-|
| Editable quad topology | Quad remesh of the generated high-poly, with edge loops on creases | % quads, % irregular vertices, Hausdorff to high-poly |
| Polycount / texel density from real size | MeshSmith's budget formulas (kept) | Quads and px/m vs. target |
| Clean UVs | Seams on hard edges + hidden sides, packed | Overlaps, flips, coverage, density spread |
| Baked maps | High-poly → low-poly bake (normal, AO, curvature, etc.) | Bake error vs. high-poly render |
| PBR textures | From the generator's PBR output, cleaned and re-baked | Colour error vs. input image |
| Few images | 1 image is the default; extra views only improve it | Quality vs. number of inputs |
| Fast, smooth | Everything runs on your GPU; UI never blocks | Seconds per stage, total time |

## 1b. Your machine (measured 2026-11-30) and what it means

| Part | Value | Consequence |
|-|-|-|
| GPU | GTX 1070, 8 GB VRAM, Pascal (sm_61), driver 582.66 | Rules out TRELLIS.2, Pixal3D and Hunyuan 2.1 texturing (16–24 GB). Pascal runs fp16 very slowly, so models run in fp32, which doubles memory. PyTorch's last Pascal wheels are the CUDA 12.6 builds, which stop at PyTorch 2.14, so we pin that version. |
| CPU | Ryzen 5 2600, 6 cores / 12 threads | Fine for the geometry stages |
| RAM | 16 GB | CPU offload of big models is tight. One model loaded at a time. |
| C: | 180 GB SSD, 72 GB free | Python env and model weights go here, because they load much faster from it |
| D: | 1 TB HDD, 673 GB free | Code, projects, datasets and outputs |
| Installed | git, VS Build Tools 2022 | Missing: Python, Blender, Node, gh, CUDA toolkit. We install Python with uv, plus Blender and Node. PyTorch wheels bring their own CUDA, so no toolkit is needed unless a model needs compiled kernels. |

The **single biggest upgrade** for this project would be a GPU with 16–24 GB (for example a used RTX 3090).
The plan does not depend on one, but the generator interface is built so a bigger GPU just unlocks the
larger models.

## 2. The key change from MeshSmith

MeshSmith tried to *reconstruct* shape from silhouettes of inconsistent drawings, and half its code
repaired bad input. Since ML is now allowed, v2 splits the problem in two:

1. **Front half: generate the shape with a pretrained image-to-3D model.** These models already solve
   "what does the hidden side look like", hollows, crossings and thin parts, which is exactly where
   MeshSmith got stuck.
2. **Back half: turn that raw mesh into a production asset, deterministically.** Generated meshes are
   dense triangle soup with baked-in lighting and no usable UVs. This is where MeshSmith was already
   strong (budget, UVs, bake, materials, export), and where the real product value is.

The app is therefore an **asset finisher wrapped around a swappable generator**, not a new 3D
reconstruction method.

## 3. Technology choices (recommended)

### 3.1 Shape generator (local, free, fits 8 GB, swappable behind one interface)

On your GPU the model only has to produce the **shape**. Textures come from the input images and the
back half (§3.2), which is also where MeshSmith was already good.

| Candidate | Inputs | Output | License | Fit on GTX 1070 |
|-|-|-|-|-|
| **Hunyuan3D-2mini** (+ turbo / FlashVDM decoding) | 1 image | Shape | Tencent Community (fine for academic use in Pakistan) | Shape needs about 5–6 GB, the best fit **[verify]** |
| **Hunyuan3D-2mv / 2mv-turbo** | 2–4 views (front, back, left, right) | Shape | Tencent Community | Same size class, and the multi-image path **[verify]** |
| **TripoSG** (VAST, 1.5B) | 1 image | Shape, sharp detail | MIT | Borderline on 8 GB in fp32 **[verify]** |
| **Stable Fast 3D / SPAR3D** (Stability) | 1 image | Shape + UVs + albedo, in seconds | Stability Community (free under $1M revenue) | Fits, fast, lower detail. A good "quick preview" mode |
| TRELLIS v1 (low-VRAM community builds) | 1 image | Shape + colour | MIT | Possible, with offload **[verify]** |
| TRELLIS.2, Pixal3D, Hunyuan 2.1 texture | | | | Out of reach on 8 GB, kept in the interface for a future GPU |

The generator sits behind one `generate(images, hints) → raw_mesh` interface, so we can swap or
compare models with a single setting. M2 picks the default by measurements on the regression set.
No paid or online services: everything runs locally after a one-time weight download.

**Textures:** MeshSmith's colour projection is reused to project the input images onto the mesh, with
view weights, exposure levelling and fill for unseen areas. It is then baked through the UVs. PBR comes
from material regions plus the CC0 library (roughness, metallic, detail normals), and the generator only
supplies the shape. If an input image is AI-made, light it flat with no shadows, so there is less baked
lighting to remove.

### 3.1b Which input method is best (tested, not assumed)

You asked me to find this out, so it is part of the M2 bake-off. Each regression object gets run with:

| Method | What you provide |
|-|-|
| A. One photo | A single 3/4 view photo on a plain background |
| B. Few photos | 2–4 photos (front, back, sides) |
| C. AI hero image | One clean, flat-lit 3/4 view made from a photo or a text prompt in a free image generator |
| D. AI multi-view | C plus front, back and side views drawn from it (MeshSmith's hero → views method) for 2mv |

We score shape error (against ground truth where we have it), texture error, time and your effort, then
make the winner the app's default flow and keep the others as options. My expectation, **not yet
tested**: B or D will give the best shape, and C will be the best one-image option, because these models
are trained on clean, centred, evenly lit renders.

### 3.2 Back half (deterministic)

* **Blender (headless, `blender -b --python`) as the geometry/bake engine.** Blender is not installed yet; we install the
  current LTS. It gives us, for free and well tested: UV unwrapping and
  packing, Cycles GPU baking (CUDA works on Pascal), quad remesh add-ons, decimation, and glTF/FBX/OBJ export. This replaces most of
  MeshSmith's hand-written UV/bake code and is much faster on GPU. Run as a separate process, so its
  GPL licence does not affect the app.
* **Quad retopology:** candidates to benchmark on the regression set, pick by numbers:
  QuadWild / QRemeshify (Blender add-on), AutoRemesher (open source, MIT since Jul 2026 **[verify]**),
  Instant Meshes, and MeshSmith's field remesher as the reference. No paid tools.
* **Keep from MeshSmith** (port the ideas, not the code): stage contract, content-hashed cache, worker
  process, warnings with fixes, guided UI with Advanced toggle, size/budget formulas, UV gates, LODs
  sharing vertices, engine profiles, double glTF validation, safe export, CC0 material library.
* **Delete** all silhouette-hull, panel-cutting and sheet-registration code paths. Reference sheets become
  optional extra inputs, not the core.

### 3.3 App shell

**Python engine + web UI** (approved).
* Engine: Python 3.12, PyTorch (CUDA), FastAPI on localhost, one job worker process.
* UI: React + three.js viewport (PBR preview, wireframe, UV checker, texel density view).
* Shell: Tauri (small, fast) once the UI is stable; during development it runs in a browser.
* Decided: a web-style UI is fine (you, 2026-11-30).
* Why: modern look with less effort, and **Claude can verify every screen itself** with Playwright
  screenshots, which made PySide6 hard to check in MeshSmith.
* Alternative: keep PySide6 (known, one language, but dated UI and harder for Claude to verify).

## 4. Pipeline (v2 stages)

```
ingest → clean (bg removal, de-light) → generate (raw mesh + PBR)
      → scale (real size) → repair (manifold, fill, thin parts)
      → retopo (quads to budget) → uv → bake (normal, AO, colour, ORM)
      → material cleanup (de-light, optional library detail) → lods + collision → export
```

Each stage: `id, version, Params, run(ctx) → outputs, metrics, warnings(+fixes), preview`, cached by hash.
Every stage has a **gate** (thresholds it must pass) and reports one-line metrics.

## 5. How Claude builds it (the "Claude-centric" part)

### 5.1 Where the work runs
* The cloud sessions Claude normally runs in have **no GPU**. So:
  * **Planning, code, unit tests, docs, CPU stages:** a cloud thread working on a GitHub repo, with PRs.
  * **GPU work (models, bakes, benchmarks, UI screenshots):** a Remote Control session on your PC,
    started from the thread, which runs scripts and sends back metrics and images.
* One repo on GitHub. My sessions can't create GitHub repos, so you create an empty private repo (suggested name `image-to-3d`) and I attach it. `D:\Image to 3D App` becomes the local clone, holding the code and this plan.

### 5.2 Ground rules for every Claude session (go into `CLAUDE.md`)
1. One milestone per thread; one PR per stage change; you merge.
2. Every change reports the **regression table** (one row per asset, one number per stage) before and
   after. No change lands that makes another asset worse without saying so.
3. A fix must name the general failure it handles. No per-asset tuning.
4. Show results as images (turntable, wireframe, UV layout, maps), not just numbers.
5. Ask before downloads over ~500 MB (model weights) and before deleting anything.
6. Docs stay short: one page per stage (what, why, current number). History lives in commits.
7. Say plainly what is unverified.

### 5.3 What you do vs. what Claude does

| You | Claude |
|-|-|
| Answer the [decide] items | Draft designs, write code, tests, PRs |
| Provide/approve the regression images | Run benchmarks, report tables + images |
| Approve each stage's results before moving on | Propose the next step with a recommendation |
| Merge PRs, approve big downloads | Keep CLAUDE.md, stage docs and project memory current |
| Judge "is this artist-editable?" in Blender | Measure everything that can be measured |

## 6. Milestones and gates

| # | Milestone | Done when (gate) | Rough size |
|-|-|-|-|
| M0 | **Setup.** Repo, CLAUDE.md, uv + Python 3.12, PyTorch pinned to the CUDA 12.6 build, Blender LTS, Node, env and weights on C: | `doctor` script prints GPU/VRAM/driver/Blender and runs a tiny CUDA test | 1 thread |
| M1 | **Regression set.** 8–10 objects across classes (hard-surface prop, round/lathe, organic, thin parts, container, symmetric/asymmetric), each with 1–4 input images, real size, and where possible a ground-truth mesh (synthetic renders of known models) | Set frozen in `datasets/regression/`, never deleted (10 CC0 Poly Haven objects with GT meshes; the old MeshSmith cart is deliberately left out, 2026-11-30) | 1 thread |
| M2 | **Generator + input bake-off.** Run the §3.1 candidates with input methods A–D on the set; time, peak VRAM, Chamfer to GT, visual sheet | You pick the default generator and input flow from a side-by-side page | 2 threads |
| M3 | **Engine skeleton.** Stage contract, cache, worker, CLI `i23d run <images> --size "90 cm"` end to end with trivial stages | Raw generated mesh exported to `.glb` from the CLI | 1 thread |
| M4 | **Retopo.** Benchmark quad remeshers; pick; integrate with budget from real size | ≥ 98 % quads, irregular vertices ≤ 10 %, 99th-percentile distance to the high-poly ≤ 0.75 % of the diagonal (was Hausdorff ≤ 0.5 %, changed with you 2026-12-04), on all assets; you approve in Blender | 2 threads |
| M5 | **UV + bake.** Blender unwrap/pack, Cycles GPU bake of normal/AO/colour/ORM from high-poly | 0 overlaps/flips, coverage ≥ 0.55 (was 0.70, changed with you 2026-12-04), texel density ≥ target, shading error ≤ 3 % and no worse with the map | 1–2 threads |
| M6 | **Materials.** Project the input photos onto the UVs (cameras fitted from outlines), de-light, roughness/metal from presets; optional CC0 library detail not built yet | Colour error vs. input ≤ 0.05 (re-rendered from each photo's camera); you approve looks | 1–2 threads |
| M7 | **Export.** `.glb`, `.fbx`, `.obj` (+ textures), LODs, collision, glTF validation; generic files for any engine or DCC | 0 validator errors; every format re-imports cleanly in Blender with correct scale, normals and materials (met on all 10, 2026-12-04; .obj maps need Non-Color in Blender) | 1 thread |
| M8 | **App UI.** Guided flow: Images → Size & target → Generate → Review (topology/UV/maps) → Export, with Advanced | Playwright screenshots of every step; you do a first real-use test | 2–3 threads |
| M9 | **Speed + polish.** Profiling, model warm-start, caching, installer | Total time target met; first guess for a GTX 1070 is ≤ 10 min per asset, with a quick-preview mode under 1 min **[set after M2]** | 1 thread |
| M10 | **Bulk test + release.** Run 20+ new objects, fix general failures only | Agreed pass rate | 1–2 threads |

Order rationale: the generator choice (M2) and the regression set (M1) come before any app code,
because MeshSmith's biggest cost was building on a front half that could not work.

## 7. Risks

* **8 GB Pascal GPU.** The best open models do not fit. Mitigation: shape-only generation with small
  models, fp32, one model in memory at a time, and a generator interface ready for a bigger GPU.
* **PyTorch support for Pascal ends** after the CUDA 12.6 builds (last in PyTorch 2.14). We pin
  versions; some models need newer kernels (flash-attention, bf16) and will not run.
* **Speed.** Generation will take minutes on this GPU, not seconds. The UI stays responsive, with a fast
  preview mode, and caching means a change re-runs only the stages after it.
* **Retopo quality** is still the hardest "artist-grade" requirement; no tool does perfect edge loops.
  We measure it and you judge it in Blender at M4.
* **Texture quality** from projecting a few images is limited on hidden sides; mirror fill and the
  library help, and more input images help most.
* **Slow downloads** (seen before at 20–40 KB/s): weights are several GB each, so I ask first,
  download once to C:, and resume on failure.

## 8. Decisions so far (2026-11-30)

* Use: academic, for now. Model licences that allow academic use are fine.
* Input method: to be decided by measurement in M2.
* Outputs: generic `.glb`, `.fbx` and `.obj` for any engine or 3D app; Blender is the test tool.
* UI: web-style UI.
* No paid or online services; everything runs locally.
* GitHub: a new repo, which you create (my sessions can't create one).
