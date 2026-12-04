# Engine (M3)

`engine/i23d/` runs a job (1 to 4 images, a size in words, settings) through the stages in order.

**Stage contract** (`stage.py`). Each stage has an `id`, a `version`, frozen `Params` with defaults, the
earlier stages it `needs`, and `run(ctx, params) → StageResult`: files it wrote, small values for later
stages, one-line metrics, warnings (each with a fix), an optional preview, and `gates` on its metrics. A
failed gate stops the job with the reason. User mistakes raise `StageError(message, fix)`. Anything else
is treated as a bug and keeps its trace.

**Cache** (`cache.py`). A stage's key is the hash of its id, version, params, the job fields it reads (image
bytes for ingest, the size for scale) and the keys of the stages it needs. So a new size re-runs only
scale and export, and a new generator setting re-runs from generate on. Bump `version` whenever a stage's
output changes. Entries are written to a temporary folder and then renamed into place.

**Worker** (`worker.py`). One long-lived process runs the jobs one at a time and streams their events back
as JSON. A crash or out-of-memory error in the model code can't take the CLI (or, later, the UI) down with
it. The last model stays loaded between jobs, and only one model is in memory at a time.

**CLI**
```
pip install -e engine                  # on the PC: uv pip install -c C:\i23d\constraints.txt -e engine
i23d run photos\ --size "90 cm tall"   # folder or files; front/right/back/left in the file names
i23d run hero.png --size "60 cm wide" --format glb,obj --set generate.seed=1
i23d run bust\ --size "50 cm tall" --set retopo.kind=organic --set retopo.platform=hero
i23d stages | i23d generators
i23d app                               # the app: local server + web UI (docs/app.md)
```
Outputs: `<I23D_HOME>/runs/<name>/asset.glb` and `report.json`, which holds every stage's metrics and
warnings. The cache is in `<I23D_HOME>/cache`. `I23D_HOME` defaults to `D:\i23d_out` on the PC.

**Frame.** The engine uses glTF axes: +Y up, front towards +Z, metres.

**Regression table.** `python scripts/regression/engine_table.py` runs all 10 assets with method B and
prints one number per stage.

Stages: [ingest](stages/ingest.md) → [prepare](stages/prepare.md) → [generate](stages/generate.md) →
[scale](stages/scale.md) → [retopo](stages/retopo.md) → [uv](stages/uv.md) → [bake](stages/bake.md) →
[materials](stages/materials.md) → [lods](stages/lods.md) → [collision](stages/collision.md) → [export](stages/export.md).

**Blender.** uv, bake, lods and export run Blender 4.5 headless, one process per call (`i23d/blender/`). It is found at
`I23D_BLENDER`, else the default install, else PATH. `I23D_BLENDER` may name a Python with `bpy==4.5.*`
installed, which is how cloud sessions and tests run without a Blender install.

**Node.js** runs the vendored Khronos glTF Validator in the export check (`I23D_NODE`, else PATH).
