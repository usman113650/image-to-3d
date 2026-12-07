# Fallbacks and quality flags (R1)

**What.** No job stops at a stage that can still give something. Each stage has a ladder of rungs
(`Stage.rungs`): when it raises, the pipeline runs it again on the next rung, with the rung's settings over the
job's. The last rung of every stage works without Blender, the GPU or Node.js. Only a stage whose every rung
fails stops the job (bad settings typed by the user still stop it at once, with the fix).

**Flags.** Every fallback taken (a rung, or a stage's own fallback: a warning whose code starts with
`fallback_`) and every gate missed is a quality flag. Flags go to the `quality` event, the `job_done` event,
`report.json` and `quality.md` next to the exported files. A gate flag names the stage's next rung, which the
app offers as **Retry with ...**; the other buttons are **Continue anyway** and **Change settings**.
`Job.strict` brings back the v1 behaviour (a missed gate stops the job, no rungs) for tests.

**Fault injection.** `I23D_FAULT="uv,bake:0-1"` makes the uv stage's normal run, and the bake stage's normal
run and first rung, raise before they look in the cache. `scripts/r1/faults.py` fails every stage on all
rungs but the last and checks that the job still exports.

**Ladders** (each stage's page has the details):

| stage | rungs, in order |
|-|-|
| ingest | use what can be read |
| prepare | key out by colour; no cut-out |
| generate | single-image model; placeholder shape |
| scale | keep the model's scale |
| retopo | quad-dominant remesh |
| uv | box projection, no Blender |
| bake | CPU; flat maps, no Blender |
| materials | one flat colour |
| lods | no LODs |
| collision | one convex hull |
| export | .glb and .obj without Blender |

CoACD runs in its own process with a 300 s cap (`collision.timeout_s`): in the fault runs it ran over 16 minutes on a shapeless mesh (the "no cut-out" rung); past the cap the job uses one convex hull and flags it.

A measurement that comes out NaN or infinite (a degenerate mesh) is stored as "not measured" (`None`), and its
gate counts as missed; before, it broke the app's JSON and the review page stayed blank.

**Current number.** Fault injection on drill (4 photos): 11 of 11 faulted jobs exported, one per stage
(`scripts/r1/faults.py`). A stage that already fell back inside itself (retopo's auto method) offers no retry.
