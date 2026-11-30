"""The regression table for the engine: every regression asset through the pipeline, one number per stage.

  python scripts/regression/engine_table.py [--generator auto] [--method B_few_photos] [--stop-after scale]
                                            [--assets a,b] [--json out.json]

Runs in one worker process, so the shape model loads once. Each asset uses its own size hint from
meta.json, the way a user would type it. Columns:

  prepare   smallest share of an image the cut-out object fills
  generate  seconds, and faces of the raw mesh
  scale     largest error of the three real dimensions, % (against meta.json real_size_m). The size hint
            fixes one side; the other two come from the generated proportions and the generator's frame,
            so a wrong up or front axis shows up here as a large error.

Ground truth sizes are in Blender axes (Z up, front -Y); glTF/engine axes are Y up, front +Z, so
engine (x, y, z) = Blender (x, z, y) as extents.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REG = REPO / "datasets" / "regression"
sys.path.insert(0, str(REPO / "engine"))

from i23d.job import Job  # noqa: E402
from i23d.worker import Worker  # noqa: E402

ASSETS = ["drill", "hammer", "tv", "vase", "watering_can", "bucket", "bust", "school_chair", "armchair", "apple"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", default="auto")
    ap.add_argument("--method", default="B_few_photos")
    ap.add_argument("--stop-after", default="scale")
    ap.add_argument("--assets", default=",".join(ASSETS))
    ap.add_argument("--cache", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    rows = []
    with Worker() as w:
        for asset in a.assets.split(","):
            meta = json.loads((REG / asset / "meta.json").read_text(encoding="utf-8"))
            images = [REG / asset / p for p in meta["inputs"][a.method]]
            job = Job(images=images, size=meta["size_hint"], params={"generate": {"model": a.generator}},
                      stop_after=a.stop_after, name=f"regression_{asset}_{a.method}",
                      cache=Path(a.cache) if a.cache else None)
            stages, last = {}, {}
            for ev in w.run(job):
                if ev["type"] == "stage_done":
                    stages[ev["stage"]] = ev["metrics"]
                last = ev
            row = {"asset": asset, "ok": last.get("type") == "job_done", "error": last.get("error")}
            if "prepare" in stages:
                row["prepare_min_coverage"] = stages["prepare"]["min_coverage"]
            if "generate" in stages:
                row["generate_s"] = stages["generate"]["generate_s"]
                row["generate_faces"] = stages["generate"]["faces"]
            if "scale" in stages:
                s, gt = stages["scale"], meta["real_size_m"]
                got = [s["width_m"], s["height_m"], s["depth_m"]]
                want = [gt["x"], gt["z"], gt["y"]]
                row["scale_dims_m"] = got
                row["scale_max_err_pct"] = round(max(abs(g - t) / t for g, t in zip(got, want)) * 100, 1)
            rows.append(row)
            print(json.dumps(row), flush=True)

    print("\n| asset | prepare coverage | generate s | faces | scale max dim error % |\n|-|-|-|-|-|")
    for r in rows:
        if not r["ok"]:
            print(f"| {r['asset']} | failed: {r['error']} | | | |")
            continue
        print(f"| {r['asset']} | {r.get('prepare_min_coverage', '')} | {r.get('generate_s', '')} | "
              f"{r.get('generate_faces', '')} | {r.get('scale_max_err_pct', '')} |")
    errs = [r["scale_max_err_pct"] for r in rows if "scale_max_err_pct" in r]
    if errs:
        print(f"| **mean** | | | | {sum(errs) / len(errs):.1f} |")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    return 0 if all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
