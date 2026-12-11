"""The regression table for the engine: every regression asset through the pipeline, one number per stage.

  python scripts/regression/engine_table.py [--generator auto] [--method B_few_photos] [--stop-after retopo]
                                            [--assets a,b] [--json out.json] [--sheet out.png]

Runs in one worker process, so the shape model loads once. Each asset uses its own size hint from
meta.json, the way a user would type it. Columns:

  prepare   smallest share of an image the cut-out object fills
  generate  seconds, and faces of the raw mesh
  scale     largest error of the three real dimensions, % (against meta.json real_size_m). The size hint
            fixes one side; the other two come from the generated proportions and the generator's frame,
            so a wrong up or front axis shows up here as a large error.
  retopo    quads (and the real-size budget), % quads, % irregular vertices, 99th-percentile distance to
            the high-poly (% of the diagonal). --sheet renders every asset's quads with their edges
            (front 3/4 view) into one contact sheet, through Blender.
  uv        texture size, share of it the charts fill, charts, stretch, flipped + overlapping texels
  bake      shading difference to the high-poly with the normal map (and without), % grey; bake seconds.
            --uv-sheet writes one review sheet per asset (UV layout, renders, maps) and an overview.
  lods      triangles of LOD0..LOD3, worst LOD error over its allowance (<= 1 passes)
  collision convex pieces, % of the surface they cover, % bigger than the object
  export    glTF validator errors / warnings, files re-imported cleanly in Blender (of all written).
            --export-sheet copies every asset's export review sheet (re-imports, LODs, collision) and makes
            an overview.

Ground truth sizes are in Blender axes (Z up, front -Y); glTF/engine axes are Y up, front +Z, so
engine (x, y, z) = Blender (x, z, y) as extents.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REG = REPO / "datasets" / os.environ.get("I23D_SET", "regression")  # I23D_SET=bulk: the M10 bulk set
sys.path.insert(0, str(REPO / "engine"))

from i23d.job import Job  # noqa: E402
from i23d.worker import Worker  # noqa: E402

ORGANIC = {"bust", "apple"}  # the user would pick "organic" for these (creature, character, plant)
ASSETS = ["drill", "hammer", "tv", "vase", "watering_can", "bucket", "bust", "school_chair", "armchair", "apple"]
if REG.name != "regression":  # other sets list their objects (and which are organic) in sources.json
    _src = json.loads((REG / "sources.json").read_text(encoding="utf-8"))["objects"]
    ASSETS = [o["id"] for o in _src]
    ORGANIC = {o["id"] for o in _src if o.get("organic")}


def collect(w: Worker, asset: str, a: argparse.Namespace) -> dict:
    """Run one asset through the worker and return its row: one number per stage, plus the stage folders."""
    meta = json.loads((REG / asset / "meta.json").read_text(encoding="utf-8"))
    images = [REG / asset / p for p in meta["inputs"][a.method]]
    job = Job(images=images, size=meta["size_hint"], params={"generate": {"model": a.generator},
                                                    "retopo": {"kind": "organic" if asset in ORGANIC
                                                               else "hard-surface"}},
              formats=a.formats.split(","), stop_after=a.stop_after, name=f"{REG.name}_{asset}_{a.method}",
              cache=Path(a.cache) if a.cache else None)
    stages, dirs, last, warns, secs = {}, {}, {}, {}, {}
    for ev in w.run(job):
        if ev["type"] == "stage_done":
            stages[ev["stage"]] = ev["metrics"]
            secs[ev["stage"]] = ev.get("seconds")
            dirs[ev["stage"]] = ev["dir"]
            warns[ev["stage"]] = [w["code"] + ": " + w["message"] for w in ev["warnings"]]
        last = ev
    row = {"asset": asset, "ok": last.get("type") == "job_done", "error": last.get("error"), "stage_s": secs,
           "quality": [f"{q['kind']} {q['stage']}: {q['message']}" for q in last.get("quality", [])],
           "fallbacks": sorted({q["stage"] for q in last.get("quality", []) if q["kind"] == "fallback"})}
    if "prepare" in stages:
        row["prepare_min_coverage"] = stages["prepare"]["min_coverage"]
    if "generate" in stages:
        row["generate_s"] = stages["generate"]["generate_s"]
        row["generate_faces"] = stages["generate"]["faces"]
        row["peak_vram_gb"] = stages["generate"].get("peak_vram_gb")
    if "scale" in stages:
        s, gt = stages["scale"], meta["real_size_m"]
        got = [s["width_m"], s["height_m"], s["depth_m"]]
        want = [gt["x"], gt["z"], gt["y"]]
        row["scale_dims_m"] = got
        row["scale_max_err_pct"] = round(max(abs(g - t) / t for g, t in zip(got, want)) * 100, 1)
    if "retopo" in stages:
        r = stages["retopo"]
        row.update({"retopo_quads": r["faces"], "retopo_target": r.get("target_quads"), "retopo_method": r.get("method"),
                    "retopo_quad_pct": r["quad_pct"], "retopo_irregular_pct": r["irregular_pct"],
                    "retopo_p99_pct": r["dist_p99_pct"], "retopo_dir": dirs["retopo"]})
    if "uv" in stages:
        u = stages["uv"]
        row.update({"uv_res": u["res"], "uv_coverage": u["coverage"], "uv_islands": u["islands"],
                    "uv_stretch": u["stretch"], "uv_bad": u["flipped"] + u["overlap_px"],
                    "uv_px_per_m": u["px_per_m"], "uv_dir": dirs["uv"]})
    if "materials" in stages:
        row["colour_err"] = stages["materials"].get("colour_err")
    if "bake" in stages:
        b = stages["bake"]
        row.update({"bake_err": b.get("shading_err"), "bake_err_nomap": b.get("shading_err_nomap"),
                    "bake_s": round(sum(v for k, v in b.items() if k.startswith("bake_")), 1),
                    "bake_device": b.get("device"), "bake_dir": dirs["bake"]})
    if "lods" in stages:
        lo = stages["lods"]
        row.update({"lod_tris": [lo["lod0_tris"]] + [lo[f"lod{k}_tris"] for k in range(1, lo["lods"] + 1)],
                    "lod_err_ratio": lo["err_ratio"], "lod_dir": dirs["lods"],
                    "lod_p99_pct": [lo.get(f"lod{k}_p99_pct") for k in range(1, lo["lods"] + 1)]})
    if "collision" in stages:
        c = stages["collision"]
        row.update({"coll_hulls": c["hulls"], "coll_covered": c["covered_pct"], "coll_excess": c["excess_pct"],
                    "coll_max_verts": c["max_hull_verts"]})
    if "export" in stages:
        x = stages["export"]
        row.update({"exp_val_err": x.get("validator_errors"), "exp_val_warn": x.get("validator_warnings"),
                    "exp_reimport_ok": x.get("reimport_ok"), "exp_files": x.get("checked"),
                    "exp_offset": x.get("offset_pct_max"), "exp_ndot": x.get("normal_dot_p1_min"),
                    "exp_tdot": x.get("tangent_dot_p1_min"), "exp_check_s": x.get("check_s"),
                    "exp_validate_s": x.get("validate_s"), "exp_khronos": x.get("validator_khronos"),
                    "exp_dir": dirs["export"], "exp_warnings": warns["export"],
                    "lod_warnings": warns.get("lods"), "coll_warnings": warns.get("collision")})
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", default="auto")
    ap.add_argument("--method", default="B_few_photos")
    ap.add_argument("--stop-after", default="export")
    ap.add_argument("--uv-sheet", default=None, help="folder for the M5 review sheets")
    ap.add_argument("--sheet", default=None)
    ap.add_argument("--export-sheet", default=None, help="folder for the M7 review sheets")
    ap.add_argument("--formats", default="glb,fbx,obj")
    ap.add_argument("--assets", default=",".join(ASSETS))
    ap.add_argument("--cache", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    rows = []
    with Worker() as w:
        for asset in a.assets.split(","):
            row = collect(w, asset, a)
            rows.append(row)
            print(json.dumps(row), flush=True)

    print("\n| asset | prepare coverage | generate s | faces | scale max dim error % | retopo quads (budget) | "
          "quads % | irregular % | p99 dist % |\n|-|-|-|-|-|-|-|-|-|")
    for r in rows:
        if not r["ok"]:
            print(f"| {r['asset']} | failed: {r['error']} | | | | | | | |")
            continue
        rq = f"{r['retopo_quads']} ({r['retopo_target']})" if "retopo_quads" in r else ""
        print(f"| {r['asset']} | {r.get('prepare_min_coverage', '')} | {r.get('generate_s', '')} | "
              f"{r.get('generate_faces', '')} | {r.get('scale_max_err_pct', '')} | {rq} | "
              f"{r.get('retopo_quad_pct', '')} | {r.get('retopo_irregular_pct', '')} | {r.get('retopo_p99_pct', '')} |")
    errs = [r["scale_max_err_pct"] for r in rows if "scale_max_err_pct" in r]
    if errs:
        print(f"| **mean** | | | | {sum(errs) / len(errs):.1f} |")
    p99 = [r["retopo_p99_pct"] for r in rows if "retopo_p99_pct" in r]
    if p99:
        print(f"| **mean retopo p99** | | | | | | | | {sum(p99) / len(p99):.2f} |")
    if any("uv_res" in r for r in rows):
        print("\n| asset | texture px | px/m | fill | charts | stretch | flipped + overlap | shading err % (no map) | "
              "bake s |\n|-|-|-|-|-|-|-|-|-|")
        for r in rows:
            if "uv_res" in r:
                print(f"| {r['asset']} | {r['uv_res']} | {r['uv_px_per_m']:.0f} | {r['uv_coverage']:.2f} | "
                      f"{r['uv_islands']} | {r['uv_stretch']:.3f} | {r['uv_bad']} | "
                      f"{r.get('bake_err', '')} ({r.get('bake_err_nomap', '')}) | {r.get('bake_s', '')} |")
        cov = [r["uv_coverage"] for r in rows if "uv_coverage" in r]
        be = [r["bake_err"] for r in rows if "bake_err" in r]
        print(f"| **mean** | | | {sum(cov) / len(cov):.3f} | | | | {sum(be) / max(len(be), 1):.2f} | |")
    if any("lod_tris" in r or "exp_val_err" in r for r in rows):
        print("\n| asset | LOD0..3 triangles | LOD err / allowed | collision pieces | covered % | excess % | "
              "validator errors / warnings | re-import ok | worst offset % | worst normal dot |\n|-|-|-|-|-|-|-|-|-|-|")
        for r in rows:
            if "lod_tris" in r:
                print(f"| {r['asset']} | {' / '.join(map(str, r['lod_tris']))} | {r['lod_err_ratio']} | "
                      f"{r.get('coll_hulls', '')} | {r.get('coll_covered', '')} | {r.get('coll_excess', '')} | "
                      f"{r.get('exp_val_err', '')} / {r.get('exp_val_warn', '')} | {r.get('exp_reimport_ok', '')} | "
                      f"{r.get('exp_offset', '')} | {r.get('exp_ndot', '')} |")
    if a.export_sheet:
        export_sheets(rows, Path(a.export_sheet))
    if a.sheet:
        sheet(rows, Path(a.sheet))
    if a.uv_sheet:
        sys.path.insert(0, str(REPO / "scripts" / "uv"))
        from sheet import review_sheets

        review_sheets(rows, Path(a.uv_sheet))
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    return 0 if all(r["ok"] for r in rows) else 1


def export_sheets(rows: list[dict], out: Path) -> None:
    """Each asset's export_preview.png as <asset>.jpg, and the LOD0 re-imports of all assets in one overview."""
    from PIL import Image, ImageDraw

    out.mkdir(parents=True, exist_ok=True)
    done = [r for r in rows if "exp_dir" in r and (Path(r["exp_dir"]) / "export_preview.png").exists()]
    for r in done:
        Image.open(Path(r["exp_dir"]) / "export_preview.png").convert("RGB").save(out / f"{r['asset']}.jpg", quality=88)
    if not done:
        return
    t = 300
    head = 20
    im = Image.new("RGB", (5 * t, ((len(done) + 4) // 5) * (2 * t + head)), "white")
    dr = ImageDraw.Draw(im)
    for i, r in enumerate(done):
        prev = Image.open(Path(r["exp_dir"]) / "export_preview.png").convert("RGB")
        x, y = (i % 5) * t, (i // 5) * (2 * t + head)
        im.paste(prev.crop((0, 20, t, 20 + t)), (x, y + head))  # LOD0 from the first format
        last = prev.crop((0, prev.height - t, t, prev.height))  # collision row
        im.paste(last, (x, y + head + t))
        dr.text((x + 6, y + 4), f"{r['asset']}: {r.get('coll_hulls')} collision pieces", fill="black")
    im.save(out / "overview.jpg", quality=88)


def sheet(rows: list[dict], out: Path) -> None:
    """Front 3/4 renders of every asset's quads with edges drawn, 5 per row, labelled."""
    import os
    import subprocess

    import trimesh
    from PIL import Image, ImageDraw

    blender = os.environ.get("BLENDER", r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / (out.stem + "_renders")
    tmp.mkdir(exist_ok=True)
    jobs = []
    for r in rows:
        if "retopo_dir" not in r:
            continue
        d = Path(r["retopo_dir"])
        hp = trimesh.load(str(d / "highpoly.ply"), force="mesh", process=False)
        jobs.append({"mesh": str(d / "quads.obj"), "out": str(tmp / r["asset"]), "wire": True,
                     "frame": [hp.bounds[0].tolist(), hp.bounds[1].tolist()]})
    jp = tmp / "jobs.json"
    jp.write_text(json.dumps(jobs), encoding="utf-8")
    subprocess.run([blender, "-b", "--factory-startup", "--python", str(REPO / "scripts" / "retopo" / "render_wire.py"),
                    "--", str(jp)], check=True, stdout=subprocess.DEVNULL)
    tile, head, per_row = 400, 44, 5
    done = [r for r in rows if "retopo_dir" in r]
    n_rows = (len(done) + per_row - 1) // per_row
    im = Image.new("RGB", (tile * per_row, n_rows * (tile + head)), "white")
    dr = ImageDraw.Draw(im)
    for i, r in enumerate(done):
        x, y = (i % per_row) * tile, (i // per_row) * (tile + head)
        dr.text((x + 8, y + 4), f"{r['asset']}: {r['retopo_quads']} quads (budget {r['retopo_target']})",
                fill="black")
        dr.text((x + 8, y + 22), f"{r['retopo_quad_pct']}% quads, {r['retopo_irregular_pct']}% irregular, "
                f"p99 {r['retopo_p99_pct']}%", fill=(70, 70, 70))
        im.paste(Image.open(tmp / f"{r['asset']}_front.png").convert("RGB").resize((tile, tile)), (x, y + head))
    im.save(out, optimize=True)
    print(f"sheet: {out}")


if __name__ == "__main__":
    sys.exit(main())
