"""R4 PR 3: the UV stage before (Blender: Smart UV charts + ABF++) and after (unwrap.py: own charts + LSCM/SLIM).

    python scripts/r4/uv_ab.py --rows <rows.json> [--rows ...] --out out/r4/uv/<set> [--assets a,b]

For each row (an engine_table or bulk run row with retopo_dir and uv_dir), runs the current UV stage directly
on the cached retopo result (no pipeline, so nothing upstream can rerun), and reads the before numbers from the
row's cached UV result. If a gate fails, the stage's fallback rungs are run too, as the pipeline would.
Writes ab.json, table.md and, with --images, <asset>_uv.jpg: before | after, each a 3D checker render (Blender,
test tool only) and the UV layout.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "engine"))
from i23d.stage import Context, Output, StageResult  # noqa: E402
from i23d.stages.uv import UV, UVParams  # noqa: E402

BLENDER = r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"
KEYS = ("coverage", "stretch", "density_spread", "islands", "seam_pct", "flipped", "overlap_px", "outside",
        "density_ok", "px_per_m", "res")


def gate_fails(m: dict) -> list[str]:
    ops = {"==": lambda a, b: a == b, ">=": lambda a, b: a >= b}
    return [k for k, (op, v) in UV.gates.items() if m.get(k) is None or not ops[op](m[k], v)]


def run_stage(retopo_dir: Path, out: Path, extra: dict) -> tuple[StageResult, float]:
    stored = json.loads((retopo_dir / "result.json").read_text(encoding="utf-8"))
    rt = Output("retopo", retopo_dir, StageResult.from_json(stored["result"]), stored["key"])
    out.mkdir(parents=True, exist_ok=True)
    ctx = Context(None, out, {"retopo": rt})
    t0 = time.perf_counter()
    res = UV().run(ctx, UVParams(**extra))
    return res, round(time.perf_counter() - t0, 2)


def checker_png(path: Path, n: int = 16, res: int = 1024):
    import numpy as np
    from PIL import Image

    i = (np.arange(res) * n // res)
    c = ((i[:, None] + i[None, :]) % 2).astype(np.uint8)
    rgb = np.where(c[..., None] == 1, [235, 235, 235], [70, 110, 190]).astype(np.uint8)
    rgb[::res // n, :] = rgb[:, ::res // n] = [200, 60, 60]
    Image.fromarray(rgb).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--assets", default=None)
    ap.add_argument("--images", action="store_true")
    ap.add_argument("--method", default="charts", help="force one rung: charts, xatlas or box")
    ap.add_argument("--before-times", default=None, help="engine_table json with fresh before stage_s.uv")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for f in a.rows for r in json.load(open(f, encoding="utf-8"))]
    if a.assets:
        rows = [r for r in rows if r["asset"] in a.assets.split(",")]
    bt = {r["asset"]: r["stage_s"].get("uv") for r in json.load(open(a.before_times))} if a.before_times else {}
    ab = []
    for r in rows:
        if not r.get("retopo_dir") or not r.get("uv_dir"):
            continue
        bres = json.loads((Path(r["uv_dir"]) / "result.json").read_text(encoding="utf-8"))["result"]
        bm = bres["metrics"]
        d = out / "runs" / r["asset"]
        res, sec = run_stage(Path(r["retopo_dir"]), d / a.method, {"method": a.method})
        m, used, tries = res.metrics, a.method, []
        if gate_fails(m) and a.method == "charts":
            for rung in UV.rungs:
                tries.append((used, gate_fails(m)))
                res, s2 = run_stage(Path(r["retopo_dir"]), d / rung.params["method"], rung.params)
                sec += s2
                m, used = res.metrics, rung.params["method"]
                if not gate_fails(m):
                    break
        row = {"asset": r["asset"], "before": {k: bm.get(k) for k in KEYS} | {"fails": gate_fails(bm),
               "seconds": bt.get(r["asset"])},
               "after": {k: m.get(k) for k in KEYS} | {"fails": gate_fails(m), "seconds": sec, "method": used,
                                                         "tried": tries, "unwrap_s": m.get("unwrap_s")},
               "before_dir": r["uv_dir"], "after_dir": str(d / used)}
        ab.append(row)
        print(json.dumps(row), flush=True)
    (out / "ab.json").write_text(json.dumps(ab, indent=1), encoding="utf-8")
    lines = ["| asset | fill before / after | stretch | density spread | charts | seam % | flipped / overlap px "
             "| gate misses before / after | seconds before / after |", "|-" * 9 + "|"]
    for x in ab:
        b, f = x["before"], x["after"]
        lines.append(f"| {x['asset']} | {b['coverage']} / {f['coverage']} | {b['stretch']} / {f['stretch']} | "
                     f"{b['density_spread']} / {f['density_spread']} | {b['islands']} / {f['islands']} | "
                     f"{b['seam_pct']} / {f['seam_pct']} | {b['flipped']}, {b['overlap_px']} / {f['flipped']}, "
                     f"{f['overlap_px']} | {','.join(b['fails']) or '-'} / {','.join(f['fails']) or '-'}"
                     f"{'' if f['method'] == 'charts' else ' (' + f['method'] + ')'} | {b['seconds']} / {f['seconds']} |")
    (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if a.images:
        images(ab, out)


def images(ab, out: Path):
    from PIL import Image, ImageDraw

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        checker_png(td / "checker.png")
        jobs = []
        for x in ab:
            for side in ("before", "after"):
                jobs.append({"obj": str(Path(x[f"{side}_dir"]) / "uv.obj"), "tex": str(td / "checker.png"),
                             "out": str(td / f"{x['asset']}_{side}")})
        (td / "jobs.json").write_text(json.dumps(jobs))
        subprocess.run([BLENDER, "-b", "--factory-startup", "--python", str(REPO / "scripts/r4/render_checker.py"),
                        "--", str(td / "jobs.json")], check=True, capture_output=True)
        S = 512
        for x in ab:
            im = Image.new("RGB", (4 * S, S + 44), "white")
            dr = ImageDraw.Draw(im)
            dr.text((4, 4), f"{x['asset']}: left before (Blender ABF++), right after (LSCM + SLIM"
                    f"{'' if x['after']['method'] == 'charts' else ', fallback ' + x['after']['method']})", fill="black")
            for i, side in enumerate(("before", "after")):
                m = x[side]
                ren = td / f"{x['asset']}_{side}_front.png"
                if ren.exists():
                    im.paste(Image.open(ren).convert("RGB").resize((S, S)), (2 * i * S, 44))
                lay = Path(x[f"{side}_dir"]) / "uv_layout.png"
                if lay.exists():
                    im.paste(Image.open(lay).convert("RGB").resize((S, S)), ((2 * i + 1) * S, 44))
                dr.text((2 * i * S + 4, 24), f"{side}: fill {m['coverage']}, stretch {m['stretch']}, "
                        f"{m['islands']} charts, seams {m['seam_pct']} %", fill="black")
            im.save(out / f"{x['asset']}_uv.jpg", quality=90)


if __name__ == "__main__":
    main()
