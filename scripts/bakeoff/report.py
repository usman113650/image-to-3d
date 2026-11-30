"""Score every bake-off output against GT, render aligned views, and build the comparison sheets.

  C:/i23d/venv/Scripts/python.exe scripts/bakeoff/report.py [--no-render]

Reads D:/i23d_out/bakeoff/<model>/<asset>/<method>/{mesh.glb,run.json}; writes score.json next to each
(cached), D:/i23d_out/bakeoff/results.json, and sheets to D:/i23d_out/bakeoff/sheets/<asset>.png.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import score as S  # noqa: E402

BLENDER = os.environ.get("BLENDER", r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe")
SHORT = {"A_one_photo": "A", "B_few_photos": "B", "C_hero": "C", "D_multiview": "D"}


def runs():
    for run in sorted(C.OUT.glob("*/*/*/run.json")):
        if run.parts[-4].startswith("_"):
            continue
        yield run.parent, json.loads(run.read_text(encoding="utf-8"))


def main():
    render = "--no-render" not in sys.argv
    results, jobs = [], []
    for d, rec in runs():
        row = {k: rec.get(k) for k in ("model", "asset", "method", "ok", "generate_s", "peak_vram_gb", "faces", "error")}
        if rec.get("ok"):
            sp = d / "score.json"
            if not sp.exists():
                sp.write_text(json.dumps(S.score(str(d / "mesh.glb"), str(C.gt_path(rec["asset"])))), encoding="utf-8")
            sc = json.loads(sp.read_text(encoding="utf-8"))
            row.update({k: sc[k] for k in ("chamfer_pct", "fscore_1", "fscore_2")})
            if not (d / "view_front.png").exists():
                jobs.append({"mesh": str(d / "mesh.glb"), "gt": str(C.gt_path(rec["asset"])),
                             "transform": sc["transform"], "out": str(d / "view")})
        results.append(row)
        print(f"{row['model']:8s} {row['asset']:13s} {SHORT[row['method']]} chamfer {row.get('chamfer_pct')}", flush=True)
    for a in C.ASSETS:
        gd = C.OUT / "_gt" / a
        gd.mkdir(parents=True, exist_ok=True)
        if not (gd / "view_front.png").exists():
            jobs.append({"mesh": str(C.gt_path(a)), "gt": str(C.gt_path(a)), "out": str(gd / "view")})
    (C.OUT / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    if render and jobs:
        jp = C.OUT / "_render_jobs.json"
        jp.write_text(json.dumps(jobs), encoding="utf-8")
        subprocess.run([BLENDER, "-b", "--factory-startup", "--python", str(Path(__file__).parent / "render_views.py"),
                        "--", str(jp)], check=True, stdout=subprocess.DEVNULL)
    sheets(results)


def sheets(results, t=192):
    out = C.OUT / "sheets"
    out.mkdir(exist_ok=True)
    for a in C.ASSETS:
        rows = [("input C", [C.prepared(C.inputs(a, "C_hero")[0])], ""),
                ("ground truth", [C.OUT / "_gt" / a / f"view_{v}.png" for v in ("front", "back")], "")]
        for r in sorted((r for r in results if r["asset"] == a), key=lambda r: (r["model"], r["method"])):
            d = C.OUT / r["model"] / a / r["method"]
            label = f"{r['model']} {SHORT[r['method']]}"
            sub = f"CD {r.get('chamfer_pct')}%  F1 {r.get('fscore_1')}  {r.get('generate_s')}s" if r["ok"] else "FAILED"
            rows.append((label, [d / f"view_{v}.png" for v in ("front", "back")], sub))
        lw = 170
        sheet = Image.new("RGB", (lw + 2 * t, t * len(rows)), "white")
        dr = ImageDraw.Draw(sheet)
        for j, (label, ims, sub) in enumerate(rows):
            dr.text((6, j * t + 8), label, fill="black")
            dr.text((6, j * t + 24), sub, fill=(90, 90, 90))
            for i, im in enumerate(ims):
                if isinstance(im, Path):
                    if not im.exists():
                        continue
                    im = Image.open(im)
                im = C.on_white(im.convert("RGBA")) if im.mode == "RGBA" else im.convert("RGB")
                sheet.paste(im.resize((t, t)), (lw + i * t, j * t))
        sheet.save(out / f"{a}.png")


if __name__ == "__main__":
    main()
