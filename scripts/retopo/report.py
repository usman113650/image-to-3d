"""Score every remesher output, render wireframes, and build the comparison sheets and table.

  C:/i23d/venv/Scripts/python.exe scripts/retopo/report.py [--no-render] [--remeshers a,b]

Reads OUT/<remesher>/<asset>/{quads.obj, run.json}; writes score.json next to each (cached), OUT/results.json,
OUT/summary.md, and OUT/sheets/<asset>.png (reference + one column per remesher, front and back views).

Ranking: for each asset the remeshers are ranked on five criteria (a failed run ranks last on all of them),
and the overall rank is the mean over criteria and assets:
  shape       mean of dist_p99_pct and hausdorff_pct (how far the quads stray from the high-poly)
  regularity  irregular_pct (fewer poles = cleaner edge loops)
  elements    sj_bad_pct (share of badly shaped quads)
  purity      100 - quad_pct (triangles and n-gons left)
  speed       seconds for the run that was kept
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402
import score as S  # noqa: E402

ORDER = ["quadwild", "autoremesher", "instant", "quadriflow"]
LABEL = {"quadwild": "QuadWild Bi-MDF", "autoremesher": "AutoRemesher", "instant": "Instant Meshes",
         "quadriflow": "QuadriFlow", "reference": "high-poly reference"}
CRITERIA = {
    "shape": lambda s: (s["dist_p99_pct"] + s["hausdorff_pct"]) / 2,
    "regularity": lambda s: s["irregular_pct"],
    "elements": lambda s: s["sj_bad_pct"],
    "purity": lambda s: 100 - s["quad_pct"],
    "speed": lambda s: s["seconds"],
}
KEYS = ["faces", "quad_pct", "irregular_pct", "sj_mean", "sj_bad_pct", "edge_cv", "hausdorff_pct", "dist_p99_pct",
        "dist_mean_pct", "flipped_pct", "boundary_edges", "nonmanifold_edges", "components", "euler_change"]


def score_all(remeshers: list[str]) -> list[dict]:
    rows = []
    for asset in C.ASSETS:
        info = C.prepare(asset)
        ref = None
        surf = None
        for r in remeshers:
            d = C.OUT / r / asset
            rp = d / "run.json"
            if not rp.exists():
                continue
            rec = json.loads(rp.read_text(encoding="utf-8"))
            row = {"remesher": r, "asset": asset, "ok": rec["ok"], "target_quads": rec["target_quads"],
                   "seconds": rec.get("last_try_s"), "total_seconds": rec["seconds"],
                   "tries": len(rec["attempts"]), "error": rec.get("error")}
            if rec["ok"]:
                sp = d / "score.json"
                if not sp.exists():
                    if ref is None:
                        ref = trimesh.load(str(C.OUT / "_prepared" / asset / "reference.ply"), force="mesh",
                                           process=False)
                        surf = S.Surface(ref)
                    sc = S.score(d / "quads.obj", ref, surf, info["reference"]["euler"])
                    C.write_json(sp, sc)
                sc = json.loads(sp.read_text(encoding="utf-8"))
                row.update({k: sc[k] for k in KEYS})
                row["gates"] = sc["gates"]
                row["budget_pct"] = round(100 * sc["faces"] / rec["target_quads"], 1)
            rows.append(row)
            print(f"{r:13s} {asset:13s} " + (f"quads {row.get('quad_pct')}% irregular {row.get('irregular_pct')}% "
                  f"H {row.get('hausdorff_pct')}% p99 {row.get('dist_p99_pct')}%" if row["ok"] else
                  f"FAILED: {row['error']}"), flush=True)
    return rows


def rank(rows: list[dict], remeshers: list[str]) -> dict:
    ranks = {r: {c: [] for c in CRITERIA} for r in remeshers}
    for asset in C.ASSETS:
        here = [x for x in rows if x["asset"] == asset]
        if not here:
            continue
        for c, f in CRITERIA.items():
            vals = {x["remesher"]: (f(x) if x["ok"] else np.inf) for x in here}
            for r in remeshers:
                vals.setdefault(r, np.inf)
            order = sorted(vals.values())
            for r, v in vals.items():
                # ties share the mean of their places
                places = [i + 1 for i, o in enumerate(order) if o == v]
                ranks[r][c].append(float(np.mean(places)))
    out = {}
    for r in remeshers:
        mine = [x for x in rows if x["remesher"] == r]
        ok = [x for x in mine if x["ok"]]
        m = {c: round(float(np.mean(v)), 2) for c, v in ranks[r].items() if v}
        m["overall_rank"] = round(float(np.mean(list(m.values()))), 2) if m else None
        m["ok"] = f"{len(ok)}/{len(C.ASSETS)}"
        for k in ("quad_pct", "irregular_pct", "sj_bad_pct", "hausdorff_pct", "dist_p99_pct", "dist_mean_pct",
                  "flipped_pct", "budget_pct", "seconds", "total_seconds"):
            v = [x[k] for x in ok if x.get(k) is not None]
            m["mean_" + k] = round(float(np.mean(v)), 3) if v else None
        m["all_gates"] = sum(all(x["gates"].values()) for x in ok)
        m["topology_changed"] = sum(1 for x in ok if x["euler_change"] != 0 or x["boundary_edges"] > 0)
        out[r] = m
    return out


def render(rows: list[dict], remeshers: list[str]) -> None:
    jobs = []
    for asset in C.ASSETS:
        ref = C.OUT / "_prepared" / asset / "reference.ply"
        m = trimesh.load(str(ref), force="mesh", process=False)
        frame = [m.bounds[0].tolist(), m.bounds[1].tolist()]
        rd = C.OUT / "_render" / asset
        rd.mkdir(parents=True, exist_ok=True)
        if not (rd / "reference_front.png").exists():
            jobs.append({"mesh": str(ref), "out": str(rd / "reference"), "wire": False, "frame": frame})
        for x in rows:
            if x["asset"] == asset and x["ok"] and not (rd / f"{x['remesher']}_front.png").exists():
                jobs.append({"mesh": str(C.OUT / x["remesher"] / asset / "quads.obj"),
                             "out": str(rd / x["remesher"]), "wire": True, "frame": frame})
    if not jobs:
        return
    jp = C.OUT / "_render_jobs.json"
    C.write_json(jp, jobs)
    subprocess.run([C.BLENDER, "-b", "--factory-startup", "--python", str(HERE / "render_wire.py"), "--", str(jp)],
                   check=True, stdout=subprocess.DEVNULL)


def _font(size):
    for f in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def sheets(rows: list[dict], remeshers: list[str], tile: int = 400) -> None:
    sd = C.OUT / "sheets"
    sd.mkdir(exist_ok=True)
    f_big, f_small = _font(20), _font(15)
    cols = ["reference"] + remeshers
    for asset in C.ASSETS:
        rd = C.OUT / "_render" / asset
        head = 64
        sheet = Image.new("RGB", (tile * len(cols), head + 2 * tile), "white")
        dr = ImageDraw.Draw(sheet)
        for i, c in enumerate(cols):
            x0 = i * tile
            row = next((x for x in rows if x["asset"] == asset and x["remesher"] == c), None)
            dr.text((x0 + 8, 6), LABEL.get(c, c), fill="black", font=f_big)
            if c == "reference":
                info = C.prepare(asset)
                sub = f"{info['reference']['faces']:,} tris, target {info['target_quads']:,} quads"
            elif row is None:
                sub = "not run"
            elif not row["ok"]:
                sub = f"failed: {str(row['error'])[:40]}"
            else:
                sub = (f"{row['faces']:,} f, {row['quad_pct']:.0f}% quads, {row['irregular_pct']:.1f}% irreg\n"
                       f"H {row['hausdorff_pct']:.2f}%  p99 {row['dist_p99_pct']:.2f}%  {row['seconds']:.0f} s")
            dr.multiline_text((x0 + 8, 30), sub, fill=(60, 60, 60), font=f_small, spacing=2)
            for j, v in enumerate(("front", "back")):
                p = rd / f"{c}_{v}.png"
                if p.exists():
                    sheet.paste(Image.open(p).convert("RGB").resize((tile, tile), Image.LANCZOS),
                                (x0, head + j * tile))
        sheet.save(sd / f"{asset}.png", optimize=True)


def summary(rows: list[dict], ranking: dict, remeshers: list[str]) -> str:
    lines = ["| Remesher | ok | overall rank | shape | regularity | elements | purity | speed | quads % | "
             "irregular % | bad quads % | Hausdorff % | p99 % | mean dist % | budget % | s | all 3 gates | "
             "topology changed |", "|" + "-|" * 18]
    for r in sorted(remeshers, key=lambda r: ranking[r]["overall_rank"] or 99):
        m = ranking[r]
        lines.append(f"| {LABEL[r]} | {m['ok']} | {m['overall_rank']} | {m.get('shape')} | {m.get('regularity')} | "
                     f"{m.get('elements')} | {m.get('purity')} | {m.get('speed')} | {m['mean_quad_pct']} | "
                     f"{m['mean_irregular_pct']} | {m['mean_sj_bad_pct']} | {m['mean_hausdorff_pct']} | "
                     f"{m['mean_dist_p99_pct']} | {m['mean_dist_mean_pct']} | {m['mean_budget_pct']} | "
                     f"{m['mean_seconds']} | {m['all_gates']} | {m['topology_changed']} |")
    lines += ["", "| asset | remesher | faces | quads % | irregular % | bad quads % | Hausdorff % | p99 % | s | note |",
              "|-|-|-|-|-|-|-|-|-|-|"]
    for x in rows:
        if x["ok"]:
            note = "" if x["boundary_edges"] == 0 and x["euler_change"] == 0 else \
                f"holes {x['boundary_edges']} edges, euler {x['euler_change']:+d}"
            lines.append(f"| {x['asset']} | {LABEL[x['remesher']]} | {x['faces']} | {x['quad_pct']} | "
                         f"{x['irregular_pct']} | {x['sj_bad_pct']} | {x['hausdorff_pct']} | {x['dist_p99_pct']} | "
                         f"{x['seconds']} | {note} |")
        else:
            lines.append(f"| {x['asset']} | {LABEL[x['remesher']]} | failed | | | | | | | {x['error']} |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--remeshers", default=None)
    a = ap.parse_args()
    remeshers = a.remeshers.split(",") if a.remeshers else [r for r in ORDER if (C.OUT / r).exists()]
    rows = score_all(remeshers)
    ranking = rank(rows, remeshers)
    C.write_json(C.OUT / "results.json", {"rows": rows, "ranking": ranking})
    md = summary(rows, ranking, remeshers)
    (C.OUT / "summary.md").write_text(md, encoding="utf-8")
    print(md)
    if not a.no_render:
        render(rows, remeshers)
        sheets(rows, remeshers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
