"""R4 PR 1: the Blender bake (before) against the ray-cast bake (after), asset by asset.

  python scripts/r4/bake_ab.py --before out/r4/bake/before.json --after out/r4/bake/after.json --out out/r4/bake

The two JSONs are engine_table rows (--stop-after bake) from main and from this branch. Per asset:
  * how far the maps differ: angle between the two normal maps (texels inside the charts), AO difference
  * each bake under both checks: the stage's own render check (raster.py, Lambert, no shadows) and the old
    Cycles check (Blender as a test tool, scripts/r4/blender_render_check.py), so a change in the number can be
    told apart from a change in the check
  * images: <asset>_maps.jpg (normal + AO, before | after | difference) and <asset>_turntable.jpg (high-poly,
    quads + before map, quads + after map, from 6 sides), plus overview sheets
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "engine"))
sys.path.insert(0, str(REPO / "engine" / "tests"))  # blender_tools: Blender as a test tool

import blender_tools as BL  # noqa: E402
from i23d import mikk  # noqa: E402
from i23d import raybake as RB  # noqa: E402
from i23d.stages import bake as BK  # noqa: E402


def low_mesh(d: Path):
    z = np.load(d / "low.npz")
    V, T, uv = z["verts"].astype(np.float64), z["corners"].reshape(-1, 3).astype(np.int64), z["uv"].reshape(-1, 3, 2)
    N = mikk.vertex_normals(V, T)
    return V, T, uv, N, mikk.tangents(V, T, uv, N)


def map_diff(old: Path, new: Path, T, uv) -> dict:
    no = np.asarray(Image.open(old / "normal.png").convert("RGB"), np.float64) / 127.5 - 1
    nn = np.asarray(Image.open(new / "normal.png").convert("RGB"), np.float64) / 127.5 - 1
    res = no.shape[0]
    rr, cc, _, _ = RB._texels(T, uv, res)
    a, b = no[rr, cc], nn[rr, cc]
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    ang = np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1)))
    ao_o = np.asarray(Image.open(old / "ao.png").convert("L"), np.float64)[rr, cc] / 255
    ao_n = np.asarray(Image.open(new / "ao.png").convert("L"), np.float64)[rr, cc] / 255
    return {"normal_deg_mean": round(float(ang.mean()), 2), "normal_deg_p95": round(float(np.percentile(ang, 95)), 2),
            "ao_mean_before": round(float(ao_o.mean()), 3), "ao_mean_after": round(float(ao_n.mean()), 3),
            "ao_absdiff": round(float(np.abs(ao_o - ao_n).mean()), 3),
            "ao_corr": round(float(np.corrcoef(ao_o, ao_n)[0, 1]), 3) if ao_o.std() > 0 and ao_n.std() > 0 else None}


def raster_check(d_maps: Path, hV, hF, low, tmp: Path) -> dict:
    V, T, uv, N, tan = low
    tmp.mkdir(parents=True, exist_ok=True)
    BK.check_renders(tmp, hV, hF, V, T, N, tan, uv, d_maps / "normal.png")
    return BK.compare(tmp, V)


def cycles_check(d_maps: Path, low_npz: Path, high_npz: Path, tmp: Path) -> dict:
    tmp.mkdir(parents=True, exist_ok=True)
    job = {"low": str(low_npz), "high": str(high_npz), "normal": str(d_maps / "normal.png"), "out_dir": str(tmp),
           "views": BK.VIEWS, "view_res": 384, "device": "auto"}
    jp = tmp / "job.json"
    jp.write_text(json.dumps(job), encoding="utf-8")
    exe = BL.find_blender()
    p = subprocess.run([exe, "-b", "--factory-startup", "--python", str(REPO / "scripts" / "r4" / "blender_render_check.py"),
                        "--", str(jp)], capture_output=True, text=True)
    if not (tmp / "done.json").exists():
        raise RuntimeError(p.stdout[-2000:] + p.stderr[-2000:])
    V = np.load(low_npz)["verts"]
    return BK.compare(tmp, V)


def turntable(hV, hF, low, maps: list[Path], out: Path, labels: list[str], n: int = 6, t: int = 256):
    V, T, uv, N, tan = low
    hN = mikk.vertex_normals(hV, hF)
    lo, hi = hV.min(0), hV.max(0)
    centre, radius = (lo + hi) / 2, float(np.linalg.norm(hi - lo)) / 2
    nmaps = [np.asarray(Image.open(m / "normal.png").convert("RGB")) for m in maps]
    rows = 1 + len(maps)
    head = 18
    im = Image.new("RGB", (n * t + 140, rows * t + head), "white")
    dr = ImageDraw.Draw(im)
    for j in range(n):
        v = RB.View(centre, radius, 360 * j / n + 20, 20, t)
        tiles = [RB.render(v, hV, hF, hN)[0]] + [RB.render(v, V, T, N, tan, uv, nm)[0] for nm in nmaps]
        for i, rgba in enumerate(tiles):
            a = Image.fromarray(rgba)
            bg = Image.new("RGBA", a.size, (255, 255, 255, 255))
            im.paste(Image.alpha_composite(bg, a).convert("RGB"), (140 + j * t, head + i * t))
    for i, s in enumerate(["high-poly"] + labels):
        dr.text((6, head + i * t + t // 2), s, fill="black")
    im.save(out, quality=88)


def maps_sheet(old: Path, new: Path, out: Path, title: str, t: int = 384):
    im = Image.new("RGB", (3 * t, 2 * t + 20), "white")
    dr = ImageDraw.Draw(im)
    for r, m in enumerate(("normal", "ao")):
        a = Image.open(old / f"{m}.png").convert("RGB")
        b = Image.open(new / f"{m}.png").convert("RGB")
        diff = np.abs(np.asarray(a, np.int16) - np.asarray(b, np.int16)).max(2)
        dimg = Image.fromarray(np.clip(255 - diff * 8, 0, 255).astype(np.uint8)).convert("RGB")  # x8: 32 levels = black
        for c, x in enumerate((a, b, dimg)):
            im.paste(x.resize((t, t)), (c * t, 20 + r * t))
    dr.text((6, 4), f"{title}: before (Blender Cycles) | after (ray casting) | difference x8 (white = same)", fill="black")
    im.save(out, quality=90)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-cycles", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    before = {r["asset"]: r for r in json.loads(Path(a.before).read_text(encoding="utf-8"))}
    after = {r["asset"]: r for r in json.loads(Path(a.after).read_text(encoding="utf-8"))}
    rows = []
    for asset, ra in after.items():
        rb = before[asset]
        old, new = Path(rb["bake_dir"]), Path(ra["bake_dir"])
        hp = trimesh.load(str(Path(ra["retopo_dir"]) / "highpoly.ply"), force="mesh", process=False)
        hV, hF = np.asarray(hp.vertices, np.float64), np.asarray(hp.faces, np.int64)
        low = low_mesh(new)
        row = {"asset": asset, "before_err": rb["bake_err"], "before_nomap": rb["bake_err_nomap"],
               "after_err": ra["bake_err"], "after_nomap": ra["bake_err_nomap"],
               "before_stage_s": rb["stage_s"]["bake"], "after_stage_s": ra["stage_s"]["bake"]}
        row.update(map_diff(old, new, low[1], low[2]))
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            row["raster_check_before_maps"] = raster_check(old, hV, hF, low, td / "rb")["shading_err"]
            if not a.no_cycles:
                hn = td / "high.npz"
                np.savez(hn, verts=hV.astype(np.float32), sizes=np.full(len(hF), 3, np.int32),
                         corners=hF.ravel().astype(np.int32))
                row["cycles_check_after_maps"] = cycles_check(new, new / "low.npz", hn, td / "ca")["shading_err"]
        maps_sheet(old, new, out / f"{asset}_maps.jpg", asset)
        turntable(hV, hF, low, [old, new], out / f"{asset}_turntable.jpg", ["before map", "after map"])
        rows.append(row)
        print(json.dumps(row), flush=True)
    (out / "ab.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")

    def mean(k):
        v = [r[k] for r in rows if r.get(k) is not None]
        return round(sum(v) / len(v), 2) if v else ""

    lines = ["| asset | before: Cycles bake, Cycles check (no map) | after: ray bake, raster check (no map) | "
             "before maps, raster check | after maps, Cycles check | normal maps differ, mean / p95 deg | "
             "AO mean before / after | stage s before / after |", "|-|-|-|-|-|-|-|-|"]
    for r in rows:
        lines.append(f"| {r['asset']} | {r['before_err']} ({r['before_nomap']}) | {r['after_err']} ({r['after_nomap']}) | "
                     f"{r['raster_check_before_maps']} | {r.get('cycles_check_after_maps', '')} | "
                     f"{r['normal_deg_mean']} / {r['normal_deg_p95']} | {r['ao_mean_before']} / {r['ao_mean_after']} | "
                     f"{r['before_stage_s']} / {r['after_stage_s']} |")
    lines.append(f"| **mean** | {mean('before_err')} ({mean('before_nomap')}) | {mean('after_err')} ({mean('after_nomap')}) | "
                 f"{mean('raster_check_before_maps')} | {mean('cycles_check_after_maps')} | "
                 f"{mean('normal_deg_mean')} / {mean('normal_deg_p95')} | {mean('ao_mean_before')} / {mean('ao_mean_after')} | "
                 f"{mean('before_stage_s')} / {mean('after_stage_s')} |")
    (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    # overview: every asset's turntable, stacked
    tts = [Image.open(out / f"{r['asset']}_turntable.jpg") for r in rows]
    if tts:
        w = max(x.width for x in tts)
        ov = Image.new("RGB", (w, sum(x.height for x in tts)), "white")
        y = 0
        for x in tts:
            ov.paste(x, (0, y))
            y += x.height
        ov.thumbnail((1600, 100000))
        ov.save(out / "turntables_overview.jpg", quality=85)
    return 0


if __name__ == "__main__":
    sys.exit(main())
