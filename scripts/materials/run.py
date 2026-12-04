"""Run the materials stage on saved earlier results and score it against the true textures.

  python scripts/materials/run.py <in_dir> <bake_dir> <out_dir> [--assets a,b] [--set materials.delight=false]
                                  [--tag name]

<in_dir>/<asset>/ holds quads.obj, highpoly.ply, report.json and prepare/ (the cut-out photos and the prepare
stage's result.json); <bake_dir>/<asset>/bake/ the bake stage's folder (scripts/uv/run_stages.py). Writes
<out_dir>/<asset>/materials/ and one row per asset into <out_dir>/results.json.

Scores against the truth (texels whose point lies on the true surface):
  albedo_err       mean |base colour - true base colour|, sRGB 0-1, all such texels
  albedo_err_seen  the same on texels a photo saw
  albedo_err_lvl   the same after one brightness/tint gain per object (exposure can't be known from photos)
  lit_err_lvl      the projected colour before de-lighting, scored the same way (what de-lighting started from)
  albedo_err_flat  albedo_err_lvl on seen texels where the true colour is flat within 1 % of the size (so the
                   generator's shape error can't swap colours); the main de-lighting score
  lit_err_flat     the same for the projected colour before de-lighting
  rough_err, metal_err   mean |value - truth|
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "engine"))
sys.path.insert(0, str(Path(__file__).parent))

from gtref import GT  # noqa: E402
from i23d import texture as TX  # noqa: E402
from i23d.job import Job  # noqa: E402
from i23d.stage import Context, Output, StageResult  # noqa: E402
from i23d.stages.materials import Materials  # noqa: E402


def load_out(stage, d):
    r = json.loads((d / "result.json").read_text())
    r = r.get("result", r)
    return Output(stage, d, StageResult.from_json(r), stage)


def lvl_err(ours, truth):
    """Error after the best single gain per channel (in linear light)."""
    a, b = TX.srgb_to_linear(ours), TX.srgb_to_linear(truth)
    g = (a * b).sum(0) / np.maximum((a * a).sum(0), 1e-9)
    return float(np.abs(TX.linear_to_srgb(a * g) - truth).mean())


def memo_cameras(cache_dir: Path):
    """Experiments re-run the stage with other settings on the same shape: fit each asset's cameras once."""
    import i23d.stages.materials as M
    from i23d.project import Camera

    real = M.fit_cameras

    def fit(V, polys, masks, **kw):
        f = cache_dir / f"cams_{len(V)}_{float(np.asarray(V).sum()):.6f}.json"
        if f.exists():
            return {v: Camera.from_json(c) for v, c in json.loads(f.read_text()).items()}
        cams = real(V, polys, masks, **kw)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({v: c.to_json() for v, c in cams.items()}))
        return cams

    M.fit_cameras = fit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp", type=Path)
    ap.add_argument("bake", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--assets", default=None)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--tag", default="default")
    ap.add_argument("--no-gt", action="store_true")
    ap.add_argument("--glb", action="store_true", help="also write <asset>/materials/asset.glb")
    ap.add_argument("--memo", action="store_true", help="reuse each asset's fitted cameras between runs")
    a = ap.parse_args()
    if a.memo:
        memo_cameras(a.out / "_cams")
    over = {}
    for s in a.set:
        k, v = s.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        over[k.split(".", 1)[1]] = v
    assets = a.assets.split(",") if a.assets else sorted(p.name for p in a.inp.iterdir() if p.is_dir())
    rp = a.out / "results.json"
    allres = json.loads(rp.read_text()) if rp.exists() else {}
    for asset in assets:
        src = a.inp / asset
        rep = json.loads((src / "report.json").read_text(encoding="utf-8"))["stages"]["retopo"]
        done = {"retopo": Output("retopo", src, StageResult(files={"mesh": "quads.obj", "highpoly": "highpoly.ply"},
                                                            metrics=rep["metrics"]), "retopo"),
                "prepare": load_out("prepare", src / "prepare"),
                "bake": load_out("bake", a.bake / asset / "bake")}
        stage = Materials()
        d = a.out / asset / "materials"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        ctx = Context(Job(images=[src / "report.json"], name=asset), d, done)
        t0 = time.perf_counter()
        res = stage.run(ctx, stage.Params(**over))
        secs = round(time.perf_counter() - t0, 1)
        (d / "result.json").write_text(json.dumps(res.to_json(), indent=1))
        row = {"seconds": secs, **res.metrics, "gates_failed": stage.check_gates(res.metrics),
               "warnings": [w.code for w in res.warnings], "params": over}
        if not a.no_gt:
            row.update(score_gt(asset, done, d, res))
        if a.glb:
            from i23d.stages.export import glb_mesh

            bk = done["bake"]
            glb_mesh(bk.path("low_tris"), bk.dir / "low_normals.npy", bk.path("normal"), bk.path("ao"),
                     d / "basecolor.png", d / "orm.png").export(str(d / "asset.glb"))
        allres.setdefault(a.tag, {})[asset] = row
        print(a.tag, asset, json.dumps(row), flush=True)
        a.out.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(allres, indent=1))


def score_gt(asset, done, d, res):
    from i23d.quality import read_obj

    bake = done["bake"]
    z = np.load(bake.path("low_tris"))
    V, tris, cuv = z["verts"], z["corners"].reshape(-1, 3), z["uv"]
    N = np.load(bake.dir / "low_normals.npy")
    r = int(bake.result.metrics["res"])
    atlas = TX.Atlas(V, tris, cuv, N, r)
    cache = d.parent.parent / "_gt" / f"{asset}_{r}.npz"
    if cache.exists():
        z = np.load(cache)
        ok, flat, col, rough, metal = z["ok"], z["flat"], z["col"], z["rough"], z["metal"]
    else:
        gt = GT(asset, np.asarray(read_obj(done["retopo"].path("mesh"))[0]))
        ok, flat, col, rough, metal = gt.lookup(atlas.pos)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, ok=ok, flat=flat, col=col, rough=rough, metal=metal)
    base = np.asarray(Image.open(d / "basecolor.png").convert("RGB"), np.float32)[atlas.mask] / 255
    lit = np.asarray(Image.open(d / "lit.png").convert("RGB"), np.float32)[atlas.mask] / 255
    seen = np.asarray(Image.open(d / "seen.png").convert("L"))[atlas.mask] > 127
    orm = np.asarray(Image.open(d / "orm.png").convert("RGB"), np.float32)[atlas.mask] / 255
    s = ok & seen
    f = flat & seen
    return {
        "gt_on_surface_pct": round(100 * float(ok.mean()), 1),
        "albedo_err": round(float(np.abs(base[ok] - col[ok]).mean()), 4),
        "albedo_err_seen": round(float(np.abs(base[s] - col[s]).mean()), 4),
        "albedo_err_lvl": round(lvl_err(base[ok], col[ok]), 4),
        "flat_pct": round(100 * float(f.mean()), 1),
        "albedo_err_flat": round(lvl_err(base[f], col[f]), 4),
        "lit_err_flat": round(lvl_err(lit[f], col[f]), 4),
        "lit_err": round(float(np.abs(lit[ok] - col[ok]).mean()), 4),
        "lit_err_lvl": round(lvl_err(lit[ok], col[ok]), 4),
        "rough_err": round(float(np.abs(orm[ok, 1] - rough[ok]).mean()), 4),
        "metal_err": round(float(np.abs(orm[ok, 2] - metal[ok]).mean()), 4),
        "gt_rough_mean": round(float(rough[ok].mean()), 3), "gt_metal_mean": round(float(metal[ok].mean()), 3),
    }


if __name__ == "__main__":
    main()
