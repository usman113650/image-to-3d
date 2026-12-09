"""Per-region roughness / metal on the regression set (true textures): what a colour region tells about its material.

  C:/i23d/venv/Scripts/python.exe scripts/r3/orm_study.py [--input B_few_photos] [--out D:/i23d_out/r3/orm]

Uses the finished regression runs (D:/i23d_out/runs/regression_<asset>_<input>/report.json): their base colour,
lit colour and texel positions; the truth per texel from scripts/materials/gtref.py (true roughness and metal
where the texel lies on the true surface). For each method in engine/i23d/regions.py it reports the mean
|roughness - truth| and |metal - truth| against the old single default (0.5, 0), and per region what it guessed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "engine"), str(REPO / "scripts" / "materials")]

from gtref import GT  # noqa: E402

from i23d import regions as RG  # noqa: E402
from i23d.texturing import load_stage_dirs  # noqa: E402

ASSETS = "apple,armchair,bucket,bust,drill,hammer,school_chair,tv,vase,watering_can"


def truth(asset, tin, cache: Path):
    f = cache / f"{asset}_{tin.res}_{len(tin.V)}_orm.npz"
    if f.exists():
        z = np.load(f)
        return z["ok"], z["col"], z["rough"], z["metal"]
    gt = GT(asset, np.asarray(tin.QV))
    ok, _, col, rough, metal = gt.lookup(tin.atlas.pos)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, ok=ok, col=col, rough=rough, metal=metal)
    return ok, col, rough, metal


def texels(img_path: Path, tin) -> np.ndarray:
    img = Image.open(img_path).convert("RGB")
    if img.size[0] != tin.res:
        img = img.resize((tin.res, tin.res), Image.BILINEAR)
    a = np.asarray(img, np.float32) / 255
    iy, ix = np.nonzero(tin.atlas.mask)
    return a[iy, ix]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="B_few_photos")
    ap.add_argument("--assets", default=ASSETS)
    ap.add_argument("--out", default="D:/i23d_out/r3/orm")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for asset in a.assets.split(","):
        rep = Path("D:/i23d_out/runs") / f"regression_{asset}_{a.input}" / "report.json"
        if not rep.exists():
            continue
        st = json.loads(rep.read_text(encoding="utf-8"))["stages"]
        d = {k: Path(v["dir"]) for k, v in st.items()}
        tin = load_stage_dirs(d["prepare"], d["retopo"], d["bake"])
        ok, _, rough_t, metal_t = truth(asset, tin, out / "_gt")
        base = texels(d["materials"] / "basecolor.png", tin)
        lit = texels(d["materials"] / "lit.png", tin)
        seen = texels(d["materials"] / "seen.png", tin)[:, 0] > 0.5
        row = {"asset": asset, "gt_metal": round(float(metal_t[ok].mean()), 3),
               "gt_rough": round(float(rough_t[ok].mean()), 3),
               "default_rough_err": round(float(np.abs(0.5 - rough_t[ok]).mean()), 4),
               "default_metal_err": round(float(np.abs(0.0 - metal_t[ok]).mean()), 4)}
        lab, info = RG.regions(base, tin.atlas.pos, seen)
        rr, mm, guess = RG.guess_orm(base, lit, lab, info, tin.atlas.nrm)
        row["auto_rough_err"] = round(float(np.abs(rr[ok] - rough_t[ok]).mean()), 4)
        row["auto_metal_err"] = round(float(np.abs(mm[ok] - metal_t[ok]).mean()), 4)
        row["regions"] = [{**g, "gt_metal": round(float(metal_t[ok & (lab == i)].mean()), 2)
                           if (ok & (lab == i)).any() else None,
                           "gt_rough": round(float(rough_t[ok & (lab == i)].mean()), 2)
                           if (ok & (lab == i)).any() else None} for i, g in enumerate(guess)]
        rows.append(row)
        print(json.dumps(row), flush=True)
        # a picture of the regions on the atlas
        pal = np.array(RG.PALETTE, np.float32)
        img = np.ones((tin.res, tin.res, 3), np.float32)
        iy, ix = np.nonzero(tin.atlas.mask)
        img[iy, ix] = pal[lab % len(pal)]
        Image.fromarray((img * 255).astype(np.uint8)).resize((512, 512)).save(out / f"{asset}_regions.png")
    (out / "rows.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    m = lambda k: np.mean([r[k] for r in rows])  # noqa: E731
    print(f"rough err default {m('default_rough_err'):.4f} -> auto {m('auto_rough_err'):.4f}; "
          f"metal err default {m('default_metal_err'):.4f} -> auto {m('auto_metal_err'):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
