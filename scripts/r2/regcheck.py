"""R2 on the regression set (clean photos): does a texturing method hurt where the inputs agree?

The regression objects have true textures but no true-colour renders, so each method's base colour is scored
per texel against the true base colour (scripts/materials/gtref.py: texels whose point lies on the true surface),
as scripts/materials/run.py does. Shapes, UVs and bakes are the ones the regression runs made
(D:/i23d_out/runs/regression_<object>_<input>/report.json); `base` is that run's own texture.

  C:/i23d/venv/Scripts/python.exe scripts/r2/regcheck.py --methods base,t1fb,t2,t3 [--inputs B_few_photos]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "engine"), str(REPO / "scripts" / "materials"), str(REPO / "scripts" / "ai"),
                str(Path(__file__).parent)]

from bakeoff import GPU, make  # noqa: E402
from gtref import GT  # noqa: E402

from i23d import texture as TX  # noqa: E402
from i23d.texturing import load_stage_dirs  # noqa: E402

ASSETS = ["apple", "armchair", "bucket", "bust", "drill", "hammer", "school_chair", "tv", "vase", "watering_can"]


def lvl_err(ours, truth_):
    """Error after the best single gain per channel in linear light (as scripts/materials/run.py)."""
    a, b = TX.srgb_to_linear(ours), TX.srgb_to_linear(truth_)
    g = (a * b).sum(0) / np.maximum((a * a).sum(0), 1e-9)
    return float(np.abs(TX.linear_to_srgb(a * g) - truth_).mean())


def truth(asset: str, tin, cache: Path):
    f = cache / f"{asset}_{tin.res}_{len(tin.V)}.npz"
    if f.exists():
        z = np.load(f)
        return z["ok"], z["col"]
    gt = GT(asset, np.asarray(tin.QV))  # the retopo quads' vertices, as scripts/materials/run.py aligns them
    ok, _, col, _, _ = gt.lookup(tin.atlas.pos)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, ok=ok, col=col)
    return ok, col


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="base,t1fb,t2")
    ap.add_argument("--inputs", default="B_few_photos,A_one_photo")
    ap.add_argument("--assets", default=",".join(ASSETS))
    ap.add_argument("--out", default="D:/i23d_out/r2/regression")
    a = ap.parse_args()
    import psutil

    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rp = out / "rows.json"
    rows = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else []
    done = {(r["asset"], r["input"], r["method"]) for r in rows if not r.get("error")}
    rows = [r for r in rows if (r["asset"], r["input"], r["method"]) in done]
    holder: dict = {}

    def get_painter():
        if "p" not in holder:
            from i23d.texturing.paint import Painter

            holder["p"] = Painter()
        return holder["p"]

    for inp in a.inputs.split(","):
        for asset in a.assets.split(","):
            todo = [m for m in a.methods.split(",") if (asset, inp, m) not in done]
            rep = Path("D:/i23d_out/runs") / f"regression_{asset}_{inp}" / "report.json"
            if not todo or not rep.exists():
                continue
            st = json.loads(rep.read_text(encoding="utf-8"))["stages"]
            if not all(k in st for k in ("prepare", "retopo", "bake", "materials")):
                print(f"{asset} {inp}: incomplete run", flush=True)
                continue
            d = {k: Path(v["dir"]) for k, v in st.items()}
            tin = load_stage_dirs(d["prepare"], d["retopo"], d["bake"])
            ok, col = truth(asset, tin, out / "_gt")
            od = out / inp / asset
            od.mkdir(parents=True, exist_ok=True)
            for m in todo:
                row = {"asset": asset, "input": inp, "method": m}
                try:
                    if m == "base":
                        img = np.asarray(Image.open(d["materials"] / "basecolor.png").convert("RGB"), np.float32) / 255
                        if img.shape[0] != tin.res:
                            img = np.asarray(Image.fromarray((img * 255).astype(np.uint8)).resize(
                                (tin.res, tin.res), Image.LANCZOS), np.float32) / 255
                        info = {}
                    elif m.startswith("lab:"):  # an R3 texlab variant, e.g. lab:proj_dl90
                        sys.path.insert(0, str(REPO / "scripts" / "r3"))
                        from texlab import make as lab_make

                        img, info = lab_make(m[4:], tin)
                        Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)).save(
                            od / f"{m[4:]}.png")
                    else:
                        t0 = time.perf_counter()
                        img, info = make(m, tin, get_painter if m in GPU else None, od)
                        info.pop("_keep", None)
                        info.setdefault("seconds", round(time.perf_counter() - t0, 1))
                        Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)).save(od / f"{m}.png")
                    b = img[tin.atlas.mask]
                    row.update(info)
                    row["albedo_err"] = round(float(np.abs(b[ok] - col[ok]).mean()), 4)
                    row["albedo_err_lvl"] = round(lvl_err(b[ok], col[ok]), 4)
                except Exception as e:  # report, keep going
                    row["error"] = f"{type(e).__name__}: {e}"
                    row["trace"] = traceback.format_exc()[-1500:]
                rows.append(row)
                rp.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
                print(json.dumps({k: row.get(k) for k in ("asset", "input", "method", "albedo_err", "albedo_err_lvl",
                                                           "seconds", "error")}), flush=True)
    report(rows, out)
    return 0


def report(rows, out: Path) -> None:
    lines = ["# R2 on the regression set (clean photos)", "",
             "Base colour error per texel against the true texture (sRGB 0-1; `lvl`: after one gain per channel, "
             "since exposure can't be known from photos). Lower is better.", ""]
    for inp in dict.fromkeys(r["input"] for r in rows):
        rs = [r for r in rows if r["input"] == inp and not r.get("error")]
        ms = list(dict.fromkeys(r["method"] for r in rs))
        assets = list(dict.fromkeys(r["asset"] for r in rs))
        by = {(r["asset"], r["method"]): r for r in rs}
        lines += [f"## {inp}", "", "| object | " + " | ".join(ms) + " |", "|-|" + "-|" * len(ms)]
        for a_ in assets:
            lines.append(f"| {a_} | " + " | ".join(
                f"{by[(a_, m)]['albedo_err']:.3f} / {by[(a_, m)]['albedo_err_lvl']:.3f}" if (a_, m) in by else ""
                for m in ms) + " |")
        common = [a_ for a_ in assets if all((a_, m) in by for m in ms)]
        if common:
            lines.append(f"| **mean ({len(common)})** | " + " | ".join(
                f"{np.mean([by[(a_, m)]['albedo_err'] for a_ in common]):.3f} / "
                f"{np.mean([by[(a_, m)]['albedo_err_lvl'] for a_ in common]):.3f}" for m in ms) + " |")
        lines.append("")
    (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    raise SystemExit(main())
