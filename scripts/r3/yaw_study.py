"""R3: the one-image hero camera, fitted with the old +-25 deg turn and the full-circle search, against the true
azimuth of the render (datasets/ai/<asset>/ai_render.json). Writes D:/i23d_out/r3/yaw.json.

  C:/i23d/venv/Scripts/python.exe scripts/r3/yaw_study.py [--assets a,b]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "engine"))
sys.path.insert(0, str(REPO / "scripts" / "r2"))
sys.path.insert(0, str(REPO / "scripts" / "regression"))

from bakeoff import stage_dirs  # noqa: E402
from engine_table import ASSETS  # noqa: E402

OUT = Path("D:/i23d_out/r3/yaw.json")


def main() -> int:
    from i23d.project import fit_cameras
    from i23d.texturing import _mask, load_stage_dirs

    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", default=",".join(ASSETS))
    a = ap.parse_args()
    rows = json.loads(OUT.read_text()) if OUT.exists() else {}
    for asset in a.assets.split(","):
        if asset in rows:
            continue
        d = stage_dirs(asset, "AI_one_image")
        tin = load_stage_dirs(d["prepare"], d["retopo"], d["bake"])
        (v, img), = tin.views.items()
        m = {v: _mask(img, 256)}
        meta = json.loads((REPO / "datasets/ai" / asset / "ai_render.json").read_text())["views"]["AI_one_image/00.png"]
        r = {"view": v, "true_az": round(meta["az_deg"], 1), "true_elev": round(meta["elev_deg"], 1)}
        for name, yr in (("narrow", 25.0), ("wide", 180.0)):
            c = fit_cameras(np.asarray(tin.QV), tin.QF, m, yaw_range=yr)[v]
            r[name] = {"yaw": round(c.yaw, 1), "pitch": round(c.pitch, 1), "iou": round(c.iou, 4)}
        rows[asset] = r
        OUT.write_text(json.dumps(rows, indent=1))
        print(asset, r, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
