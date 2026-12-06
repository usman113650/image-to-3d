"""M10: the bake check's shading error at several blur scales, from the renders the bake stage already made.

  python scripts/m10/bake_metric.py docs/speed/final/reg_new.json docs/m10/smoke/rows_first.json ... [--json out]

The bake stage compares the low-poly-with-map render to the high-poly render pixel by pixel (mean absolute grey
difference, % of white). A generated high-poly often has fine surface noise, finer than one texel of the
size-budget texture, so no normal map can carry it, and a half-pixel shift of that noise counts as error. This
prints the error with both renders first smoothed by a Gaussian of sigma px (inside the object only), for
sigma 0 (the current number), 0.75, 1, 1.5, 2, next to the texel size in render pixels, so the gate can compare
at the scale the map can hold. Reads rows.json files (bulk/engine_table output) for asset names and bake dirs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

SIGMAS = (0.0, 0.75, 1.0, 1.5, 2.0)


def grey(path: Path):
    a = np.asarray(Image.open(path).convert("RGBA"), np.float32) / 255
    return a[..., :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32), a[..., 3] > 0.5


def smooth(g, m, s):
    if s == 0:
        return g
    w = gaussian_filter(m.astype(np.float32), s)
    return gaussian_filter(g * m, s) / np.maximum(w, 1e-6)


def errors(d: Path) -> dict | None:
    out = {s: ([], []) for s in SIGMAS}
    i = 0
    while (d / f"render_{i}_high.png").exists():
        gh, mh = grey(d / f"render_{i}_high.png")
        gl, ml = grey(d / f"render_{i}_low.png")
        gm, _ = grey(d / f"render_{i}_lowmap.png")
        m = mh & ml
        for s in SIGMAS:
            h, low, lm = smooth(gh, mh, s), smooth(gl, ml, s), smooth(gm, ml, s)
            out[s][0].append(float(np.abs(lm - h)[m].mean()))
            out[s][1].append(float(np.abs(low - h)[m].mean()))
        i += 1
    if i == 0:
        return None
    return {str(s): {"err": round(100 * np.mean(a), 2), "err_nomap": round(100 * np.mean(b), 2)}
            for s, (a, b) in out.items()}


def diff_image(d: Path, out: Path) -> None:
    """Per view: high-poly, low + map, and |difference| x4 (white = 25 % grey or more), side by side."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tiles = []
    i = 0
    while (d / f"render_{i}_high.png").exists():
        gh, mh = grey(d / f"render_{i}_high.png")
        gm, ml = grey(d / f"render_{i}_lowmap.png")
        m = mh & ml
        diff = np.where(m, np.clip(np.abs(gm - gh) * 4, 0, 1), 0)
        row = np.concatenate([gh * mh, gm * ml, diff], 1)
        tiles.append((row * 255).astype(np.uint8))
        i += 1
    Image.fromarray(np.concatenate(tiles, 0)).save(out, quality=88)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", nargs="+")
    ap.add_argument("--json", default=None)
    ap.add_argument("--diff", default=None, help="folder: write a difference image for these assets (--assets)")
    ap.add_argument("--assets", default="", help="comma list of assets for --diff")
    a = ap.parse_args()
    res = {}
    print("| set | asset | " + " | ".join(f"sigma {s}: map (no map)" for s in SIGMAS) + " |")
    print("|-|-|" + "-|" * len(SIGMAS))
    for f in a.rows:
        for r in json.loads(Path(f).read_text(encoding="utf-8")):
            if not r.get("bake_dir"):
                continue
            e = errors(Path(r["bake_dir"]))
            if e is None:
                continue
            res[f"{Path(f).parent.name}/{r['asset']}"] = e
            if a.diff and r["asset"] in a.assets.split(","):
                diff_image(Path(r["bake_dir"]), Path(a.diff) / f"{r['asset']}_diff.jpg")
            print(f"| {Path(f).parent.name} | {r['asset']} | "
                  + " | ".join(f"{e[str(s)]['err']} ({e[str(s)]['err_nomap']})" for s in SIGMAS) + " |", flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
