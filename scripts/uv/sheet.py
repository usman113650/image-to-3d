"""M5 review sheets: per asset, the UV layout (charts and polygon edges), the high-poly and the quads with the
baked normal map side by side, and the normal and AO maps. Plus one overview of all assets.

  review_sheets(rows, out_dir)   rows from scripts/regression/engine_table.py (need uv_dir and bake_dir)
  python scripts/uv/sheet.py <stages_dir> <out_dir>   for scripts/uv/run_stages.py output
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "engine"))
sys.path.insert(0, str(Path(__file__).parent))

from draw import layout  # noqa: E402
from i23d import blender as BL  # noqa: E402

T = 400


def _render(p):
    im = Image.open(p).convert("RGBA").resize((T, T))
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, im).convert("RGB")


def one(asset: str, uv_dir: Path, bake_dir: Path, uvm: dict, bm: dict) -> Image.Image:
    V, F, uv = BL.load_mesh(uv_dir / "uvmesh.npz")
    head = 46
    im = Image.new("RGB", (5 * T, head + 2 * T), "white")
    dr = ImageDraw.Draw(im)
    dr.text((8, 6), f"{asset}: {uvm['res']} px texture, {uvm['px_per_m']:.0f} px/m (target {uvm['target_px_per_m']}), "
            f"fill {uvm['coverage']:.2f}, {uvm['islands']} charts, stretch {uvm['stretch']:.3f}, "
            f"flipped {uvm['flipped']}, overlap {uvm['overlap_px']} px", fill="black")
    dr.text((8, 24), f"shading difference to the high-poly: {bm['shading_err']} % with the normal map, "
            f"{bm['shading_err_nomap']} % without ({bm['gap_closed_pct']} % of it closed); baked on {bm.get('device')}",
            fill=(60, 60, 60))
    im.paste(layout(F, uv, 2 * T), (0, head))
    for i, tag in enumerate(("high", "lowmap")):
        for v in range(2):
            im.paste(_render(bake_dir / f"render_{v}_{tag}.png"), (2 * T + i * T, head + v * T))
    for j, m in enumerate(("normal", "ao")):
        p = bake_dir / f"{m}.png"
        if p.exists():
            im.paste(Image.open(p).convert("RGB").resize((T, T)), (4 * T, head + j * T))
    for x, s in ((2 * T, "high-poly"), (3 * T, "quads + normal map"), (4 * T, "normal / AO")):
        dr.text((x + 6, head + 4), s, fill="black")
    return im


def _metrics(d: Path) -> dict:
    """Metrics from a stage's result.json: the cache wraps the result ({"stage", "key", "result"}),
    scripts/uv/run_stages.py writes it bare."""
    j = json.loads((d / "result.json").read_text(encoding="utf-8"))
    return j.get("result", j)["metrics"]


def review_sheets(rows: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    thumbs = []
    for r in rows:
        if "uv_dir" not in r or "bake_dir" not in r:
            continue
        ud, bd = Path(r["uv_dir"]), Path(r["bake_dir"])
        uvm, bm = _metrics(ud), _metrics(bd)
        im = one(r["asset"], ud, bd, uvm, bm)
        im.save(out / f"{r['asset']}.jpg", quality=90)
        thumbs.append(im.resize((im.width // 2, im.height // 2)))
    if thumbs:
        w, h = thumbs[0].size
        ov = Image.new("RGB", (2 * w, ((len(thumbs) + 1) // 2) * h), "white")
        for i, t in enumerate(thumbs):
            ov.paste(t, ((i % 2) * w, (i // 2) * h))
        ov.save(out / "overview.jpg", quality=88)
    print(f"review sheets: {out}")


if __name__ == "__main__":
    st, out = Path(sys.argv[1]), Path(sys.argv[2])
    rows = [{"asset": d.name, "uv_dir": str(d / "uv"), "bake_dir": str(d / "bake")}
            for d in sorted(st.iterdir()) if (d / "bake" / "result.json").exists()]
    review_sheets(rows, out)
