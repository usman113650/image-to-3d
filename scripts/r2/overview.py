"""Side-by-side overview: for each object, the true colour turntable, then each method's (from the per-method
sheets the bake-off wrote: top row truth, bottom row the method).

  C:/i23d/venv/Scripts/python.exe scripts/r2/overview.py <bakeoff out dir[,more dirs]> <png> <methods> <objects>
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

outs, png, methods, assets = [Path(p) for p in sys.argv[1].split(",")], sys.argv[2], sys.argv[3].split(","), sys.argv[4].split(",")
rows = {(r["asset"], r["method"]): r for out in outs for r in json.loads((out / "rows.json").read_text(encoding="utf-8"))}


def sheet_of(a, m):
    return next((o / a / f"{m}_sheet.jpg" for o in outs if (o / a / f"{m}_sheet.jpg").exists()), outs[0] / a / "-")


W = 1400
strips = []
for a in assets:
    first = Image.open(sheet_of(a, methods[0]))
    w, h = first.size
    half = int(h * 0.47)
    k = W / w
    def lab(im, text):
        im = im.resize((W, int(im.height * k)))
        c = Image.new("RGB", (W + 180, im.height), "white")
        c.paste(im, (180, 0))
        ImageDraw.Draw(c).text((6, im.height // 2 - 6), text, fill="black")
        return c
    strips.append(lab(first.crop((0, 0, w, half)), f"{a}\ntruth"))
    for m in methods:
        f = sheet_of(a, m)
        if not f.exists():
            continue
        r = rows.get((a, m), {})
        t = f"{m}\nerr {r.get('tex_hero_err', 0):.3f}\n8 turns {r.get('tex_turns_err', 0):.3f}\nSSIM {r.get('tex_turns_ssim', 0):.2f}"
        strips.append(lab(Image.open(f).crop((0, half, w, h)), t))
    strips.append(Image.new("RGB", (W + 180, 12), (200, 200, 200)))
H = sum(s.height for s in strips)
sheet = Image.new("RGB", (W + 180, H), "white")
y = 0
for s in strips:
    sheet.paste(s, (0, y))
    y += s.height
sheet.save(png, quality=88)
print(sheet.size)
