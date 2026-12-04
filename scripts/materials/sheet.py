"""Review sheets for the materials stage: per object, the input photo (front), the exported .glb rendered in
Blender from 4 turns (render_review.py), and the base colour texture; plus an overview of all objects.

  python scripts/materials/sheet.py <photos_root> <renders_dir> <materials_root> <out_dir>
  photos_root/<asset>/prepare/front.png, renders_dir/<asset>_<i>.png, materials_root/<asset>/materials/basecolor.png
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

photos, renders, mats, out = map(Path, sys.argv[1:5])
out.mkdir(parents=True, exist_ok=True)
T = 300


def on_white(p):
    im = Image.open(p).convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    return Image.alpha_composite(bg, im).convert("RGB").resize((T, T), Image.LANCZOS)


rows = []
for d in sorted(p for p in photos.iterdir() if p.is_dir()):
    a = d.name
    tiles = [on_white(d / "prepare" / "front.png")] + [on_white(renders / f"{a}_{i}.png") for i in range(4)]
    tiles.append(Image.open(mats / a / "materials" / "basecolor.png").convert("RGB").resize((T, T), Image.LANCZOS))
    row = Image.new("RGB", (T * len(tiles), T + 22), "white")
    for i, t in enumerate(tiles):
        row.paste(t, (i * T, 22))
    dr = ImageDraw.Draw(row)
    for i, s in enumerate(["input photo (front)", "Blender: .glb, 35°", "125°", "215°", "305°", "base colour texture"]):
        dr.text((i * T + 6, 5), (a + " | " if i == 0 else "") + s, fill="black")
    row.save(out / f"{a}.jpg", quality=88)
    rows.append(row)
sheet = Image.new("RGB", (rows[0].width // 2, sum(r.height for r in rows) // 2), "white")
y = 0
for r in rows:
    sheet.paste(r.resize((r.width // 2, r.height // 2)), (0, y))
    y += r.height // 2
sheet.save(out / "overview.jpg", quality=88)
