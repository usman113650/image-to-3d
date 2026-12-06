"""Build the frozen regression set: fetch sources, render every object, write metadata and a contact sheet.

  C:/i23d/venv/Scripts/python.exe scripts/regression/build.py [ids...] [--samples N] [--only A,B,C,D,GT] [--sheet-only]

Needs Blender (BLENDER env var, or the default 4.5 install path) and Pillow.
Writes datasets/regression/<id>/meta.json and datasets/regression/contact_sheet.png.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]
REG = REPO / "datasets" / os.environ.get("I23D_SET", "regression")  # I23D_SET=bulk for the M10 bulk set
BLENDER = os.environ.get("BLENDER", r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe")
METHODS = {
    "A_one_photo": "A. One photo: realistic 3/4 view, room light, plain floor",
    "B_few_photos": "B. Few photos: front, right, back, left, same set-up as A",
    "C_hero": "C. AI-style hero image: one flat-lit 3/4 view on white",
    "D_multiview": "D. Multi-view: flat-lit orthographic front, right, back, left on white (ideal version)",
}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def flatten_on_white(png: Path) -> None:
    """Turn a transparent render into RGB on white, and keep the alpha as masks/<name>."""
    im = Image.open(png)
    if im.mode != "RGBA":
        return
    mask_dir = png.parent / "masks"
    mask_dir.mkdir(exist_ok=True)
    im.getchannel("A").save(mask_dir / png.name, optimize=True)
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    bg.alpha_composite(im)
    bg.convert("RGB").save(png, optimize=True)


def write_meta(obj: dict, lock: dict) -> dict:
    out = REG / obj["id"]
    info = json.loads((out / "render_info.json").read_text(encoding="utf-8"))
    src = lock["assets"][obj["id"]]
    inputs = {}
    for m in METHODS:
        files = sorted(p.relative_to(out).as_posix() for p in (out / "inputs" / m).glob("*.png"))
        inputs[m] = files
    gt = out / "gt" / "mesh.glb"
    meta = {
        "id": obj["id"],
        "name": src["name"],
        "class": obj["class"],
        "size_hint": obj["size_hint"],
        "real_size_m": dict(zip("xyz", info["size_m"])),
        "source": {k: src[k] for k in ("polyhaven_id", "page", "authors", "license", "files_hash", "dimensions_mm", "polycount")},
        "ground_truth": {"file": "gt/mesh.glb", "units": "m", "up": "+Y (glTF), +Z in Blender",
                         "placement": "standing on the floor, centred in x/y, front faces -Y in Blender",
                         "verts": info["verts"], "tris": info["tris"], "sha256": sha256(gt),
                         "note": "game-asset mesh: some fine detail lives only in the normal map, so the renders show slightly more detail than this mesh"},
        "inputs": inputs,
        "cameras": "render_info.json",
        "rendered_with": f"Blender {info['blender']}, Cycles, {info['device']}",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return meta


def contact_sheet(objs: list[dict]) -> Path:
    t = 160
    cols = ["A_one_photo/00.png"] + [f"B_few_photos/{n}.png" for n in ("00_front", "01_right", "02_back", "03_left")] \
        + ["C_hero/00.png"] + [f"D_multiview/{n}.png" for n in ("00_front", "01_right", "02_back", "03_left")]
    label_w, head_h = 170, 24
    sheet = Image.new("RGB", (label_w + t * len(cols), head_h + t * len(objs)), "white")
    d = ImageDraw.Draw(sheet)
    for j, c in enumerate(cols):
        d.text((label_w + j * t + 4, 6), c.split("/")[0][:1] + " " + c.split("/")[1][:-4], fill="black")
    for i, o in enumerate(objs):
        y = head_h + i * t
        meta = json.loads((REG / o["id"] / "meta.json").read_text(encoding="utf-8"))
        s = meta["real_size_m"]
        d.text((6, y + 6), o["id"], fill="black")
        d.text((6, y + 22), f"{s['x']*100:.0f}x{s['y']*100:.0f}x{s['z']*100:.0f} cm", fill="gray")
        d.text((6, y + 38), o["class"][:26], fill="gray")
        for j, c in enumerate(cols):
            p = REG / o["id"] / "inputs" / c
            if p.exists():
                sheet.paste(Image.open(p).convert("RGB").resize((t, t), Image.LANCZOS), (label_w + j * t, y))
    path = REG / "contact_sheet.png"
    sheet.save(path, optimize=True)
    return path


def main() -> int:
    argv = sys.argv[1:]
    samples = argv[argv.index("--samples") + 1] if "--samples" in argv else "128"
    only = argv[argv.index("--only") + 1] if "--only" in argv else "A,B,C,D,GT"
    sheet_only = "--sheet-only" in argv
    ids = [a for a in argv if not a.startswith("--") and a not in (samples, only)]
    src = json.loads((REG / "sources.json").read_text(encoding="utf-8"))
    objs = [o for o in src["objects"] if not ids or o["id"] in ids]
    if not sheet_only:
        subprocess.run([sys.executable, "-I", str(REPO / "scripts" / "regression" / "fetch.py")], check=True)
        lock = json.loads((REG / "sources.lock.json").read_text(encoding="utf-8"))
        for o in objs:
            print(f"== {o['id']}", flush=True)
            subprocess.run([BLENDER, "-b", "--factory-startup", "--python",
                            str(REPO / "scripts" / "regression" / "render.py"), "--", o["id"], "--samples", samples, "--only", only],
                           check=True, stdout=subprocess.DEVNULL)
            for m in ("C_hero", "D_multiview"):
                for p in (REG / o["id"] / "inputs" / m).glob("*.png"):
                    flatten_on_white(p)
            write_meta(o, lock)
    print("contact sheet:", contact_sheet([o for o in src["objects"] if (REG / o["id"] / "meta.json").exists()]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
