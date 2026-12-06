"""Build the AI-like test set (R0): every regression and bulk object rendered with AI images' faults, with ground truth.

  C:/i23d/venv/Scripts/python.exe scripts/ai/build.py [ids...] [--samples 64] [--strength 1.0] [--sheet-only]
                                                      [--keep-going]

For each object in datasets/ai/sources.json:
1. scripts/ai/render.py in Blender (below-normal priority) renders the hero image, the four multi-view images and
   the true-colour views into datasets/ai/<id>/ (see that file for the faults per view);
2. the 2D faults are added here, per image, from the same seed: softer or sharper, more or less saturated and
   contrasty, and in some non-truth views a patch of detail smoothed away (inpainted), as AI images lose detail;
   then the image is flattened on white and its cut-out kept in masks/;
3. the ground-truth mesh is copied from the source set (same placement, so the true-colour cameras fit it);
4. meta.json is written in the regression set's format, so the engine scripts read it with I23D_SET=ai.
Then contact_sheet.png (every object) and compare_sheet.jpg (real AI multi-view images next to ours).

Needs Blender (BLENDER env var or the default 4.5 path), the source sets' raw/ folders (scripts/regression/fetch.py
with I23D_SET=regression and I23D_SET=bulk) and Hunyuan3D-2's example images for the comparison sheet.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

REPO = Path(__file__).resolve().parents[2]
AI = REPO / "datasets" / "ai"
BLENDER = os.environ.get("BLENDER", r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe")
HY_MV = Path(os.environ.get("HY_MV", r"C:\i23d\third_party\Hunyuan3D-2\assets\example_mv_images"))
TRUTH = {"AI_one_image/00.png", "AI_multi/00_front.png"}  # true shape; an AI model's own input or hero image
BELOW_NORMAL = 0x00004000
RAW = Path(os.environ.get("I23D_AI_RAW", "D:/i23d_out/r0/renders"))  # untouched renders, for --post-only


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def post_params(rng: random.Random, truth: bool) -> dict:
    p = {"saturation": rng.uniform(1.0, 1.2) if truth else rng.uniform(0.9, 1.25),
         "contrast": rng.uniform(1.0, 1.08) if truth else rng.uniform(0.95, 1.12)}
    if rng.random() < 0.3:
        p["sharpen_pct"] = rng.randint(40, 120)
    else:
        p["blur_px"] = rng.uniform(0.0, 0.6) if truth else rng.uniform(0.2, 1.5)
    if not truth and rng.random() < 0.5:
        p["smooth_away"] = {"radius_frac": rng.uniform(0.025, 0.05), "pick": rng.random()}
    return p


def post(png: Path, p: dict, keep: Path | None = None) -> dict:
    """2D faults on one RGBA render; writes RGB on white and the cut-out to masks/. The untouched render is copied
    to `keep` first (outside the repo), so the 2D step can be redone with --post-only without rendering again."""
    if keep is not None:
        keep.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(png, keep)
    im = Image.open(png).convert("RGBA")
    alpha = im.getchannel("A")
    mask_dir = png.parent / "masks"
    mask_dir.mkdir(exist_ok=True)
    alpha.save(mask_dir / png.name, optimize=True)
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    bg.alpha_composite(im)
    rgb = bg.convert("RGB")
    done = dict(p)
    if "smooth_away" in p:  # inpaint a disc well inside the object: a detail that this view has lost
        m = np.asarray(alpha) > 127
        r = int(p["smooth_away"]["radius_frac"] * im.width)
        inner = cv2.erode(m.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0
        ys, xs = np.nonzero(inner)
        if len(ys):
            i = int(p["smooth_away"]["pick"] * len(ys))
            hole = np.zeros(m.shape, np.uint8)
            cv2.circle(hole, (int(xs[i]), int(ys[i])), r, 255, -1)
            a = cv2.inpaint(np.asarray(rgb)[:, :, ::-1].copy(), hole, 7, cv2.INPAINT_TELEA)
            rgb = Image.fromarray(a[:, :, ::-1].copy())
            done["smooth_away"] = {**p["smooth_away"], "centre_px": [int(xs[i]), int(ys[i])], "radius_px": r}
        else:
            done.pop("smooth_away")
    if "blur_px" in p and p["blur_px"] > 0.05:
        rgb = rgb.filter(ImageFilter.GaussianBlur(p["blur_px"]))
    if "sharpen_pct" in p:
        rgb = rgb.filter(ImageFilter.UnsharpMask(radius=2, percent=p["sharpen_pct"], threshold=2))
    rgb = ImageEnhance.Color(rgb).enhance(p["saturation"])
    rgb = ImageEnhance.Contrast(rgb).enhance(p["contrast"])
    # AI images sit on clean white: the tone changes apply to the object only (contrast < 1 would grey the
    # background), using the cut-out softened as much as the image was, so the edge stays as soft as the image
    a = alpha.filter(ImageFilter.GaussianBlur(p["blur_px"])) if p.get("blur_px", 0) > 0.05 else alpha
    rgb = Image.composite(rgb, Image.new("RGB", im.size, "white"), a)
    rgb.save(png, optimize=True)
    return done


def finish(o: dict, out: Path, from_raw: bool) -> None:
    """2D faults, ground-truth mesh and meta.json for one rendered object."""
    src = REPO / "datasets" / o["from"] / o["id"]
    info = json.loads((out / "ai_render.json").read_text(encoding="utf-8"))
    rng = random.Random(info["seed"] * 7 + 1)
    for key in sorted(info["views"]):
        raw = RAW / o["id"] / key
        if from_raw:
            shutil.copyfile(raw, out / "inputs" / key)
        info["views"][key]["post"] = post(out / "inputs" / key, post_params(rng, key in TRUTH),
                                          None if from_raw else raw)
    (out / "ai_render.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    (out / "gt").mkdir(exist_ok=True)
    shutil.copyfile(src / "gt" / "mesh.glb", out / "gt" / "mesh.glb")
    sm = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    multi = sorted(p.relative_to(out).as_posix() for p in (out / "inputs" / "AI_multi").glob("*.png"))
    meta = {
        "id": o["id"], "name": sm["name"], "class": sm["class"], "size_hint": sm["size_hint"],
        "real_size_m": sm["real_size_m"], "organic": bool(o.get("organic")),
        "source": {"set": o["from"], **sm["source"]},
        "ground_truth": {**sm["ground_truth"], "sha256": sha256(out / "gt" / "mesh.glb"),
                         "albedo_views": sorted(info["gt_views"]),
                         "albedo_note": "true base colour (no light), undeformed object, 512 px; cameras in "
                                        "ai_render.json gt_views"},
        "inputs": {"AI_one_image": ["inputs/AI_one_image/00.png"], "AI_multi": multi,
                   "AI_two_views": [m for m in multi if m.endswith(("00_front.png", "02_back.png"))]},
        "truth_views": sorted(TRUTH),
        "faults": "ai_render.json views: camera, lens, light, shape change, extra detail, 2D post",
        "rendered_with": f"Blender {info['blender']}, Cycles, {info['device']}",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")


def build_one(o: dict, samples: int, strength: float) -> None:
    out = AI / o["id"]
    out.mkdir(parents=True, exist_ok=True)
    cmd = [BLENDER, "-b", "--factory-startup", "--python", str(REPO / "scripts" / "ai" / "render.py"), "--",
           o["from"], o["id"], str(out), "--samples", str(samples), "--strength", str(strength)]
    log = out / "_render.log"
    with open(log, "w", encoding="utf-8") as f:
        subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT,
                       creationflags=BELOW_NORMAL if os.name == "nt" else 0)
    log.unlink()
    finish(o, out, False)


def white(p: Path) -> Image.Image:
    im = Image.open(p).convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    bg.alpha_composite(im)
    return bg.convert("RGB")


def square(im: Image.Image, t: int) -> Image.Image:
    s = max(im.size)
    bg = Image.new("RGB", (s, s), "white")
    bg.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
    return bg.resize((t, t), Image.LANCZOS)


def contact_sheet(objs: list[dict]) -> Path:
    t, label_w, head = 150, 150, 22
    cols = ["AI_one_image/00.png", "AI_multi/00_front.png", "AI_multi/01_right.png", "AI_multi/02_back.png",
            "AI_multi/03_left.png", "gt turn_000", "gt turn_090"]
    sheet = Image.new("RGB", (label_w + t * len(cols), head + t * len(objs)), "white")
    d = ImageDraw.Draw(sheet)
    for j, c in enumerate(cols):
        d.text((label_w + j * t + 4, 5), c.replace("AI_multi/", "multi ").replace("AI_one_image/00.png", "hero"),
               fill="black")
    for i, o in enumerate(objs):
        y = head + i * t
        info = json.loads((AI / o["id"] / "ai_render.json").read_text(encoding="utf-8"))
        d.text((6, y + 6), o["id"], fill="black")
        d.text((6, y + 22), f"from {o['from']}", fill="gray")
        for j, c in enumerate(cols):
            if c.startswith("gt "):
                p = AI / o["id"] / "gt" / "albedo" / f"{c[3:]}.png"
                if p.exists():
                    sheet.paste(white(p).resize((t, t)), (label_w + j * t, y))
                continue
            p = AI / o["id"] / "inputs" / c
            if p.exists():
                sheet.paste(Image.open(p).convert("RGB").resize((t, t), Image.LANCZOS), (label_w + j * t, y))
                v = info["views"][c]
                lens = "ortho" if v["lens_mm"] is None else f"{v['lens_mm']:.0f}mm"
                tag = f"{v['az_deg']:.0f}deg {lens}"
                if v.get("shape"):
                    tag += f" s{v['shape']['max_move_pct']:.1f}%"
                if v.get("detail"):
                    tag += " +d"
                if v.get("post", {}).get("smooth_away"):
                    tag += " -d"
                d.text((label_w + j * t + 3, y + t - 13), tag, fill=(120, 0, 0))
    path = AI / "contact_sheet.png"
    sheet.save(path, optimize=True)
    return path


def compare_sheet(objs: list[dict], n: int = 6) -> Path | None:
    """Real AI multi-view sets (Hunyuan3D-2's examples: front, left, back) beside ours in the same layout.
    Hunyuan's 'left' shows the object's right side as image-left, which is our 01_right."""
    if not HY_MV.exists():
        return None
    t, gap, head = 170, 30, 26
    real = sorted((d for d in HY_MV.iterdir() if d.is_dir()), key=lambda d: int(d.name) if d.name.isdigit() else 0)[:n]
    ours = objs[:: max(1, len(objs) // n)][:n]
    w = 3 * t * 2 + gap
    sheet = Image.new("RGB", (w, head + t * n), "white")
    dr = ImageDraw.Draw(sheet)
    dr.text((6, 6), "Real AI multi-view (Hunyuan3D-2 examples): front, left, back", fill="black")
    dr.text((3 * t + gap + 6, 6), "Ours (AI-like renders): 00_front, 01_right, 02_back", fill="black")
    for i in range(n):
        y = head + i * t
        if i < len(real):
            for j, nm in enumerate(("front", "left", "back")):
                p = real[i] / f"{nm}.png"
                if p.exists():
                    sheet.paste(square(white(p), t), (j * t, y))
        if i < len(ours):
            for j, nm in enumerate(("00_front", "01_right", "02_back")):
                p = AI / ours[i]["id"] / "inputs" / "AI_multi" / f"{nm}.png"
                if p.exists():
                    sheet.paste(Image.open(p).convert("RGB").resize((t, t), Image.LANCZOS), (3 * t + gap + j * t, y))
    path = AI / "compare_sheet.jpg"
    sheet.save(path, quality=90)
    return path


def main() -> int:
    argv = sys.argv[1:]
    val = lambda k, dflt: argv[argv.index(k) + 1] if k in argv else dflt  # noqa: E731
    samples, strength = int(val("--samples", 64)), float(val("--strength", 1.0))
    flags = {"--samples", "--strength"}
    ids = [x for i, x in enumerate(argv) if not x.startswith("--") and (i == 0 or argv[i - 1] not in flags)]
    src = json.loads((AI / "sources.json").read_text(encoding="utf-8"))
    objs = [o for o in src["objects"] if not ids or o["id"] in ids]
    if "--post-only" in argv:  # redo the 2D faults from the kept renders, no Blender
        for o in objs:
            finish(o, AI / o["id"], True)
            print(f"== {o['id']} post", flush=True)
    elif "--sheet-only" not in argv:
        for o in objs:
            t = time.perf_counter()
            try:
                build_one(o, samples, strength)
            except Exception as e:  # noqa: BLE001
                print(f"== {o['id']} FAILED: {e!r}", flush=True)
                if "--keep-going" not in argv:
                    raise
                continue
            print(f"== {o['id']} {time.perf_counter() - t:.0f} s", flush=True)
    done = [o for o in src["objects"] if (AI / o["id"] / "meta.json").exists()]
    print("contact sheet:", contact_sheet(done))
    print("compare sheet:", compare_sheet(done))
    return 0


if __name__ == "__main__":
    sys.exit(main())
