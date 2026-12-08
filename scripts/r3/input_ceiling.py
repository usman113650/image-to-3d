"""How far the input image itself is from the true colour: the floor of the texture score without de-lighting.

  C:/i23d/venv/Scripts/python.exe scripts/r3/input_ceiling.py [--out D:/i23d_out/r3/ceiling.json]

For every object in datasets/ai: the truth image (the hero for one image, the front for 4 views) is drawn by the
same camera as gt/albedo/view_<input>.png, so the lit image and the true albedo line up pixel for pixel (the truth
images keep the true shape). Reported per object: mean |sRGB| difference over pixels both cut-outs cover
("raw"), and after one best gain per channel ("gain": what is left once exposure and colour cast are taken out,
i.e. the shading). A texture copied perfectly from the image scores about "raw"; doing better needs de-lighting.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
AI = REPO / "datasets" / "ai"
CASES = {"AI_one_image": ("00.png", "view_AI_one_image_00.png"),
         "AI_multi": ("00_front.png", "view_AI_multi_00_front.png")}


def one(obj: Path, inp: str, img_name: str, truth_name: str) -> dict:
    truth = np.asarray(Image.open(obj / "gt" / "albedo" / truth_name).convert("RGBA"), np.float32) / 255
    W, H = truth.shape[1], truth.shape[0]
    img = np.asarray(Image.open(obj / "inputs" / inp / img_name).convert("RGB").resize((W, H), Image.LANCZOS),
                     np.float32) / 255
    mask = np.asarray(Image.open(obj / "inputs" / inp / "masks" / img_name).convert("L").resize((W, H)),
                      np.float32) / 255
    m = (truth[..., 3] > 0.5) & (mask > 0.5)
    a, t = img[m], truth[..., :3][m]
    raw = float(np.abs(a - t).mean())
    g = (a * t).sum(0) / np.maximum((a * a).sum(0), 1e-9)
    gain = float(np.abs(a * g - t).mean())
    return {"raw": round(raw, 4), "gain": round(gain, 4), "gain_rgb": [round(float(x), 3) for x in g]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="D:/i23d_out/r3/ceiling.json")
    a = ap.parse_args()
    objs = json.loads((AI / "sources.json").read_text(encoding="utf-8"))["objects"]
    res = {}
    for o in objs:
        for inp, (img, tv) in CASES.items():
            res.setdefault(inp, {})[o["id"]] = one(AI / o["id"], inp, img, tv)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    for inp, d in res.items():
        print(inp, "mean raw", round(np.mean([v["raw"] for v in d.values()]), 4),
              "mean gain", round(np.mean([v["gain"] for v in d.values()]), 4))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
