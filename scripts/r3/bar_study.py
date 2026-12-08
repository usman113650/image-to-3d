"""What the texture error at the truth view is made of, per object (R3, to set the accuracy bar).

  C:/i23d/venv/Scripts/python.exe scripts/r3/bar_study.py --input AI_one_image [--out D:/i23d_out/r3/bar]

For each finished run (D:/i23d_out/runs/ai_<asset>_<input>/asset.glb):
  albedo      the scorer's number: our base colour at the truth camera vs the true albedo (texture_score.py)
  albedo_rot  the same after the best turn about the up axis (-30..30 deg, 3 deg steps) among poses whose
              Chamfer stays within 15 % of the best: how much is the asset's orientation, not its colour
  image       our base colour vs the lit truth image itself (the hero / front input), at the scorer's pose:
              what is left once the image's own light is not counted against us
  image_rot   the same at the albedo_rot pose
  input       the lit image vs the true albedo (scripts/r3/input_ceiling.py): the floor without de-lighting
Writes rows.json and table.md and a diagnostic sheet per object (truth | ours | ours rotated | input).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "engine"), str(REPO / "scripts" / "ai"), str(REPO / "scripts" / "bakeoff"),
                str(REPO / "scripts" / "regression")]

import texture_score as T  # noqa: E402
from score import chamfer, load_mesh, sample  # noqa: E402

AI = REPO / "datasets" / "ai"
CASES = {"AI_one_image": ("00.png", "gt/albedo/view_AI_one_image_00.png"),
         "AI_multi": ("00_front.png", "gt/albedo/view_AI_multi_00_front.png")}


def rot_y(deg: float, c: np.ndarray) -> np.ndarray:
    a = np.radians(deg)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = c - R @ c
    return M


def study(asset: str, inp: str, runs: Path, sheet: Path) -> dict:
    img_name, key = CASES[inp]
    od = AI / asset
    glb = str(runs / f"ai_{asset}_{inp}" / "asset.glb")
    V, F, UV, tex = T.load_textured(glb)
    cam = json.loads((od / "ai_render.json").read_text(encoding="utf-8"))["gt_views"][key]
    cands = T.align(glb, od)
    best_d = min(c[2] for c in cands)
    gt = sample(load_mesh(str(od / "gt" / "mesh.glb")))
    tree = cKDTree(gt)
    gen = sample(load_mesh(glb))
    c = (gt.min(0) + gt.max(0)) / 2
    lit = np.asarray(Image.open(od / "inputs" / inp / img_name).convert("RGB").resize((512, 512), Image.LANCZOS),
                     np.float32) / 255
    lm = np.asarray(Image.open(od / "inputs" / inp / "masks" / img_name).convert("L").resize((512, 512)),
                    np.float32) > 127

    def errs(M):
        vs = T.view_scores(T.to_blender(V, M), F, UV, tex, od, {key: cam})[key]
        img, tr = vs["_img"], vs["_truth"]
        both = (tr[..., 3] > 0.5) & np.any(img != 0, -1)
        both = both & lm
        e_img = float(np.abs(img[both] - lit[both]).mean()) if both.any() else 1.0
        return vs["colour_err"], e_img, img, tr

    scored = []
    for name, M, d in cands:
        if d <= best_d * 1.15:
            scored.append((errs(M), M))
    (a0, i0, img0, tr), M0 = min(scored, key=lambda s: s[0][0])
    best = (a0, i0, img0, 0.0)
    for _, M, d in cands:
        if d > best_d * 1.15:
            continue
        for deg in np.arange(-30, 31, 3):
            if deg == 0:
                continue
            Mr = rot_y(deg, c) @ M
            p = gen @ Mr[:3, :3].T + Mr[:3, 3]
            if chamfer(p, gt, tree)[0] > best_d * 1.15:
                continue
            a, i, im, _ = errs(Mr)
            if a < best[0]:
                best = (a, i, im, float(deg))
    white = lambda x, m: np.where(m[..., None], x, 1.0)  # noqa: E731
    tm = tr[..., 3] > 0.5
    row = np.concatenate([white(tr[..., :3], tm), white(img0, np.any(img0 != 0, -1)),
                          white(best[2], np.any(best[2] != 0, -1)), white(lit, lm)], 1)
    Image.fromarray((np.clip(row, 0, 1) * 255).astype(np.uint8)).resize((1024, 256)).save(sheet, quality=85)
    return {"asset": asset, "albedo": round(a0, 4), "image": round(i0, 4), "albedo_rot": round(best[0], 4),
            "image_rot": round(best[1], 4), "rot_deg": best[3]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="AI_one_image")
    ap.add_argument("--runs", default="D:/i23d_out/runs")
    ap.add_argument("--assets", default=None)
    ap.add_argument("--out", default="D:/i23d_out/r3/bar")
    a = ap.parse_args()
    out = Path(a.out) / a.input
    out.mkdir(parents=True, exist_ok=True)
    ceil = json.loads(Path("D:/i23d_out/r3/ceiling.json").read_text(encoding="utf-8"))[a.input]
    objs = [o["id"] for o in json.loads((AI / "sources.json").read_text(encoding="utf-8"))["objects"]]
    if a.assets:
        objs = a.assets.split(",")
    rp = out / "rows.json"
    rows = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else []
    have = {r["asset"] for r in rows}
    for x in objs:
        if x in have or not (Path(a.runs) / f"ai_{x}_{a.input}" / "asset.glb").exists():
            continue
        try:
            r = study(x, a.input, Path(a.runs), out / f"{x}.jpg")
        except Exception as e:  # report, keep going
            r = {"asset": x, "error": f"{type(e).__name__}: {e}"}
        r["input"] = ceil[x]["raw"]
        rows.append(r)
        rp.write_text(json.dumps(rows, indent=1), encoding="utf-8")
        print(json.dumps(r), flush=True)
    ok = [r for r in rows if "error" not in r]
    L = ["| object | input vs albedo | ours vs albedo | after turn | turn deg | ours vs image | after turn |",
         "|-|-|-|-|-|-|-|"]
    for r in ok:
        L.append(f"| {r['asset']} | {r['input']:.3f} | {r['albedo']:.3f} | {r['albedo_rot']:.3f} | {r['rot_deg']:.0f} "
                 f"| {r['image']:.3f} | {r['image_rot']:.3f} |")
    m = lambda k: np.mean([r[k] for r in ok])  # noqa: E731
    L.append(f"| **mean** | {m('input'):.3f} | {m('albedo'):.3f} | {m('albedo_rot'):.3f} | | {m('image'):.3f} "
             f"| {m('image_rot'):.3f} |")
    (out / "table.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
