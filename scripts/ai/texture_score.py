"""Texture score of an exported asset against the AI set's true colour views.

  python scripts/ai/texture_score.py <asset.glb> <datasets/ai/<id>> [--truth-view <key>] [--sheet out.jpg]

The asset is put onto the ground truth (pose and scale, as the shape score does), then its base colour is drawn
with our own rasterizer from every true-colour camera in ai_render.json (8 turns at 20 deg up, plus each input
image's camera) and compared with Cycles' true albedo there (no light, the undeformed object):

  colour_err      mean absolute difference, sRGB 0-1, over pixels both cover (the R3 bar is <= 0.05 at the hero)
  ssim            structure (luminance SSIM) over the same pixels: doubled edges, smears and lost detail lower it
  iou             overlap of the two cut-outs: a shape number, shown so a bad colour score can be told apart from
                  a bad shape

Reported for the truth view (the hero image's camera for one image, the front image's camera for several), as the
mean over the 8 turns, and for the back turn (what no image or only an AI view showed).

Alignment: a near-symmetric object (vase, barrel) has several poses that fit the shape almost equally well but put
the texture in the wrong place. So two poses are tried, the shape score's best and the engine's own frame (glTF
+Y up, front +Z, which is also the ground truth's frame) refined by ICP; of those within 15 % of the best Chamfer,
the one with the lower texture error is kept. That favours the asset, never punishes it for symmetry.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "engine"))
sys.path.insert(0, str(REPO / "scripts" / "bakeoff"))

from i23d.raster import rasterize  # noqa: E402
from score import chamfer, icp, load_mesh, sample, score  # noqa: E402

GLTF_TO_BLENDER = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # Blender (x, y, z) = glTF (x, -z, y)


def load_textured(path: str):
    m = trimesh.load(path, force="mesh", process=False)
    tex = m.visual.material.baseColorTexture
    if tex is None:
        raise ValueError("no base colour texture")
    return np.asarray(m.vertices, float), np.asarray(m.faces), np.asarray(m.visual.uv, float), \
        np.asarray(tex.convert("RGB"), np.float32) / 255.0


def project(pts_b: np.ndarray, cam: dict) -> tuple[np.ndarray, np.ndarray]:
    """Blender world points -> pixel xy and depth for a camera from ai_render.json."""
    M = np.array(cam["matrix_world"], float)
    R, t = M[:3, :3], M[:3, 3]
    pc = (pts_b - t) @ R  # camera space, looking down -Z
    W, H = cam["resolution"]
    if cam["type"] == "ORTHO":
        half = cam["ortho_scale"] / 2
        x, y, depth = pc[:, 0] / half, pc[:, 1] / half, -pc[:, 2]
    else:
        f = cam["lens_mm"] / cam["sensor_mm"] * 2
        depth = -pc[:, 2]
        x, y = f * pc[:, 0] / depth, f * pc[:, 1] / depth
    return np.stack([(x + 1) / 2 * W, (1 - y) / 2 * H], 1), depth  # square images


def draw(V_b, F, UV, tex, cam):
    xy, depth = project(V_b, cam)
    W, H = cam["resolution"]
    tri, bary, _ = rasterize(xy, F, W, H, depth)
    hit = tri >= 0
    uv = (UV[F[tri[hit]]] * bary[hit][:, :, None]).sum(1)
    th, tw = tex.shape[:2]
    px = np.clip(np.round(uv[:, 0] * (tw - 1)), 0, tw - 1).astype(int)
    py = np.clip(np.round((1 - uv[:, 1]) * (th - 1)), 0, th - 1).astype(int)
    img = np.ones((H, W, 3), np.float32)
    img[hit] = tex[py, px]
    return img, hit


def ssim_lum(a, b, m):
    la, lb = a @ [0.299, 0.587, 0.114], b @ [0.299, 0.587, 0.114]
    g = lambda x: gaussian_filter(x, 1.5)  # noqa: E731
    ma, mb = g(la), g(lb)
    va, vb, cv = g(la * la) - ma ** 2, g(lb * lb) - mb ** 2, g(la * lb) - ma * mb
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * ma * mb + c1) * (2 * cv + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))
    return float(s[m].mean()) if m.any() else 0.0


def view_scores(V_b, F, UV, tex, obj_dir: Path, views: dict) -> dict:
    out = {}
    for key, cam in views.items():
        truth = np.asarray(Image.open(obj_dir / key).convert("RGBA"), np.float32) / 255.0
        tm = truth[..., 3] > 0.5
        img, hit = draw(V_b, F, UV, tex, cam)
        both = tm & hit
        err = float(np.abs(img[both] - truth[..., :3][both]).mean()) if both.any() else 1.0
        out[key] = {"colour_err": round(err, 4), "ssim": round(ssim_lum(img, truth[..., :3], both), 4),
                    "iou": round(float(both.sum() / max((tm | hit).sum(), 1)), 4), "_img": img, "_truth": truth}
    return out


def to_blender(V, T):
    return (V @ T[:3, :3].T + T[:3, 3]) @ GLTF_TO_BLENDER.T


_ALIGN: dict = {}


def align(asset: str, obj_dir: Path) -> list:
    """The candidate poses of the asset on the truth (see the module doc), remembered per asset: they depend
    only on the shape, so several textures of one asset are scored on the same poses."""
    key = (str(asset), str(obj_dir))
    if key in _ALIGN:
        return _ALIGN[key]
    gt_path = str(Path(obj_dir) / "gt" / "mesh.glb")
    s = score(asset, gt_path)
    gt = sample(load_mesh(gt_path))
    tree = cKDTree(gt)
    diag = float(np.linalg.norm(gt.max(0) - gt.min(0)))
    gen = sample(load_mesh(asset))
    # the engine's own frame, scaled to the truth's box and refined
    lo, hi, glo, ghi = gen.min(0), gen.max(0), gt.min(0), gt.max(0)
    k = float(np.exp(np.mean(np.log(np.maximum(ghi - glo, 1e-9) / np.maximum(hi - lo, 1e-9)))))
    init = np.eye(4)
    init[:3, :3] *= k
    init[:3, 3] = (glo + ghi) / 2 - k * (lo + hi) / 2
    p, m = icp(gen @ init[:3, :3].T + init[:3, 3], gt, tree)
    cands = [("shape", np.array(s["transform"]), s["chamfer_pct"] / 100 * diag),
             ("frame", m @ init, chamfer(p, gt, tree)[0])]
    _ALIGN[key] = cands
    return cands


def texture_score(asset: str, obj_dir: Path, truth_view: str, sheet: Path | None = None,
                  tex: np.ndarray | None = None) -> dict:
    """`tex`: score this base colour image (sRGB 0-1, same UV layout) instead of the asset's own (R2 bake-off)."""
    obj_dir = Path(obj_dir)
    info = json.loads((obj_dir / "ai_render.json").read_text(encoding="utf-8"))
    views = info["gt_views"]
    V, F, UV, own = load_textured(asset)
    tex = own if tex is None else np.asarray(tex, np.float32)
    cands = align(asset, obj_dir)
    best_d = min(c[2] for c in cands)
    picked = None
    for name, T, d in cands:
        if d > best_d * 1.15:
            continue
        vs = view_scores(to_blender(V, T), F, UV, tex, obj_dir, views)
        tv = vs[truth_view]["colour_err"]
        if picked is None or tv < picked[2]:
            picked = (name, vs, tv)
    name, vs, _ = picked
    turns = [k2 for k2 in vs if "/turn_" in k2]
    res = {"tex_align": name, "tex_truth_view": truth_view,
           "tex_hero_err": vs[truth_view]["colour_err"], "tex_hero_ssim": vs[truth_view]["ssim"],
           "tex_turns_err": round(float(np.mean([vs[t]["colour_err"] for t in turns])), 4),
           "tex_turns_ssim": round(float(np.mean([vs[t]["ssim"] for t in turns])), 4),
           "tex_back_err": vs["gt/albedo/turn_180.png"]["colour_err"],
           "tex_iou": round(float(np.mean([vs[t]["iou"] for t in turns])), 4),
           "tex_views": {k2: {a: b for a, b in v.items() if not a.startswith("_")} for k2, v in vs.items()}}
    if sheet:
        write_sheet(vs, [truth_view] + turns, sheet)
    return res


def write_sheet(vs: dict, keys: list[str], path: Path, t: int = 200) -> None:
    """Row 1: the truth (true colour, no light). Row 2: the asset's base colour from the same camera."""
    from PIL import ImageDraw

    im = Image.new("RGB", (t * len(keys), 2 * t + 36), "white")
    d = ImageDraw.Draw(im)
    for j, k in enumerate(keys):
        v = vs[k]
        tr = v["_truth"]
        a = tr[..., 3:4]
        truth = tr[..., :3] * a + (1 - a)
        for i, arr in enumerate((truth, v["_img"])):
            im.paste(Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).resize((t, t)), (j * t, i * t))
        name = k.split("/")[-1][:-4].replace("view_", "")
        d.text((j * t + 4, 2 * t + 3), name, fill="black")
        d.text((j * t + 4, 2 * t + 18), f"err {v['colour_err']:.3f}  ssim {v['ssim']:.2f}", fill=(120, 0, 0))
    im.save(path, quality=88)


if __name__ == "__main__":
    argv = sys.argv[1:]
    tv = argv[argv.index("--truth-view") + 1] if "--truth-view" in argv else "gt/albedo/view_AI_multi_00_front.png"
    sh = Path(argv[argv.index("--sheet") + 1]) if "--sheet" in argv else None
    r = texture_score(argv[0], Path(argv[1]), tv, sh)
    r.pop("tex_views")
    print(json.dumps(r, indent=1))
