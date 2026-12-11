"""R4 PR 2: compare LODs and export tangents before (Blender) and after (meshoptimizer + mikk.py).

    python scripts/r4/lods_ab.py --before out/r4/lods/before.json --after out/r4/lods/after.json --out out/r4/lods
        [--no-blender]

Per asset and LOD: triangles, shape error (p99, % of the diagonal, from the lods stage), flipped area, triangles
mirrored in UV, and two texture measures this script adds:
  texture shift  where a point of the LOD samples the texture compared with where LOD0 samples it at the same
                 place (ray along the LOD's normal onto LOD0), in texels; median and 90th percentile (a point
                 next to a seam can land in the next chart, so the top tail is not meaningful)
  seam mismatch  on each UV seam edge of the LOD (an edge whose two triangles have different UVs on it), the
                 difference between its length in texels on one side and on the other: where it is not 0 the
                 two sides of the seam show different stretches of texture; 95th percentile, LOD0 for reference
Tangents: the export's tangents for every file (work/tan_<k>.npy), against Blender's calc_tangents on the same
input (blender/tangents.py, run here as a test tool): mean and max angle, sign differences.
Stage seconds come from the runs. Images: <asset>_lods.jpg (the export review sheets before | after, textured,
as Blender re-imports them), lods_overview.jpg, and table.md / ab.json. Wireframes: scripts/r4/lods_wire.py.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "engine"))
sys.path.insert(0, str(REPO / "engine" / "tests"))  # blender_tools: Blender as a test tool
import blender_tools as BL  # noqa: E402
from i23d.raybake import Scene  # noqa: E402


def area_samples(V, T, m, seed=0):
    P = V[T]
    a = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    rng = np.random.default_rng(seed)
    f = rng.choice(len(T), m, p=a / a.sum())
    r1, r2 = np.sqrt(rng.random(m)), rng.random(m)
    b = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], 1)
    return f, b


def texture_shift(lod, lod0, res, m=40_000):
    V, T, uv = lod["verts"], lod["corners"].reshape(-1, 3), lod["uv"].reshape(-1, 3, 2)
    V0, T0, uv0 = lod0["verts"], lod0["corners"].reshape(-1, 3), lod0["uv"].reshape(-1, 3, 2)
    f, b = area_samples(V, T, m)
    P = V[T]
    X = (b[:, :, None] * P[f]).sum(1)
    U = (b[:, :, None] * uv[f]).sum(1)
    n = np.cross(P[f, 1] - P[f, 0], P[f, 2] - P[f, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    diag = float(np.linalg.norm(V0.max(0) - V0.min(0)))
    sc = Scene(V0, T0)
    best = np.full(m, np.inf)
    pr_, u_, v_ = np.full(m, -1), np.zeros(m), np.zeros(m)
    for s in (1.0, -1.0):
        pr, u, v, t = sc.intersect(X - s * n * 1e-6 * diag, s * n, 0.05 * diag)
        t = np.where(pr >= 0, t, np.inf)
        k = t < best
        best[k], pr_[k], u_[k], v_[k] = t[k], pr[k], u[k], v[k]
    ok = pr_ >= 0
    w = np.stack([1 - u_[ok] - v_[ok], u_[ok], v_[ok]], 1)
    U0 = (w[:, :, None] * uv0[pr_[ok]]).sum(1)
    d = np.linalg.norm(U[ok] - U0, axis=1) * res
    return round(float(np.median(d)), 3), round(float(np.percentile(d, 90)), 3)


def seam_mismatch(lod, res):
    T = lod["corners"].reshape(-1, 3)
    uv = lod["uv"].reshape(-1, 3, 2)
    side = {}
    for t in range(len(T)):
        for k in range(3):
            a, b = int(T[t, k]), int(T[t, (k + 1) % 3])
            ua, ub = uv[t, k], uv[t, (k + 1) % 3]
            key = (a, b) if a < b else (b, a)
            pair = (ua, ub) if a < b else (ub, ua)
            side.setdefault(key, []).append(pair)
    mism = []
    for pairs in side.values():
        if len(pairs) != 2:
            continue
        (a1, b1), (a2, b2) = pairs
        if np.allclose(a1, a2, atol=1e-6) and np.allclose(b1, b2, atol=1e-6):
            continue  # not a seam
        mism.append(abs(np.linalg.norm(b1 - a1) - np.linalg.norm(b2 - a2)) * res)
    if not mism:
        return 0, 0.0
    return len(mism), round(float(np.percentile(mism, 95)), 3)


def lod_rows(row):
    """Per LOD of one run: stage numbers plus the texture measures."""
    bake = Path(row["bake_dir"])
    lod0 = dict(np.load(bake / "low.npz"))
    res = Image.open(bake / "normal.png").size[0]
    res_data = json.loads((Path(row["lod_dir"]) / "result.json").read_text(encoding="utf-8"))["result"]
    out = [{"k": 0, "tris": len(lod0["corners"]) // 3, "seam": seam_mismatch(lod0, res)}]
    for d in res_data["data"]["lods"]:
        lod = dict(np.load(Path(row["lod_dir"]) / f"lod{d['k']}.npz"))
        out.append({**d, "shift": texture_shift(lod, lod0, res), "seam": seam_mismatch(lod, res)})
    return out, res_data["metrics"]


def tangent_check(exp_dir: Path, blender: bool):
    """Our tangents (work/tan_<k>.npy) against Blender's calc_tangents on the same inputs."""
    work = exp_dir / "work"
    ks = sorted(int(p.stem.split("_")[-1]) for p in work.glob("tan_in_*.npz"))
    if not blender or not ks:
        return None
    with tempfile.TemporaryDirectory() as td:
        jobs = [{"mesh": str(work / f"tan_in_{k}.npz"), "out": str(Path(td) / f"bl_{k}.npy")} for k in ks]
        BL.run("tangents.py", {"meshes": jobs}, Path(td) / "run")
        ang, sign, n = [], 0, 0
        for k, j in zip(ks, jobs):
            ours, bl = np.load(work / f"tan_{k}.npy"), np.load(j["out"])
            a = ours[:, :3] / np.maximum(np.linalg.norm(ours[:, :3], axis=1, keepdims=True), 1e-12)
            b = bl[:, :3] / np.maximum(np.linalg.norm(bl[:, :3], axis=1, keepdims=True), 1e-12)
            ok = (np.linalg.norm(ours[:, :3], axis=1) > 1e-6) & (np.linalg.norm(bl[:, :3], axis=1) > 1e-6)
            ang.append(np.degrees(np.arccos(np.clip((a[ok] * b[ok]).sum(1), -1, 1))))
            sign += int((np.sign(ours[ok, 3]) != np.sign(bl[ok, 3])).sum())
            n += int(ok.sum())
    ang = np.concatenate(ang)
    return {"corners": n, "mean_deg": round(float(ang.mean()), 4), "p99_deg": round(float(np.percentile(ang, 99)), 3),
            "max_deg": round(float(ang.max()), 2), "sign_diff": sign}


def side_by_side(a: Path, b: Path, out: Path, title: str):
    A, B = Image.open(a).convert("RGB"), Image.open(b).convert("RGB")
    h = max(A.height, B.height)
    im = Image.new("RGB", (A.width + B.width + 10, h + 24), "white")
    im.paste(A, (0, 24))
    im.paste(B, (A.width + 10, 24))
    ImageDraw.Draw(im).text((4, 4), title, fill="black")
    im.save(out, quality=88)
    return im


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-blender", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    before = {r["asset"]: r for r in json.load(open(a.before))}
    after = {r["asset"]: r for r in json.load(open(a.after))}
    res, lines = [], []
    for asset, rb in before.items():
        ra = after[asset]
        lb, mb = lod_rows(rb)
        la, ma = lod_rows(ra)
        tb = tangent_check(Path(rb["exp_dir"]), not a.no_blender)
        ta = tangent_check(Path(ra["exp_dir"]), not a.no_blender)
        rec = {"asset": asset, "before": lb, "after": la, "tangents_before": tb, "tangents_after": ta,
               "lods_s": [rb["stage_s"].get("lods"), ra["stage_s"].get("lods")],
               "export_s": [rb["stage_s"].get("export"), ra["stage_s"].get("export")],
               "export_ok": [rb.get("exp_reimport_ok"), ra.get("exp_reimport_ok")],
               "validator": [[rb.get("exp_val_err"), rb.get("exp_val_warn")], [ra.get("exp_val_err"), ra.get("exp_val_warn")]]}
        res.append(rec)
        print(json.dumps(rec), flush=True)
        sb, sa = Path(out / "before_sheets" / f"{asset}.jpg"), Path(out / "after_sheets" / f"{asset}.jpg")
        if sb.exists() and sa.exists():
            side_by_side(sb, sa, out / f"{asset}_lods.jpg", f"{asset}: export review sheet, before (Blender LODs) | after (meshoptimizer)")
    (out / "ab.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    L = ["| asset | LOD | triangles before / after | p99 % before / after | flipped % | mirrored in UV | "
         "texture shift px, median / p90 before → after | seam mismatch px p95 before → after |", "|-|-|-|-|-|-|-|-|"]
    for r in res:
        for b, c in zip(r["before"], r["after"]):
            if b["k"] == 0:
                L.append(f"| {r['asset']} | 0 | {b['tris']} | | | | | {b['seam'][1]} (LOD0) |")
                continue
            L.append(f"| | {b['k']} | {b['tris']} / {c['tris']} | {b['p99_pct']} / {c['p99_pct']} | "
                     f"{b['flipped_pct']} / {c['flipped_pct']} | {b['uv_flipped']} / {c['uv_flipped']} | "
                     f"{b['shift'][0]} / {b['shift'][1]} → {c['shift'][0]} / {c['shift'][1]} | {b['seam'][1]} → {c['seam'][1]} |")
    L += ["", "| asset | lods stage s before / after | export stage s before / after | re-import ok | validator errors / warnings | "
          "tangents vs Blender: mean / p99 / max °, sign diffs (before = Blender's own) |", "|-|-|-|-|-|-|"]
    for r in res:
        ta = r["tangents_after"]
        tb = r["tangents_before"]
        tt = (f"{ta['mean_deg']} / {ta['p99_deg']} / {ta['max_deg']}, {ta['sign_diff']} of {ta['corners']}" if ta else "not run")
        tt0 = (f" (before: {tb['mean_deg']} / {tb['max_deg']})" if tb else "")
        L.append(f"| {r['asset']} | {r['lods_s'][0]} / {r['lods_s'][1]} | {r['export_s'][0]} / {r['export_s'][1]} | "
                 f"{r['export_ok'][0]} / {r['export_ok'][1]} | {r['validator'][0]} / {r['validator'][1]} | {tt}{tt0} |")
    (out / "table.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
