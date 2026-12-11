"""R4 PR 4: compare the .fbx files before (written by Blender) and after (our writer, fbx.py).

    python scripts/r4/fbx_ab.py --before out/r4/fbx/before.json --after out/r4/fbx/after.json --out out/r4/fbx
        [--no-blender]

Per asset and file (asset, asset_LOD1..3, asset_collision):
  ufbx      read by ufbx (an independent C reader; test tool only, not an app dependency): mesh objects,
            vertices, polygons, corners, UVs, whether normals and tangents are there, and the material slots
            that have a texture with embedded image bytes
  size      real size read back (our reader, metres, Y up), and its largest difference from what was written,
            % of the diagonal
  normals   1st percentile dot of the file's corner normals against the written ones (export work/tan_in_<k>.npz)
  tangents  1st percentile dot of the file's tangents against mikk.py's (work/tan_<k>.npy), and % of corners
            with the same bitangent sign
  file KB, and the export stage's seconds (both runs).
With Blender (test only): every after .fbx imported with Blender's FBX importer (blender/check.py) and compared
with what was written (the stage's old check), and asset.fbx before and after rendered textured:
blender_before_after.jpg. Writes table.md and ab.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "engine"))
sys.path.insert(0, str(REPO / "engine" / "tests"))  # blender_tools: Blender as a test tool
import blender_tools as BL  # noqa: E402
from i23d import fbx  # noqa: E402
from i23d.stages.export import ExportParams, Piece, compare  # noqa: E402

FILES = ("asset", "asset_LOD1", "asset_LOD2", "asset_LOD3", "asset_collision")


def ufbx_info(path: Path) -> dict:
    import ufbx

    s = ufbx.load_file(str(path))
    try:
        ms = list(s.meshes)
        out = {"objects": len(ms), "verts": int(sum(m.num_vertices for m in ms)),
               "polys": int(sum(m.num_faces for m in ms)), "corners": int(sum(m.num_indices for m in ms)),
               "uvs": int(sum(len(m.vertex_uv.values) for m in ms if m.vertex_uv)),
               "normals": all(bool(m.vertex_normal) for m in ms),
               "tangents": all(bool(m.vertex_tangent) for m in ms),
               "unit_m": float(s.settings.unit_meters), "slots": []}
        for mat in s.materials:
            for t in mat.textures:
                c = t.texture.content
                out["slots"].append(f"{t.material_prop}{'' if c is not None and len(c) > 0 else ' (no image)'}")
        out["slots"] = sorted(set(out["slots"]))
        return out
    finally:
        s.free()


def ours(path: Path, exp: Path, k: int | None) -> dict:
    sc = fbx.meshes(fbx.read(path))
    V = np.concatenate([o["verts"] for o in sc["objects"]])
    out = {"dims_m": [round(float(x), 4) for x in V.max(0) - V.min(0)]}
    if k is None:
        return out
    pc = np.load(exp / "work" / f"tan_in_{k}.npz")
    W = pc["verts"][np.unique(pc["corners"])]
    diag = float(np.linalg.norm(W.max(0) - W.min(0)))
    out["offset_pct"] = round(100 * float(max(np.abs(V.min(0) - W.min(0)).max(), np.abs(V.max(0) - W.max(0)).max()))
                              / diag, 4)
    o = sc["objects"][0]
    if len(o["corners"]) != len(pc["corners"]):
        out["note"] = f"{len(o['corners'])} corners, wrote {len(pc['corners'])}"
        return out
    nw = pc["normals"][pc["corners"]]
    nw = nw / np.linalg.norm(nw, axis=1, keepdims=True)
    out["normal_p1"] = round(float(np.percentile((o["normals"] * nw).sum(1), 1)), 4)
    tw = np.load(exp / "work" / f"tan_{k}.npy")
    if o["tangents"] is not None:
        a = tw[:, :3] / np.maximum(np.linalg.norm(tw[:, :3], axis=1, keepdims=True), 1e-30)
        out["tangent_p1"] = round(float(np.percentile((o["tangents"] * a).sum(1), 1)), 4)
        if o["binormals"] is not None:
            w = np.where((np.cross(o["normals"], o["tangents"]) * o["binormals"]).sum(1) < 0, -1.0, 1.0)
            out["sign_same_pct"] = round(100 * float((w == np.where(tw[:, 3] < 0, -1.0, 1.0)).mean()), 2)
    return out


def blender_check(after_rows, before_rows, out: Path) -> tuple[dict, dict]:
    """Blender's FBX importer on every after file (compare() as the old stage did), and renders of asset.fbx."""
    shots = out / "shots"
    shots.mkdir(parents=True, exist_ok=True)
    jobs, meta = [], []
    for tag, rows in (("after", after_rows), ("before", before_rows)):
        for r in rows:
            exp = Path(r["exp_dir"])
            for i, f in enumerate(FILES):
                p = exp / f"{f}.fbx"
                if not p.exists() or (tag == "before" and f != "asset"):
                    continue
                jobs.append({"path": str(p), "dump": str(shots / f"{r['asset']}_{tag}_{i}.npz"),
                             "render": str(shots / f"{r['asset']}_{tag}.png") if f == "asset" else None,
                             "render_wire": None, "frame_blender": None})
                meta.append((tag, r["asset"], f, exp))
    res = BL.run("check.py", {"files": jobs, "render_res": 384}, shots / "check")
    checks = {}
    for (tag, asset, f, exp), job, rec in zip(meta, jobs, res["files"]):
        if tag != "after":
            continue
        if f == "asset_collision":
            pieces = [Piece(n, np.zeros((1, 3)), np.zeros(0, np.int32), np.zeros(0, np.int64), material=False)
                      for n in rec.get("objects", [])]
            names = sorted(o.split(".")[0] for o in rec.get("objects", []))
            checks[(asset, f)] = {"ok": "error" not in rec and all(n.startswith("UCX_") for n in names),
                                  "objects": len(names)}
            continue
        k = 0 if f == "asset" else int(f[-1])
        pc = Piece.from_npz(f, exp / "work" / f"tan_in_{k}.npz")
        lo, hi = pc.verts.min(0), pc.verts.max(0)
        row = compare(f + ".fbx", "fbx", [pc], True, job["dump"], rec, float(np.linalg.norm(hi - lo)), ExportParams())
        checks[(asset, f)] = {"ok": row["ok"], "problems": row["problems"], "normal_dot_p1": row.get("normal_dot_p1"),
                              "textures": row.get("textures")}
    # before | after renders, 5 assets per row
    assets = [r["asset"] for r in after_rows]
    t, head = 256, 20
    im = Image.new("RGB", (5 * 2 * t, ((len(assets) + 4) // 5) * (t + head)), "white")
    dr = ImageDraw.Draw(im)
    for i, a in enumerate(assets):
        x, y = (i % 5) * 2 * t, (i // 5) * (t + head)
        for j, tag in enumerate(("before", "after")):
            f = shots / f"{a}_{tag}.png"
            if f.exists():
                s = Image.open(f).convert("RGBA").resize((t, t))
                bg = Image.new("RGBA", s.size, (255, 255, 255, 255))
                im.paste(Image.alpha_composite(bg, s).convert("RGB"), (x + j * t, y + head))
        dr.text((x + 4, y + 4), f"{a}: Blender writer | ours (both imported in Blender)", fill="black")
    im.save(out / "blender_before_after.jpg", quality=90)
    return checks, res


def check_s(r) -> str:
    try:
        return str(json.loads((Path(r["exp_dir"]) / "result.json").read_text())["result"]["metrics"].get("check_s"))
    except (OSError, KeyError, ValueError):
        return ""


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-blender", action="store_true")
    a = ap.parse_args()
    out = Path(a.out).resolve()  # Blender runs in another folder: give it absolute paths
    before = {r["asset"]: r for r in json.loads(Path(a.before).read_text()) if r.get("ok")}
    after = {r["asset"]: r for r in json.loads(Path(a.after).read_text()) if r.get("ok")}
    assets = [x for x in after if x in before]
    res = {}
    for asset in assets:
        for tag, r in (("before", before[asset]), ("after", after[asset])):
            exp = Path(r["exp_dir"])
            for f in FILES:
                p = exp / f"{f}.fbx"
                if not p.exists():
                    continue
                k = None if f == "asset_collision" else (0 if f == "asset" else int(f[-1]))
                rec = {"kb": round(p.stat().st_size / 1024, 1), "ufbx": ufbx_info(p), **ours(p, exp, k)}
                res.setdefault(asset, {}).setdefault(f, {})[tag] = rec
                print(asset, f, tag, json.dumps(rec), flush=True)
    checks = {}
    if not a.no_blender:
        checks, _ = blender_check([after[x] for x in assets], [before[x] for x in assets], out)

    L = ["| asset | file | polys | verts (ufbx) | UVs (ufbx) | slots with image | size m | offset % | normal p1 | "
         "tangent p1 | sign same % | KB | Blender import |", "|" + "-|" * 13]

    def cell(r, k):
        return "" if r is None else str(r.get(k, ""))

    for asset in assets:
        for f in FILES:
            if f not in res.get(asset, {}):
                continue
            b_, a_ = res[asset][f].get("before"), res[asset][f].get("after")
            def ba(fn):
                return f"{fn(b_) if b_ else ''} → {fn(a_) if a_ else ''}"
            ck = checks.get((asset, f))
            L.append(f"| {asset} | {f} | {ba(lambda r: r['ufbx']['polys'])} | {ba(lambda r: r['ufbx']['verts'])} | "
                     f"{ba(lambda r: r['ufbx']['uvs'])} | {ba(lambda r: len([s for s in r['ufbx']['slots'] if 'no image' not in s]))} | "
                     f"{ba(lambda r: 'x'.join(f'{d:.3f}' for d in r['dims_m']))} | {ba(lambda r: cell(r, 'offset_pct'))} | "
                     f"{ba(lambda r: cell(r, 'normal_p1'))} | {ba(lambda r: cell(r, 'tangent_p1'))} | "
                     f"{ba(lambda r: cell(r, 'sign_same_pct'))} | {ba(lambda r: r['kb'])} | "
                     f"{'' if ck is None else ('ok' if ck['ok'] else '; '.join(ck.get('problems', ['fail'])))} |")
    L += ["", "| asset | export s before → after | check s (Blender re-import → our read-back) |", "|-|-|-|"]
    for asset in assets:
        L.append(f"| {asset} | {before[asset]['stage_s'].get('export')} → {after[asset]['stage_s'].get('export')} | "
                 f"{check_s(before[asset])} → {check_s(after[asset])} |")
    eb = [before[x]["stage_s"]["export"] for x in assets]
    ea = [after[x]["stage_s"]["export"] for x in assets]
    cs = [[float(check_s(r[x]) or 0) for x in assets] for r in (before, after)]
    L.append(f"| **total** | {sum(eb):.1f} → {sum(ea):.1f} | {sum(cs[0]):.1f} → {sum(cs[1]):.1f} |")
    (out / "table.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "ab.json").write_text(json.dumps({"files": res, "blender": {f"{k[0]}/{k[1]}": v for k, v in checks.items()}},
                                            indent=1) + "\n", encoding="utf-8")
    print("\n".join(L))
    sys.stdout.flush()
    os._exit(0)  # the ufbx binding can crash while Python shuts down; everything is written by now


if __name__ == "__main__":
    main()
