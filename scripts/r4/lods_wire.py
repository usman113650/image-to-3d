"""R4 PR 2: wireframe of every LOD, before (Blender Decimate) above after (meshoptimizer + normal fit).

    python scripts/r4/lods_wire.py --before out/r4/lods/before.json --after out/r4/lods/after.json --out out/r4/lods

For each asset: <asset>_wire.jpg, two rows (before, after) of LOD0..LOD3 in clay with their edges, 3/4 front
view, all in LOD0's frame. Rendered with Blender (scripts/retopo/render_wire.py) as a test tool only.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[2]
BLENDER = r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe"


def write_obj(path: Path, d: dict):
    V, T = d["verts"], d["corners"].reshape(-1, 3) + 1
    with open(path, "w") as f:
        f.write("".join(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in V))
        f.write("".join(f"f {a} {b} {c}\n" for a, b, c in T))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    runs = {k: {r["asset"]: r for r in json.load(open(p))} for k, p in (("before", a.before), ("after", a.after))}
    with tempfile.TemporaryDirectory() as td:
        td, jobs, cells = Path(td), [], {}
        for asset, row in runs["after"].items():
            lod0 = dict(np.load(Path(row["bake_dir"]) / "low.npz"))
            frame = [lod0["verts"].min(0).tolist(), lod0["verts"].max(0).tolist()]
            for side in ("before", "after"):
                r = runs[side].get(asset)
                if not r:
                    continue
                for k in range(4):
                    src = lod0 if k == 0 else Path(r["lod_dir"]) / f"lod{k}.npz"
                    if k and not src.exists():
                        continue
                    d = src if k == 0 else dict(np.load(src))
                    m = td / f"{asset}_{side}_{k}.obj"
                    write_obj(m, d)
                    jobs.append({"mesh": str(m), "out": str(td / m.stem), "wire": True, "frame": frame})
                    cells[(asset, side, k)] = (td / f"{m.stem}_front.png", len(d["corners"]) // 3)
        (td / "jobs.json").write_text(json.dumps(jobs))
        subprocess.run([BLENDER, "-b", "--factory-startup", "--python", str(REPO / "scripts/retopo/render_wire.py"),
                        "--", str(td / "jobs.json")], check=True, capture_output=True)
        S = 420
        for asset in runs["after"]:
            im = Image.new("RGB", (4 * S, 2 * (S + 20) + 24), "white")
            dr = ImageDraw.Draw(im)
            dr.text((4, 4), f"{asset}: LOD wireframes, top before (Blender Decimate), bottom after (meshoptimizer)",
                    fill="black")
            for i, side in enumerate(("before", "after")):
                for k in range(4):
                    c = cells.get((asset, side, k))
                    if not c or not c[0].exists():
                        continue
                    y = 24 + i * (S + 20)
                    im.paste(Image.open(c[0]).convert("RGB").resize((S, S)), (k * S, y + 20))
                    dr.text((k * S + 4, y + 4), f"{side} LOD{k}: {c[1]} triangles", fill="black")
            im.save(out / f"{asset}_wire.jpg", quality=90)
            print(out / f"{asset}_wire.jpg")


if __name__ == "__main__":
    main()
