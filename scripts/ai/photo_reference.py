"""Reference for the texture score: v1's assets made from clean, consistent photos, scored against the AI set's truth.

  C:/i23d/venv/Scripts/python.exe scripts/ai/photo_reference.py [--runs D:/i23d_out/runs] [--out D:/i23d_out/r0/photo_ref]

For every object in datasets/ai, takes the existing v1 export made from the source set's photos
(<runs>/<set>_<id>_B_few_photos/asset.glb and _A_one_photo) and runs scripts/ai/texture_score.py on it, with the
B photos judged at the multi front camera and A at the hero camera. Same object, same placement, so this says what
texture error the current pipeline reaches when its images agree; the AI baseline is compared with it.
Writes rows.json and table.md; no GPU.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
AI = REPO / "datasets" / "ai"
sys.path.insert(0, str(Path(__file__).parent))

from texture_score import texture_score  # noqa: E402

TRUTH = {"B_few_photos": "gt/albedo/view_AI_multi_00_front.png", "A_one_photo": "gt/albedo/view_AI_one_image_00.png"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="D:/i23d_out/runs")
    ap.add_argument("--out", default="D:/i23d_out/r0/photo_ref")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "review").mkdir(parents=True, exist_ok=True)
    objs = json.loads((AI / "sources.json").read_text(encoding="utf-8"))["objects"]
    rows = []
    for o in objs:
        for method, tv in TRUTH.items():
            glb = Path(a.runs) / f"{o['from']}_{o['id']}_{method}" / "asset.glb"
            row = {"asset": o["id"], "method": method}
            if not glb.exists() or not (AI / o["id"] / "ai_render.json").exists():
                row["missing"] = True
            else:
                try:
                    t = texture_score(str(glb), AI / o["id"], tv, out / "review" / f"{o['id']}_{method}.jpg")
                    t.pop("tex_views")
                    row.update(t)
                except Exception as e:  # noqa: BLE001
                    row["tex_error"] = repr(e)
            rows.append(row)
            print(json.dumps({k: row.get(k) for k in ("asset", "method", "tex_hero_err", "tex_turns_err",
                                                       "tex_error", "missing")}), flush=True)
    (out / "rows.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    lines = ["# Texture reference: v1 from clean photos, scored against the AI set's true colour", "",
             "| object | method | err truth view | err 8 turns | err back | SSIM 8 turns | cut-out IoU | pose |",
             "|-|-|-|-|-|-|-|-|"]
    for r in rows:
        lines.append(f"| {r['asset']} | {r['method']} | {r.get('tex_hero_err', '')} | {r.get('tex_turns_err', '')} | "
                     f"{r.get('tex_back_err', '')} | {r.get('tex_turns_ssim', '')} | {r.get('tex_iou', '')} | "
                     f"{r.get('tex_align', r.get('tex_error', 'missing'))} |")
    for m in TRUTH:
        v = [r for r in rows if r["method"] == m and "tex_hero_err" in r]
        if v:
            mean = lambda k: sum(r[k] for r in v) / len(v)  # noqa: E731
            lines.append(f"\n{m}: {len(v)} scored, mean error truth view {mean('tex_hero_err'):.3f}, 8 turns "
                         f"{mean('tex_turns_err'):.3f}, SSIM {mean('tex_turns_ssim'):.3f}.")
    (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[-2:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
