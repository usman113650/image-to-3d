"""Bulk test: every object in a set through the whole pipeline; success and accuracy reported separately.

  set I23D_SET=bulk
  C:/i23d/venv/Scripts/python.exe scripts/bulk/run.py --method B_few_photos --out D:/i23d_out/m10/B
  C:/i23d/venv/Scripts/python.exe scripts/bulk/run.py --report D:/i23d_out/m10/B/rows.json   # table + sheet only
  set I23D_SET=ai
  C:/i23d/venv/Scripts/python.exe scripts/bulk/run.py --method AI_multi --out D:/i23d_out/r0/AI_multi

Success (PLAN2 requirement 6): the run ends with an exported asset whose files all re-import cleanly.
Accuracy: success, and the object passes the quality bar below. One worker for the whole set, the way the app
keeps one open. An object passes the bar when:
  * the job finishes and every stage gate held (R1: a missed gate is a quality flag, the job still exports) (retopo, UV, bake, materials, LODs, collision, export);
  * shape: the final quads are within CHAMFER_MAX % of the true object's diagonal (Chamfer after pose and scale
    alignment, scripts/bakeoff/score.py, the same measure M2 used to pick the generator);
  * size: each real dimension is within SIZE_MAX % of the truth, or within THIN_MAX % of the longest side (a thin
    side of 3 cm is a few mm off at most, which is all a relative error says there);
  * time: the whole run of that object, start to export, takes at most TIME_MAX s;
  * texture (sets with true colour views, i.e. datasets/ai): the base colour seen from the truth image's camera is
    at most TEX_MARGIN worse than the input image itself (both against the true albedo, scripts/ai/texture_score.py;
    the image's own error is datasets/ai/input_err.json, from scripts/r3/input_ceiling.py). AI images are lit and
    tinted, so many are over 0.10 from the truth before any texturing; the bar counts only what the texture adds.
Writes rows.json (updated after every object, so a long run can be resumed with --resume), table.md and
sheet.jpg (input photo next to the exported LOD0 for every object, labelled pass / fail and why).

While it runs, a thread at normal priority wakes every 0.1 s and records how late it was (a rough check that the
PC stays usable; the M9 desktop probe measured the same idea) and the lowest free RAM.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
os.environ.setdefault("I23D_SET", "bulk")
sys.path.insert(0, str(REPO / "engine"))
sys.path.insert(0, str(REPO / "scripts" / "regression"))
sys.path.insert(0, str(REPO / "scripts" / "bakeoff"))

from engine_table import ASSETS, REG, collect  # noqa: E402

CHAMFER_MAX = 1.5  # % of the diagonal; M2 means were 0.83 (Hunyuan mv, B) and 1.00 (Hunyuan mini, A)
SIZE_MAX = 15.0    # %; the regression mean is 8.5 %, thin sides run higher
THIN_MAX = 2.0     # % of the longest side: the allowance for thin sides
TIME_MAX = 600.0   # s; the plan's first guess for a GTX 1070 was 10 min per asset
TEX_MARGIN = 0.03  # mean |sRGB| difference to the true albedo at the truth view, over the input image's own (R3)
TRUTH_VIEW = {"AI_one_image": "gt/albedo/view_AI_one_image_00.png"}  # others: the front image's camera


class Probe:
    """Lateness of a 0.1 s timer and the lowest free RAM, sampled until stopped."""

    def __init__(self) -> None:
        from i23d.resources import free_ram_gb

        self.free = free_ram_gb
        self.max_late_ms, self.min_free_gb, self.late_500 = 0.0, None, 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        n = 0
        while not self._stop.is_set():
            t = time.perf_counter()
            time.sleep(0.1)
            late = (time.perf_counter() - t - 0.1) * 1000
            self.max_late_ms = max(self.max_late_ms, late)
            self.late_500 += late > 500
            n += 1
            if n % 20 == 0:
                f = self.free()
                if f is not None:
                    self.min_free_gb = f if self.min_free_gb is None else min(self.min_free_gb, f)

    def __enter__(self) -> "Probe":
        self._t.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._t.join()


def shape_score(row: dict) -> dict:
    """Chamfer of the final quads against the ground truth, after pose and scale alignment."""
    if "retopo_dir" not in row:
        return {}
    from score import score

    quads = Path(row["retopo_dir"]) / "quads.obj"
    gt = REG / row["asset"] / "gt" / "mesh.glb"
    try:
        s = score(str(quads), str(gt))
    except Exception as e:  # report, don't stop the bulk run
        return {"shape_error": repr(e)}
    return {"chamfer_pct": s["chamfer_pct"], "fscore_1": s["fscore_1"]}


def texture(row: dict, method: str, out: Path) -> dict:
    """Base colour against the true colour views, where the set has them (datasets/ai)."""
    if not row.get("exp_dir") or not (REG / row["asset"] / "gt" / "albedo").exists():
        return {}
    sys.path.insert(0, str(REPO / "scripts" / "ai"))
    from texture_score import texture_score

    tv = TRUTH_VIEW.get(method, "gt/albedo/view_AI_multi_00_front.png")
    (out / "review").mkdir(exist_ok=True)
    try:
        t = texture_score(str(Path(row["exp_dir"]) / "asset.glb"), REG / row["asset"], tv,
                          out / "review" / f"{row['asset']}_texture.jpg")
    except Exception as e:  # report, don't stop the bulk run
        return {"tex_error": repr(e)}
    t.pop("tex_views")
    ie = REG / "input_err.json"
    if ie.exists():
        t["tex_input_err"] = json.loads(ie.read_text(encoding="utf-8")).get(method, {}).get(row["asset"], {}).get("raw")
    return t


def success(row: dict) -> bool:
    """An exported asset whose every written file re-imports cleanly."""
    return bool(row.get("ok") and row.get("exp_reimport_ok") == 1 and (row.get("exp_files") or 0) > 0)


def judge(row: dict) -> list[str]:
    """Reasons an object fails; empty means it passes."""
    why = []
    if not row.get("ok"):
        why.append(f"stopped: {row.get('error')}")
    # R1: a missed gate no longer stops the job; it is a quality flag, and still fails accuracy
    gates = [q.split(": ", 1)[0].split(" ", 1)[1] for q in row.get("quality", []) if q.startswith("gate ")]
    if gates:
        why.append(f"check missed: {', '.join(gates)}")
    c = row.get("chamfer_pct")
    if c is None and row.get("ok"):
        why.append("shape not scored")
    elif c is not None and c > CHAMFER_MAX:
        why.append(f"shape {c:.2f} % > {CHAMFER_MAX}")
    if row.get("scale_dims_m"):
        got, want = row["scale_dims_m"], row["size_true_m"]
        longest = max(want)
        bad = [(g, t) for g, t in zip(got, want) if abs(g - t) > max(SIZE_MAX / 100 * t, THIN_MAX / 100 * longest)]
        if bad:
            g, t = max(bad, key=lambda b: abs(b[0] - b[1]) / b[1])
            why.append(f"size {100 * abs(g - t) / t:.0f} % ({100 * (g - t):+.1f} cm) on a {100 * t:.0f} cm side")
    t = row.get("total_s")
    if t is not None and t > TIME_MAX:
        why.append(f"time {t:.0f} s > {TIME_MAX:.0f}")
    te, ie = row.get("tex_hero_err"), row.get("tex_input_err")
    if te is not None and ie is not None and te > ie + TEX_MARGIN:
        why.append(f"texture {te:.3f} > input {ie:.3f} + {TEX_MARGIN}")
    elif te is not None and ie is None:
        why.append("texture: no input error to compare with")
    elif row.get("tex_error"):
        why.append("texture not scored")
    return why


def table(rows: list[dict], method: str) -> str:
    n_pass = sum(not r["fail"] for r in rows)
    n_ok = sum(r["success"] for r in rows)
    pc = lambda n: f"{100 * n / max(len(rows), 1):.0f} %"  # noqa: E731
    tex = any("tex_hero_err" in r for r in rows)
    out = [f"# Bulk test, {REG.name} / {method}: success {n_ok} of {len(rows)} ({pc(n_ok)}), "
           f"accuracy {n_pass} of {len(rows)} ({pc(n_pass)})", "",
           "Success = an exported asset whose files all re-import. Accuracy = success and the bar below.", "",
           f"Pass = every stage gate, shape Chamfer <= {CHAMFER_MAX} % of the diagonal, every side within "
           f"{SIZE_MAX:.0f} % (or {THIN_MAX:.0f} % of the longest side), <= {TIME_MAX:.0f} s"
           + (f", texture error at the truth view <= the input image's own + {TEX_MARGIN}." if tex else "."), "",
           "| object | success | accurate | shape % | F@1% | size err % | total s | generate s | quads | UV fill | "
           "fallbacks | bake err % | colour err | tex err truth | tex err turns | tex SSIM | worst timer lag ms | min free GB | why |",
           "|-|-|-|-|-|-|-|-|-|-|-|-|-|-|-|-|-|-|-|"]
    for r in rows:
        out.append(f"| {r['asset']} | {'yes' if r['success'] else '**no**'} | {'yes' if not r['fail'] else '**no**'} | "
                   f"{r.get('chamfer_pct', '')} | "
                   f"{r.get('fscore_1', '')} | {r.get('scale_max_err_pct', '')} | {r.get('total_s', '')} | "
                   f"{r.get('generate_s', '')} | {r.get('retopo_quads', '')} | {r.get('uv_coverage', '')} | "
                   f"{', '.join(r.get('fallbacks', [])) or '-'} | "
                   f"{r.get('bake_err', '')} | {r.get('colour_err', '')} | {r.get('tex_hero_err', '')} | "
                   f"{r.get('tex_turns_err', '')} | {r.get('tex_turns_ssim', '')} | {r.get('probe_max_late_ms', '')} | "
                   f"{r.get('probe_min_free_gb', '')} | {'; '.join(r['fail'])} |")
    done = [r for r in rows if r.get("total_s")]
    if done:
        ts = sorted(r["total_s"] for r in done)
        out += ["", f"Time: mean {sum(ts) / len(ts):.0f} s, median {ts[len(ts) // 2]:.0f} s, max {ts[-1]:.0f} s."]
    ch = [r["chamfer_pct"] for r in rows if r.get("chamfer_pct") is not None]
    if ch:
        out.append(f"Shape: mean Chamfer {sum(ch) / len(ch):.2f} % (M2 regression mean: 0.83 % B, 1.00 % A).")
    for k, name in (("tex_hero_err", "texture error at the truth view"), ("tex_turns_err", "texture error, 8 turns"),
                    ("tex_turns_ssim", "texture SSIM, 8 turns")):
        v = [r[k] for r in rows if r.get(k) is not None]
        if v:
            out.append(f"Texture: mean {name} {sum(v) / len(v):.3f}.")
    return "\n".join(out) + "\n"


def sheet(rows: list[dict], method: str, path: Path) -> None:
    """Input photo and exported LOD0 side by side, 4 objects per row, a green or red label."""
    from PIL import Image, ImageDraw

    t, head, per = 240, 34, 4
    im = Image.new("RGB", (per * 2 * t, ((len(rows) + per - 1) // per) * (t + head)), "white")
    dr = ImageDraw.Draw(im)
    for i, r in enumerate(rows):
        x, y = (i % per) * 2 * t, (i // per) * (t + head)
        meta = json.loads((REG / r["asset"] / "meta.json").read_text(encoding="utf-8"))
        photo = REG / r["asset"] / meta["inputs"][method][0]
        im.paste(Image.open(photo).convert("RGB").resize((t, t)), (x, y + head))
        prev = Path(r["exp_dir"]) / "export_preview.png" if r.get("exp_dir") else None
        if prev and prev.exists():
            p = Image.open(prev).convert("RGB")
            im.paste(p.crop((0, 20, 300, 320)).resize((t, t)), (x + t, y + head))
        else:
            dr.text((x + t + 10, y + head + t // 2), "no export", fill=(160, 0, 0))
        ok = not r["fail"]
        dr.rectangle((x, y, x + 2 * t - 1, y + head - 2), fill=(214, 240, 214) if ok else (248, 214, 214))
        dr.text((x + 6, y + 3), f"{r['asset']}: {'PASS' if ok else 'FAIL'}  shape {r.get('chamfer_pct', '-')} %  "
                f"{r.get('total_s', '-')} s", fill="black")
        dr.text((x + 6, y + 18), ("; ".join(r["fail"]) or f"size err {r.get('scale_max_err_pct', '-')} %")[:70],
                fill=(90, 90, 90))
    im.save(path, quality=88)


def review_images(row: dict, out: Path) -> None:
    """Small copies of the stage review sheets (bake check renders, export re-imports) in <out>/review/."""
    from PIL import Image

    d = out / "review"
    d.mkdir(exist_ok=True)
    for key, name, tag in (("bake_dir", "bake_preview.png", "bake"), ("exp_dir", "export_preview.png", "export")):
        f = Path(row[key]) / name if row.get(key) else None
        if f and f.exists():
            im = Image.open(f).convert("RGB")
            im.thumbnail((1200, 1200))
            im.save(d / f"{row['asset']}_{tag}.jpg", quality=85)


def report(rows: list[dict], method: str, out: Path) -> None:
    for r in rows:
        if "size_true_m" not in r:
            gt = json.loads((REG / r["asset"] / "meta.json").read_text(encoding="utf-8"))["real_size_m"]
            r["size_true_m"] = [gt["x"], gt["z"], gt["y"]]
        r["success"] = success(r)
        r["fail"] = judge(r)
    (out / "rows.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    md = table(rows, method)
    (out / "table.md").write_text(md, encoding="utf-8")
    sheet(rows, method, out / "sheet.jpg")
    print(md)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="B_few_photos", help="B_few_photos (2-4 photos) or A_one_photo; on the ai "
                    "set AI_multi, AI_two_views or AI_one_image")
    ap.add_argument("--assets", default=",".join(ASSETS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true", help="skip objects already in <out>/rows.json")
    ap.add_argument("--report", default=None, help="only rebuild table and sheet from this rows.json")
    ap.add_argument("--generator", default="auto")
    ap.add_argument("--formats", default="glb,fbx,obj")
    ap.add_argument("--cache", default=None)
    a = ap.parse_args()
    a.stop_after = "export"
    if a.report:
        p = Path(a.report)
        report(json.loads(p.read_text(encoding="utf-8")), a.method, p.parent)
        return 0
    from i23d.job import default_home
    from i23d.worker import Worker

    out = Path(a.out or default_home() / ("m10" if REG.name == "bulk" else REG.name) / a.method)
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.json"
    rows = json.loads(rows_path.read_text(encoding="utf-8")) if a.resume and rows_path.exists() else []
    done = {r["asset"] for r in rows}
    with Worker() as w:
        for asset in a.assets.split(","):
            if asset in done:
                continue
            t = time.perf_counter()
            with Probe() as pr:
                row = collect(w, asset, a)
            row["total_s"] = round(time.perf_counter() - t, 1)
            row["probe_max_late_ms"] = round(pr.max_late_ms)
            row["probe_late_500"] = pr.late_500
            row["probe_min_free_gb"] = None if pr.min_free_gb is None else round(pr.min_free_gb, 1)
            meta = json.loads((REG / asset / "meta.json").read_text(encoding="utf-8"))
            gt = meta["real_size_m"]
            row["size_true_m"] = [gt["x"], gt["z"], gt["y"]]  # engine (width, height, depth) = Blender (x, z, y)
            row.update(shape_score(row))
            row.update(texture(row, a.method, out))
            review_images(row, out)
            row["success"] = success(row)
            row["fail"] = judge(row)
            rows.append(row)
            rows_path.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
            print(json.dumps({k: row.get(k) for k in ("asset", "ok", "success", "total_s", "chamfer_pct",
                                                       "scale_max_err_pct", "tex_hero_err", "fail")}), flush=True)
    report(rows, a.method, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
