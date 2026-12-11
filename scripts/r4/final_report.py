"""R4 acceptance report: the runs made without Blender or Node (scripts/r4/no_blender_node.py) against pre-R4.

  python scripts/r4/final_report.py --out out/r4/final

Regression set: out/r4/final/regression.json against each R4 PR's "before"
run, the last one with Blender for that stage (uv: out/r4/uv, bake: out/r4/bake, lods: out/r4/lods,
export: out/r4/fbx). AI-like set: D:/i23d_out/r4final/<input>/rows.json against R3's runs
(D:/i23d_out/r3/after/<input>, the last full AI runs before R4). Stage times that were cache hits in
regression.json (only export reran after the export v17 fix) come from the fresh-cache run made just before it,
regression_export_v16.json, whose earlier stages were the same code. Writes table.md and report.json to --out.
"""
from __future__ import annotations

import argparse
import json
import statistics as S
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
R4 = REPO / "out" / "r4"
BEFORE = {"uv": R4 / "uv" / "before.json", "bake": R4 / "bake" / "before.json", "lods": R4 / "lods" / "before.json",
          "export": R4 / "fbx" / "before.json"}
STAGES = ["ingest", "prepare", "generate", "scale", "retopo", "uv", "bake", "materials", "lods", "collision", "export"]
AI = {"AI_multi": "4 views", "AI_one_image": "one image"}
CACHED_S = 0.05  # a stage time at or under this was a cache hit


def rows(path):
    x = json.loads(Path(path).read_text(encoding="utf-8"))
    x = x.get("rows", x) if isinstance(x, dict) else x
    return {r["asset"]: r for r in x}


def mean(v):
    v = [x for x in v if x is not None]
    return round(S.mean(v), 3) if v else None


def fmt(v, d=2):
    return "–" if v is None else f"{v:.{d}f}"


def stage_means(rs, st):
    v = [r["stage_s"].get(st) for r in rs if r.get("ok") and r.get("stage_s")]
    v = [x for x in v if x is not None and x > CACHED_S]
    return (round(S.mean(v), 1), len(v)) if v else (None, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(R4 / "final"))
    a = ap.parse_args()
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(a.out)
    rep, L = {}, []

    # ---- regression set
    after = rows(out / "regression.json")
    fresh = out / "regression_export_v16.json"
    fresh = rows(fresh) if fresh.exists() else {}
    for x, r in after.items():  # a cached stage takes its time from the fresh-cache run
        f = fresh.get(x, {}).get("stage_s") or {}
        if r.get("stage_s"):
            r["stage_s"] = {st: (v if v > CACHED_S or st not in f else f[st]) for st, v in r["stage_s"].items()}
    before = {st: rows(p) for st, p in BEFORE.items()}
    ok = [r for r in after.values() if r.get("ok")]
    L += ["## Regression set (10 objects, 2–4 photos, no Blender or Node)", "",
          f"Exported: {len(ok)}/{len(after)}; all files read back: "
          f"{sum(r.get('exp_reimport_ok') == 1 for r in ok)}/{len(ok)}; fallbacks: "
          f"{sum(bool(r.get('fallbacks')) for r in ok)}; glTF errors: {sum(r.get('exp_val_err') or 0 for r in ok)}; "
          f"Khronos native validator used: {sum(r.get('exp_khronos') == 1 for r in ok)}/{len(ok)}.", "",
          "| asset | UV fill pre-R4 → now | bake err % pre-R4 → now | glTF err | re-import | uv s | bake s | lods s | "
          "export s (pre-R4 → now) |", "|-|-|-|-|-|-|-|-|-|"]
    for x, r in after.items():
        if not r.get("ok"):
            L.append(f"| {x} | failed: {r.get('error')} |")
            continue
        b = {st: before[st].get(x, {}) for st in BEFORE}
        sb = {st: b[st].get("stage_s", {}).get(st) for st in BEFORE}
        L.append(f"| {x} | {fmt(b['uv'].get('uv_coverage'), 3)} → {fmt(r.get('uv_coverage'), 3)} | "
                 f"{fmt(b['bake'].get('bake_err'))} → {fmt(r.get('bake_err'))} | {r.get('exp_val_err')} | "
                 f"{r.get('exp_reimport_ok')} | {sb['uv']} → {r['stage_s'].get('uv')} | "
                 f"{sb['bake']} → {r['stage_s'].get('bake')} | {sb['lods']} → {r['stage_s'].get('lods')} | "
                 f"{sb['export']} → {r['stage_s'].get('export')} |")
    m = {"uv_fill": (mean(before["uv"][x].get("uv_coverage") for x in after if x in before["uv"]),
                     mean(r.get("uv_coverage") for r in ok)),
         "bake_err": (mean(before["bake"][x].get("bake_err") for x in after if x in before["bake"]),
                      mean(r.get("bake_err") for r in ok))}
    L.append(f"| **mean** | {fmt(m['uv_fill'][0], 3)} → {fmt(m['uv_fill'][1], 3)} | "
             f"{fmt(m['bake_err'][0])} → {fmt(m['bake_err'][1])} | | | | | | |")
    L += ["", "Per-stage time, regression set (mean s over objects where the stage ran; pre-R4 = that stage's "
          "PR \"before\" run, with Blender):", "", "| stage | pre-R4 | now |", "|-|-|-|"]
    st_rows = {}
    for st in STAGES:
        pre = stage_means(before[st].values(), st)[0] if st in before else None
        now = stage_means(ok, st)[0]
        st_rows[st] = (pre, now)
        L.append(f"| {st} | {fmt(pre, 1) if st in before else 'not changed in R4'} | {fmt(now, 1)} |")
    tot = [sum(r["stage_s"].values()) for r in ok]
    L.append(f"| **whole run** | | {fmt(mean(tot), 1)} (min {min(tot):.0f}, max {max(tot):.0f}) |")
    rep["regression"] = {"n": len(after), "ok": len(ok), "means": m, "stage_s": st_rows}

    # ---- AI-like set
    for k, name in AI.items():
        p = Path(f"D:/i23d_out/r4final/{k}/rows.json")
        q = Path(f"D:/i23d_out/r3/after/{k}/rows.json")
        if not p.exists():
            L += ["", f"## AI-like set, {name}: not run"]
            continue
        now, pre = rows(p), rows(q)
        def summ(rs):
            rs = list(rs)
            okr = [r for r in rs if r.get("ok")]
            return {"n": len(rs), "exported": len(okr),
                    "reimport": sum(r.get("exp_reimport_ok") == 1 for r in okr),
                    "success": sum(bool(r.get("success")) for r in rs),
                    "accurate": sum(not r.get("fail") for r in rs),
                    "fallbacks": sum(bool(r.get("fallbacks")) for r in okr),
                    "gltf_err": sum(r.get("exp_val_err") or 0 for r in okr),
                    "uv_fill": mean(r.get("uv_coverage") for r in okr),
                    "uv_fill_min": min((r.get("uv_coverage") for r in okr if r.get("uv_coverage") is not None),
                                       default=None),
                    "bake_err": mean(r.get("bake_err") for r in okr),
                    "bake_err_max": max((r.get("bake_err") for r in okr if r.get("bake_err") is not None),
                                        default=None),
                    "tex_err": mean(r.get("tex_hero_err") for r in okr),
                    "chamfer": mean(r.get("chamfer_pct") for r in okr)}
        a_, b_ = summ(now.values()), summ(pre.values())
        rep[k] = {"now": a_, "pre": b_, "stage_s": {st: (stage_means(pre.values(), st)[0],
                                                        stage_means(now.values(), st)[0]) for st in STAGES}}
        L += ["", f"## AI-like set, {name} (35 objects): R3 (with Blender) → now (no Blender or Node)", "",
              "| measure | R3 | now |", "|-|-|-|"]
        for key, lab in [("exported", "exported"), ("reimport", "all files read back"), ("success", "success"),
                         ("accurate", "accurate (passes the bar)"), ("fallbacks", "objects with a fallback"),
                         ("gltf_err", "glTF errors"), ("uv_fill", "UV fill, mean"), ("uv_fill_min", "UV fill, lowest"),
                         ("bake_err", "bake err %, mean"), ("bake_err_max", "bake err %, highest"),
                         ("tex_err", "texture err, mean"), ("chamfer", "shape Chamfer %, mean")]:
            L.append(f"| {lab} | {b_[key]} | {a_[key]} |")
        L += ["", "| stage | R3 mean s | now mean s |", "|-|-|-|"]
        for st, (x0, x1) in rep[k]["stage_s"].items():
            L.append(f"| {st} | {fmt(x0, 1)} | {fmt(x1, 1)} |")
        fails = [f"{r['asset']}: {r.get('error') or ', '.join(r.get('fail') or [])}" for r in now.values()
                 if not r.get("ok")]
        if fails:
            L += ["", "Not exported: " + "; ".join(fails)]

    g = out / "guard.log"
    L += ["", f"Blender/Node launch attempts caught by the guard: "
              f"{len(g.read_text().splitlines()) if g.exists() else 0}"]
    (out / "table.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "report.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
