"""R5 bench table: per-stage seconds and the quality numbers of the 6-object subset, optionally against a before run.

  python scripts/r5/table.py D:/i23d_out/r5/<run> out/r5/<run> [--before D:/i23d_out/r5/baseline]

Reads <run>/{reg,ai}/rows.json (scripts/bulk/run.py), writes table.md and rows.json to the out folder.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

STAGES = ["ingest", "prepare", "generate", "scale", "retopo", "uv", "bake", "materials", "export",
          "lods", "collision"]  # the last two: removed in R5, shown for runs before that
UPSTREAM = ["ingest", "prepare", "generate", "scale", "retopo"]
QUALITY = [("success", "ok"), ("chamfer_pct", "shape %"), ("uv_coverage", "UV fill"), ("bake_err", "bake err"),
           ("tex_hero_err", "tex err"), ("peak_vram_gb", "VRAM GB"), ("probe_min_free_gb", "min free RAM GB")]


def rows(run: Path) -> list[dict]:
    out = []
    for part in ("reg", "ai"):
        p = run / part / "rows.json"
        if p.exists():
            out += json.loads(p.read_text(encoding="utf-8"))
    return out


def fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "NO"
    if isinstance(v, float):
        return f"{v:.3g}" if abs(v) < 10 else f"{v:.1f}"
    return str(v)


def pair(b, a) -> str:
    return fmt(a) if b is None else f"{fmt(b)} → {fmt(a)}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--before", default=None)
    a = ap.parse_args()
    now = rows(Path(a.run))
    before = {r["asset"]: r for r in rows(Path(a.before))} if a.before else {}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rows.json").write_text(json.dumps(now, indent=1) + "\n", encoding="utf-8")

    def st(r, s):
        return (r.get("stage_s") or {}).get(s)

    def after(r):  # wall time after retopo: the stages R5 changes; the upstream may come from a seeded cache
        if r.get("total_s") is None:
            return None
        return round(r["total_s"] - sum(st(r, s) or 0 for s in UPSTREAM), 1)

    lines = ["## Seconds per stage" + (" (before → now)" if before else ""), "",
             "| asset | total | after retopo | " + " | ".join(STAGES) + " |", "|" + "-|" * (len(STAGES) + 3)]
    for r in now:
        b = before.get(r["asset"], {})
        lines.append(f"| {r['asset']} | {pair(b.get('total_s'), r.get('total_s'))} | "
                     f"{pair(after(b) if b else None, after(r))} | "
                     + " | ".join(pair(st(b, s) if b else None, st(r, s)) for s in STAGES) + " |")

    def mean(rs, f):
        v = [f(r) for r in rs if f(r) is not None]
        return sum(v) / len(v) if v else None

    bl = list(before.values())
    lines.append("| **mean** | " + pair(mean(bl, lambda r: r.get("total_s")) if bl else None,
                                       mean(now, lambda r: r.get("total_s"))) + " | "
                 + pair(mean(bl, after) if bl else None, mean(now, after)) + " | "
                 + " | ".join(pair(mean(bl, lambda r, s=s: st(r, s)) if bl else None,
                                   mean(now, lambda r, s=s: st(r, s))) for s in STAGES) + " |")
    lines += ["", "## Quality" + (" (before → now)" if before else ""), "",
              "| asset | " + " | ".join(h for _, h in QUALITY) + " |", "|" + "-|" * (len(QUALITY) + 1)]
    for r in now:
        b = before.get(r["asset"], {})
        lines.append(f"| {r['asset']} | " + " | ".join(pair(b.get(k) if b else None, r.get(k)) for k, _ in QUALITY)
                     + " |")
    text = "\n".join(lines) + "\n"
    (out / "table.md").write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
