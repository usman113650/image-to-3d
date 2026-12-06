"""M10: for each object that failed a bulk run, the full record of the stage that stopped it (metrics, data,
warnings) from the stage cache, so the cause can be read without the PC.

  python scripts/m10/failure_details.py D:/i23d_out/m10/B1/rows.json [--out docs/m10/B1/failures.json]

A gate failure still caches the stage and emits its folder, so the row's *_dir field points at it (retopo, uv,
bake, export). For lods, collision and materials the newest folder of that stage in the same cache is used.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

DIR_KEYS = {"retopo": "retopo_dir", "uv": "uv_dir", "bake": "bake_dir", "export": "exp_dir"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("rows")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = json.loads(Path(a.rows).read_text(encoding="utf-8"))
    out = {}
    for r in rows:
        if not r.get("fail"):
            continue
        rec = {"fail": r["fail"], "error": r.get("error")}
        m = re.search(r"gate failed: (\w+)\.", r.get("error") or "")
        stage = m.group(1) if m else None
        rec["stage"] = stage
        d = r.get(DIR_KEYS.get(stage, ""), None) if stage else None
        if stage and not d:  # lods/collision/materials: siblings of the bake dir in the same cache
            base = Path(r["bake_dir"]).parents[1] if r.get("bake_dir") else None
            if base and (base / stage).exists():
                cands = sorted((base / stage).iterdir(), key=lambda p: p.stat().st_mtime)
                d = str(cands[-1]) if cands else None
                rec["dir_guess"] = True
        if d and (Path(d) / "result.json").exists():
            res = json.loads((Path(d) / "result.json").read_text(encoding="utf-8"))["result"]
            rec.update({"dir": d, "metrics": res.get("metrics"), "data": res.get("data"),
                        "warnings": res.get("warnings")})
        out[r["asset"]] = rec
        print(r["asset"], stage, json.dumps(rec.get("metrics"))[:300], flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1, default=str) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
