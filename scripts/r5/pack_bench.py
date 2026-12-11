"""Time the UV packer alone on cached UV stage results (their flat.npz + in.npz), and report its coverage.

  python scripts/r5/pack_bench.py <cache>/uv [--only <key prefix>]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))
from i23d import resources, texel  # noqa: E402
from i23d.meshio import load_mesh  # noqa: E402
from i23d.stages.uv import _cov, even_density, isolate_bad  # noqa: E402
from i23d.uvpack import pack  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("uvcache")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    resources.apply_to_this_process()
    for d in sorted(Path(a.uvcache).iterdir()):
        if not d.name.startswith(a.only) or not (d / "flat.npz").exists():
            continue
        V, F, _ = load_mesh(d / "in.npz")
        res = json.loads((d / "result.json").read_text())["result"]["data"]
        starts = np.concatenate([[0], np.cumsum([len(f) for f in F])[:-1]])
        corners = [np.arange(s, s + len(f)) for s, f in zip(starts, F)]
        fl = dict(np.load(d / "flat.npz"))
        uv, chart = fl["uv"].copy(), fl["chart"].copy()
        isolate_bad(F, V, uv, chart, corners)
        even_density(F, V, uv, chart, corners)
        t = time.perf_counter()
        new, info = pack(chart, uv, corners, res["margin_px"], res["res"])
        s = time.perf_counter() - t
        print(f"{d.name[:8]} charts {len(np.unique(chart))} res {res['res']} pack {s:.1f} s "
              f"cov {_cov(F, new, res['res']):.4f} {info}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
