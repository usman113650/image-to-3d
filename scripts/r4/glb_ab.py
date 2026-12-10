"""R4 PR 5: the .glb checks the app runs (the native Khronos glTF Validator, i23d/gltfcheck.py, and our own
fallback, i23d/glbcheck.py) against the Khronos validator's JavaScript build on Node.js (test only, the
reference the app used before).

  python scripts/r4/glb_ab.py --before out/r4/fbx/after.json --after out/r4/glb/after.json --out out/r4/glb

For every exported .glb of the after run, the three reports (errors, warnings, infos, codes). Then every
deliberate break in engine/tests/glb_breaks.py applied to each asset's LOD0: does each check give an error,
and the same codes as Node? Then the export stage time and the check time, before and after.
Writes table.md and ab.json to --out.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "engine"), str(REPO / "engine" / "tests")]

import glb_breaks as B  # noqa: E402
import khronos_node  # noqa: E402
from i23d import gltfcheck, glbcheck  # noqa: E402

CHECKS = {"node": lambda fs, o: khronos_node.validate(fs, o / "node.json"),
          "native": lambda fs, o: gltfcheck.validate(fs, o / "native.json"),
          "ours": lambda fs, o: glbcheck.validate(fs)}
NAMES = {"node": "Khronos on Node (before)", "native": "Khronos native exe (app)", "ours": "ours (fallback)"}


def rows(path):
    x = json.loads(Path(path).read_text())
    x = x.get("rows", x) if isinstance(x, dict) else x
    return {r["asset"]: r for r in x if r.get("ok")}


def codes(rep, sev=0):
    return sorted({m["code"] for m in rep["messages"] if m["severity"] == sev})


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    before, after = rows(a.before), rows(a.after)
    assets = [x for x in after if x in before]

    # 1. every exported .glb, all three checks, timed per asset as the stage runs them
    reps = {k: {} for k in CHECKS}
    secs = {x: {} for x in assets}
    for x in assets:
        fs = sorted(Path(after[x]["exp_dir"]).glob("*.glb"))
        for k, run in CHECKS.items():
            t = time.perf_counter()
            reps[k].update(run(fs, out))
            secs[x][k] = time.perf_counter() - t
    tot_s = {k: sum(secs[x][k] for x in assets) for k in CHECKS}
    files = [Path(f) for f in reps["node"]]
    clean = []
    for f in files:
        r = {k: reps[k][str(f)] for k in CHECKS}
        clean.append({"asset": f.parent.name, "file": f.name,
                      **{k: [v["errors"], v["warnings"], v["infos"]] for k, v in r.items()},
                      "same_errors": all(codes(v) == codes(r["node"]) for v in r.values())})

    # 2. the breaks on every asset's LOD0
    bdir = out / "broken"
    bdir.mkdir(exist_ok=True)
    bfiles = []
    for x in assets:
        src = (Path(after[x]["exp_dir"]) / "asset.glb").read_bytes()
        for name in B.BREAKS:
            p = bdir / f"{x}__{name}.glb"
            p.write_bytes(B.broken(src, name))
            bfiles.append((x, name, p))
    bout = out / "broken_reports"
    bout.mkdir(exist_ok=True)
    brep = {k: run([p for _, _, p in bfiles], bout) for k, run in CHECKS.items()}
    breaks = {}
    for x, name, p in bfiles:
        r = {k: brep[k][str(p)] for k in CHECKS}
        b = breaks.setdefault(name, {"want": B.BREAKS[name][2], "n": 0, "same_codes": 0,
                                     **{f"{k}_caught": 0 for k in CHECKS}, **{f"{k}_codes": set() for k in CHECKS}})
        b["n"] += 1
        b["same_codes"] += all(codes(v) == codes(r["node"]) for v in r.values())
        for k, v in r.items():
            b[f"{k}_caught"] += v["errors"] > 0
            b[f"{k}_codes"] |= set(codes(v))

    L = [f"## Exported .glb files ({len(files)}): errors / warnings / infos", "",
         "| asset | files | " + " | ".join(NAMES.values()) + " | same error codes, all three |",
         "|-|-|-|-|-|-|"]
    for x in assets:
        cs = [c for c in clean if Path(after[x]["exp_dir"]).name == c["asset"]]
        tot = lambda key: "/".join(str(sum(c[key][i] for c in cs)) for i in range(3))  # noqa: E731
        L.append(f"| {x} | {len(cs)} | " + " | ".join(tot(k) for k in CHECKS)
                 + f" | {sum(c['same_errors'] for c in cs)}/{len(cs)} |")
    L.append(f"\nCheck time for all {len(files)} files: "
             + ", ".join(f"{NAMES[k]} {tot_s[k]:.2f} s" for k in CHECKS) + ".\n")
    L += [f"## Deliberately broken files ({len(assets)} assets × {len(B.BREAKS)} breaks)", "",
          "| break | Khronos code | caught: node / native / ours | same codes, all three | codes (node) |",
          "|-|-|-|-|-|"]
    for name, b in breaks.items():
        caught = " / ".join(f"{b[f'{k}_caught']}" for k in CHECKS)
        L.append(f"| {name} | {b['want']} | {caught} of {b['n']} | {b['same_codes']}/{b['n']} | "
                 f"{', '.join(sorted(b['node_codes']))} |")
    L += ["", "## Export stage", "",
          "| asset | export s before → after | .glb check s: node → native (ours) | validator errors before → after |",
          "|-|-|-|-|"]
    for x in assets:
        b, f = before[x], after[x]
        L.append(f"| {x} | {b['stage_s'].get('export')} → {f['stage_s'].get('export')} | "
                 f"{secs[x]['node']:.2f} → {secs[x]['native']:.2f} ({secs[x]['ours']:.2f}) | "
                 f"{b.get('exp_val_err')} → {f.get('exp_val_err')} |")
    eb = sum(before[x]["stage_s"]["export"] for x in assets)
    ea = sum(after[x]["stage_s"]["export"] for x in assets)
    L.append(f"| **total** | {eb:.1f} → {ea:.1f} | {tot_s['node']:.1f} → {tot_s['native']:.1f} "
             f"({tot_s['ours']:.1f}) | |")
    (out / "table.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    for b in breaks.values():
        for k in CHECKS:
            b[f"{k}_codes"] = sorted(b[f"{k}_codes"])
    (out / "ab.json").write_text(json.dumps({"clean": clean, "breaks": breaks, "check_s": tot_s},
                                            indent=1) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
