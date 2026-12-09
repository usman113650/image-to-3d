"""R3: why Hunyuan3D-Paint takes ~70 s on one object and ~650 s on another. Runs Paint on existing one-image runs
with memory settings and reports time and peak GPU memory per setting (one setting per process, so each starts
from a clean card).

  C:/i23d/venv/Scripts/python.exe scripts/r3/paint_mem.py --asset drill --setting base
  settings: base           as the app runs it (fp32, model CPU offload)
            vae            + VAE slicing (decode the six views one at a time)
            vae_attn       + VAE slicing + attention slicing
            tile           + VAE slicing + VAE tiling
            seq            sequential CPU offload (layer by layer) instead of model offload
            probe          base, recording the peak before the VAE decode
            cap            base, but the card capped at 95 % of its memory so an overflow raises instead of
                           spilling into shared system memory (Windows' sysmem fallback)
Appends a row to D:/i23d_out/r3/paint_mem.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "engine"), str(REPO / "scripts" / "r2")]

OUT = Path("D:/i23d_out/r3/paint_mem.json")


def main() -> int:
    import torch
    from bakeoff import stage_dirs

    from i23d.texturing import load_stage_dirs
    from i23d.texturing.paint import Painter, paint_texture

    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", required=True)
    ap.add_argument("--setting", default="base")
    a = ap.parse_args()
    d = stage_dirs(a.asset, "AI_one_image")
    tin = load_stage_dirs(d["prepare"], d["retopo"], d["bake"])
    total = torch.cuda.get_device_properties(0).total_memory
    free0, _ = torch.cuda.mem_get_info()
    if a.setting == "cap":
        torch.cuda.set_per_process_memory_fraction(0.95 * free0 / total)
    if a.setting == "seq":  # weights streamed to the card layer by layer, not model by model
        import diffusers

        diffusers.DiffusionPipeline.enable_model_cpu_offload = diffusers.DiffusionPipeline.enable_sequential_cpu_offload
    p = Painter()
    t0 = time.perf_counter()
    p._load_paint()
    load_s = time.perf_counter() - t0
    if a.setting in ("vae", "vae_attn"):
        p.pipe.vae.enable_slicing()
    if a.setting == "tile":  # decode each view in tiles (VAE mid-block attention over a whole view is the big one)
        p.pipe.vae.enable_slicing()
        p.pipe.vae.enable_tiling()
    if a.setting == "probe":  # peak memory before and after the VAE decode
        dec = p.pipe.vae.decode

        def probe_decode(*args, **kw):
            row["peak_before_vae_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
            return dec(*args, **kw)

        p.pipe.vae.decode = probe_decode
    if a.setting == "vae_attn":
        p.pipe.enable_attention_slicing()
    row: dict = {}
    row |= {"asset": a.asset, "setting": a.setting, "load_s": round(load_s, 1), "card_gb": round(total / 2 ** 30, 2),
           "free_before_gb": round(free0 / 2 ** 30, 2)}
    try:
        _, _, info = paint_texture(tin, p)
        row.update(info)
        row["reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)
    except Exception as e:  # an OOM under the cap is the answer, not a failure
        row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    rows = json.loads(OUT.read_text()) if OUT.exists() else []
    rows.append(row)
    OUT.write_text(json.dumps(rows, indent=1))
    print(json.dumps(row), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
