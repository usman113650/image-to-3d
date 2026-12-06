"""M10: where the shape step's time goes, and how close a low-resolution decode is to the full one.

  python scripts/speed/gen_profile.py [--assets drill,vase,school_chair] [--method B_few_photos] [--json out.json]

Per asset (regression set, prepared images from the engine's prepare stage):
  1. One normal generate at the default settings, with each part timed: image encoder (with its moves to and
     from the GPU), diffusion steps, VAE forward, volume decoding, surface extraction, mesh export.
  2. The diffusion latents decoded again at lower octree resolutions (256, 192, 128): seconds, and the mesh's
     Chamfer distance to the full-resolution mesh (% of its diagonal; same frame, no alignment).
  3. The denoiser's guess of the finished latents after each step, decoded at 192, against the full mesh: how
     early a usable preview exists.
That says whether a shape preview can come from a cheap decode of the same latents, before the full decode.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REG = REPO / "datasets" / "regression"
sys.path.insert(0, str(REPO / "engine"))


def chamfer_pct(a, b, n: int = 60000) -> float:
    import numpy as np
    from scipy.spatial import cKDTree

    pa = a.sample(n)
    pb = b.sample(n)
    d = (cKDTree(pb).query(pa, workers=-1)[0].mean() + cKDTree(pa).query(pb, workers=-1)[0].mean()) / 2
    return round(float(100 * d / np.linalg.norm(b.bounds[1] - b.bounds[0])), 3)


class Timers:
    def __init__(self):
        self.t: dict[str, float] = {}

    def wrap(self, obj, name: str, key: str):
        import torch

        orig = getattr(obj, name)

        def timed(*a, **k):
            torch.cuda.synchronize()
            t = time.perf_counter()
            try:
                return orig(*a, **k)
            finally:
                torch.cuda.synchronize()
                self.t[key] = round(self.t.get(key, 0.0) + time.perf_counter() - t, 2)

        setattr(obj, name, timed)

    def replace(self, obj, name: str, key: str):
        """For callables stored as attributes (obj.name(...) uses type(obj.name).__call__, not an instance attr)."""
        import torch

        orig = getattr(obj, name)
        tm = self

        class Timed:
            def __call__(self, *a, **k):
                torch.cuda.synchronize()
                t = time.perf_counter()
                try:
                    return orig(*a, **k)
                finally:
                    torch.cuda.synchronize()
                    tm.t[key] = round(tm.t.get(key, 0.0) + time.perf_counter() - t, 2)

        setattr(obj, name, Timed())
        return orig


def prepared_views(asset: str, method: str):
    from PIL import Image

    from i23d import generators as G
    from i23d.job import Job, default_home
    from i23d.worker import Worker

    meta = json.loads((REG / asset / "meta.json").read_text(encoding="utf-8"))
    job = Job(images=[REG / asset / p for p in meta["inputs"][method]], size=meta["size_hint"],
              stop_after="prepare", name=f"genprof_{asset}", cache=default_home() / "m10" / "cache_genprof")
    d = None
    with Worker() as w:
        for ev in w.run(job):
            if ev["type"] == "stage_done" and ev["stage"] == "prepare":
                d = Path(ev["dir"])
    data = json.loads((d / "result.json").read_text(encoding="utf-8")) if (d / "result.json").exists() else None
    names = (data or {}).get("result", {}).get("data", {}).get("views") or [p.stem for p in sorted(d.glob("*.png"))
                                                          if p.stem in G.VIEW_NAMES]
    return [G.View(Image.open(d / f"{n}.png").convert("RGBA"), n) for n in names]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", default="drill,vase,school_chair")
    ap.add_argument("--method", default="B_few_photos")
    ap.add_argument("--res", default="256,192,128")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    import torch

    from i23d import generators as G
    from i23d import resources

    resources.apply_to_this_process()
    views = {asset: prepared_views(asset, a.method) for asset in a.assets.split(",")}
    key = G.choose("auto", len(next(iter(views.values()))))
    t = time.perf_counter()
    gen = G.get(key)
    load_s = round(time.perf_counter() - t, 1)
    p = gen.p
    out = {"model": key, "load_s": load_s, "assets": {}}
    for asset, vs in views.items():
        tm = Timers()
        saved = {id(o): (o, dict(o.__dict__)) for o in (p, p.model, p.vae, p.conditioner, p.scheduler)}
        tm.wrap(p, "encode_cond", "encode_cond_with_moves")
        tm.wrap(p.conditioner, "forward", "cond_forward")
        tm.wrap(p.conditioner, "to", "cond_moves")
        tm.wrap(p.model, "to", "dit_moves")
        tm.wrap(p.vae, "to", "vae_moves")
        tm.wrap(p.model, "forward", "dit_forward")
        tm.wrap(p, "_export", "export_with_moves")
        tm.wrap(p.vae, "forward", "vae_forward")
        vd = tm.replace(p.vae, "volume_decoder", "volume_decoding")
        se = tm.replace(p.vae, "surface_extractor", "surface_extraction")
        # the denoiser's own guess of the finished latents after each step (flow matching: x1 = x + (1 - s) v)
        x0 = []
        step = p.scheduler.step

        def capture(model_output, timestep, sample, *a, **k):
            i = p.scheduler.step_index if p.scheduler.step_index is not None else 0
            sig = p.scheduler.sigmas_[i] if hasattr(p.scheduler, "sigmas_") else p.scheduler.sigmas[i]
            x0.append((sample + (1 - sig) * model_output).detach().clone())
            return step(model_output, timestep, sample, *a, **k)

        p.scheduler.step = capture
        s = gen.settings(G.Hints())
        torch.cuda.synchronize()
        t = time.perf_counter()
        latents = p(image=gen._image_arg(vs), generator=torch.manual_seed(0), output_type="latent", **s)
        sample_s = round(time.perf_counter() - t, 2)
        sample_parts = dict(tm.t)
        dit_calls = len(x0)
        meshes, decode, decode_parts = {}, {}, {}
        for r in [s["octree_resolution"]] + [int(x) for x in a.res.split(",")]:
            tm.t = {}
            torch.cuda.synchronize()
            t = time.perf_counter()
            m = p._export(latents.clone(), "trimesh", 1.01, 0.0, s["num_chunks"], r, None, enable_pbar=False)[0]
            decode[r] = round(time.perf_counter() - t, 2)
            decode_parts[r] = tm.t
            meshes[r] = m
        full = meshes[s["octree_resolution"]]
        early = {}
        for k, z in enumerate(x0[:-1], start=1):  # after step k of n: decode the guess at 192
            try:
                m = p._export(z.clone(), "trimesh", 1.01, 0.0, s["num_chunks"], 192, None, enable_pbar=False)[0]
            except Exception as e:  # e.g. "no surface found" on a very early guess
                m = None
                early[f"after_step_{k}"] = f"no mesh ({type(e).__name__})"
            if m is not None:
                early[f"after_step_{k}"] = chamfer_pct(m, full)
            elif f"after_step_{k}" not in early:
                early[f"after_step_{k}"] = "no mesh"
        for obj, d in saved.values():  # undo every wrapper (the engine's own patches included)
            obj.__dict__.clear()
            obj.__dict__.update(d)
        p.vae.volume_decoder, p.vae.surface_extractor = vd, se
        gen._off_gpu(p.model)
        torch.cuda.empty_cache()
        row = {"sample_s_until_latents": sample_s, "sample_parts_s": sample_parts, "steps": dit_calls,
               "decode_s": decode, "decode_parts_s": decode_parts,
               "faces": {r: len(m.faces) for r, m in meshes.items()},
               "chamfer_to_full_pct": {r: chamfer_pct(m, full) for r, m in meshes.items()
                                       if r != s["octree_resolution"]},
               "early_guess_192_chamfer_to_full_pct": early}
        out["assets"][asset] = row
        print(asset, json.dumps(row), flush=True)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
