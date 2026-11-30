"""Run one generator over the regression set. One model per process, so only one is ever in memory.

  C:/i23d/venv/Scripts/python.exe scripts/bakeoff/run.py <model> [--assets a,b] [--methods A_one_photo,...] [--force]

Models (see ADAPTERS): hy-mini, hy-mv, triposg, sf3d. Outputs go to D:/i23d_out/bakeoff/<model>/<asset>/<method>/
as mesh.glb (raw, in the model's own normalised space) and run.json (seconds, peak VRAM, settings).

All models run in fp32 (Pascal fp16 is very slow) with seed 0. Each adapter keeps only the sub-network
that is working on the GPU and parks the rest in system RAM, so the bigger models fit in 8 GB.
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import traceback
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

THIRD = Path(os.environ.get("I23D_THIRD_PARTY", r"C:\i23d\third_party"))
MODELS = Path(os.environ.get("I23D_MODELS", r"C:\i23d\models"))
SEED = 0
CUDA = torch.device("cuda")


def free():
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------- Hunyuan3D-2 (mini and mv)

class Hunyuan:
    single = True
    repo, subfolder = "tencent/Hunyuan3D-2mini", "hunyuan3d-dit-v2-mini-turbo"
    settings = dict(num_inference_steps=5, octree_resolution=380, num_chunks=20000, guidance_scale=5.0)
    # our file order is front, right, back, left (camera azimuth 0, 90, 180, 270).
    # Hunyuan's "left" view is "front turned clockwise 90", where the object faces image-left, which is our
    # "right" camera. Checked by eye on their example views; the swap test in the docs confirms it.
    view_keys = {"front": "front", "right": "left", "back": "back", "left": "right"}

    def __init__(self):
        sys.path.insert(0, str(THIRD / "Hunyuan3D-2"))
        os.environ.setdefault("HY3DGEN_MODELS", str(MODELS))
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

        p = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            self.repo, subfolder=self.subfolder, use_safetensors=True, variant="fp16",
            device="cpu", dtype=torch.float32)
        p.enable_flashvdm(topk_mode="merge")
        p.to("cpu", torch.float32)
        p.device = CUDA  # tensors are made on the GPU; modules move there only while they work
        self.p = p
        orig_cond, orig_export = p.encode_cond, p._export

        def encode_cond(self_, *a, **k):
            self_.conditioner.to(CUDA)
            try:
                return orig_cond(*a, **k)
            finally:
                self_.conditioner.to("cpu")
                free()
                self_.model.to(CUDA)

        def export(self_, *a, **k):
            self_.model.to("cpu")
            free()
            self_.vae.to(CUDA)
            try:
                return orig_export(*a, **k)
            finally:
                self_.vae.to("cpu")
                free()

        p.encode_cond = types.MethodType(encode_cond, p)
        p._export = types.MethodType(export, p)

    def methods(self):
        return ["A_one_photo", "C_hero"] if self.single else ["B_few_photos", "D_multiview"]

    def generate(self, images: list, method: str):
        if self.single:
            image = images[0]
        else:
            image = {self.view_keys[n]: im for n, im in zip(C.VIEW_NAMES, images)}
        return self.p(image=image, generator=torch.manual_seed(SEED), output_type="trimesh", **self.settings)[0]


class HunyuanMV(Hunyuan):
    single = False
    repo, subfolder = "tencent/Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv-turbo"


class HunyuanMVSwapped(HunyuanMV):
    """Only for checking the view order: left and right fed the other way round. The better-scoring order wins."""
    view_keys = {"front": "front", "right": "right", "back": "back", "left": "left"}


# ---------------------------------------------------------------- TripoSG

class TripoSG:
    settings = dict(num_inference_steps=50, guidance_scale=7.0, use_flash_decoder=False)

    def __init__(self):
        # TripoSG's fast decoder needs the compiled `diso` CUDA kernels. We use its marching-cubes path
        # (use_flash_decoder=False), so a stub module is enough for the import.
        sys.modules.setdefault("diso", types.SimpleNamespace(DiffDMC=None))
        # diffusers 0.43 dropped its LayerNorm wrapper, which has been plain torch.nn.LayerNorm since torch 2.1
        import diffusers.models.normalization as dn
        if not hasattr(dn, "LayerNorm"):
            dn.LayerNorm = torch.nn.LayerNorm
        sys.path.insert(0, str(THIRD / "TripoSG"))
        sys.path.insert(0, str(THIRD / "TripoSG" / "scripts"))
        from triposg.pipelines.pipeline_triposg import TripoSGPipeline

        p = TripoSGPipeline.from_pretrained(str(MODELS / "VAST-AI" / "TripoSG")).to("cpu", torch.float32)
        type(p)._execution_device = property(lambda s: CUDA)
        orig_encode, orig_decode = p.encode_image, p.vae.decode

        def encode_image(*a, **k):
            p.image_encoder_dinov2.to(CUDA)
            try:
                return orig_encode(*a, **k)
            finally:
                p.image_encoder_dinov2.to("cpu")
                free()
                p.transformer.to(CUDA)

        def decode(*a, **k):
            if p.transformer.device.type == "cuda":  # first decode call: swap the denoiser out
                p.transformer.to("cpu")
                free()
                p.vae.to(CUDA)
            return orig_decode(*a, **k)

        p.encode_image = encode_image
        p.vae.decode = decode
        self.p = p

    def methods(self):
        return ["A_one_photo", "C_hero"]

    def generate(self, images: list, method: str):
        import numpy as np
        import trimesh
        from image_process import prepare_image

        img = prepare_image(str(images[0].filename), bg_color=np.array([1.0, 1.0, 1.0]), rmbg_net=None)
        try:
            out = self.p(image=img, generator=torch.Generator(device=CUDA).manual_seed(SEED), **self.settings).samples[0]
        finally:
            self.p.vae.to("cpu")
            self.p.transformer.to("cpu")
            free()
        return trimesh.Trimesh(out[0].astype(np.float32), np.ascontiguousarray(out[1]))


# ---------------------------------------------------------------- Stable Fast 3D

class SF3D:
    """Shape only: we stop after the marching-tetrahedra mesh, before SF3D's UV unwrap and texture bake.

    So its compiled `texture_baker` / `uv_unwrapper` extensions aren't needed (stubbed), and no bf16 autocast
    (Pascal has no bf16). Its DINOv2 encoder is built from config only: the weights are inside SF3D's own
    model.safetensors, so the separate 1.2 GB facebook/dinov2-large download is skipped."""
    settings = dict(isosurface="marching tetrahedra, res 160 (model default)", remesh="none", texture="not baked")

    def __init__(self):
        sys.modules.setdefault("texture_baker", types.SimpleNamespace(TextureBaker=lambda: None))
        sys.modules.setdefault("uv_unwrapper", types.SimpleNamespace(Unwrapper=lambda: None))
        sys.path.insert(0, str(THIRD / "stable-fast-3d"))
        import transformers.pytorch_utils as tpu
        if not hasattr(tpu, "find_pruneable_heads_and_indices"):
            # removed in transformers 5; SF3D's copy of DINOv2 imports it but only head pruning uses it
            tpu.find_pruneable_heads_and_indices = lambda *a, **k: (_ for _ in ()).throw(
                NotImplementedError("head pruning is not used"))
        from sf3d.models.tokenizers import dinov2 as sf_dino
        from transformers import Dinov2Config

        def from_config_only(name, *a, **k):
            return sf_dino.Dinov2Model(Dinov2Config.from_pretrained(name))  # config.json only, ~1 kB

        sf_dino.Dinov2Model.from_pretrained = from_config_only
        if not hasattr(sf_dino.Dinov2Model, "get_head_mask"):  # also removed in transformers 5; we never mask heads
            sf_dino.Dinov2Model.get_head_mask = lambda self, mask, n, *a, **k: [None] * n if mask is None else mask
        from sf3d.system import SF3D as Model

        m = Model.from_pretrained(str(MODELS / "stabilityai" / "stable-fast-3d"),
                                  config_name="config.yaml", weight_name="model.safetensors")
        self.m = m.to(CUDA).eval()

    def methods(self):
        return ["A_one_photo", "C_hero"]

    def generate(self, images: list, method: str):
        import trimesh
        from sf3d.utils import create_intrinsic_from_fov_deg, default_cond_c2w

        m, cfg = self.m, self.m.cfg
        # mirrors SF3D.run_image for one image; its demo uses foreground_ratio 0.85, the same fill our prep uses
        with torch.no_grad():
            mask, rgb = m.prepare_image(images[0])
            c2w = default_cond_c2w(cfg.default_distance).to(CUDA)
            intr, intr_n = create_intrinsic_from_fov_deg(cfg.default_fovy_deg, cfg.cond_image_size, cfg.cond_image_size)
            batch = {"rgb_cond": m.image_processor(rgb, cfg.cond_image_size),
                     "mask_cond": m.image_processor(mask, cfg.cond_image_size),
                     "c2w_cond": c2w.view(1, 1, 4, 4), "intrinsic_cond": intr.to(CUDA).view(1, 1, 3, 3),
                     "intrinsic_normed_cond": intr_n.to(CUDA).view(1, 1, 3, 3)}
            codes, _ = m.get_scene_codes(batch)
            mesh = m.triplane_to_meshes(codes)[0]
        return trimesh.Trimesh(mesh.v_pos.cpu().numpy(), mesh.t_pos_idx.cpu().numpy())


ADAPTERS = {"hy-mini": Hunyuan, "hy-mv": HunyuanMV, "hy-mv-swap": HunyuanMVSwapped, "triposg": TripoSG, "sf3d": SF3D}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=list(ADAPTERS))
    ap.add_argument("--assets", default=",".join(C.ASSETS))
    ap.add_argument("--methods", default="")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    record_load: dict = {}
    with C.timed(record_load, "load_s"):
        gen = ADAPTERS[args.model]()
    print(f"loaded {args.model} in {record_load['load_s']} s", flush=True)
    methods = args.methods.split(",") if args.methods else gen.methods()

    for asset in args.assets.split(","):
        for method in methods:
            d = C.out_dir(args.model, asset, method)
            if C.done(d) and not args.force:
                continue
            paths = C.inputs(asset, method)
            images = []
            for pth in paths:
                im = C.prepared(pth)
                im.filename = str(C.OUT / "_prepared" / pth.relative_to(C.REG).with_suffix(".png"))
                images.append(im)
            rec = {"model": args.model, "asset": asset, "method": method, "seed": SEED,
                   "settings": getattr(gen, "settings", {}), "inputs": [p.name for p in paths]}
            try:
                with C.timed(rec, "generate_s"):
                    mesh = gen.generate(images, method)
                mesh.export(d / "mesh.glb")
                rec.update(verts=len(mesh.vertices), faces=len(mesh.faces), ok=True)
            except Exception as e:  # keep going: a failure is a result too
                rec.update(ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:])
                free()
            C.write_run(d, rec)
            print(f"{asset:13s} {method:13s} ok={rec['ok']} {rec.get('generate_s')} s "
                  f"peak {rec.get('peak_vram_gb')} GB", flush=True)


if __name__ == "__main__":
    main()
