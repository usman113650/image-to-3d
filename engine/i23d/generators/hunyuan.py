"""Hunyuan3D-2mv and Hunyuan3D-2mini (Tencent), shape only. Ported from scripts/bakeoff/run.py, where the
M2 bake-off picked them (docs/stages/generate.md). Same settings: turbo DiT, 5 steps, octree 380, FlashVDM
(R5: the multi-view model takes 4 steps).

Runs in fp32 (Pascal fp16 is very slow). Only the sub-network that is working sits on the GPU, in fp32; the
others wait in system RAM in fp16, so it peaks at about 4.9 GB on the GTX 1070 and holds half the RAM it did.

Needs the PC set-up from HANDOFF.md: model code in I23D_THIRD_PARTY (default C:\\i23d\\third_party), weights
in I23D_MODELS (default C:\\i23d\\models), torch 2.14.1+cu126.
"""
from __future__ import annotations

import contextlib
import os
import sys
import types
from pathlib import Path

import numpy as np

from ..stage import StageError
from . import Generator, Hints, View, apply_frame

THIRD = Path(os.environ.get("I23D_THIRD_PARTY", r"C:\i23d\third_party"))
MODELS = Path(os.environ.get("I23D_MODELS", r"C:\i23d\models"))

# Hunyuan's output frame. Its meshes are Y-up like glTF; which way the front faces is not yet checked
# against the engine's +Z front [unverified, check with scripts/regression/engine_table.py on the PC].
TO_ENGINE = np.eye(3)


def _params_to(m, dtype) -> None:
    """Cast a module's weights only; buffers (embedding tables and the like) stay as they were built, in fp32."""
    for prm in m.parameters():
        if prm.is_floating_point() and prm.dtype != dtype:
            prm.data = prm.data.to(dtype)


@contextlib.contextmanager
def _no_random_init():
    """Skip random weight init while building modules: the checkpoint replaces every weight, and filling ~2
    billion numbers on the CPU takes a while."""
    import torch

    names = ("normal_", "uniform_", "trunc_normal_", "kaiming_uniform_", "kaiming_normal_", "xavier_uniform_",
             "xavier_normal_", "orthogonal_")
    saved = {n: getattr(torch.nn.init, n) for n in names if hasattr(torch.nn.init, n)}
    try:
        for n in saved:
            setattr(torch.nn.init, n, lambda t, *a, **k: t)
        yield
    finally:
        for n, f in saved.items():
            setattr(torch.nn.init, n, f)


def _build(instantiate, cfg: dict, sd: dict):
    """One sub-network with the checkpoint's weights. First try building it with no memory at all (the meta
    device) and taking the checkpoint's fp16 tensors as its weights, so the weights exist once; if anything is
    left unfilled, build it the ordinary way (in fp32, then fill it)."""
    import itertools

    import torch

    if sd:
        try:
            with torch.device("meta"), _no_random_init():
                m = instantiate(cfg)
            m.load_state_dict(sd, strict=True, assign=True)
            if not any(t.is_meta for t in itertools.chain(m.parameters(), m.buffers())):
                return m
        except Exception:
            pass
    with _no_random_init():
        m = instantiate(cfg)
    if sd:
        m.load_state_dict(sd, strict=True)
    return m


def _load_lean(cls, repo: str, subfolder: str):
    """Hunyuan's from_single_file, rebuilt to use less RAM. The original reads the whole fp16 checkpoint into
    memory, then builds every sub-network in fp32 next to it, and builds a VAE that enable_flashvdm throws away.
    Here the file is memory-mapped, the DiT and image encoder are built and filled one at a time, then their
    weights drop to fp16 (exact: they ship in fp16). The modules are the same as the original's; only where their
    weights wait between uses differs. Needs the same hy3dgen code as the M2 bake-off."""
    import torch
    import yaml
    from hy3dgen.shapegen.pipelines import instantiate_from_config
    from hy3dgen.shapegen.utils import smart_load_model
    from safetensors import safe_open

    config_path, ckpt_path = smart_load_model(repo, subfolder=subfolder, use_safetensors=True, variant="fp16")
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    parts = {}
    with safe_open(ckpt_path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        for name in ("model", "conditioner"):  # the VAE is replaced by the turbo one in enable_flashvdm
            pre = name + "."
            sd = {k[len(pre):]: f.get_tensor(k) for k in keys if k.startswith(pre)}
            m = _build(instantiate_from_config, config[name], sd)
            del sd
            _params_to(m, torch.float16)
            m.eval()
            parts[name] = m
    p = cls(vae=None, model=parts["model"], conditioner=parts["conditioner"],
            scheduler=instantiate_from_config(config["scheduler"]),
            image_processor=instantiate_from_config(config["image_processor"]),
            device=None, dtype=None,  # nothing to move: everything is already on the CPU
            from_pretrained_kwargs=dict(model_path=repo, subfolder=subfolder, use_safetensors=True,
                                        variant="fp16", dtype=torch.float16, device="cpu"))
    p.device = torch.device("cpu")
    return p


class _Hunyuan(Generator):
    licence = "Tencent Hunyuan Community Licence (academic use OK; not in the EU, UK or South Korea)"
    repo = ""
    subfolder = ""
    defaults = dict(num_inference_steps=5, octree_resolution=380, num_chunks=20000, guidance_scale=5.0)
    # Our views are cameras at azimuth front 0, right 90, back 180, left 270. Hunyuan's "left" view is
    # "front turned clockwise 90", where the object faces image-left: that is our "right" camera.
    view_keys = {"front": "front", "right": "left", "back": "back", "left": "right"}

    def load(self) -> None:
        try:
            import torch
        except ImportError:
            raise StageError(f"{self.title} needs PyTorch, which isn't installed here",
                             "run on the PC's venv (C:\\i23d\\venv), or use --generator placeholder") from None
        if not torch.cuda.is_available():
            raise StageError(f"{self.title} needs a CUDA GPU and none was found",
                             "run on the PC, or use --generator placeholder to test the pipeline without a model")
        code = THIRD / "Hunyuan3D-2"
        if not (code / "hy3dgen").exists():
            raise StageError(f"Hunyuan3D-2 code not found in {code}", "set I23D_THIRD_PARTY (see HANDOFF.md)")
        if not (MODELS / self.repo).exists():
            raise StageError(f"weights not found in {MODELS / self.repo}",
                             "download them with scripts/bakeoff/download.py, or set I23D_MODELS")
        sys.path.insert(0, str(code))
        os.environ.setdefault("HY3DGEN_MODELS", str(MODELS))
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

        cuda = torch.device("cuda")
        from .. import resources

        resources.set_torch_threads()
        p = _load_lean(Hunyuan3DDiTFlowMatchingPipeline, self.repo, self.subfolder)
        with _no_random_init():
            p.enable_flashvdm(topk_mode="merge")  # loads the turbo VAE (fp16, on the CPU)
        p.dtype = torch.float32  # inputs and latents are made in fp32, as before
        p.device = cuda  # tensors are made on the GPU; modules move there only while they work

        # Weights wait on the CPU in fp16 and work on the GPU in fp32. Cast on the GPU side of each move: half
        # the bytes cross the bus and the GPU casts far faster than the CPU (about 2.7x per move on the PC; the
        # numbers are the same either way, fp16 -> fp32 is exact and fp32 -> fp16 rounds the same).
        def on_gpu(m):
            m.to(cuda)
            m.to(torch.float32)

        def off_gpu(m):
            _params_to(m, torch.float16)
            m.to("cpu")

        def free():
            import gc

            gc.collect()
            torch.cuda.empty_cache()

        orig_cond, orig_export = p.encode_cond, p._export

        def encode_cond(self_, *a, **k):
            on_gpu(self_.conditioner)
            try:
                return orig_cond(*a, **k)
            finally:
                off_gpu(self_.conditioner)
                free()
                on_gpu(self_.model)

        def export(self_, *a, **k):
            off_gpu(self_.model)
            free()
            on_gpu(self_.vae)
            try:
                return orig_export(*a, **k)
            finally:
                off_gpu(self_.vae)
                free()

        def decode_preview(latents, resolution: int):
            """Decode a rough mesh while the denoiser stays on the GPU (the VAE is small; a low octree
            resolution needs little memory). None if it doesn't fit."""
            try:
                on_gpu(p.vae)
                z = p.vae(1.0 / p.vae.scale_factor * latents)
                out = p.vae.latents2mesh(z, bounds=1.01, mc_level=0.0, num_chunks=self.defaults["num_chunks"],
                                         octree_resolution=resolution, enable_pbar=False)
                return export_to_trimesh(out)[0]
            except torch.cuda.OutOfMemoryError:
                return None
            finally:
                off_gpu(p.vae)
                free()

        from hy3dgen.shapegen.pipelines import export_to_trimesh

        p.encode_cond = types.MethodType(encode_cond, p)
        p._export = types.MethodType(export, p)
        self._off_gpu = off_gpu
        self._decode_preview = decode_preview
        self.p = p
        # The image encoder goes to the GPU now (about 1.2 GB), so a preloaded model starts a run without that
        # move; encode_cond moves it back to the CPU when it is done, to make room for the denoiser.
        on_gpu(p.conditioner)

    def settings(self, hints: Hints) -> dict:
        s = dict(self.defaults)
        if hints.steps:
            s["num_inference_steps"] = hints.steps
        if hints.resolution:
            s["octree_resolution"] = hints.resolution
        return s

    def _image_arg(self, views: list[View]):
        raise NotImplementedError

    def generate(self, views: list[View], hints: Hints):
        """hints.extra["on_preview"](mesh), if given, gets a rough mesh before the last `preview_steps_left`
        denoising steps: the denoiser's own guess of the finished latents (flow matching: x + (1 - sigma) v),
        decoded at a low resolution. The final mesh is not changed by it."""
        import torch

        settings = self.settings(hints)
        on_preview = hints.extra.get("on_preview")
        sched = self.p.scheduler
        step = sched.step
        if on_preview:
            at = settings["num_inference_steps"] - int(hints.extra.get("preview_steps_left", 2))
            calls = [0]

            def step_with_preview(model_output, timestep, sample, *a, **k):
                calls[0] += 1
                if calls[0] == at:
                    i = sched.step_index if sched.step_index is not None else 0
                    sigmas = sched.sigmas_ if hasattr(sched, "sigmas_") else sched.sigmas
                    guess = sample + (1 - sigmas[i].to(sample.device, sample.dtype)) * model_output
                    m = self._decode_preview(guess, int(hints.extra.get("preview_resolution", 160)))
                    if m is not None:
                        on_preview(apply_frame(m, TO_ENGINE))
                return step(model_output, timestep, sample, *a, **k)

            sched.step = step_with_preview
        try:
            mesh = self.p(image=self._image_arg(views), generator=torch.manual_seed(hints.seed),
                          output_type="trimesh", **settings)[0]
        finally:
            sched.__dict__.pop("step", None)
            self._off_gpu(self.p.model)
            torch.cuda.empty_cache()
        return apply_frame(mesh, TO_ENGINE)


class HunyuanMV(_Hunyuan):
    key = "hy-mv"
    title = "Hunyuan3D-2mv turbo"
    min_views, max_views = 2, 4
    repo, subfolder = "tencent/Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv-turbo"
    # R5: 4 denoising steps instead of 5 save ~9 s; on the 6-object subset the shape error against the truth
    # moved less than a second seed moves it (mean Chamfer 0.956 -> 0.935 %, seed 1: 0.957 %).
    defaults = {**_Hunyuan.defaults, "num_inference_steps": 4}

    def _image_arg(self, views):
        return {self.view_keys[v.name]: v.image for v in views}


class HunyuanMini(_Hunyuan):
    key = "hy-mini"
    title = "Hunyuan3D-2mini turbo"
    min_views, max_views = 1, 1
    repo, subfolder = "tencent/Hunyuan3D-2mini", "hunyuan3d-dit-v2-mini-turbo"

    def _image_arg(self, views):
        front = [v for v in views if v.name == "front"]
        return (front or views)[0].image
