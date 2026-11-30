"""Hunyuan3D-2mv and Hunyuan3D-2mini (Tencent), shape only. Ported from scripts/bakeoff/run.py, where the
M2 bake-off picked them (docs/stages/generate.md). Same settings: turbo DiT, 5 steps, octree 380, FlashVDM.

Runs in fp32 (Pascal fp16 is very slow). Only the sub-network that is working sits on the GPU; the others
wait in system RAM, so it peaks at about 4.9 GB on the GTX 1070.

Needs the PC set-up from HANDOFF.md: model code in I23D_THIRD_PARTY (default C:\\i23d\\third_party), weights
in I23D_MODELS (default C:\\i23d\\models), torch 2.14.1+cu126.
"""
from __future__ import annotations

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
        p = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            self.repo, subfolder=self.subfolder, use_safetensors=True, variant="fp16",
            device="cpu", dtype=torch.float32)
        p.enable_flashvdm(topk_mode="merge")
        p.to("cpu", torch.float32)
        p.device = cuda  # tensors are made on the GPU; modules move there only while they work

        def free():
            import gc

            gc.collect()
            torch.cuda.empty_cache()

        orig_cond, orig_export = p.encode_cond, p._export

        def encode_cond(self_, *a, **k):
            self_.conditioner.to(cuda)
            try:
                return orig_cond(*a, **k)
            finally:
                self_.conditioner.to("cpu")
                free()
                self_.model.to(cuda)

        def export(self_, *a, **k):
            self_.model.to("cpu")
            free()
            self_.vae.to(cuda)
            try:
                return orig_export(*a, **k)
            finally:
                self_.vae.to("cpu")
                free()

        p.encode_cond = types.MethodType(encode_cond, p)
        p._export = types.MethodType(export, p)
        self.p = p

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
        import torch

        try:
            mesh = self.p(image=self._image_arg(views), generator=torch.manual_seed(hints.seed),
                          output_type="trimesh", **self.settings(hints))[0]
        finally:
            self.p.model.to("cpu")
            torch.cuda.empty_cache()
        return apply_frame(mesh, TO_ENGINE)


class HunyuanMV(_Hunyuan):
    key = "hy-mv"
    title = "Hunyuan3D-2mv turbo"
    min_views, max_views = 2, 4
    repo, subfolder = "tencent/Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv-turbo"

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
