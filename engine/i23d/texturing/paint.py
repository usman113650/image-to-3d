"""T3: Hunyuan3D-Paint v2.0 turbo makes six consistent views of *this* mesh from the hero image; we project them.

The model (a multi-view Stable Diffusion 2.1 UNet) is given the hero image and, for six cameras round the mesh,
the mesh's normal and position maps; it paints the object from those six cameras, consistent with each other and
with the mesh, so the other input images never need to agree. Only the diffusion model is used: the condition
maps are drawn and the views projected back with our own rasterizer (raster.py), so Hunyuan's compiled CUDA
rasterizer is not needed. fp32 throughout (Pascal's fp16 is very slow); the parts are moved to the GPU one at a
time (accelerate's model offload), so it fits 8 GB.

The condition maps follow Hunyuan's renderer (hy3dgen/texgen/differentiable_renderer) exactly, because the model
was trained on them: the mesh is centred on its box, scaled so its farthest vertex is 0.575 from the centre, turned
into Hunyuan's frame (x, y, z) -> (-x, z, -y) (Z up), and seen by orthographic cameras 1.2 wide. Normals are those of
the turned triangles (the turn is a mirror, so they point the other way: kept, since that is what it was trained
on), coloured (n + 1) / 2; positions coloured 0.5 - p / 1.15. Background white.

Optional de-light: Hunyuan's de-light model (InstructPix2Pix) takes the light and shadows out of the hero image
first (T3+).
"""
from __future__ import annotations

import gc
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .. import texture as TX
from ..raster import rasterize
from . import TexInput

MODELS = Path(r"C:\i23d\models\tencent\Hunyuan3D-2")
CODE = Path(r"C:\i23d\third_party\Hunyuan3D-2")
# Hunyuan's six cameras (azimuth, elevation) and how much each view counts when they are blended
VIEWS = [(0, 0), (90, 0), (180, 0), (270, 0), (0, 90), (180, -90)]
VIEW_WEIGHTS = [1.0, 0.1, 0.5, 0.1, 0.05, 0.05]
ORTHO = 1.2
SCALE = 1.15
M = np.array([[-1, 0, 0], [0, 0, 1], [0, -1, 0]], float)  # engine/glTF frame -> Hunyuan's (a mirror, det -1)


def to_hunyuan(V: np.ndarray) -> np.ndarray:
    P = np.asarray(V, np.float64) @ M.T
    c = (P.max(0) + P.min(0)) / 2
    s = np.linalg.norm(P - c, axis=1).max() * 2.0
    return (P - c) * (SCALE / s)


def w2c(elev: float, azim: float, dist: float = 1.45) -> np.ndarray:
    """Hunyuan's get_mv_matrix (camera looks down -z, Z up)."""
    e, a = math.radians(-elev), math.radians(azim + 90)
    pos = np.array([dist * math.cos(e) * math.cos(a), dist * math.cos(e) * math.sin(a), dist * math.sin(e)])
    look = -pos / np.linalg.norm(pos)
    right = np.cross(look, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, look)
    up /= np.linalg.norm(up)
    R = np.stack([right, up, -look], 1)  # camera to world rotation
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ pos
    return out


def project(P: np.ndarray, elev: float, azim: float, size: int):
    """Pixel xy (PIL convention: row 0 at the top, as Hunyuan's images come out of nvdiffrast) and depth."""
    W = w2c(elev, azim)
    pc = P @ W[:3, :3].T + W[:3, 3]
    x, y = pc[:, 0] / (ORTHO / 2), pc[:, 1] / (ORTHO / 2)
    # nvdiffrast's row 0 is clip y = -1, and the images are used as they come: camera-up is at the bottom row
    return np.stack([(x + 1) / 2 * size, (y + 1) / 2 * size], 1), -pc[:, 2]


def _face_normals(P, tris):
    fn = np.cross(P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]])
    return fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)


def _vertex_normals(P, tris):
    fn = _face_normals(P, tris)
    N = np.zeros_like(P)
    for k in range(3):
        np.add.at(N, tris[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def condition_maps(V: np.ndarray, tris: np.ndarray, size: int = 512, ss: int = 2):
    """The normal and position maps of the six cameras (PIL RGB), drawn at ss x size and averaged down."""
    P = to_hunyuan(V)
    vn = _vertex_normals(P, tris)
    pos_col = 0.5 - P / SCALE
    normals, positions = [], []
    big = size * ss
    for azim, elev in VIEWS:
        xy, d = project(P, elev, azim, big)
        tid, bary, _ = rasterize(xy, tris, big, big, d)
        m = tid >= 0
        nimg = np.ones((big, big, 3), np.float32)
        pimg = np.ones((big, big, 3), np.float32)
        tv = tris[tid[m]]
        b = bary[m][:, :, None]
        n = (b * vn[tv]).sum(1)
        nimg[m] = (n + 1) * 0.5
        pimg[m] = (b * pos_col[tv]).sum(1)
        for img, out in ((nimg, normals), (pimg, positions)):
            small = img.reshape(size, ss, size, ss, 3).mean((1, 3))
            out.append(Image.fromarray((np.clip(small, 0, 1) * 255 + 0.5).astype(np.uint8)))
    return normals, positions


def recenter(rgba: np.ndarray, border: float = 0.2) -> Image.Image:
    """Hunyuan's recenter_image: crop to the cut-out, a 20 % border, square, transparent."""
    im = Image.fromarray((np.clip(rgba, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA")
    a = np.asarray(im)[..., 3]
    ys, xs = np.nonzero(a > 0)
    crop = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    w, h = crop.size
    bw, bh = int(w * border), int(h * border)
    side = max(w + 2 * bw, h + 2 * bh)
    out = Image.new("RGBA", (side, side), (255, 255, 255, 0))
    out.paste(crop, ((side - w - 2 * bw) // 2 + bw, (side - h - 2 * bh) // 2 + bh))
    return out


class _SafetensorsUnet:
    """Hunyuan's UNet2p5DConditionModel.from_pretrained reads unet/diffusion_pytorch_model.bin with torch.load,
    but the weights ship as .safetensors. While the pipeline loads, a torch.load of that missing .bin is
    answered from the safetensors. They also carry IP-adapter weights (image_proj_model, attn2.to_k_ip /
    to_v_ip) that the published v2.0 pipeline never builds; those are dropped, everything else must match
    (their loader is strict)."""

    def __init__(self, folder):
        self.bin = Path(folder) / "diffusion_pytorch_model.bin"
        self.st = Path(folder) / "diffusion_pytorch_model.safetensors"

    def __enter__(self):
        import torch

        self.torch, self.orig = torch, torch.load

        def load(f, *a, **k):
            if isinstance(f, (str, Path)) and Path(f) == self.bin and not self.bin.exists() and self.st.exists():
                from safetensors.torch import load_file

                sd = load_file(str(self.st))
                return {n: v for n, v in sd.items() if "image_proj_model" not in n and "_ip." not in n}
            return self.orig(f, *a, **k)

        torch.load = load
        return self

    def __exit__(self, *exc):
        self.torch.load = self.orig


class _OneUnetOnCard:
    """Paint's UNet is two SD 2.1 UNets (3.5 GB each in fp32): `unet_dual` reads the reference image, `unet` paints.
    Model offload moves them to the card together (7 GB of weights), and with activations the peak is 8.1 GB, more
    than the ~7 GB Windows leaves free on an 8 GB card, so the driver spills into system memory and a 70 s paint
    takes 520-650 s (R3, scripts/r3/paint_mem.py). Here only one is on the card at a time, and the reference pass,
    whose inputs are the same at every step (the reference latents at timestep 0), runs once per image instead of
    at every step; its output is reused, so the result is unchanged."""

    def __init__(self, outer, torch):
        self.torch = torch
        self.outer = outer
        self.big = {"unet": outer.unet, "unet_dual": getattr(outer, "unet_dual", None)}
        self.cond = None
        if self.big["unet_dual"] is None:
            return
        cls_to = type(outer).to

        def to(*args, **kw):  # accelerate's offload hook calls this: move the small parts only
            dev = torch._C._nn._parse_to(*args, **kw)[0]
            mods = outer._modules
            saved = {k: mods.pop(k) for k in self.big}
            try:
                cls_to(outer, *args, **kw)
            finally:
                mods.update(saved)
            if dev is not None and dev.type == "cpu":
                for m in self.big.values():
                    m.to("cpu")
            elif dev is not None:
                small_on_card()
            return outer

        def small_on_card():  # the UNets' own few parameters (learned text embeddings) are read outside them
            for m in self.big.values():
                for p in m._parameters.values():
                    if p is not None:
                        p.data = p.data.to("cuda")

        outer.to = to
        dual, unet = self.big["unet_dual"], self.big["unet"]

        def before_dual(_m, _args, kwargs):
            unet.to("cpu")
            dual.to("cuda")
            small_on_card()
            self.cond = kwargs["cross_attention_kwargs"]["condition_embed_dict"]  # filled by this pass

        def before_unet(_m, _args, _kwargs):
            dual.to("cpu")
            unet.to("cuda")
            small_on_card()

        dual.register_forward_pre_hook(before_dual, with_kwargs=True)
        unet.register_forward_pre_hook(before_unet, with_kwargs=True)
        fwd = outer.forward

        def forward(*args, **kw):
            if self.cond is not None and "condition_embed_dict" not in kw:
                kw["condition_embed_dict"] = self.cond
            return fwd(*args, **kw)

        outer.forward = forward

    def new_image(self):
        self.cond = None


class Painter:
    """Loads Hunyuan3D-Paint (and optionally de-light) once; `paint` and `delight` run them. fp32, offloaded."""

    def __init__(self, delight: bool = False, steps: int = 30, offload: bool = True):
        import torch

        self.torch = torch
        self.steps = steps
        self.offload = offload
        self.pipe = None
        self.delighter = None
        self.want_delight = delight

    def _load_paint(self):
        if self.pipe is not None:
            return
        # one model at a time: with CPU offload both live in RAM, and Paint (~8 GB) plus de-light (~4 GB) page
        # on a 16 GB machine (Paint went from ~70 s to ~520 s)
        self.delighter = None
        gc.collect()
        torch = self.torch
        from diffusers import DiffusionPipeline, LCMScheduler

        if str(CODE) not in sys.path:
            sys.path.insert(0, str(CODE))
        root = MODELS / "hunyuan3d-paint-v2-0-turbo"
        with _SafetensorsUnet(root / "unet"):
            pipe = DiffusionPipeline.from_pretrained(
                str(root), custom_pipeline=str(CODE / "hy3dgen" / "texgen" / "hunyuanpaint"),
                torch_dtype=torch.float32)
        pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
        pipe.set_turbo(True)
        pipe.set_progress_bar_config(disable=True)
        if self.offload:
            pipe.enable_model_cpu_offload()
            self._dual = _OneUnetOnCard(pipe.unet, torch)
        else:
            pipe.to("cuda")
        self.pipe = pipe

    def _load_delight(self):
        if self.delighter is not None:
            return
        self.pipe = None
        gc.collect()
        torch = self.torch
        from diffusers import EulerAncestralDiscreteScheduler, StableDiffusionInstructPix2PixPipeline

        pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
            str(MODELS / "hunyuan3d-delight-v2-0"), torch_dtype=torch.float32, safety_checker=None)
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
        pipe.set_progress_bar_config(disable=True)
        if self.offload:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")
        self.delighter = pipe

    def unload(self):
        self.pipe = None
        self.delighter = None
        gc.collect()
        self.torch.cuda.empty_cache()

    def delight(self, im: Image.Image) -> Image.Image:
        """Hunyuan's Light_Shadow_Remover: 512 px, alpha eroded, white background, then each channel's mean and
        spread matched back to the input's (keeps the exposure, drops the shading)."""
        import cv2

        torch = self.torch
        self._load_delight()
        im = im.resize((512, 512))
        arr = np.array(im)
        alpha = cv2.erode(arr[..., 3], np.ones((3, 3), np.uint8), iterations=1)
        arr[alpha == 0, :3] = 255
        arr[..., 3] = alpha
        target = arr[..., :3].astype(np.float64) / 255
        a = alpha[..., None].astype(np.float64) / 255
        out = self.delighter(prompt="", image=Image.fromarray(arr).convert("RGB"),
                             generator=torch.manual_seed(42), height=512, width=512, num_inference_steps=50,
                             image_guidance_scale=1.5, guidance_scale=1.0).images[0]
        src = np.asarray(out, np.float64) / 255
        m = a[..., 0] > 0.5
        cor = np.zeros_like(src)
        for i in range(3):
            sm, ss_ = src[m, i].mean(), src[m, i].std()
            tm, ts = target[m, i].mean(), target[m, i].std()
            cor[..., i] = np.clip((src[..., i] - 0.95 * sm) * (ts / max(ss_, 1e-6)) + 0.95 * tm, 0, 1)
        if ((src - target) ** 2).mean() < ((cor - target) ** 2).mean():
            cor = src
        rgb = cor * a + (1 - a)
        return Image.fromarray((rgb * 255).astype(np.uint8))

    def paint(self, ref: Image.Image, normals, positions) -> list[Image.Image]:
        """Hunyuan's Multiview_Diffusion_Net: six 512 px views."""
        torch = self.torch
        self._load_paint()
        import random

        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        cams = [(((az // 30) + 9) % 12) // {-20: 1, 0: 1, 20: 1, -90: 3, 90: 3}[el]
                + {-20: 0, 0: 12, 20: 24, -90: 36, 90: 40}[el] for az, el in VIEWS]
        ref = ref.resize((512, 512))
        if getattr(self, "_dual", None) is not None:
            self._dual.new_image()
        out = self.pipe([ref], num_inference_steps=self.steps, width=512, height=512, num_in_batch=len(VIEWS),
                        camera_info_gen=[cams], camera_info_ref=[[0]], normal_imgs=[list(normals)],
                        position_imgs=[list(positions)],
                        generator=torch.Generator(device="cuda").manual_seed(0))
        return out.images


def back_project(inp: TexInput, views: list[Image.Image], weights=VIEW_WEIGHTS, exp: float = 4.0,
                 size: int = 1024):
    """Blend the six generated views onto the atlas: each texel takes the colour of the views that see it,
    weighted by (cos of the angle to that camera) ** exp times the view's weight (Hunyuan's 'fast' bake).
    Returns linear colour (n, 3) and total weight (n,)."""
    a = inp.atlas
    P = to_hunyuan(inp.V)
    Pt = to_hunyuan_points(inp.V, a.pos)
    fn_n = a.nrm @ M.T  # texel normals turned with the mesh (outward)
    col = np.zeros((a.n, 3))
    tot = np.zeros(a.n)
    for (azim, elev), w, im in zip(VIEWS, weights, views):
        img = np.asarray(im.convert("RGB").resize((size, size), Image.BICUBIC), np.float32) / 255
        xy, d = project(P, elev, azim, size)
        _, _, zbuf = rasterize(xy, inp.tris, size, size, d)
        p, dt = project(Pt, elev, azim, size)
        inside = (p[:, 0] >= 0) & (p[:, 0] < size) & (p[:, 1] >= 0) & (p[:, 1] < size)
        pi = np.clip(p.astype(np.int64), 0, size - 1)
        vis = inside & (dt <= zbuf[pi[:, 1], pi[:, 0]] + 2.0 / size * ORTHO)
        Wm = w2c(elev, azim)
        towards = Wm[2, :3]  # the camera's +z (it looks down -z) in Hunyuan's frame
        cos = np.clip(fn_n @ towards, 0, 1)
        # white is the background: keep a texel off it unless its view is well inside the object
        wt = vis * cos ** exp * w
        c = TX.srgb_to_linear(TX.bilinear(img, p))
        col += c * wt[:, None]
        tot += wt
    col = col / np.maximum(tot, 1e-12)[:, None]
    return col.astype(np.float32), tot


def to_hunyuan_points(V: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Other points (texel positions) with the same centring and scale as `to_hunyuan(V)`."""
    P = np.asarray(V, np.float64) @ M.T
    c = (P.max(0) + P.min(0)) / 2
    s = np.linalg.norm(P - c, axis=1).max() * 2.0
    return (np.asarray(X, np.float64) @ M.T - c) * (SCALE / s)


def paint_texture(inp: TexInput, painter: Painter, delight: bool = False, keep: dict | None = None):
    """T3 (and T3+ with delight): returns linear colour (n, 3), weight (n,), info. `keep` collects images."""
    t0 = time.perf_counter()
    torch = painter.torch
    torch.cuda.reset_peak_memory_stats()
    normals, positions = condition_maps(inp.V, inp.tris)
    t_maps = time.perf_counter() - t0
    ref = recenter(inp.views[inp.hero])
    t1 = time.perf_counter()
    if delight:
        ref = painter.delight(ref)
    t_delight = time.perf_counter() - t1
    t2 = time.perf_counter()
    views = painter.paint(ref, normals, positions)
    t_paint = time.perf_counter() - t2
    col, tot = back_project(inp, views)
    info = {"maps_s": round(t_maps, 1), "delight_s": round(t_delight, 1), "paint_s": round(t_paint, 1),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
    if keep is not None:
        keep.update(ref=ref, normals=normals, positions=positions, views=views)
    return col, tot, info


def hero_merge(inp: TexInput, col: np.ndarray, tot: np.ndarray, hero_first: bool = True, hero_boost: float = 3.0,
               sharpen: float = 4.0, edge_px: float = 6.0, power: float = 3.0):
    """Generated views drift from the reference in colour (muted, shifted) and lose fine detail (labels).
    Match their colour to the hero on the texels both see (one gain per channel), and, with `hero_first`, let
    the hero's own projection win wherever it sees the surface well; the painted colour fills the rest.
    Returns linear colour, weight, info."""
    from .. import texture as TX

    a = inp.atlas
    cam = inp.camera([inp.hero])[inp.hero]
    h, hw = TX.view_samples(a, cam, inp.views[inp.hero], inp.V, inp.tris, edge_px, power)
    pw = tot / max(float(tot.max()), 1e-9)
    share = (hw > 0.2) & (pw > 0.2)
    g = np.ones(3, np.float32)
    if share.sum() >= 200:
        g = np.clip((col[share] * h[share]).sum(0) / np.maximum((col[share] ** 2).sum(0), 1e-9), 0.6, 1.8)
    col = col * g
    info = {"paint_gain": [round(float(x), 3) for x in g]}
    if hero_first:
        W = np.stack([hero_boost * hw, pw]) ** sharpen
        s = W.sum(0)
        m = s > 1e-12
        col = col.copy()
        col[m] = (h[m] * W[0, m, None] + col[m] * W[1, m, None]) / s[m, None]
        tot = np.maximum(hw, pw)
        info["hero_pct"] = round(100 * float((W[0] > W[1]).mean()), 1)
    return col.astype(np.float32), tot.astype(np.float32), info
