"""Bake the high-poly's detail onto the low-poly's UVs by ray casting on the CPU (Embree, through embreex),
and render grey-clay views for the bake check with our own rasterizer. No Blender.

Normal map (tangent space, OpenGL / glTF: green is +Y). For each texel the low-poly's surface point P and its
smooth normal n are found by rasterizing the triangles in UV space. A ray starts `extrusion` outside the surface
(P + extrusion n) and goes inward (-n) up to `max_ray`; the first high-poly surface it meets gives the normal
(the high-poly's smooth normal there). That normal is written in the texel's tangent frame: MikkTSpace tangent t
and sign s interpolated from the corners, normal n, bitangent b = s (n x t), all normalised as a viewer does,
and the frame's inverse applied, so a viewer that rebuilds t*x + b*y + n*z gets the high-poly normal back.
`normal_ss` x `normal_ss` samples per texel (anti-aliasing). A ray that misses tries again from twice as far
out, both ways; a texel that still misses keeps the low-poly's own normal (flat).

Ambient occlusion: from the point each texel's ray hit on the high-poly, `ao_samples` cosine-weighted rays over
the hemisphere of its normal (a stratified set, turned at random per texel); the map is the share that
escapes. Only the high-poly occludes.

Texels outside the charts get the colour of the nearest chart texel up to `margin` pixels away (Blender's
"extend" margin), so mip-maps don't bleed the background into the charts; further out the background is flat
normal (128, 128, 255) and black AO, as before.
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import ndimage

from . import resources as R
from .mikk import vertex_normals
from .raster import rasterize

RAYS_PER_CHUNK = 1 << 18


class Scene:
    """An Embree scene of one triangle mesh; rays are cast in chunks on `threads` threads (embreex releases
    the GIL while Embree traces)."""

    def __init__(self, V: np.ndarray, F: np.ndarray, threads: int | None = None):
        from embreex import rtcore_scene as rtcs
        from embreex.mesh_construction import TriangleMesh

        self.V = np.ascontiguousarray(V, np.float32)
        self.F = np.ascontiguousarray(F, np.int32)
        self.scene = rtcs.EmbreeScene()
        TriangleMesh(self.scene, self.V, self.F)
        self.threads = threads or R.threads()
        self.rays = 0

    def _map(self, fn, n: int):
        parts = [(s, min(s + RAYS_PER_CHUNK, n)) for s in range(0, n, RAYS_PER_CHUNK)]
        if len(parts) <= 1 or self.threads <= 1:
            return [fn(a, b) for a, b in parts]
        with ThreadPoolExecutor(self.threads) as ex:
            return list(ex.map(lambda ab: fn(*ab), parts))

    def intersect(self, o: np.ndarray, d: np.ndarray, tfar: np.ndarray | float):
        """Nearest hit of each ray: (primID (-1 = miss), u, v, t)."""
        o = np.ascontiguousarray(o, np.float32)
        d = np.ascontiguousarray(d, np.float32)
        n = len(o)
        tf = np.ascontiguousarray(np.broadcast_to(np.asarray(tfar, np.float32), (n,)))
        self.rays += n

        def one(a, b):
            r = self.scene.run(o[a:b], d[a:b], dists=tf[a:b].copy(), output=1)
            return r["primID"], r["u"], r["v"], r["tfar"]

        out = self._map(one, n)
        if not out:
            return np.zeros(0, np.int32), np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)
        return tuple(np.concatenate([x[k] for x in out]) for k in range(4))

    def occluded(self, o: np.ndarray, d: np.ndarray, tfar: float) -> np.ndarray:
        """True where the ray hits anything before tfar."""
        o = np.ascontiguousarray(o, np.float32)
        d = np.ascontiguousarray(d, np.float32)
        n = len(o)
        self.rays += n

        def one(a, b):
            return np.asarray(self.scene.run(o[a:b], d[a:b], dists=np.full(b - a, tfar, np.float32),
                                             query="OCCLUDED")) != -1

        out = self._map(one, n)
        return np.concatenate(out) if out else np.zeros(0, bool)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-30)


def _texels(T, uvc, res: int):
    """Rasterize the triangles in UV space: (row, col) of each covered texel centre, its triangle, barycentrics."""
    xy = np.stack([uvc[..., 0] * res, (1 - uvc[..., 1]) * res], -1).reshape(-1, 2)
    tid, bary, _ = rasterize(xy, np.arange(3 * len(T)).reshape(-1, 3), res, res)
    rr, cc = np.nonzero(tid >= 0)
    return rr, cc, tid[rr, cc], bary[rr, cc].astype(np.float64)


def _surface(V, T, Nv, tan, t, b):
    """Point, unit normal, unit tangent and bitangent sign at barycentrics b of triangles t."""
    tv = T[t]
    P = (b[:, :, None] * V[tv]).sum(1)
    n = _unit((b[:, :, None] * Nv[tv]).sum(1))
    tc = tan.reshape(-1, 3, 4)[t]
    tg = (b[:, :, None] * tc[:, :, :3]).sum(1)
    tg = _unit(tg - n * (n * tg).sum(1, keepdims=True))
    s = np.where((b * tc[:, :, 3]).sum(1) < 0, -1.0, 1.0)
    return P, n, tg, s


def _hit_normals(scene: Scene, HN, P, n, extrusion, max_ray):
    """Cast from outside the low-poly inwards; returns (hit point, high-poly normal, hit mask)."""
    o = P + extrusion * n
    prim, u, v, tf = scene.intersect(o, -n, max_ray)
    H = o - n * tf[:, None].astype(np.float64)
    hit = prim >= 0
    miss = np.nonzero(~hit)[0]
    # retry the misses: from twice as far out, then outwards from the surface (where the high-poly bulges out
    # further than the retopo's 99th-percentile distance)
    for scale, sign, far in ((2.0, -1.0, 4 * extrusion), (0.0, 1.0, 2 * extrusion)):
        if not len(miss):
            break
        o2 = P[miss] + scale * extrusion * n[miss]
        d2 = sign * n[miss]
        p2, u2, v2, t2 = scene.intersect(o2, d2, far)
        got = p2 >= 0
        idx = miss[got]
        prim[idx], u[idx], v[idx] = p2[got], u2[got], v2[got]
        H[idx] = o2[got] + d2[got] * t2[got, None].astype(np.float64)
        hit[idx] = True
        miss = miss[~got]
    F = scene.F
    pr = np.where(hit, prim, 0)
    fv = F[pr]  # float32 interpolation: half the memory traffic of float64, far finer than 8-bit output
    hn = _unit(HN[fv[:, 0]] * (1 - u - v)[:, None] + HN[fv[:, 1]] * u[:, None] + HN[fv[:, 2]] * v[:, None])
    hn = hn.astype(np.float64)
    hn[~hit] = n[~hit]
    H[~hit] = P[~hit]
    return H, hn, hit


def _hemisphere(k: int) -> np.ndarray:
    """k stratified points on the unit square (Hammersley)."""
    i = np.arange(k)
    rev = np.zeros(k)
    f, x = 0.5, i.copy()
    while x.any():
        rev += f * (x & 1)
        x >>= 1
        f /= 2
    return np.stack([(i + 0.5) / k, rev], 1)


def _ao(scene: Scene, H, hn, samples: int, dist: float, eps: float, seed: int = 0) -> np.ndarray:
    """Share of `samples` cosine-weighted rays from H over hn's hemisphere that escape within dist. The rays
    of each chunk are made and traced in a worker thread (numpy and Embree both release the GIL). Tracing a
    quarter first and the rest only where one was blocked raised the armchair's mean AO by 0.03 (too open)."""
    base = _hemisphere(samples).astype(np.float32)
    n = len(H)
    hn = hn.astype(np.float32)
    ref = np.where(np.abs(hn[:, :1]) < 0.9, np.float32([[1, 0, 0]]), np.float32([[0, 1, 0]]))
    tx = _unit(np.cross(hn, ref)).astype(np.float32)
    ty = np.cross(hn, tx)
    o = (H + hn * eps).astype(np.float32)
    shift = np.random.default_rng(seed).random((n, 1, 2), dtype=np.float32)  # one rotation per texel
    blocked = np.zeros(n, np.float32)

    def run(idx, dirs):
        k = len(dirs)
        per = max(1, RAYS_PER_CHUNK // k)
        scene.rays += len(idx) * k

        def chunk(s):
            ii = idx[s:s + per]
            m = len(ii)
            q = (dirs[None] + shift[ii]) % 1.0  # Cranley-Patterson rotation per texel
            r, phi = np.sqrt(q[..., 0]), np.float32(2 * math.pi) * q[..., 1]
            x, y, z = r * np.cos(phi), r * np.sin(phi), np.sqrt(np.maximum(0, 1 - q[..., 0]))
            d = x[..., None] * tx[ii, None] + y[..., None] * ty[ii, None] + z[..., None] * hn[ii, None]
            oo = np.broadcast_to(o[ii, None], (m, k, 3)).reshape(-1, 3)
            hit = np.asarray(scene.scene.run(np.ascontiguousarray(oo), np.ascontiguousarray(d.reshape(-1, 3)),
                                             dists=np.full(m * k, dist, np.float32), query="OCCLUDED")) != -1
            blocked[ii] += hit.reshape(m, k).sum(1)

        starts = range(0, len(idx), per)
        if scene.threads > 1 and len(starts) > 1:
            with ThreadPoolExecutor(scene.threads) as ex:
                list(ex.map(chunk, starts))
        else:
            for s0 in starts:
                chunk(s0)

    run(np.arange(n), base)
    free = 1 - blocked / samples
    return free


def _extend(img: np.ndarray, mask: np.ndarray, margin: int, background) -> np.ndarray:
    """Copy each chart texel's value to the uncovered texels up to `margin` px away (nearest wins)."""
    dist, (iy, ix) = ndimage.distance_transform_edt(~mask, return_indices=True)
    out = img[iy, ix]
    out[dist > margin] = background
    return out


def _inverse_apply(t, b, n, x):
    """Solve [t b n] y = x for each row (the inverse of a 3x3 with columns t, b, n, by cross products)."""
    r0, r1, r2 = np.cross(b, n), np.cross(n, t), np.cross(t, b)
    det = (t * r0).sum(1, keepdims=True)
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)
    return np.stack([(r0 * x).sum(1), (r1 * x).sum(1), (r2 * x).sum(1)], 1) / det


def bake(low_V, low_T, low_uv, low_N, low_tan, high_V, high_F, res: int, margin: int, extrusion: float,
         max_ray: float, maps=("normal", "ao"), normal_ss: int = 2, ao_samples: int = 64,
         threads: int | None = None) -> dict:
    """Returns {"normal": (res, res, 3) uint8, "ao": (res, res) uint8, "stats": {...}}.

    Each texel covered by a triangle (its centre inside it, in UV) gets normal_ss x normal_ss rays: the centre
    point moved by sub-texel offsets along the triangle's own 3-D-per-texel gradient, all along the texel's
    normal. The high-poly normals they hit are averaged; AO starts from their mean hit point and normal."""
    t0 = time.perf_counter()
    low_V = np.asarray(low_V, np.float64)
    low_T = np.asarray(low_T, np.int64)
    uvc = np.asarray(low_uv, np.float64).reshape(-1, 3, 2)
    Nv = np.asarray(low_N, np.float64)
    high_V = np.asarray(high_V, np.float64)
    high_F = np.asarray(high_F, np.int64)
    scene = Scene(high_V, high_F, threads)
    HN = vertex_normals(high_V, high_F).astype(np.float32)
    diag = float(np.linalg.norm(high_V.max(0) - high_V.min(0)))
    stats = {"build_s": round(time.perf_counter() - t0, 2)}
    out = {}

    t = time.perf_counter()
    rr, cc, tid, b = _texels(low_T, uvc, res)
    P, n, tg, s = _surface(low_V, low_T, Nv, low_tan, tid, b)
    # per triangle: 3-D position change per texel step in x (column) and y (row) of the texture
    xy = np.stack([uvc[..., 0] * res, (1 - uvc[..., 1]) * res], -1)
    e1, e2 = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)
    P3 = low_V[low_T]
    d1, d2 = P3[:, 1] - P3[:, 0], P3[:, 2] - P3[:, 0]
    dPdx = (d1 * e2[:, 1:2] - d2 * e1[:, 1:2]) / det[:, None]
    dPdy = (d2 * e1[:, 0:1] - d1 * e2[:, 0:1]) / det[:, None]
    ss = max(1, int(normal_ss)) if "normal" in maps else 1
    offs = (np.arange(ss) + 0.5) / ss - 0.5
    ox, oy = [a.ravel() for a in np.meshgrid(offs, offs)]
    k = len(ox)
    Ps = (P[:, None] + ox[None, :, None] * dPdx[tid][:, None] + oy[None, :, None] * dPdy[tid][:, None]).reshape(-1, 3)
    ns = np.repeat(n, k, 0)
    H, hn, hit = _hit_normals(scene, HN, Ps, ns, extrusion, max_ray)
    hn_mean = _unit(hn.reshape(-1, k, 3).sum(1))
    H_mean = H.reshape(-1, k, 3).mean(1)
    mask = np.zeros((res, res), bool)
    mask[rr, cc] = True
    stats.update({"rays_s": round(time.perf_counter() - t, 2), "normal_miss_pct": round(100 * float((~hit).mean()), 3),
                  "texels": int(len(rr))})

    if "normal" in maps:
        bt = _unit(s[:, None] * np.cross(n, tg))
        ts = _unit(_inverse_apply(tg, bt, n, hn_mean))
        img = np.zeros((res, res, 3), np.uint8)
        img[rr, cc] = np.clip(np.round((ts * 0.5 + 0.5) * 255), 0, 255).astype(np.uint8)
        out["normal"] = _extend(img, mask, margin, (128, 128, 255))
        stats["normal_s"] = round(time.perf_counter() - t, 2)

    if "ao" in maps:
        t = time.perf_counter()
        free = _ao(scene, H_mean, hn_mean, ao_samples, dist=diag, eps=1e-4 * diag + 1e-6)
        img = np.zeros((res, res), np.uint8)
        img[rr, cc] = np.clip(np.round(free * 255), 0, 255).astype(np.uint8)
        out["ao"] = _extend(img, mask, margin, 0)
        stats.update({"ao_s": round(time.perf_counter() - t, 2), "ao_mean": round(float(free.mean()), 4)})
    stats["rays_m"] = round(scene.rays / 1e6, 2)
    stats["total_s"] = round(time.perf_counter() - t0, 2)
    out["stats"] = stats
    return out


# ---------------------------------------------------------------- check renders

class View:
    """A pinhole camera as the old Blender check used: 50 mm lens on a 36 mm sensor, square image, looking at
    `centre` from azimuth/elevation (degrees; in Blender's Z-up frame, front -Y), framing a sphere of `radius`.
    Works in glTF axes (Y up, front +Z)."""

    def __init__(self, centre, radius: float, az: float, el: float, res: int):
        a, e = math.radians(az), math.radians(el)
        d = np.array([math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)])
        dist = radius / math.sin(math.atan(18 / 50)) * 1.05
        self.pos = np.asarray(centre, np.float64) + d * dist
        self.fwd = -d
        right = np.cross(self.fwd, [0.0, 1.0, 0.0])
        if np.linalg.norm(right) < 1e-9:
            right = np.array([1.0, 0, 0])
        self.right = _unit(right)
        self.up = np.cross(self.right, self.fwd)
        self.res = res
        self.f = 50 / 36 * res
        ld = d + 0.8 * np.array([-math.cos(a), 0, math.sin(a)]) + np.array([0, 1.0, 0])
        self.light = _unit(ld)

    def project(self, X):
        rel = np.asarray(X, np.float64) - self.pos
        z = rel @ self.fwd
        x = self.res / 2 + self.f * (rel @ self.right) / z
        y = self.res / 2 - self.f * (rel @ self.up) / z
        return np.stack([x, y], 1), z


def render(view: View, V, T, N, tan=None, uv=None, nmap=None, albedo: float = 0.6, basecolor=None):
    """Grey clay under one sun and a uniform sky (Lambert), no shadows. Returns (rgba uint8 (H, W, 4),
    depth float32 (H, W): distance from the camera to the surface at each pixel centre, 0 where empty).
    With tan/uv/nmap (corner tangents, corner UVs (t, 3, 2), normal map uint8) the normal map is applied
    as a glTF viewer does. With uv and basecolor (sRGB uint8 image) the clay takes the map's colour."""
    from .texture import bilinear, linear_to_srgb

    V = np.asarray(V, np.float64)
    T = np.asarray(T, np.int64)
    xy, z = view.project(V)
    front = z > 1e-9
    keep = front[T].all(1)
    Tk = T[keep]
    tid, bary, inv = rasterize(xy, Tk, view.res, view.res, -1.0 / np.where(front, z, 1))
    m = tid >= 0
    t = tid[m]
    b = bary[m].astype(np.float64)
    tv = Tk[t]
    w = b / z[tv]
    w /= w.sum(1, keepdims=True)  # perspective-correct barycentrics
    n = _unit((w[:, :, None] * np.asarray(N, np.float64)[tv]).sum(1))
    orig = np.nonzero(keep)[0][t]
    uvp = None
    if uv is not None and (nmap is not None or basecolor is not None):
        uvp = (w[:, :, None] * np.asarray(uv, np.float64).reshape(-1, 3, 2)[orig]).sum(1)
    if nmap is not None:
        tc = np.asarray(tan, np.float64).reshape(-1, 3, 4)[orig]
        tg = (w[:, :, None] * tc[:, :, :3]).sum(1)
        tg = _unit(tg - n * (n * tg).sum(1, keepdims=True))
        s = np.where((w * tc[:, :, 3]).sum(1) < 0, -1.0, 1.0)
        bt = _unit(s[:, None] * np.cross(n, tg))
        h = nmap.shape[0]
        c = bilinear(nmap.astype(np.float64) / 255, np.stack([uvp[:, 0] * h, (1 - uvp[:, 1]) * h], 1))
        c = c * 2 - 1
        n = _unit(tg * c[:, :1] + bt * c[:, 1:2] + n * c[:, 2:3])
    P = (w[:, :, None] * V[tv]).sum(1)
    shade = 3.0 / math.pi * np.maximum((n * view.light).sum(1), 0) + 0.25
    if basecolor is not None and uvp is not None:
        from .texture import srgb_to_linear

        h, wd = basecolor.shape[:2]
        c = bilinear(np.asarray(basecolor, np.float64)[..., :3] / 255,
                     np.stack([uvp[:, 0] * wd, (1 - uvp[:, 1]) * h], 1))
        lin = srgb_to_linear(c) * shade[:, None]
    else:
        lin = (albedo * shade)[:, None]
    g = np.round(linear_to_srgb(lin) * 255).astype(np.uint8)
    rgba = np.zeros((view.res, view.res, 4), np.uint8)
    rgba[m, :3] = g
    rgba[m, 3] = 255
    depth = np.zeros((view.res, view.res), np.float32)
    depth[m] = np.linalg.norm(P - view.pos, axis=1)
    return rgba, depth
