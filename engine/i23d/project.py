"""Cameras for the input photos, found by fitting the mesh's silhouette to each photo's cut-out.

The photos come with no camera data, only a view name (front, right, back, left). A camera here is a turn
about the up axis (yaw: 0 = front, the camera on +Z looking back; 90 = right, on +X), a tilt (pitch, the
camera above the object looking down), a perspective strength (distance from the centre in bounding radii;
0 = orthographic) and a 2-D scale and shift onto the prepared image. The prepare stage crops each photo to the
object and scales its longest side to a fixed share of the square; the fit does the same to the mesh's
outline, so only yaw, pitch and distance are searched, and then the scale and shift are refined. The score is
the overlap (IoU) of the mesh's silhouette and the photo's mask.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import minimize

from .raster import group_polys, silhouette

VIEW_YAW = {"front": 0.0, "right": 90.0, "back": 180.0, "left": 270.0}
UP = np.array([0.0, 1.0, 0.0])


@dataclass
class Camera:
    yaw: float
    pitch: float
    dist: float  # bounding radii from the centre; 0 = orthographic
    centre: tuple[float, float, float]
    radius: float
    s: float = 1.0  # plane units (m at the centre) -> pixels
    tx: float = 0.0
    ty: float = 0.0
    iou: float = 0.0

    def to_json(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self).items()}

    @classmethod
    def from_json(cls, d: dict) -> "Camera":
        d = dict(d)
        d["centre"] = tuple(d["centre"])
        return cls(**d)

    def direction(self) -> np.ndarray:
        """Unit vector from the centre towards the camera."""
        a, e = math.radians(self.yaw), math.radians(self.pitch)
        return np.array([math.cos(e) * math.sin(a), math.sin(e), math.cos(e) * math.cos(a)])

    def basis(self):
        d = self.direction()
        f = -d
        r = np.cross(f, UP)
        n = np.linalg.norm(r)
        r = r / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(r, f)
        return r, u, f

    def position(self) -> np.ndarray | None:
        if self.dist <= 0:
            return None
        return np.asarray(self.centre) + self.direction() * self.dist * self.radius

    def plane(self, X: np.ndarray):
        """Image-plane coordinates (metres at the centre's depth) and depth (m along the view) of points."""
        r, u, f = self.basis()
        v = np.asarray(X, np.float64) - np.asarray(self.centre)
        xc, yc, zc = v @ r, v @ u, v @ f
        if self.dist > 0:
            depth = self.dist * self.radius + zc
            k = (self.dist * self.radius) / np.maximum(depth, 1e-6 * self.radius)
            return np.stack([xc * k, yc * k], 1), depth
        return np.stack([xc, yc], 1), zc + 10 * self.radius

    def project(self, X: np.ndarray, scale: float = 1.0):
        """Pixel coordinates (x right, y down; pixel centres at +0.5) and depth. `scale` resizes the image."""
        p, depth = self.plane(X)
        xy = np.stack([self.s * p[:, 0] + self.tx, -self.s * p[:, 1] + self.ty], 1) * scale
        return xy, depth

    def towards(self, X: np.ndarray) -> np.ndarray:
        """Unit vectors from points towards the camera."""
        c = self.position()
        if c is None:
            return np.broadcast_to(self.direction(), np.shape(X)).copy()
        v = c - np.asarray(X)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def _bbox(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def _place(cam: Camera, V: np.ndarray, box, res: int) -> Camera:
    """Scale and shift so the mesh's outline box matches the mask's box the way the prepare stage crops:
    longest sides equal, centres equal. `box` is in pixels of an image `res` wide."""
    p, _ = cam.plane(V)
    lo, hi = p.min(0), p.max(0)
    ext = hi - lo
    bw, bh = box[2] - box[0], box[3] - box[1]
    s = max(bw, bh) / max(float(ext.max()), 1e-12)
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    pc = (lo + hi) / 2
    cam.s, cam.tx, cam.ty = s, cx - s * pc[0], cy + s * pc[1]
    return cam


def _iou(cam: Camera, V, polys, mask) -> float:
    res = mask.shape[0]
    xy, _ = cam.project(V)
    sil = silhouette(xy - 0.5, polys, res, res)
    inter = np.logical_and(sil, mask).sum()
    union = np.logical_or(sil, mask).sum()
    return float(inter / max(union, 1))


def _refine_2d(c: Camera, V, polys, mask) -> Camera:
    """The outline box is sensitive to a single stray part; nudge scale and shift for the best overlap."""
    res = mask.shape[0]
    c.iou = _iou(c, V, polys, mask)
    for st in (2.0, 1.0, 0.5):
        improved = True
        while improved:
            improved = False
            for name, d in (("tx", st), ("tx", -st), ("ty", st), ("ty", -st), ("s", 0.01 * st), ("s", -0.01 * st)):
                cand = Camera(**asdict(c))
                if name == "s":
                    k = 1 + d
                    cx, cy = res / 2, res / 2
                    cand.s, cand.tx, cand.ty = c.s * k, cx + (c.tx - cx) * k, cy + (c.ty - cy) * k
                else:
                    setattr(cand, name, getattr(c, name) + d)
                cand.iou = _iou(cand, V, polys, mask)
                if cand.iou > c.iou + 1e-6:
                    c, improved = cand, True
    return c


ONE_IMAGE_YAW = 180.0
ONE_IMAGE_PITCH = 15.0  # a single hero image is usually taken from a little above (AI sets: 12-27 degrees)
ONE_IMAGE_PRIOR_W = 5e-3  # IoU per 10 degrees of tilt away from ONE_IMAGE_PITCH


def fit_kw(n_views: int) -> dict:
    """fit_cameras options for a job with this many images (one image: search all round, prefer a raised camera)."""
    if n_views != 1:
        return {}
    return {"yaw_range": ONE_IMAGE_YAW, "pitch_prior": ONE_IMAGE_PITCH, "prior_w": ONE_IMAGE_PRIOR_W}


def fit_cameras(V: np.ndarray, polys, masks: dict[str, np.ndarray], yaw_range: float = 25.0,
                pitch_range=(-15.0, 55.0), free: float = 0.004, starts: int = 2,
                pitch_prior: float = 0.0, prior_w: float = 1e-4) -> dict[str, Camera]:
    """Find each photo's camera from the overlap of the mesh's silhouette with its mask (bool, square).

    Photos of one object are usually taken the same way all round (same height, same distance), and the
    shape model built the mesh with the views at their named turns. So the cameras are fitted together first:
    one turn of the object, one tilt, one distance for all photos (coarse grid, then Nelder-Mead). A single
    silhouette can't tell a tilt from a perspective or a small turn (a box seen from the side looks alike at
    85 and 95 degrees), and the joint fit removes most of that freedom. Then each photo may move away from the
    shared camera, but only where that improves its overlap by more than `free` per degree (handheld photos).
    Last, each photo's 2-D scale and shift are refined. Ties prefer the named turn and a level camera, so
    round objects keep the turn their view name says.

    `yaw_range` (degrees either side of the named turn): 25 for named views. A job with a single image has no
    turn to go by (one AI image is usually a three-quarter view, 25-45 degrees off the front; held to 25 the fit
    put the colour up to 30 degrees round the object), so callers pass ONE_IMAGE_YAW and it is searched all round.
    `pitch_prior`/`prior_w`: the tilt a tie goes to, and how much IoU per 10 degrees away from it is worth. A
    round object's outline is the same from any tilt (an apple seen from above fitted 14 degrees below), so a
    single image passes ONE_IMAGE_PITCH with a stronger weight."""
    V = np.asarray(V, np.float64)
    polys = group_polys(polys)
    lo, hi = V.min(0), V.max(0)
    centre = tuple(((lo + hi) / 2).tolist())
    radius = float(np.linalg.norm(hi - lo) / 2)
    views = list(masks)
    step = 12.5 if yaw_range <= 30 else 15.0
    boxes = {v: _bbox(masks[v]) for v in views}

    def cam(v, dyaw, pitch, q):
        q = min(max(q, 0.0), 0.6)
        c = Camera(VIEW_YAW.get(v, 0.0) + dyaw, pitch, 1 / q if q > 1e-3 else 0.0, centre, radius)
        return _place(c, V, boxes[v], masks[v].shape[0])

    def joint(x):
        dyaw, pitch, q = x
        pen = max(0.0, abs(dyaw) - yaw_range) + max(0.0, pitch_range[0] - pitch, pitch - pitch_range[1]) \
            + max(0.0, -q, q - 0.6)
        iou = np.mean([_iou(cam(v, dyaw, pitch, q), V, polys, masks[v]) for v in views])
        return -(iou - 2e-4 * abs(dyaw) / 10 - prior_w * abs(pitch - pitch_prior) / 10) + pen

    grid = [(joint((dy, pi, q)), dy, pi, q)
            for dy in np.arange(-yaw_range, yaw_range + 1e-6, step)
            for pi in np.arange(pitch_range[0], pitch_range[1] + 1e-6, 10.0)
            for q in (0.0, 1 / 6, 1 / 3.5, 1 / 2.4)]
    grid.sort()
    best = None
    for _, dy, pi, q in grid[:starts if yaw_range <= 30 else max(starts, 4)]:
        r = minimize(joint, [dy, pi, q], method="Nelder-Mead",
                     options={"initial_simplex": [[dy, pi, q], [dy + 6, pi, q], [dy, pi + 6, q], [dy, pi, q + 0.08]],
                              "xatol": 0.2, "fatol": 1e-5, "maxfev": 150})
        if best is None or r.fun < best.fun:
            best = r
    shared = best.x

    out = {}
    for v in views:
        def own(x, v=v):
            dyaw, pitch, q = x
            c = cam(v, dyaw, pitch, q)
            move = abs(dyaw - shared[0]) + abs(pitch - shared[1]) + 50 * abs(q - shared[2])
            pen = max(0.0, abs(dyaw) - yaw_range) + max(0.0, -q, q - 0.6)
            return -(_iou(c, V, polys, masks[v]) - free * move) + pen

        r = minimize(own, shared, method="Nelder-Mead",
                     options={"initial_simplex": [shared, shared + [4, 0, 0], shared + [0, 4, 0], shared + [0, 0, 0.05]],
                              "xatol": 0.2, "fatol": 1e-5, "maxfev": 100})
        x = r.x if r.fun < own(shared) else shared
        out[v] = _refine_2d(cam(v, *x), V, polys, masks[v])
    return out


def fit_camera(V: np.ndarray, polys, mask: np.ndarray, view: str, **kw) -> Camera:
    """One photo on its own (see fit_cameras)."""
    return fit_cameras(V, polys, {view: mask}, **kw)[view]


def scaled(cam: Camera, k: float) -> Camera:
    """The same camera for an image k times as large."""
    return Camera(**{**asdict(cam), "s": cam.s * k, "tx": cam.tx * k, "ty": cam.ty * k})
