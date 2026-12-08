"""The materials stage's pieces: rasterizer, camera fit, projection, de-lighting; and the stage on the pipeline."""
import json

import numpy as np
import pytest
from PIL import Image

from i23d import texture as TX
from i23d.project import VIEW_YAW, Camera, fit_cameras
from i23d.raster import rasterize


def box(w=0.4, h=0.8, d=0.3):
    """A closed box standing on the floor, centred: 8 vertices, 6 quads (outward), 12 triangles."""
    x, z = w / 2, d / 2
    V = np.array([[-x, 0, -z], [x, 0, -z], [x, h, -z], [-x, h, -z], [-x, 0, z], [x, 0, z], [x, h, z], [-x, h, z]], float)
    Q = [[4, 5, 6, 7], [1, 0, 3, 2], [5, 1, 2, 6], [0, 4, 7, 3], [7, 6, 2, 3], [0, 1, 5, 4]]  # +z -z +x -x +y -y
    T = np.array([t for q in Q for t in ([q[0], q[1], q[2]], [q[0], q[2], q[3]])])
    return V, Q, T


def test_raster_covers_square_once_and_nearest_wins():
    xy = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    tid, bary, z = rasterize(xy, np.array([[0, 1, 2], [0, 2, 3]]), 10, 10)
    assert (tid >= 0).all()  # no gaps on the shared diagonal
    assert np.allclose(bary.sum(-1), 1, atol=1e-5)
    # two overlapping triangles at different depths: the nearer one wins everywhere they overlap
    xy2 = np.vstack([xy, xy])
    tid, _, z = rasterize(xy2, np.array([[0, 1, 2], [4, 5, 6]]), 10, 10, depth=np.r_[np.full(4, 2.0), np.full(4, 1.0)])
    assert (tid[tid >= 0] == 1).all() and np.allclose(z[tid >= 0], 1.0)


def _photo(V, T, cam, res=256):
    """Draw the mesh with a camera, cropped and centred like the prepare stage does; returns the mask."""
    p, _ = cam.plane(V)
    ext = p.max(0) - p.min(0)
    cam.s = 0.85 * res / ext.max()
    c = (p.max(0) + p.min(0)) / 2
    cam.tx, cam.ty = res / 2 - cam.s * c[0], res / 2 + cam.s * c[1]
    xy, depth = cam.project(V)
    return rasterize(xy, T, res, res, depth)[0] >= 0


@pytest.mark.parametrize("turn,pitch,dist", [(8, 25, 3.5), (-5, 10, 0.0), (0, 35, 5.0)])
def test_cameras_fitted_together_recover_a_rig(turn, pitch, dist):
    """Four photos taken all round at one height and distance (an L-shaped object, so turns are visible)."""
    V, Q, T = box()
    V2, Q2, T2 = box(0.4, 0.3, 0.6)
    V2 = V2 + [0, 0, 0.15]
    V, Q, T = np.vstack([V, V2]), Q + [[i + 8 for i in q] for q in Q2], np.vstack([T, T2 + 8])
    lo, hi = V.min(0), V.max(0)
    masks = {}
    for v, yaw in VIEW_YAW.items():
        masks[v] = _photo(V, T, Camera(yaw + turn, pitch, dist, tuple((lo + hi) / 2), float(np.linalg.norm(hi - lo) / 2)))
    got = fit_cameras(V, Q, masks)
    for v, c in got.items():
        assert c.iou > 0.96, (v, c)
        assert abs(c.yaw - VIEW_YAW[v] - turn) < 5 and abs(c.pitch - pitch) < 5, (v, c)


def test_projection_puts_each_photo_colour_on_the_faces_it_sees():
    V, Q, T = box()
    lo, hi = V.min(0), V.max(0)
    cam = Camera(0, 20, 0, tuple((lo + hi) / 2), float(np.linalg.norm(hi - lo) / 2), s=200, tx=128, ty=150)
    xy, depth = cam.project(V)
    tid, _, _ = rasterize(xy, T, 256, 256, depth)
    img = np.zeros((256, 256, 4), np.float32)
    face = tid // 2  # 0 = front (+z), 4 = top (+y)
    img[face == 0] = [1, 0, 0, 1]
    img[face == 4] = [0, 0, 1, 1]
    # a UV layout: every triangle at its own spot (overlap doesn't matter for this check)
    cuv = np.tile(np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9]]), (len(T), 1)) * 0 + 0.5
    for i in range(len(T)):
        r, c = divmod(i, 4)
        o = np.array([c * 0.25, r * 0.33])
        cuv[3 * i:3 * i + 3] = o + np.array([[0.02, 0.02], [0.22, 0.02], [0.22, 0.3]]) if i % 2 == 0 else \
            o + np.array([[0.02, 0.02], [0.22, 0.3], [0.02, 0.3]])
    N = np.zeros_like(V)
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    for k in range(3):
        np.add.at(N, T[:, k], fn)
    atlas = TX.Atlas(V, T, cuv, N / np.linalg.norm(N, axis=1, keepdims=True), 256)
    col, w = TX.view_samples(atlas, cam, img, V, T, edge_px=2, power=1)
    seen = w > 0
    # the back (-z) and bottom are never seen; seen texels on the front are red
    tri_of = rasterize(np.stack([cuv[:, 0] * 256, (1 - cuv[:, 1]) * 256], 1),
                       np.arange(3 * len(T)).reshape(-1, 3), 256, 256)[0][atlas.mask]
    f = tri_of // 2
    assert not seen[f == 1].any() and not seen[f == 5].any()
    assert seen[f == 0].mean() > 0.5
    assert np.allclose(col[seen & (f == 0)].mean(0), [1, 0, 0], atol=0.05)


def test_delight_removes_light_from_above_but_keeps_colour_patches():
    rng = np.random.default_rng(0)
    n = rng.normal(size=(20000, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    albedo = np.where(rng.random(20000)[:, None] < 0.3, [0.1, 0.1, 0.1], [0.8, 0.6, 0.2])
    light = 0.5 + 0.5 * np.clip(n[:, 1], 0, 1)  # brighter from above
    col = albedo * light[:, None]
    alb, est, _ = TX.delight(col, n, np.ones(len(n)), np.ones(len(n)), ao_strength=0, order=1)
    up, down = n[:, 1] > 0.7, n[:, 1] < -0.7
    patch = albedo[:, 0] > 0.5
    before = col[up & patch, 0].mean() / col[down & patch, 0].mean()
    after = alb[up & patch, 0].mean() / alb[down & patch, 0].mean()
    assert before > 1.5 and abs(after - 1) < abs(before - 1) / 2


def test_materials_on_the_pipeline(views, home):
    from i23d.job import Job
    from i23d.pipeline import Pipeline

    ev = []
    last = Pipeline().run(Job(images=views, size="90 cm tall", params={"generate": {"model": "placeholder"},
                                                                       "bake": {"ao_samples": 8},
                                                                       "materials": {"region_presets": ["metal"]}},
                              formats=["glb", "obj"]), emit=ev.append)
    assert last["type"] == "job_done", last
    m = {e["stage"]: e for e in ev if e["type"] == "stage_done"}["materials"]["metrics"]
    assert m["colour_err"] <= 0.05 and m["views_used"] == 4 and m["cam_iou_min"] > 0.75  # an ellipsoid fitted to rectangles
    out = home / "runs" / "00_front"
    import trimesh

    g = trimesh.load(out / "asset.glb", force="mesh")
    mat = g.visual.material
    assert mat.baseColorTexture is not None and mat.metallicRoughnessTexture is not None
    orm = np.asarray(mat.metallicRoughnessTexture.convert("RGB"), np.float32) / 255
    assert orm[..., 2].mean() > 0.95 and abs(orm[..., 1].mean() - 0.35) < 0.02  # the one region took "metal"
    base = np.asarray(mat.baseColorTexture.convert("RGB"), float).reshape(-1, 3).mean(0)
    assert base[0] > base[1] > base[2]  # the blob photos are rust red (180, 60, 40)
    mtl = (out / "asset.mtl").read_text()
    assert "map_Kd asset_basecolor.png" in mtl and "map_Pr asset_roughness.png" in mtl


def test_regions_split_parts_by_colour():
    """Two parts of different colour (a wooden handle, a grey head), with texture noise: two regions, each part
    one region (bar the border), the speckles joined to the part around them."""
    from i23d.regions import regions

    rng = np.random.default_rng(0)
    pos = rng.uniform(0, 1, (20000, 3))
    head = pos[:, 1] > 0.7
    base = np.where(head[:, None], [0.45, 0.45, 0.47], [0.55, 0.36, 0.2]) + rng.normal(0, 0.02, (len(pos), 3))
    speck = rng.random(len(pos)) < 0.02
    base[speck] = [0.1, 0.1, 0.1]
    lab, info = regions(np.clip(base, 0, 1), pos)
    assert len(info) == 2
    h, b = np.bincount(lab[head]).argmax(), np.bincount(lab[~head]).argmax()
    assert h != b and (lab[head] == h).mean() > 0.97 and (lab[~head] == b).mean() > 0.97  # only the border mixes
