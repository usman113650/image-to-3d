"""Blender script: render one object's AI-like views and its ground-truth colour views.

  blender -b --factory-startup --python scripts/ai/render.py -- <set> <id> <out_dir> [--samples N] [--strength K]
                                                             [--seed S] [--only inputs,gt]

<set> is the source set (regression or bulk); the object is read from datasets/<set>/raw/<id>/ the same way
scripts/regression/render.py reads it (same front turn, same placement), so its ground truth is that set's
gt/mesh.glb. Writes into <out_dir>:

  inputs/AI_one_image/00.png       one hero image (RGBA; build.py flattens it on white and post-processes it)
  inputs/AI_multi/0k_<view>.png    front, right, back, left, each with its own AI-like faults (below)
  gt/albedo/<name>.png             true base colour (Cycles' denoising albedo, no light) from 8 turns and from
                                   the hero's and every multi view's camera, undeformed, 512 px, RGBA
  ai_render.json                   every camera, light, lens, shape change and extra detail, per view

What makes a view AI-like (one setting per view, drawn from the seeded random generator):
  * camera: turned off its nominal angle (up to +-15 deg), tilted, rolled a little, off-centre, framed tighter or
    looser; a different lens per view (35-135 mm or orthographic);
  * shape: a smooth non-rigid change of 3-8 % of the diagonal at its largest (per-axis stretch, taper, bend, a
    low-frequency wave), measured on the mesh and scaled into that range;
  * detail: a small part (knob, block or bead) that exists in this view only, on a surface facing the camera;
  * light: key light from a random side, softer or harder, warm or cool, with a tinted fill and its own exposure.
The truth views (the hero image, and the front of the multi set, which an AI multi-view model is given as its
input) keep the true shape and get no extra details; their camera and light still vary.
"""
import json
import math
import random
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

REPO = Path(__file__).resolve().parents[2]
RES, GT_RES = 1024, 512
MULTI = [("front", 0.0), ("right", 90.0), ("back", 180.0), ("left", 270.0)]
GT_TURNS = [0, 45, 90, 135, 180, 225, 270, 315]
GT_ELEV = 20.0
SHAPE_RANGE = (3.0, 8.0)  # % of the diagonal: largest vertex move of the shape change


def args():
    a = sys.argv[sys.argv.index("--") + 1:]
    out = {"set": a[0], "id": a[1], "out": Path(a[2]), "samples": 64, "strength": 1.0, "seed": None,
           "only": {"inputs", "gt"}}
    for i, x in enumerate(a):
        if x == "--samples":
            out["samples"] = int(a[i + 1])
        if x == "--strength":
            out["strength"] = float(a[i + 1])
        if x == "--seed":
            out["seed"] = int(a[i + 1])
        if x == "--only":
            out["only"] = set(a[i + 1].split(","))
    return out


# ---------------------------------------------------------------- scene

def setup_gpu(scene):
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue
        prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type == kind]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == kind
            scene.cycles.device = "GPU"
            return f"{kind}: {', '.join(d.name for d in gpus)}"
    scene.cycles.device = "CPU"
    return "CPU"


def load_object(src_dir: Path, yaw_deg: float):
    """Import, turn to the set's front, put on the floor centred (as scripts/regression/render.py does), then bake
    every transform into the vertices so a shape change can work on world positions."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    gltf = next((src_dir).glob("*.gltf"))
    bpy.ops.import_scene.gltf(filepath=str(gltf))
    roots = [o for o in bpy.context.scene.objects if o.parent is None]
    rot = Matrix.Rotation(math.radians(yaw_deg), 4, "Z")
    for r in roots:
        r.matrix_world = rot @ r.matrix_world
    bpy.context.view_layer.update()
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.make_single_user(object=True, obdata=True)
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for o in meshes:
        if o.data.shape_keys:
            o.shape_key_clear()
    rest = {}
    for o in meshes:
        co = np.empty(len(o.data.vertices) * 3)
        o.data.vertices.foreach_get("co", co)
        rest[o.name] = co.reshape(-1, 3)
    allp = np.concatenate(list(rest.values()))
    lo, hi = allp.min(0), allp.max(0)
    shift = np.array([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    for o in meshes:
        rest[o.name] = rest[o.name] + shift
    set_coords(meshes, rest)
    return meshes, rest


def set_coords(meshes, coords):
    for o in meshes:
        o.data.vertices.foreach_set("co", coords[o.name].ravel())
        o.data.update()
    bpy.context.view_layer.update()


def kelvin_rgb(k: float):
    """Approximate colour of a black body at k kelvin (Tanner Helland's fit), normalised so the brightest is 1."""
    t = k / 100.0
    r = 255.0 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = 99.4708025861 * math.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492
    b = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307)
    c = [min(max(x, 0.0), 255.0) / 255.0 for x in (r, g, b)]
    m = max(c)
    return [x / m for x in c]


def direction(az_deg, elev_deg):
    az, el = math.radians(az_deg), math.radians(elev_deg)
    return Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))


def place_camera(cam, pts: np.ndarray, v: dict, res: int):
    """Fit the camera to the points: view direction from az/elev, then roll, framing fill and off-centre shift."""
    lo, hi = pts.min(0), pts.max(0)
    centre = Vector(((lo + hi) / 2).tolist())
    back = direction(v["az_deg"], v["elev_deg"])
    right = Vector((0, 0, 1)).cross(back).normalized()
    up = back.cross(right).normalized()
    rl = math.radians(v.get("roll_deg", 0.0))
    right, up = right * math.cos(rl) + up * math.sin(rl), up * math.cos(rl) - right * math.sin(rl)
    rel = pts - np.array(centre)
    rx, uy, bz = rel @ np.array(right), rel @ np.array(up), rel @ np.array(back)
    fill = v["fill"]
    if v["lens_mm"] is None:
        cam.data.type = "ORTHO"
        ext = max(np.abs(rx).max(), np.abs(uy).max())
        cam.data.ortho_scale = 2 * ext / fill
        dist = float(np.linalg.norm(rel, axis=1).max() * 3 + 1.0)
        half = cam.data.ortho_scale / 2
    else:
        cam.data.type = "PERSP"
        cam.data.lens, cam.data.sensor_width, cam.data.sensor_fit = v["lens_mm"], 36.0, "HORIZONTAL"
        t = math.tan(cam.data.angle / 2) * fill
        dist = float(np.max(np.maximum(np.abs(rx), np.abs(uy)) / t + bz))
        half = math.tan(cam.data.angle / 2) * dist
    # off-centre: move the camera sideways by a share of the half frame (the object moves the other way)
    sx, sy = v.get("shift", (0.0, 0.0))
    pos = centre + back * dist + right * (sx * half) + up * (sy * half)
    cam.data.clip_start, cam.data.clip_end = dist * 0.01, dist * 100
    rotm = Matrix((right, up, back)).transposed().to_4x4()
    cam.matrix_world = Matrix.Translation(pos) @ rotm
    bpy.context.view_layer.update()
    d = cam.data
    return {"type": d.type, "lens_mm": d.lens if d.type == "PERSP" else None, "sensor_mm": d.sensor_width,
            "ortho_scale": d.ortho_scale if d.type == "ORTHO" else None, "resolution": [res, res],
            "matrix_world": [list(r) for r in cam.matrix_world]}


# ---------------------------------------------------------------- AI-like faults

def warp_fn(p: dict, lo, hi, rest_all):
    """A smooth, position-only shape change (so split vertices at seams stay together), kept on the floor."""
    c, h = (lo + hi) / 2, np.maximum((hi - lo) / 2, 1e-6)
    diag = float(np.linalg.norm(hi - lo))
    height = max(hi[2] - lo[2], 1e-6)

    def g(x: np.ndarray) -> np.ndarray:
        u = (x - c) / h
        uz = (x[:, 2] - lo[2]) / height  # 0 at the floor, 1 at the top
        y = x.copy()
        y = c + (y - c) * (1 + np.array(p["stretch"]))
        taper = 1 + p["taper"] * (2 * uz - 1)
        y[:, 0] = c[0] + (y[:, 0] - c[0]) * taper
        y[:, 1] = c[1] + (y[:, 1] - c[1]) * taper
        th = math.radians(p["bend_dir_deg"])
        y[:, 0] += p["bend"] * diag * uz ** 2 * math.cos(th)
        y[:, 1] += p["bend"] * diag * uz ** 2 * math.sin(th)
        ph = np.pi * p["wave_freq"] * (u @ np.array(p["wave_k"])) + p["wave_phase"]
        y += p["wave"] * diag * np.sin(ph)[:, None] * np.array(p["wave_dir"])[None]
        return y

    drop = float(g(rest_all)[:, 2].min() - lo[2])
    return lambda x: g(x) - np.array([0.0, 0.0, drop])


def draw_shape(rng: random.Random, k: float) -> dict:
    s = lambda a, b: rng.choice((-1, 1)) * rng.uniform(a, b) * k  # noqa: E731
    kv = np.array([rng.gauss(0, 1) for _ in range(3)])
    dv = np.array([rng.gauss(0, 1) for _ in range(3)])
    return {"stretch": [s(0.02, 0.06), s(0.02, 0.06), s(0.02, 0.06)], "taper": s(0.02, 0.06),
            "bend": rng.uniform(0.01, 0.04) * k, "bend_dir_deg": rng.uniform(0, 360),
            "wave": rng.uniform(0.008, 0.02) * k, "wave_freq": rng.uniform(0.8, 1.6),
            "wave_k": (kv / np.linalg.norm(kv)).tolist(), "wave_dir": (dv / np.linalg.norm(dv)).tolist(),
            "wave_phase": rng.uniform(0, 2 * math.pi)}


def fit_shape(p: dict, rest_all: np.ndarray, lo, hi, diag) -> tuple[dict, float, float]:
    """Scale the change so its largest move lands in SHAPE_RANGE (% of the diagonal)."""
    lo_t, hi_t = SHAPE_RANGE
    target = None
    for _ in range(6):
        d = np.linalg.norm(warp_fn(p, lo, hi, rest_all)(rest_all) - rest_all, axis=1) / diag * 100
        mx = float(d.max())
        if lo_t <= mx <= hi_t:
            return p, mx, float(d.mean())
        target = target or (lo_t + hi_t) / 2
        g = target / max(mx, 1e-6)
        p = dict(p, stretch=[x * g for x in p["stretch"]], taper=p["taper"] * g, bend=p["bend"] * g,
                 wave=p["wave"] * g)
    d = np.linalg.norm(warp_fn(p, lo, hi, rest_all)(rest_all) - rest_all, axis=1) / diag * 100
    return p, float(d.max()), float(d.mean())


def surface_samples(meshes, coords, n, rng: random.Random):
    """n area-weighted points on the (current) surface with their face normals."""
    P, N, A = [], [], []
    for o in meshes:
        me = o.data
        me.calc_loop_triangles()
        tri = np.empty(len(me.loop_triangles) * 3, np.int64)
        me.loop_triangles.foreach_get("vertices", tri)
        tri = tri.reshape(-1, 3)
        v = coords[o.name][tri]
        cr = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        a = np.linalg.norm(cr, axis=1)
        P.append(v), N.append(cr / np.maximum(a, 1e-12)[:, None]), A.append(a)
    P, N, A = np.concatenate(P), np.concatenate(N), np.concatenate(A)
    nr = np.random.default_rng(rng.randrange(2 ** 31))
    idx = nr.choice(len(A), size=n, p=A / A.sum())
    r1, r2 = nr.random(n), nr.random(n)
    s = np.sqrt(r1)
    b = np.stack([1 - s, s * (1 - r2), s * r2], 1)
    return (P[idx] * b[:, :, None]).sum(1), N[idx]


def add_detail(rng: random.Random, pts, nrm, cam_dir: Vector, diag: float, name: str):
    """A small part on a surface that faces this view's camera and is not hidden: knob, block or bead."""
    scene, dg = bpy.context.scene, bpy.context.evaluated_depsgraph_get()
    cd = np.array(cam_dir)
    order = list(range(len(pts)))
    rng.shuffle(order)
    for i in order:
        if nrm[i] @ cd < 0.55 or nrm[i][2] < -0.3:
            continue
        o = Vector(pts[i].tolist()) + Vector(nrm[i].tolist()) * diag * 1e-3
        hit = scene.ray_cast(dg, o, cam_dir)[0]
        if hit:
            continue
        kind = rng.choice(["knob", "block", "bead"])
        size = rng.uniform(0.03, 0.06) * diag
        loc = Vector(pts[i].tolist())
        n = Vector(nrm[i].tolist())
        if kind == "knob":
            bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=size / 2, depth=size * 0.6,
                                                location=loc + n * size * 0.15)
        elif kind == "block":
            bpy.ops.mesh.primitive_cube_add(size=1, location=loc + n * size * 0.15)
            bpy.context.active_object.scale = (size, size * rng.uniform(0.4, 1.0), size * 0.5)
        else:
            bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=10, radius=size / 2, location=loc)
        ob = bpy.context.active_object
        ob.name = name
        ob.rotation_euler = n.to_track_quat("Z", "Y").to_euler()
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        bs = m.node_tree.nodes["Principled BSDF"]
        col = rng.choice([(0.6, 0.05, 0.03), (0.05, 0.15, 0.5), (0.8, 0.6, 0.05), (0.03, 0.03, 0.03),
                          (0.75, 0.75, 0.72), (0.1, 0.4, 0.1)])
        bs.inputs["Base Color"].default_value = (*col, 1)
        bs.inputs["Roughness"].default_value = rng.uniform(0.3, 0.7)
        bs.inputs["Metallic"].default_value = rng.choice([0.0, 0.0, 1.0])
        ob.data.materials.append(m)
        return ob, {"kind": kind, "size_pct": round(size / diag * 100, 2), "at": [round(x, 4) for x in pts[i]],
                    "colour": col}
    return None, None


def set_light(scene, L: dict):
    w = scene.world or bpy.data.worlds.new("w")
    scene.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*L["fill_rgb"], 1)
    bg.inputs["Strength"].default_value = L["fill"]
    sun = bpy.data.objects.get("_key")
    if sun is None:
        sun = bpy.data.objects.new("_key", bpy.data.lights.new("_key", "SUN"))
        scene.collection.objects.link(sun)
    sun.data.energy = L["key"]
    sun.data.angle = math.radians(L["key_soft_deg"])
    sun.data.color = L["key_rgb"]
    sun.rotation_euler = direction(L["key_az_deg"], L["key_elev_deg"]).to_track_quat("Z", "Y").to_euler()
    scene.view_settings.exposure = L["exposure"]
    scene.view_settings.look = L["look"]


def draw_light(rng: random.Random) -> dict:
    kk = rng.uniform(4800, 7200)
    kf = rng.uniform(5500, 8500)
    # AI product images are bright and vivid: mostly a punchy tone curve, strong even fill, one softer key
    return {"key_az_deg": rng.uniform(0, 360), "key_elev_deg": rng.uniform(25, 70), "key": rng.uniform(1.0, 3.0),
            "key_soft_deg": rng.uniform(5, 45), "key_kelvin": round(kk), "key_rgb": kelvin_rgb(kk),
            "fill": rng.uniform(0.7, 1.2), "fill_kelvin": round(kf),
            "fill_rgb": [0.85 + 0.15 * c for c in kelvin_rgb(kf)], "exposure": rng.uniform(0.0, 0.5),
            "look": rng.choice(["AgX - Punchy", "AgX - Punchy", "AgX - Medium High Contrast"])}


def draw_camera(rng: random.Random, kind: str, az_nom: float, k: float) -> dict:
    if kind == "hero":
        az, el = az_nom + rng.uniform(-10, 10) * k, rng.uniform(12, 28)
        lens = rng.choice([35.0, 50.0, 50.0, 85.0])
        jit = 0.5
    elif kind == "front":
        az, el = az_nom + rng.uniform(-4, 4) * k, rng.uniform(0, 10)
        lens = None if rng.random() < 0.4 else rng.choice([50.0, 85.0, 135.0])
        jit = 0.5
    else:
        az = az_nom + rng.choice((-1, 1)) * rng.uniform(5, 15) * k
        el = rng.uniform(-3, 15)
        lens = None if rng.random() < 0.4 else rng.choice([35.0, 50.0, 85.0, 135.0])
        jit = 1.0
    return {"az_deg": az, "elev_deg": el, "roll_deg": rng.uniform(-3, 3) * jit * k, "lens_mm": lens,
            "fill": rng.uniform(0.72, 0.9), "shift": (rng.uniform(-0.05, 0.05) * jit, rng.uniform(-0.05, 0.05) * jit)}


# ---------------------------------------------------------------- render

def render(scene, cam, path: Path):
    scene.camera = cam
    path.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def albedo_compositor(scene, on: bool):
    """Composite = Cycles' denoising albedo (true base colour, also for metals) with the render's alpha."""
    scene.use_nodes = on
    if not on:
        return
    vl = scene.view_layers[0]
    vl.cycles.denoising_store_passes = True
    nt = scene.node_tree
    nt.nodes.clear()
    rl = nt.nodes.new("CompositorNodeRLayers")
    sa = nt.nodes.new("CompositorNodeSetAlpha")
    sa.mode = "REPLACE_ALPHA"
    comp = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(rl.outputs["Denoising Albedo"], sa.inputs["Image"])
    nt.links.new(rl.outputs["Alpha"], sa.inputs["Alpha"])
    nt.links.new(sa.outputs["Image"], comp.inputs["Image"])


def main():
    a = args()
    src = json.loads((REPO / "datasets" / a["set"] / "sources.json").read_text(encoding="utf-8"))
    obj = next(o for o in src["objects"] if o["id"] == a["id"])
    seed = a["seed"] if a["seed"] is not None else sum((i + 1) * ord(ch) for i, ch in enumerate(a["id"]))
    rng = random.Random(seed)
    k = a["strength"]
    meshes, rest = load_object(REPO / "datasets" / a["set"] / "raw" / a["id"], obj.get("front_yaw_deg", 0))
    rest_all = np.concatenate(list(rest.values()))
    lo, hi = rest_all.min(0), rest_all.max(0)
    diag = float(np.linalg.norm(hi - lo))
    fit_pts = rest_all[np.random.default_rng(seed).choice(len(rest_all), min(len(rest_all), 20000), replace=False)]

    scene = bpy.context.scene
    info = {"id": a["id"], "set": a["set"], "seed": seed, "strength": k, "blender": bpy.app.version_string,
            "device": setup_gpu(scene), "diag_m": round(diag, 4), "views": {}, "gt_views": {}}
    r = scene.render
    r.resolution_percentage = 100
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGBA"
    r.image_settings.compression = 90
    r.film_transparent = True
    scene.cycles.seed = 0
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)

    plan = [("AI_one_image/00.png", "hero", 35.0)] + \
           [(f"AI_multi/{i:02d}_{n}.png", "front" if n == "front" else "other", az) for i, (n, az) in enumerate(MULTI)]
    # draw every view's settings first, in a fixed order, so changing one part of the code doesn't reshuffle others
    drawn = []
    for key, kind, az in plan:
        drawn.append({"camera": draw_camera(rng, kind, az, k), "light": draw_light(rng),
                      "shape": draw_shape(rng, k) if kind == "other" else None,
                      "detail": kind == "other" and rng.random() < 0.7, "detail_seed": rng.randrange(2 ** 31)})

    if "inputs" in a["only"]:
        r.resolution_x = r.resolution_y = RES
        scene.cycles.samples = a["samples"]
        scene.cycles.use_denoising = True
        scene.view_settings.view_transform = "AgX"
        albedo_compositor(scene, False)
        for (key, kind, az), d in zip(plan, drawn):
            v = {"kind": kind, "nominal_az_deg": az, **d["camera"], "light": d["light"]}
            coords, pts = rest, fit_pts
            if d["shape"] is not None:
                p, mx, mean = fit_shape(d["shape"], rest_all, lo, hi, diag)
                f = warp_fn(p, lo, hi, rest_all)
                coords = {n: f(c) for n, c in rest.items()}
                pts = f(fit_pts)
                v["shape"] = {**p, "max_move_pct": round(mx, 2), "mean_move_pct": round(mean, 2)}
            set_coords(meshes, coords)
            extra = None
            if d["detail"]:
                drng = random.Random(d["detail_seed"])
                sp, sn = surface_samples(meshes, coords, 600, drng)
                extra, v["detail"] = add_detail(drng, sp, sn, direction(v["az_deg"], v["elev_deg"]), diag, "_detail")
            set_light(scene, d["light"])
            v.update(place_camera(cam, pts, v, RES))
            render(scene, cam, a["out"] / "inputs" / key)
            if extra is not None:
                bpy.data.objects.remove(extra)
            info["views"][key] = v
        set_coords(meshes, rest)

    if "gt" in a["only"]:
        r.resolution_x = r.resolution_y = GT_RES
        scene.cycles.samples = 16
        scene.cycles.use_denoising = False
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.exposure = 0.0
        scene.view_settings.look = "None"
        albedo_compositor(scene, True)
        gts = [(f"turn_{t:03d}", {"az_deg": float(t), "elev_deg": GT_ELEV, "roll_deg": 0.0, "lens_mm": None,
                                  "fill": 0.85, "shift": (0.0, 0.0)}) for t in GT_TURNS]
        # the input views' own cameras (true shape), so a texture can be compared where that image saw it
        for (key, kind, az), d in zip(plan, drawn):
            gts.append(("view_" + key.replace("/", "_")[:-4], d["camera"]))
        for name, c in gts:
            g = dict(c)
            g.update(place_camera(cam, fit_pts, c, GT_RES))
            render(scene, cam, a["out"] / "gt" / "albedo" / f"{name}.png")
            info["gt_views"][f"gt/albedo/{name}.png"] = g

    path = a["out"] / "ai_render.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    old.update({k2: v2 for k2, v2 in info.items() if k2 not in ("views", "gt_views")})
    for part in ("views", "gt_views"):
        old.setdefault(part, {}).update(info[part])
    path.write_text(json.dumps(old, indent=1, default=float) + "\n", encoding="utf-8")
    print("DONE", a["id"])


if __name__ == "__main__":
    main()
