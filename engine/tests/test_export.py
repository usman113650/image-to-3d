import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from i23d import gltf as G
import khronos_node
from i23d import glbcheck, gltfcheck
from i23d.job import Job
from i23d.pipeline import Pipeline
from i23d.stages.collision import simplify_hull
from i23d.stages.export import ExportParams, Piece, compare, glb_node


def cube_piece():
    import trimesh

    m = trimesh.creation.box((0.4, 0.2, 0.1))
    tri = np.asarray(m.faces)
    uv = np.tile([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9]], (len(tri), 1)).astype(np.float64)
    n = np.asarray(m.vertex_normals)
    return Piece("asset", np.asarray(m.vertices), np.full(len(tri), 3, np.int32), tri.ravel(), uv, n)


def pngs(d):
    out = {}
    for k, c in (("basecolor", (200, 80, 40)), ("orm", (255, 128, 0)), ("normal", (128, 128, 255))):
        out[k] = d / f"{k}.png"
        Image.new("RGB", (64, 64), c).save(out[k])
    return out


def test_glb_passes_our_checks_and_the_khronos_validator(tmp_path):
    pc = cube_piece()
    t = np.zeros((len(pc.corners), 4))
    t[:, 0], t[:, 3] = 1.0, 1.0
    tx = pngs(tmp_path)
    G.write_glb(tmp_path / "a.glb", [glb_node(pc, t, G.Material(tx["basecolor"], tx["orm"], tx["normal"]))])
    hull = Piece("UCX_asset_00", pc.verts, pc.sizes, pc.corners, None, None, False)
    G.write_glb(tmp_path / "c.glb", [glb_node(hull, None, None)])
    files = [tmp_path / "a.glb", tmp_path / "c.glb"]
    reps = [glbcheck.validate(files)]
    if gltfcheck.find_validator() is not None:  # the native Khronos build the app runs
        reps.append(gltfcheck.validate(files, tmp_path / "v.json"))
    if khronos_node.find_node() is not None:  # Node.js is a test tool only
        reps.append(khronos_node.validate(files, tmp_path / "vn.json"))
    for rep in reps:
        for r in rep.values():
            assert r["errors"] == 0 and r["warnings"] == 0, r["messages"]


def test_zero_tangents_and_normals_are_written_unit_length(tmp_path):
    """MikkTSpace gives a zero tangent where a decimated LOD's UVs collapse (B3 boombox LOD1, bar_stool LOD3:
    ACCESSOR_VECTOR3_NON_UNIT)."""
    pc = cube_piece()
    pc.normals = np.asarray(pc.normals, np.float64).copy()
    pc.normals[0] = 0.0
    t = np.zeros((len(pc.corners), 4))
    t[:, 0], t[:, 3] = 1.0, 1.0
    t[:5, :3] = 0.0
    nd = glb_node(pc, t, None)
    G.write_glb(tmp_path / "z.glb", [nd])
    n = G.unit_rows(nd.normals, np.array([0.0, 1.0, 0.0]))
    tt = G.unit_rows(nd.tangents[:, :3], n)
    assert np.allclose(np.linalg.norm(n, axis=1), 1) and np.allclose(np.linalg.norm(tt, axis=1), 1)
    assert np.abs((n * tt).sum(1)[np.linalg.norm(nd.tangents[:, :3], axis=1) == 0]).max() < 1e-9
    rep = glbcheck.validate([tmp_path / "z.glb"])
    if gltfcheck.find_validator() is not None:
        rep.update({"khronos": r for r in gltfcheck.validate([tmp_path / "z.glb"], tmp_path / "v.json").values()})
    if khronos_node.find_node() is not None:
        rep.update({"node": r for r in khronos_node.validate([tmp_path / "z.glb"], tmp_path / "vn.json").values()})
    assert all(r["errors"] == 0 for r in rep.values()), rep


def fake_dump(path, pc, verts=None, normals=None):
    C = pc.corners
    np.savez(path, n=1, v0=pc.verts if verts is None else verts, s0=pc.sizes, c0=C,
             n0=(pc.normals if normals is None else normals)[C], uv0=pc.uv.astype(np.float32))


REC = {"objects": ["asset"], "materials": [{"inputs": {
    "Base Color": {"image": "b", "size": [64, 64], "colorspace": "sRGB"},
    **{k: {"image": k, "size": [64, 64], "colorspace": "Non-Color"} for k in ("Roughness", "Metallic", "Normal")}}}]}


@pytest.mark.parametrize("change,needle", [
    (None, None),
    ("scale", "size or position"),  # a unit mix-up (cm read as m, or the reverse)
    ("flip", "normals differ"),  # normals inverted on import
    ("srgb", "colour space"),  # a data map read as colour
])
def test_reimport_comparison_catches_what_breaks(tmp_path, change, needle):
    pc = cube_piece()
    rec = json.loads(json.dumps(REC))
    if change == "scale":
        fake_dump(tmp_path / "d.npz", pc, verts=pc.verts * 1.01)
    elif change == "flip":
        fake_dump(tmp_path / "d.npz", pc, normals=-pc.normals)
    else:
        fake_dump(tmp_path / "d.npz", pc)
    if change == "srgb":
        rec["materials"][0]["inputs"]["Normal"]["colorspace"] = "sRGB"
    row = compare("asset.glb", "glb", [pc], True, tmp_path / "d.npz", rec, 0.5, ExportParams())
    if needle is None:
        assert row["ok"], row["problems"]
    else:
        assert not row["ok"] and any(needle in p for p in row["problems"]), row["problems"]
    if change == "srgb":  # .obj can't say a map is data: reported, not failed
        assert compare("asset.obj", "obj", [pc], True, tmp_path / "d.npz", rec, 0.5, ExportParams())["ok"]


def test_a_vertex_left_on_no_polygon_doesnt_count_as_size_change(tmp_path):
    """A sliver (zero-area needle) out past the object is dropped, leaving its tip on no polygon: .glb leaves
    it out, so the size check must look at used vertices only (B4/A2 boombox)."""
    pc = cube_piece()
    tip = len(pc.verts)
    a, b = pc.corners[0], pc.corners[1]
    pc.verts = np.vstack([pc.verts, pc.verts[a] + 3 * (pc.verts[b] - pc.verts[a])])  # on the line a-b
    pc.normals = np.vstack([pc.normals, [[0.0, 1.0, 0.0]]])
    pc.corners = np.concatenate([pc.corners, [a, b, tip]])
    pc.sizes = np.concatenate([pc.sizes, [3]])
    pc.uv = np.vstack([pc.uv, pc.uv[:3]])
    assert pc.drop_degenerate() == 1
    used = np.unique(pc.corners)
    remap = np.full(len(pc.verts), -1)
    remap[used] = np.arange(len(used))
    glb = Piece("asset", pc.verts[used], pc.sizes, remap[pc.corners], pc.uv, pc.normals[used])
    fake_dump(tmp_path / "d.npz", glb)
    row = compare("asset.glb", "glb", [pc], True, tmp_path / "d.npz", REC, 0.5, ExportParams())
    assert row["ok"] and row["offset_pct"] == 0, row["problems"]


def test_simplified_hull_still_contains_every_point():
    rng = np.random.default_rng(0)
    p = rng.normal(size=(3000, 3)) * [0.3, 0.1, 0.05]
    h = simplify_hull(p, 32)
    from scipy.spatial import ConvexHull

    eq = ConvexHull(h.vertices).equations
    assert len(h.vertices) <= 32
    assert (p @ eq[:, :3].T + eq[:, 3]).max() <= 1e-9
    assert h.volume < 2.0 * ConvexHull(p).volume  # contains the points without being much bigger


def test_all_formats_with_lods_and_collision_reimport(views, home, monkeypatch):
    real_run, real_popen = subprocess.run, subprocess.Popen

    def guard(argv):  # R4: nothing in the app runs Blender or Node.js
        name = Path(str(argv[0] if isinstance(argv, (list, tuple)) else argv).split()[0]).stem.lower()
        assert "node" not in name and "blender" not in name, f"a stage ran {name}"

    monkeypatch.setattr(subprocess, "run", lambda argv, *a, **k: (guard(argv), real_run(argv, *a, **k))[1])
    monkeypatch.setattr(subprocess, "Popen", lambda argv, *a, **k: (guard(argv), real_popen(argv, *a, **k))[1])
    ev = []
    last = Pipeline().run(Job(images=views, size="90 cm tall", params={"generate": {"model": "placeholder"},
                                                                       "bake": {"ao_samples": 8}},
                              formats=["glb", "fbx", "obj"]), emit=ev.append)
    assert last["type"] == "job_done", last
    st = {e["stage"]: e["metrics"] for e in ev if e["type"] == "stage_done"}
    lo, co, ex = st["lods"], st["collision"], st["export"]
    assert lo["lod0_tris"] > lo["lod1_tris"] > lo["lod2_tris"] > lo["lod3_tris"] and lo["err_ratio"] <= 1
    assert co["covered_pct"] >= 98 and co["max_hull_verts"] <= 64
    assert ex["validator_errors"] == 0 and ex["validator_warnings"] == 0 and ex["reimport_ok"] == 1
    assert ex["validator_khronos"] == int(gltfcheck.find_validator() is not None)
    assert ex["tangent_dot_p1_min"] >= 0.98 and ex["normal_dot_p1_min"] >= 0.98
    out = home / "runs" / "00_front"
    for f in ("asset", "asset_LOD1", "asset_LOD3", "asset_collision"):
        for fmt in ("glb", "fbx", "obj"):
            assert (out / f"{f}.{fmt}").exists()
    assert "o UCX_asset_00" in (out / "asset_collision.obj").read_text()
    assert (out / "asset_orm.png").exists() and (out / "asset_normal.png").exists()


def test_collapsed_and_folded_triangles_are_dropped():
    pc = cube_piece()
    V = np.vstack([pc.verts, [[1, 1, 1], [1.1, 1, 1], [1, 1.1, 1], [2, 2, 2]]])
    n = len(pc.verts)
    extra = [[n, n + 1, n + 2], [n, n + 2, n + 1],  # folded: same corners, opposite way
             [n + 3, n + 3, 0], [0, 1, 1]]  # repeated corners
    tri = np.vstack([pc.tris(), extra])
    N = np.vstack([pc.normals, np.zeros((4, 3))])
    p2 = Piece("asset", V, np.full(len(tri), 3, np.int32), tri.ravel(), np.zeros((tri.size, 2)), N)
    assert p2.drop_degenerate() == 4
    assert len(p2.sizes) == len(pc.sizes) and np.allclose(p2.tris(), pc.tris())
    assert (np.linalg.norm(p2.normals, axis=1) > 0.99).all()


def test_split_folds_gives_knife_edge_corners_their_own_normal():
    # two thin sheets joined at their top edge (a decimated wall): the shared vertices' smooth normals point up,
    # so they disagree with the faces of one side
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],          # sheet A, facing +z
                  [0, 0, -0.001], [1, 0, -0.001]], np.float64)        # sheet B shares the top edge 2-3, faces -z
    tri = np.array([[0, 1, 3], [0, 3, 2], [4, 3, 5], [4, 2, 3]])
    N = np.zeros((6, 3))
    N[[0, 1]] = [0, 0, 1]
    N[[4, 5]] = [0, 0, -1]
    N[[2, 3]] = [0, 1, 0]  # what one smooth normal at the fold gives: belongs to neither side
    pc = Piece("lod", V, np.full(len(tri), 3, np.int32), tri.ravel(), np.zeros((tri.size, 2)), N)
    assert pc.split_folds() == 2
    t = pc.tris()
    P = pc.verts[t]
    fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    assert ((fn[:, None, :] * pc.normals[t]).sum(2) > 0).all()  # every corner agrees with its face
    assert np.allclose(pc.verts[t], V[tri])  # same geometry
    assert pc.split_folds() == 0


def test_split_folds_never_writes_a_zero_normal():
    # a vertex whose out-of-line faces cancel: two triangles meeting it from opposite sides, both against its normal
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], np.float64)
    tri = np.array([[0, 1, 2], [0, 3, 4]])  # both face +z
    N = np.array([[0, 0, -1]] + [[0, 0, 1]] * 4, np.float64)  # vertex 0 points the other way
    pc = Piece("lod", V, np.full(2, 3, np.int32), tri.ravel(), np.zeros((6, 2)), N)
    pc.split_folds()
    assert (np.abs(np.linalg.norm(pc.normals, axis=1) - 1) < 1e-5).all()


def test_split_folds_repeats_until_every_corner_agrees():
    """The corners moved off a vertex can face more than 90 degrees apart, and the area-weighted sum leans to the
    big face: one round left 0.6-0.8 % of polygons facing away on AI-set LOD3s (lantern, megaphone, blowtorch)."""
    V = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0],   # big triangle facing +z
                  [0, 1, 0], [1, 0, 0.1]], np.float64)  # small one facing about -z, sharing vertex 0
    tri = np.array([[0, 1, 2], [0, 3, 4]])
    N = np.array([[-1, 0, 0], [0, 0, 1], [0, 0, 1], [0.1, 0, -1], [0.1, 0, -1]], np.float64)
    N /= np.linalg.norm(N, axis=1, keepdims=True)  # vertex 0's normal belongs to neither face
    pc = Piece("lod", V, np.full(2, 3, np.int32), tri.ravel(), np.zeros((6, 2)), N)
    once = Piece("lod", V.copy(), np.full(2, 3, np.int32), tri.ravel(), np.zeros((6, 2)), N.copy())
    once._split_once()
    assert once._bad_corners()[0].any()  # what one round left
    assert pc.split_folds() >= 2
    assert not pc._bad_corners()[0].any()
    assert np.allclose(pc.verts[pc.tris()], V[tri])
