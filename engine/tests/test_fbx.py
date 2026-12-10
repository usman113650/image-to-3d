import numpy as np
import pytest
from PIL import Image

from i23d import fbx, readback
from i23d import gltf as G
from i23d.stages.export import ExportParams, Piece, compare, glb_node, write_obj


def quad_box():
    """A 0.4 x 0.2 x 0.1 m box as 6 outward quads, normals per vertex, UVs per corner, tangents per corner."""
    h = np.array([0.2, 0.1, 0.05])
    V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float64) * h
    quads = []
    for ax in range(3):
        for sgn in (-1, 1):
            f = [i for i in range(8) if np.sign(V[i, ax]) == sgn]
            u, w = [a for a in range(3) if a != ax]
            c = V[f].mean(0)
            f.sort(key=lambda i: np.arctan2(V[i, w] - c[w], V[i, u] - c[u]))
            P = V[f]
            if np.dot(np.cross(P[1] - P[0], P[2] - P[0]), c) < 0:
                f = f[::-1]
            quads.append(f)
    corners = np.asarray(quads).ravel()
    sizes = np.full(len(quads), 4, np.int32)
    uv = np.tile([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]], (len(quads), 1)).astype(np.float64)
    n = V / np.linalg.norm(V, axis=1, keepdims=True)
    t = np.zeros((len(corners), 4))
    t[:, 0], t[:, 3] = 1.0, -1.0
    return V, sizes, corners, n, uv, t


def pngs(d):
    out = {}
    for k, c in (("basecolor", (200, 80, 40)), ("roughness", (128, 128, 128)), ("metallic", (0, 0, 0)),
                 ("normal", (128, 128, 255)), ("orm", (255, 128, 0))):
        out[k] = d / f"asset_{k}.png"
        Image.new("RGB", (32, 16), c).save(out[k])
    return out


def test_fbx_round_trip_keeps_everything_written(tmp_path):
    V, s, c, n, uv, t = quad_box()
    tx = pngs(tmp_path)
    mat = {"name": "asset", **{k: tx[k] for k in ("basecolor", "roughness", "metallic", "normal")}}
    fbx.write(tmp_path / "a.fbx", [fbx.Mesh("asset", V, s, c, n, uv, t, mat),
                                   fbx.Mesh("UCX_asset_00", V, s, c)])
    data = (tmp_path / "a.fbx").read_bytes()
    assert data.startswith(fbx.HEAD) and data.endswith(fbx.FOOT_MAGIC) and (len(data) - 140) % 16 == 0  # padded to 16, then version, 120 zeros, magic
    sc = fbx.meshes(fbx.read(tmp_path / "a.fbx"))
    assert sc["unit_m"] == 1.0 and sc["axes"]["UpAxis"] == 1
    o, h = sc["objects"]
    assert o["name"] == "asset" and h["name"] == "UCX_asset_00" and h["normals"] is None
    assert np.allclose(o["verts"], V) and (o["sizes"] == 4).all() and (o["corners"] == c).all()
    assert np.allclose(o["normals"], n[c]) and np.allclose(o["uv"], uv) and np.allclose(o["tangents"], t[:, :3])
    # binormal = sign * n x t, so the sign comes back
    b = -np.cross(n[c], t[:, :3])
    assert np.allclose(o["binormals"], b / np.linalg.norm(b, axis=1, keepdims=True))  # read back unit length
    slots = o["slots"]
    assert set(slots) == {"DiffuseColor", "NormalMap", "ShininessExponent", "ReflectionFactor"}
    assert slots["DiffuseColor"]["bytes"] == tx["basecolor"].read_bytes()


def test_readback_compare_passes_for_every_format(tmp_path):
    V, s, c, n, uv, t = quad_box()
    tx = pngs(tmp_path)
    pc = Piece("asset", V, s, c, uv, n)
    p = ExportParams()
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    # .fbx (quads)
    pc.tangents = t
    fbx.write(tmp_path / "asset.fbx", [fbx.Mesh("asset", V, s, c, n, uv, t,
                                                {k: tx[k] for k in ("basecolor", "roughness", "metallic", "normal")})])
    d, rec, imgs = readback.read(tmp_path / "asset.fbx")
    row = compare("asset.fbx", "fbx", [pc], True, d, rec, diag, p)
    assert row["ok"] and row["tangent_dot_p1"] == 1.0 and row["tangent_sign_ok_pct"] == 100, row
    assert rec["materials"][0]["inputs"]["Base Color"]["size"] == [32, 16] and imgs["Normal"]
    # .obj (quads) with its .mtl
    (tmp_path / "asset.mtl").write_text("newmtl asset\nmap_Kd asset_basecolor.png\nmap_Pr asset_roughness.png\n"
                                        "map_Pm asset_metallic.png\nmap_Bump -bm 1 asset_normal.png\n")
    write_obj(tmp_path / "asset.obj", pc, "asset.mtl", "asset")
    d, rec, _ = readback.read(tmp_path / "asset.obj")
    assert compare("asset.obj", "obj", [pc], True, d, rec, diag, p)["ok"]
    # .glb (triangles)
    tri = np.concatenate([[q[0], q[1], q[2], q[0], q[2], q[3]] for q in c.reshape(-1, 4)])
    tuv = np.concatenate([[u[0], u[1], u[2], u[0], u[2], u[3]] for u in uv.reshape(-1, 4, 2)])
    tt = np.tile([1.0, 0, 0, -1.0], (len(tri), 1))
    tp = Piece("asset", V, np.full(len(tri) // 3, 3, np.int32), tri, tuv, n)
    tp.tangents = tt
    G.write_glb(tmp_path / "asset.glb", [glb_node(tp, tt, G.Material(tx["basecolor"], tx["orm"], tx["normal"]))])
    d, rec, _ = readback.read(tmp_path / "asset.glb")
    row = compare("asset.glb", "glb", [tp], True, d, rec, diag, p)
    assert row["ok"] and row["tangent_sign_ok_pct"] == 100, row


@pytest.mark.parametrize("change,needle", [("unit", "size or position"), ("tangent", "tangent sign"),
                                           ("texture", "no texture on Normal")])
def test_readback_catches_a_broken_fbx(tmp_path, change, needle):
    V, s, c, n, uv, t = quad_box()
    tx = pngs(tmp_path)
    mats = {k: tx[k] for k in ("basecolor", "roughness", "metallic", "normal")}
    pc = Piece("asset", V, s, c, uv, n)
    pc.tangents = t.copy()
    if change == "texture":
        mats.pop("normal")
    root = fbx.scene([fbx.Mesh("asset", V, s, c, n, uv, -t if change == "tangent" else t, mats)])
    if change == "unit":  # the file says centimetres but holds metres
        gs = root.find("GlobalSettings").find("Properties70")
        next(x for x in gs.children if x.props[0] == "UnitScaleFactor").props[4] = 1.0
    (tmp_path / "a.fbx").write_bytes(fbx.encode(root))
    d, rec, _ = readback.read(tmp_path / "a.fbx")
    row = compare("a.fbx", "fbx", [pc], True, d, rec, float(np.linalg.norm(V.max(0) - V.min(0))), ExportParams())
    assert not row["ok"] and any(needle in q for q in row["problems"]), row["problems"]


def test_ufbx_reads_our_fbx(tmp_path):
    """ufbx (MIT C library; its Python binding is a test tool here, not an app dependency) as an independent
    reader."""
    ufbx = pytest.importorskip("ufbx")
    V, s, c, n, uv, t = quad_box()
    tx = pngs(tmp_path)
    fbx.write(tmp_path / "a.fbx", [fbx.Mesh("asset", V, s, c, n, uv, t,
                                            {k: tx[k] for k in ("basecolor", "roughness", "metallic", "normal")})])
    sc = ufbx.load_file(str(tmp_path / "a.fbx"))
    try:
        m = sc.meshes[0]
        assert (m.num_vertices, m.num_faces, m.num_indices) == (len(V), 6, 24)
        assert sc.settings.unit_meters == 1.0
        assert sorted(x.material_prop for x in sc.materials[0].textures) == [
            "DiffuseColor", "NormalMap", "ReflectionFactor", "ShininessExponent"]
    finally:
        sc.free()


def test_corner_mesh_fans_mixed_triangles_and_quads():
    """A file with both triangles and quads (real retopo output): the preview fan must only reach corners
    of its own polygon, never the next polygon's or one past the end."""
    from i23d.stages.export import _corner_mesh
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0]], float)
    sizes = np.array([4, 3])
    corners = np.array([0, 1, 2, 3, 1, 4, 2])
    d = {"v0": v, "s0": sizes, "c0": corners}
    V, T = _corner_mesh(d)[:2]
    assert sorted(map(tuple, T.tolist())) == [(0, 1, 2), (0, 2, 3), (4, 5, 6)]
    assert T.max() < len(V)
