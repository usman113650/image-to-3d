import json
import struct

import numpy as np
import pytest
from PIL import Image

import glb_breaks as B
import khronos_node
from i23d import gltf as G
from i23d import gltfcheck, glbcheck

KHRONOS = {"native": (gltfcheck.find_validator, lambda fs, d: gltfcheck.validate(fs, d / "khronos.json")),
           "node": (khronos_node.find_node, lambda fs, d: khronos_node.validate(fs, d / "khronos.json"))}


def textured_box(d):
    """A triangulated box with normals, tangents, UVs and one textured material, written by our .glb writer."""
    P, N, UV, I = [], [], [], []
    for ax in range(3):
        for s in (-1.0, 1.0):
            u, w = [a for a in range(3) if a != ax]
            base = len(P)
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = np.zeros(3)
                p[ax], p[u], p[w] = s, a, b
                P.append(p * [0.2, 0.1, 0.05])
                n = np.zeros(3)
                n[ax] = s
                N.append(n)
                UV.append([(a + 1) / 2, (b + 1) / 2])
            q = [base, base + 1, base + 2, base + 3]
            I += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]] if s > 0 else [[q[0], q[2], q[1]], [q[0], q[3], q[2]]]
    N = np.array(N)
    T = np.zeros((len(P), 4))
    T[:, 3] = 1.0
    T[:, :3] = np.cross(N, [0.3, 0.9, 0.2])
    tx = {}
    for k, c in (("basecolor", (200, 80, 40)), ("orm", (255, 128, 0)), ("normal", (128, 128, 255))):
        tx[k] = d / f"{k}.png"
        Image.new("RGB", (32, 16), c).save(tx[k])
    path = d / "box.glb"
    G.write_glb(path, [G.Node("box", np.array(P), np.array(I), N, T, np.array(UV),
                              G.Material(tx["basecolor"], tx["orm"], tx["normal"]))])
    return path


def errors(rep):
    return {m["code"] for m in rep["messages"] if m["severity"] == 0}


def test_our_glb_is_clean(tmp_path):
    rep = glbcheck.check_bytes(textured_box(tmp_path).read_bytes())
    assert rep["errors"] == 0 and rep["warnings"] == 0, rep["messages"]


@pytest.mark.parametrize("name", list(B.BREAKS))
def test_every_break_is_an_error(tmp_path, name):
    data = B.broken(textured_box(tmp_path).read_bytes(), name)
    rep = glbcheck.check_bytes(data)
    assert B.BREAKS[name][2] in errors(rep), rep["messages"]


@pytest.mark.parametrize("build", list(KHRONOS))
def test_agrees_with_the_khronos_validator(tmp_path, build):
    """Same error codes as the Khronos validator (native exe in the app, JS build on Node in tests only)
    on our file and on every break."""
    find, run = KHRONOS[build]
    if find() is None:
        pytest.skip(f"the Khronos validator ({build}) isn't installed")
    src = textured_box(tmp_path).read_bytes()
    files = [tmp_path / "box.glb"]
    for name in B.BREAKS:
        files.append(tmp_path / f"{name}.glb")
        files[-1].write_bytes(B.broken(src, name))
    khronos = run(files, tmp_path)
    for f in files:
        ours = glbcheck.check_bytes(f.read_bytes())
        assert errors(ours) == errors(khronos[str(f)]), f.name
        assert ours["warnings"] == khronos[str(f)]["warnings"], f.name


def test_reads_interleaved_strided_data():
    """Positions and normals interleaved in one view with byteStride: a non-unit normal is still found."""
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    nrm = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 2]], np.float32)
    data = np.concatenate([pos, nrm], 1).astype(np.float32).tobytes()
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}}]}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                          "min": [0, 0, 0], "max": [1, 1, 0]},
                         {"bufferView": 0, "byteOffset": 12, "componentType": 5126, "count": 3, "type": "VEC3"}],
           "bufferViews": [{"buffer": 0, "byteLength": len(data), "byteStride": 24, "target": 34962}],
           "buffers": [{"byteLength": len(data)}]}
    rep = glbcheck.check_bytes(B.build(doc, data))
    assert errors(rep) == {"ACCESSOR_VECTOR3_NON_UNIT"}, rep["messages"]
    assert "element 2" in next(m["message"] for m in rep["messages"] if m["severity"] == 0)


def test_garbage_is_reported_not_raised():
    for data in (b"", b"glTF" + struct.pack("<II", 2, 20) + struct.pack("<II", 4, 0x4E4F534A) + b"[1] ",
                 b"glTF" + struct.pack("<II", 2, 28) + struct.pack("<II", 8, 0x4E4F534A) + b'{"a":1} ' * 1):
        rep = glbcheck.check_bytes(data)
        assert rep["errors"] >= 1
    doc = {"asset": {"version": "2.0"}, "meshes": "oops", "nodes": [{"mesh": "x"}]}
    rep = glbcheck.check_bytes(B.build(doc, b""))
    assert rep["errors"] >= 1
    json.dumps(rep)


def test_missing_native_validator_raises_for_the_fallback(tmp_path, monkeypatch):
    """The export stage falls back to glbcheck on RuntimeError: a missing exe must raise that, not crash."""
    monkeypatch.setenv("I23D_GLTF_VALIDATOR", str(tmp_path / "nowhere.exe"))
    assert gltfcheck.find_validator() is None
    with pytest.raises(RuntimeError):
        gltfcheck.validate([textured_box(tmp_path)], tmp_path / "v.json")
