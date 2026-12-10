"""Deliberately broken copies of a .glb, for checking that a validator catches each kind of damage.

BREAKS maps a name to (break function, the error code the Khronos validator gives for it). Each function takes
the parsed file (JSON dict, BIN bytearray) and changes it in place; `raw` breaks change the finished bytes.
Every break needs only what our .glb writer always writes (positions, normals, tangents, UVs, indices, one
textured material), so it applies to any exported asset.
"""
from __future__ import annotations

import json
import struct

import numpy as np


def parse(data: bytes) -> tuple[dict, bytearray]:
    jlen = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:20 + jlen])
    blen = struct.unpack_from("<I", data, 20 + jlen)[0]
    return doc, bytearray(data[28 + jlen:28 + jlen + blen])


def build(doc: dict, bin_: bytes) -> bytes:
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    bin_ = bytes(bin_) + b"\0" * (-len(bin_) % 4)
    total = 12 + 8 + len(js) + 8 + len(bin_)
    return (struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
            + struct.pack("<II", len(bin_), 0x004E4942) + bin_)


def _prim(doc):
    return doc["meshes"][0]["primitives"][0]


def _array(doc, bin_, ai):
    """A writable numpy view of accessor ai's data in bin_ (tightly packed, as our writer stores it)."""
    a = doc["accessors"][ai]
    v = doc["bufferViews"][a["bufferView"]]
    dt = {5126: np.float32, 5123: np.uint16, 5125: np.uint32}[a["componentType"]]
    n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
    off = v.get("byteOffset", 0) + a.get("byteOffset", 0)
    return np.frombuffer(memoryview(bin_)[off:off + a["count"] * n * np.dtype(dt).itemsize], dt).reshape(-1, n)


def _attr(name):
    return lambda doc, bin_: _array(doc, bin_, _prim(doc)["attributes"][name])


def index_oob(doc, bin_):
    idx = _array(doc, bin_, _prim(doc)["indices"])
    nv = doc["accessors"][_prim(doc)["attributes"]["POSITION"]]["count"]
    idx[5, 0] = nv  # one past the last vertex
    doc["accessors"][_prim(doc)["indices"]]["max"] = [nv]  # keep max honest so only the range is wrong


def normal_long(doc, bin_):
    _attr("NORMAL")(doc, bin_)[3] *= 2.0


def tangent_sign(doc, bin_):
    _attr("TANGENT")(doc, bin_)[7, 3] = 0.5


def position_nan(doc, bin_):
    _attr("POSITION")(doc, bin_)[2, 1] = np.nan


def max_wrong(doc, bin_):
    a = doc["accessors"][_prim(doc)["attributes"]["POSITION"]]
    a["max"] = [x + 0.25 for x in a["max"]]


def accessor_too_long(doc, bin_):
    for k in ("POSITION", "NORMAL", "TANGENT", "TEXCOORD_0"):
        doc["accessors"][_prim(doc)["attributes"][k]]["count"] += 10


def view_too_long(doc, bin_):
    v = doc["bufferViews"][doc["accessors"][_prim(doc)["attributes"]["NORMAL"]]["bufferView"]]
    v["byteLength"] = doc["buffers"][0]["byteLength"]


def bad_buffer_view_ref(doc, bin_):
    doc["accessors"][_prim(doc)["attributes"]["NORMAL"]]["bufferView"] = len(doc["bufferViews"]) + 3


def bad_texture_ref(doc, bin_):
    doc["materials"][0]["normalTexture"]["index"] = len(doc["textures"]) + 1


def missing_texcoord(doc, bin_):
    doc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["texCoord"] = 1


def unequal_counts(doc, bin_):
    doc["accessors"][_prim(doc)["attributes"]["TEXCOORD_0"]]["count"] -= 1


def wrong_mime(doc, bin_):
    doc["images"][0]["mimeType"] = "image/jpeg"


def rotation_non_unit(doc, bin_):
    doc["nodes"][0]["rotation"] = [0.0, 0.5, 0.0, 0.5]


def node_loop(doc, bin_):
    doc["nodes"][0]["children"] = [0]


def no_asset_version(doc, bin_):
    del doc["asset"]["version"]


def index_float(doc, bin_):
    doc["accessors"][_prim(doc)["indices"]]["componentType"] = 5126


def required_unused(doc, bin_):
    doc["extensionsRequired"] = ["KHR_texture_transform"]


def roughness_out_of_range(doc, bin_):
    doc["materials"][0]["pbrMetallicRoughness"]["roughnessFactor"] = 2.0


def bad_scene(doc, bin_):
    doc["scene"] = 5


def bad_magic(data: bytes) -> bytes:
    return b"gLTF" + data[4:]


def length_mismatch(data: bytes) -> bytes:
    return data[:8] + struct.pack("<I", len(data) + 16) + data[12:]


def truncated(data: bytes) -> bytes:
    return data[:len(data) // 2]


BREAKS = {  # name: (function, raw bytes?, the Khronos validator's code)
    "bad_magic": (bad_magic, True, "GLB_INVALID_MAGIC"),
    "length_mismatch": (length_mismatch, True, "GLB_LENGTH_MISMATCH"),
    "truncated": (truncated, True, "GLB_UNEXPECTED_END_OF_CHUNK_DATA"),
    "no_asset_version": (no_asset_version, False, "UNDEFINED_PROPERTY"),
    "bad_scene": (bad_scene, False, "UNRESOLVED_REFERENCE"),
    "bad_buffer_view_ref": (bad_buffer_view_ref, False, "UNRESOLVED_REFERENCE"),
    "bad_texture_ref": (bad_texture_ref, False, "UNRESOLVED_REFERENCE"),
    "view_too_long": (view_too_long, False, "BUFFER_VIEW_TOO_LONG"),
    "accessor_too_long": (accessor_too_long, False, "ACCESSOR_TOO_LONG"),
    "unequal_counts": (unequal_counts, False, "MESH_PRIMITIVE_UNEQUAL_ACCESSOR_COUNT"),
    "index_oob": (index_oob, False, "ACCESSOR_INDEX_OOB"),
    "index_float": (index_float, False, "MESH_PRIMITIVE_INDICES_ACCESSOR_INVALID_FORMAT"),
    "position_nan": (position_nan, False, "ACCESSOR_INVALID_FLOAT"),
    "max_wrong": (max_wrong, False, "ACCESSOR_MAX_MISMATCH"),
    "normal_long": (normal_long, False, "ACCESSOR_VECTOR3_NON_UNIT"),
    "tangent_sign": (tangent_sign, False, "ACCESSOR_INVALID_SIGN"),
    "missing_texcoord": (missing_texcoord, False, "MESH_PRIMITIVE_TOO_FEW_TEXCOORDS"),
    "roughness_out_of_range": (roughness_out_of_range, False, "VALUE_NOT_IN_RANGE"),
    "wrong_mime": (wrong_mime, False, "IMAGE_MIME_TYPE_INVALID"),
    "rotation_non_unit": (rotation_non_unit, False, "ROTATION_NON_UNIT"),
    "node_loop": (node_loop, False, "NODE_LOOP"),
    "required_unused": (required_unused, False, "UNUSED_EXTENSION_REQUIRED"),
}


def broken(data: bytes, name: str) -> bytes:
    """A copy of the .glb bytes with one break applied."""
    fn, raw, _ = BREAKS[name]
    if raw:
        return fn(data)
    doc, bin_ = parse(data)
    fn(doc, bin_)
    return build(doc, bin_)
