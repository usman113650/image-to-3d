"""FBX 7.4 binary, without Blender: a writer for the export stage and a reader for its read-back check.

The binary layout (the one Blender's and Autodesk's exporters write, version 7400): a 27-byte header, then node
records: end offset (u32), property count (u32), property bytes (u32), name length (u8), name, properties, child
records, and a 13-byte zero record closing any list of children; then a footer. A property is a type code and
its value: Y C I F D L (int16, bool, int32, float32, float64, int64), S R (string, raw bytes: u32 length +
bytes), f d l i b (arrays: u32 count, u32 encoding (1 = zlib), u32 byte length, data).
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path

HEAD = b"Kaydara FBX Binary  \x00\x1a\x00"
VERSION = 7400


@dataclass
class Node:
    name: str
    props: list = field(default_factory=list)
    children: list["Node"] = field(default_factory=list)

    def find(self, name: str) -> "Node | None":
        return next((c for c in self.children if c.name == name), None)

    def all(self, name: str) -> list["Node"]:
        return [c for c in self.children if c.name == name]


# ---------------------------------------------------------------- reading

_SCALAR = {b"Y": "<h", b"C": "<?", b"I": "<i", b"F": "<f", b"D": "<d", b"L": "<q"}
_ARRAY = {b"f": "f4", b"d": "f8", b"l": "i8", b"i": "i4", b"b": "?"}


def read(path: Path) -> Node:
    """The file's node tree under a root node named ""."""
    import numpy as np

    data = Path(path).read_bytes()
    if not data.startswith(HEAD[:20]):
        raise ValueError(f"{path}: not a binary FBX")
    version = struct.unpack_from("<I", data, 23)[0]
    wide = version >= 7500  # 7.5+: u64 offsets and counts
    hdr = struct.Struct("<QQQB" if wide else "<IIIB")

    def prop(pos):
        t = data[pos:pos + 1]
        pos += 1
        if t in _SCALAR:
            fmt = _SCALAR[t]
            return struct.unpack_from(fmt, data, pos)[0], pos + struct.calcsize(fmt)
        if t in (b"S", b"R"):
            n = struct.unpack_from("<I", data, pos)[0]
            raw = data[pos + 4:pos + 4 + n]
            return (raw.decode("utf-8", "replace") if t == b"S" else raw), pos + 4 + n
        if t in _ARRAY:
            n, enc, blen = struct.unpack_from("<III", data, pos)
            raw = data[pos + 12:pos + 12 + blen]
            if enc == 1:
                raw = zlib.decompress(raw)
            arr = (np.frombuffer(raw, np.uint8).astype(bool) if t == b"b"
                   else np.frombuffer(raw, np.dtype("<" + _ARRAY[t])).copy())
            return arr[:n], pos + 12 + blen
        raise ValueError(f"{path}: unknown property type {t!r} at {pos - 1}")

    def node(pos):
        end, nprops, _plen, nlen = hdr.unpack_from(data, pos)
        if end == 0:
            return None, pos + hdr.size
        pos += hdr.size
        name = data[pos:pos + nlen].decode("ascii", "replace")
        pos += nlen
        props = []
        for _ in range(nprops):
            v, pos = prop(pos)
            props.append(v)
        n = Node(name, props)
        while pos < end:
            c, pos = node(pos)
            if c is None:
                break
            n.children.append(c)
        return n, end

    root, pos = Node(""), 27
    while pos < len(data):
        n, pos = node(pos)
        if n is None:
            break
        root.children.append(n)
    return root


def dump(n: Node, depth: int = 0, max_children: int = 40) -> str:
    """The tree as text, arrays shortened (for looking at a file)."""
    import numpy as np

    def show(v):
        if isinstance(v, np.ndarray):
            return f"<{v.dtype}[{len(v)}] {np.array2string(v[:6], precision=4, separator=',')}...>"
        if isinstance(v, bytes):
            return f"<raw {len(v)} B>"
        return repr(v)

    out = []
    for i, c in enumerate(n.children):
        if i == max_children:
            out.append("  " * depth + f"... {len(n.children) - i} more")
            break
        out.append("  " * depth + c.name + ": " + ", ".join(show(v) for v in c.props))
        out.append(dump(c, depth + 1, max_children))
    return "\n".join(x for x in out if x)


# ---------------------------------------------------------------- writing

FILE_ID = bytes.fromhex("28b32aebb624ccc2bfc8b02aa92bfcf1")  # with CREATION_TIME, as Blender writes them: the
CREATION_TIME = "1970-01-01 10:00:00:000"                    # footer id below belongs to this pair
FOOT_ID = bytes.fromhex("fabcab09d0c8d466b176fb831cf7267e")
FOOT_MAGIC = bytes.fromhex("f85a8c6adef5d97eece90ce3758f290b")


class L(int):
    """An int written as int64 (object ids, KTime)."""


def _prop(v) -> bytes:
    import numpy as np

    if isinstance(v, (bool, np.bool_)):
        return b"C" + struct.pack("<?", bool(v))
    if isinstance(v, L):
        return b"L" + struct.pack("<q", v)
    if isinstance(v, (int, np.integer)):
        v = int(v)
        return b"I" + struct.pack("<i", v) if -2**31 <= v < 2**31 else b"L" + struct.pack("<q", v)
    if isinstance(v, (float, np.floating)):
        return b"D" + struct.pack("<d", float(v))
    if isinstance(v, str):
        b = v.encode("utf-8")
        return b"S" + struct.pack("<I", len(b)) + b
    if isinstance(v, (bytes, bytearray)):
        return b"R" + struct.pack("<I", len(v)) + bytes(v)
    if isinstance(v, np.ndarray):
        code = {"f8": b"d", "f4": b"f", "i4": b"i", "i8": b"l", "b1": b"b"}[v.dtype.str[1:]]
        raw = np.ascontiguousarray(v.ravel()).astype(v.dtype.newbyteorder("<")).tobytes()
        enc = 0
        if len(raw) > 128:
            raw, enc = zlib.compress(raw, 6), 1
        return code + struct.pack("<III", v.size, enc, len(raw)) + raw
    raise TypeError(f"can't write {type(v).__name__} as an FBX property")


def _node(buf: bytearray, n: Node) -> None:
    start = len(buf)
    name = n.name.encode("ascii")
    buf += b"\0" * 12 + bytes([len(name)]) + name
    props = b"".join(_prop(p) for p in n.props)
    buf += props
    if n.children or not n.props:  # a list of children, or a node with nothing, ends with a zero record
        for c in n.children:
            _node(buf, c)
        buf += b"\0" * 13
    struct.pack_into("<III", buf, start, len(buf), len(n.props), len(props))


def encode(root: Node, version: int = VERSION) -> bytes:
    """The binary file for a tree of nodes (root's children are the top-level nodes)."""
    buf = bytearray(HEAD + struct.pack("<I", version))
    for c in root.children:
        _node(buf, c)
    buf += b"\0" * 13
    buf += FOOT_ID + b"\0" * 4
    buf += b"\0" * ((-len(buf) % 16) or 16)
    buf += struct.pack("<I", version) + b"\0" * 120 + FOOT_MAGIC
    return bytes(buf)


def N(name, *props, children=()):
    return Node(name, list(props), list(children))


def P(name, ptype, label, flags, *vals):
    return N("P", name, ptype, label, flags, *vals)


def P70(*ps):
    return N("Properties70", children=ps)


@dataclass
class Mesh:
    """One mesh object as written. Axes and units are glTF's (Y up, front +Z, metres), which the file says in
    GlobalSettings (Y up, front +Z, X right; 1 unit = 1 m), so no importer needs a rotation."""
    name: str
    verts: "np.ndarray"  # (n, 3)
    sizes: "np.ndarray"  # corners per polygon
    corners: "np.ndarray"  # vertex index per corner, polygon after polygon
    normals: "np.ndarray | None" = None  # (n, 3) per vertex
    uv: "np.ndarray | None" = None  # (corners, 2), v up
    tangents: "np.ndarray | None" = None  # (corners, 4), w = bitangent sign (MikkTSpace)
    material: "dict | None" = None  # {"name", "basecolor", "roughness", "metallic", "normal": png paths}


# FBX Phong slots the PBR maps go in: the ones Blender's FBX exporter and importer use, which Unity, Unreal
# and Godot read the same way (roughness rides on ShininessExponent, metal on ReflectionFactor)
SLOTS = (("basecolor", "base_color_texture", "DiffuseColor"), ("normal", "normalmap_texture", "NormalMap"),
         ("roughness", "roughness_texture", "ShininessExponent"), ("metallic", "metallic_texture", "ReflectionFactor"))


def _layer_elem(kind, name, mapping, ref, *arrays):
    return N(kind, 0, children=[N("Version", 101), N("Name", name), N("MappingInformationType", mapping),
                                N("ReferenceInformationType", ref), *[N(k, a) for k, a in arrays]])


def _geometry(gid: int, m: Mesh) -> Node:
    import numpy as np

    sizes = np.asarray(m.sizes, np.int64)
    corners = np.asarray(m.corners, np.int64)
    ends = np.cumsum(sizes) - 1
    pvi = corners.astype(np.int32).copy()
    pvi[ends] = ~pvi[ends]
    # Edges: for each distinct edge, the first polygon-vertex it starts at
    starts = np.concatenate([[0], ends[:-1] + 1])
    nxt = np.arange(len(corners)) + 1
    nxt[ends] = starts
    pair = np.sort(np.stack([corners, corners[nxt]], 1), 1)
    _, first = np.unique(pair, axis=0, return_index=True)
    kids = [N("Properties70"), N("GeometryVersion", 124),
            N("Vertices", np.asarray(m.verts, np.float64).ravel()), N("PolygonVertexIndex", pvi),
            N("Edges", np.sort(first).astype(np.int32))]
    layer = []
    if m.normals is not None:
        kids.append(_layer_elem("LayerElementNormal", "", "ByPolygonVertex", "IndexToDirect",
                                ("Normals", np.asarray(m.normals, np.float64).ravel()),
                                ("NormalsIndex", corners.astype(np.int32))))
        layer.append("LayerElementNormal")
    if m.tangents is not None and m.normals is not None:
        t = np.asarray(m.tangents, np.float64)
        nc = np.asarray(m.normals, np.float64)[corners]
        b = np.where(t[:, 3:] < 0, -1.0, 1.0) * np.cross(nc, t[:, :3])
        kids.append(_layer_elem("LayerElementBinormal", "UVMap", "ByPolygonVertex", "Direct", ("Binormals", b.ravel())))
        kids.append(_layer_elem("LayerElementTangent", "UVMap", "ByPolygonVertex", "Direct",
                                ("Tangents", np.ascontiguousarray(t[:, :3]).ravel())))
        layer += ["LayerElementBinormal", "LayerElementTangent"]
    if m.uv is not None:
        uq, idx = np.unique(np.asarray(m.uv, np.float64), axis=0, return_inverse=True)
        kids.append(_layer_elem("LayerElementUV", "UVMap", "ByPolygonVertex", "IndexToDirect",
                                ("UV", uq.ravel()), ("UVIndex", idx.ravel().astype(np.int32))))
        layer.append("LayerElementUV")
    if m.material is not None:
        kids.append(_layer_elem("LayerElementMaterial", "", "AllSame", "IndexToDirect",
                                ("Materials", np.zeros(1, np.int32))))
        layer.append("LayerElementMaterial")
    kids.append(N("Layer", 0, children=[N("Version", 100)] + [
        N("LayerElement", children=[N("Type", k), N("TypedIndex", 0)]) for k in layer]))
    return N("Geometry", L(gid), m.name + "\x00\x01Geometry", "Mesh", children=kids)


def _model(mid: int, m: Mesh) -> Node:
    return N("Model", L(mid), m.name + "\x00\x01Model", "Mesh", children=[
        N("Version", 232),
        P70(P("Lcl Translation", "Lcl Translation", "", "A", 0.0, 0.0, 0.0),
            P("Lcl Rotation", "Lcl Rotation", "", "A", 0.0, 0.0, 0.0),
            P("Lcl Scaling", "Lcl Scaling", "", "A", 1.0, 1.0, 1.0),
            P("DefaultAttributeIndex", "int", "Integer", "", 0), P("InheritType", "enum", "", "", 1)),
        N("MultiLayer", 0), N("MultiTake", 0), N("Shading", True), N("Culling", "CullingOff")])


def _material(mid: int, name: str, metallic: float, roughness: float) -> Node:
    c = lambda k, *v: P(k, "Color", "", "A", *v)  # noqa: E731
    f = lambda k, v: P(k, "Number", "", "A", v)  # noqa: E731
    return N("Material", L(mid), name + "\x00\x01Material", "", children=[
        N("Version", 102), N("ShadingModel", "Phong"), N("MultiLayer", 0),
        P70(c("DiffuseColor", 1.0, 1.0, 1.0), f("DiffuseFactor", 1.0),
            c("EmissiveColor", 0.0, 0.0, 0.0), f("EmissiveFactor", 0.0),
            c("AmbientColor", 0.0, 0.0, 0.0), f("AmbientFactor", 0.0),
            c("SpecularColor", 1.0, 1.0, 1.0), f("SpecularFactor", 0.25),
            f("Shininess", (1.0 - roughness) * 100.0), f("ShininessExponent", (1.0 - roughness) * 100.0),
            c("ReflectionColor", 1.0, 1.0, 1.0), f("ReflectionFactor", metallic))])


def _texture(tid: int, vid: int, tname: str, png: Path, data: bytes):
    fn = png.name
    tex = N("Texture", L(tid), tname + "\x00\x01Texture", "", children=[
        N("Type", "TextureVideoClip"), N("Version", 202), N("TextureName", tname + "\x00\x01Texture"),
        N("Media", fn + "\x00\x01Video"), N("FileName", fn), N("RelativeFilename", fn),
        P70(P("UseMaterial", "bool", "", "", 1))])
    vid_ = N("Video", L(vid), fn + "\x00\x01Video", "Clip", children=[
        N("Type", "Clip"), P70(P("Path", "KString", "Url", "", fn)), N("UseMipMap", 0),
        N("Filename", fn), N("RelativeFilename", fn), N("Content", data)])
    return tex, vid_


def _templates(counts: dict) -> Node:
    def ot(name, count, tmpl=None, *ps):
        kids = [N("Count", count)]
        if tmpl:
            kids.append(N("PropertyTemplate", tmpl, children=[P70(*ps)]))
        return N("ObjectType", name, children=kids)

    v3 = lambda k, *v: P(k, "Vector3D", "Vector", "", *v)  # noqa: E731
    types = [ot("GlobalSettings", 1)]
    if counts.get("Geometry"):
        types.append(ot("Geometry", counts["Geometry"], "FbxMesh",
                        P("Color", "ColorRGB", "Color", "", 0.8, 0.8, 0.8), v3("BBoxMin", 0.0, 0.0, 0.0),
                        v3("BBoxMax", 0.0, 0.0, 0.0), P("Primary Visibility", "bool", "", "", 1),
                        P("Casts Shadows", "bool", "", "", 1), P("Receive Shadows", "bool", "", "", 1)))
    if counts.get("Model"):
        types.append(ot("Model", counts["Model"], "FbxNode",
                        P("QuaternionInterpolate", "enum", "", "", 0), P("RotationOrder", "enum", "", "", 0),
                        P("InheritType", "enum", "", "", 0), v3("PreRotation", 0.0, 0.0, 0.0),
                        v3("PostRotation", 0.0, 0.0, 0.0), v3("RotationOffset", 0.0, 0.0, 0.0),
                        v3("RotationPivot", 0.0, 0.0, 0.0), v3("ScalingOffset", 0.0, 0.0, 0.0),
                        v3("ScalingPivot", 0.0, 0.0, 0.0), v3("GeometricTranslation", 0.0, 0.0, 0.0),
                        v3("GeometricRotation", 0.0, 0.0, 0.0), v3("GeometricScaling", 1.0, 1.0, 1.0),
                        P("Lcl Translation", "Lcl Translation", "", "A", 0.0, 0.0, 0.0),
                        P("Lcl Rotation", "Lcl Rotation", "", "A", 0.0, 0.0, 0.0),
                        P("Lcl Scaling", "Lcl Scaling", "", "A", 1.0, 1.0, 1.0),
                        P("Visibility", "Visibility", "", "A", 1.0),
                        P("Visibility Inheritance", "Visibility Inheritance", "", "", 1)))
    if counts.get("Material"):
        c = lambda k, *v: P(k, "Color", "", "A", *v)  # noqa: E731
        f = lambda k, v: P(k, "Number", "", "A", v)  # noqa: E731
        types.append(ot("Material", counts["Material"], "FbxSurfacePhong",
                        P("ShadingModel", "KString", "", "", "Phong"), P("MultiLayer", "bool", "", "", 0),
                        c("EmissiveColor", 0.0, 0.0, 0.0), f("EmissiveFactor", 1.0),
                        c("AmbientColor", 0.2, 0.2, 0.2), f("AmbientFactor", 1.0),
                        c("DiffuseColor", 0.8, 0.8, 0.8), f("DiffuseFactor", 1.0),
                        c("TransparentColor", 0.0, 0.0, 0.0), f("TransparencyFactor", 0.0), f("Opacity", 1.0),
                        v3("NormalMap", 0.0, 0.0, 0.0), v3("Bump", 0.0, 0.0, 0.0),
                        P("BumpFactor", "double", "Number", "", 1.0),
                        c("SpecularColor", 0.2, 0.2, 0.2), f("SpecularFactor", 1.0),
                        f("Shininess", 20.0), f("ShininessExponent", 20.0),
                        c("ReflectionColor", 0.0, 0.0, 0.0), f("ReflectionFactor", 1.0)))
    if counts.get("Texture"):
        types.append(ot("Texture", counts["Texture"], "FbxFileTexture",
                        P("TextureTypeUse", "enum", "", "", 0), P("AlphaSource", "enum", "", "", 2),
                        P("Texture alpha", "double", "Number", "", 1.0), P("PremultiplyAlpha", "bool", "", "", 1),
                        P("CurrentTextureBlendMode", "enum", "", "", 1), P("CurrentMappingType", "enum", "", "", 0),
                        P("UVSet", "KString", "", "", "default"), P("WrapModeU", "enum", "", "", 0),
                        P("WrapModeV", "enum", "", "", 0), P("UVSwap", "bool", "", "", 0),
                        v3("Translation", 0.0, 0.0, 0.0), v3("Rotation", 0.0, 0.0, 0.0),
                        v3("Scaling", 1.0, 1.0, 1.0), P("UseMaterial", "bool", "", "", 0),
                        P("UseMipMap", "bool", "", "", 0)))
    if counts.get("Video"):
        types.append(ot("Video", counts["Video"], "FbxVideo", P("Path", "KString", "Url", "", ""),
                        P("Width", "int", "Integer", "", 0), P("Height", "int", "Integer", "", 0)))
    total = sum(int(t.find("Count").props[0]) for t in types)
    return N("Definitions", children=[N("Version", 100), N("Count", total)] + types)


def scene(meshes: list[Mesh], creator: str = "i23d", metallic: float = 0.0, roughness: float = 0.5) -> Node:
    """The node tree of a file holding these meshes (each its own object, at the origin)."""
    ids = iter(range(1_000_001, 10_000_000))
    objects, conns = [], []
    counts = {"Geometry": 0, "Model": 0, "Material": 0, "Texture": 0, "Video": 0}
    mats = {}  # material key -> id
    for m in meshes:
        gid, mid = next(ids), next(ids)
        objects += [_geometry(gid, m), _model(mid, m)]
        conns += [N("C", "OO", L(mid), L(0)), N("C", "OO", L(gid), L(mid))]
        counts["Geometry"] += 1
        counts["Model"] += 1
        if m.material is None:
            continue
        key = tuple(str(m.material.get(k)) for k, _, _ in SLOTS)
        if key not in mats:
            matid = next(ids)
            mats[key] = matid
            objects.append(_material(matid, m.material.get("name", "asset"), metallic, roughness))
            counts["Material"] += 1
            for k, tname, slot in SLOTS:
                png = m.material.get(k)
                if png is None:
                    continue
                tid, vid = next(ids), next(ids)
                tex, video = _texture(tid, vid, tname, Path(png), Path(png).read_bytes())
                objects += [tex, video]
                conns += [N("C", "OP", L(tid), L(matid), slot), N("C", "OO", L(vid), L(tid))]
                counts["Texture"] += 1
                counts["Video"] += 1
        conns.append(N("C", "OO", L(mats[key]), L(mid)))

    stamp = [N(k, v) for k, v in (("Version", 1000), ("Year", 1970), ("Month", 1), ("Day", 1), ("Hour", 10),
                                  ("Minute", 0), ("Second", 0), ("Millisecond", 0))]
    info = N("SceneInfo", "GlobalInfo\x00\x01SceneInfo", "UserData", children=[
        N("Type", "UserData"), N("Version", 100),
        N("MetaData", children=[N("Version", 100)] + [N(k, "") for k in ("Title", "Subject", "Author", "Keywords",
                                                                          "Revision", "Comment")]),
        P70(P("Original|ApplicationVendor", "KString", "", "", "i23d"),
            P("Original|ApplicationName", "KString", "", "", creator),
            P("LastSaved|ApplicationVendor", "KString", "", "", "i23d"),
            P("LastSaved|ApplicationName", "KString", "", "", creator))])
    gi = lambda k, v: P(k, "int", "Integer", "", v)  # noqa: E731
    gd = lambda k, v: P(k, "double", "Number", "", v)  # noqa: E731
    return Node("", [], [
        N("FBXHeaderExtension", children=[N("FBXHeaderVersion", 1003), N("FBXVersion", VERSION),
                                          N("EncryptionType", 0), N("CreationTimeStamp", children=stamp),
                                          N("Creator", creator), info]),
        N("FileId", FILE_ID), N("CreationTime", CREATION_TIME), N("Creator", creator),
        N("GlobalSettings", children=[N("Version", 1000), P70(
            gi("UpAxis", 1), gi("UpAxisSign", 1), gi("FrontAxis", 2), gi("FrontAxisSign", 1),
            gi("CoordAxis", 0), gi("CoordAxisSign", 1), gi("OriginalUpAxis", 1), gi("OriginalUpAxisSign", 1),
            gd("UnitScaleFactor", 100.0), gd("OriginalUnitScaleFactor", 100.0),
            P("AmbientColor", "ColorRGB", "Color", "", 0.0, 0.0, 0.0),
            P("DefaultCamera", "KString", "", "", "Producer Perspective"), P("TimeMode", "enum", "", "", 11),
            P("TimeSpanStart", "KTime", "Time", "", L(0)), P("TimeSpanStop", "KTime", "Time", "", L(46186158000)),
            gd("CustomFrameRate", 24.0))]),
        N("Documents", children=[N("Count", 1), N("Document", L(next(ids)), "Scene", "Scene", children=[
            P70(P("SourceObject", "object", "", ""), P("ActiveAnimStackName", "KString", "", "", "")),
            N("RootNode", L(0))])]),
        N("References"),
        _templates(counts),
        N("Objects", children=objects),
        N("Connections", children=conns),
        N("Takes", children=[N("Current", "")]),
    ])


def write(path: Path, meshes: list[Mesh], **kw) -> None:
    Path(path).write_bytes(encode(scene(meshes, **kw)))


# ---------------------------------------------------------------- reading meshes back

def _props70(n: Node | None) -> dict:
    if n is None:
        return {}
    p = n.find("Properties70")
    return {c.props[0]: c.props[4:] for c in (p.children if p else []) if c.name == "P"}


def _layer(geom: Node, kind: str, key: str, corners, ncorner_poly):
    """A layer element's values per corner, whatever its mapping."""
    import numpy as np

    el = geom.find(kind)
    if el is None or el.find(key) is None:
        return None
    vals = np.asarray(el.find(key).props[0], np.float64)
    width = {"Normals": 3, "Binormals": 3, "Tangents": 3, "UV": 2}[key]
    vals = vals.reshape(-1, width)
    mapping = el.find("MappingInformationType").props[0]
    ref = el.find("ReferenceInformationType").props[0]
    idx_node = el.find(key + "Index") or el.find(key.rstrip("s") + "Index")
    if ref in ("IndexToDirect", "Index") and idx_node is not None:
        vals = vals[np.asarray(idx_node.props[0], np.int64)]
    if mapping == "ByPolygonVertex":
        return vals
    if mapping in ("ByVertex", "ByVertice"):
        return vals[corners]
    if mapping == "ByPolygon":
        return np.repeat(vals, ncorner_poly, axis=0)
    if mapping == "AllSame":
        return np.repeat(vals[:1], len(corners), axis=0)
    raise ValueError(f"{kind}: mapping {mapping} not read")


def _rot(deg) -> "np.ndarray":
    """Euler XYZ (FBX's default order, degrees) as a matrix acting on column vectors."""
    import numpy as np

    x, y, z = np.radians(deg)
    rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    return rz @ ry @ rx


def meshes(root: Node) -> dict:
    """What an importer gets from the file: per mesh object its name, vertices (metres, Y up: the file's own
    transforms and unit applied), polygon sizes and corners, and per corner its normal, tangent, binormal and
    UV; per material the image on each slot. {"objects": [...], "materials": {...}, "axes": {...}}"""
    import numpy as np

    gs = _props70(root.find("GlobalSettings"))
    unit = float(gs.get("UnitScaleFactor", [1.0])[0]) / 100.0
    axes = {k: int(gs[k][0]) for k in ("UpAxis", "UpAxisSign", "FrontAxis", "FrontAxisSign", "CoordAxis",
                                       "CoordAxisSign") if k in gs}
    objs = {int(o.props[0]): o for o in (root.find("Objects") or Node("")).children}
    kids, parents = {}, {}
    for c in (root.find("Connections") or Node("")).children:
        a, b = int(c.props[1]), int(c.props[2])
        kids.setdefault(b, []).append((a, c.props[3] if len(c.props) > 3 else None))
        parents.setdefault(a, []).append(b)

    def label(o):
        return o.props[1].split("\x00\x01")[0]

    def image(tid):
        """(file name, (w, h) of its embedded or neighbouring image, bytes) for a Texture object."""
        for vid, _ in kids.get(tid, []):
            v = objs.get(vid)
            if v is not None and v.name == "Video":
                content = v.find("Content")
                data = content.props[0] if content is not None and content.props else b""
                fn = (v.find("RelativeFilename") or v.find("Filename")).props[0]
                return fn, data
        t = objs[tid]
        return (t.find("RelativeFilename") or t.find("FileName")).props[0], b""

    mats = {}
    for oid, o in objs.items():
        if o.name != "Material":
            continue
        slots = {}
        for tid, slot in kids.get(oid, []):
            if objs.get(tid) is not None and objs[tid].name == "Texture" and slot:
                fn, data = image(tid)
                slots[slot] = {"file": fn, "bytes": data}
        mats[oid] = {"name": label(o), "slots": slots, "props": _props70(o)}

    out = []
    for oid, o in objs.items():
        if o.name != "Model":
            continue
        geom = next((objs[g] for g, _ in kids.get(oid, []) if objs.get(g) is not None
                     and objs[g].name == "Geometry"), None)
        if geom is None:
            continue
        V = np.asarray(geom.find("Vertices").props[0], np.float64).reshape(-1, 3)
        pvi = np.asarray(geom.find("PolygonVertexIndex").props[0], np.int64)
        ends = pvi < 0
        corners = np.where(ends, ~pvi, pvi)
        e = np.nonzero(ends)[0]
        sizes = np.diff(np.concatenate([[-1], e]))
        rec = {"name": label(o), "sizes": sizes, "corners": corners}
        for key, kind in (("normals", "LayerElementNormal"), ("tangents", "LayerElementTangent"),
                          ("binormals", "LayerElementBinormal"), ("uv", "LayerElementUV")):
            k2 = {"normals": "Normals", "tangents": "Tangents", "binormals": "Binormals", "uv": "UV"}[key]
            rec[key] = _layer(geom, kind, k2, corners, sizes)
        # the object's transform (translation, rotation, scale; pivots and pre/post rotation aren't written by
        # us or by Blender), then the file's unit
        p = _props70(o)
        R = _rot(p.get("Lcl Rotation", (0.0, 0.0, 0.0)))
        S = np.asarray(p.get("Lcl Scaling", (1.0, 1.0, 1.0)), np.float64)
        Tr = np.asarray(p.get("Lcl Translation", (0.0, 0.0, 0.0)), np.float64)
        rec["verts"] = ((V * S) @ R.T + Tr) * unit
        Rn = R @ np.diag(1.0 / S)  # normals: inverse transpose of R S
        for key in ("normals", "tangents", "binormals"):
            if rec[key] is not None:
                M = Rn if key == "normals" else R @ np.diag(S)
                v = rec[key] @ M.T
                rec[key] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-30)
        rec["materials"] = [mats[m]["name"] for m, _ in kids.get(oid, []) if m in mats]
        rec["slots"] = {}
        for m, _ in kids.get(oid, []):
            if m in mats:
                rec["slots"].update(mats[m]["slots"])
        out.append(rec)
    return {"objects": out, "materials": mats, "axes": axes, "unit_m": unit}
