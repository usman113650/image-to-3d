"""Read a real size from plain words: "about 90 cm tall", "60cm wide", "1.2 m", "3 ft long", "5 ft 6 in tall".

Axes follow glTF: +Y up, +Z towards the viewer (the object's front), +X to the object's left as seen from
the front, i.e. the viewer's right.
  tall / high / height       -> y
  wide / width / across      -> x
  deep / depth               -> z
  long / length / no word    -> the longest side
"""
from __future__ import annotations

import re
from dataclasses import dataclass

UNITS = {
    "mm": 0.001, "millimetre": 0.001, "millimetres": 0.001, "millimeter": 0.001, "millimeters": 0.001,
    "cm": 0.01, "centimetre": 0.01, "centimetres": 0.01, "centimeter": 0.01, "centimeters": 0.01,
    "m": 1.0, "metre": 1.0, "metres": 1.0, "meter": 1.0, "meters": 1.0,
    "in": 0.0254, "inch": 0.0254, "inches": 0.0254, '"': 0.0254,
    "ft": 0.3048, "foot": 0.3048, "feet": 0.3048, "'": 0.3048,
}
AXES = {
    "tall": "y", "high": "y", "height": "y",
    "wide": "x", "width": "x", "across": "x",
    "deep": "z", "depth": "z",
    "long": "longest", "length": "longest",
}
FILLER = {"about", "around", "roughly", "approx", "approximately", "~", "circa", "ca", "is", "it", "its",
          "it's", "the", "object", "of", "in", "a", "at", "maybe", "nearly", "almost"}

_UNIT_RE = "|".join(sorted((re.escape(u) for u in UNITS), key=len, reverse=True))
_MEASURE = re.compile(rf"(\d+(?:[.,]\d+)?)\s*({_UNIT_RE})(?![a-z])", re.I)


@dataclass(frozen=True)
class Size:
    metres: float
    axis: str  # "x", "y", "z" or "longest"
    text: str

    def describe(self) -> str:
        names = {"x": "wide", "y": "tall", "z": "deep", "longest": "on its longest side"}
        return f"{self.metres:g} m {names[self.axis]}"


class SizeError(ValueError):
    pass


def parse_size(text: str) -> Size:
    s = text.strip().lower().replace("’", "'").replace("”", '"')
    if not s:
        raise SizeError("no size given")
    if re.search(r"\d\s*[x×]\s*\d", s):
        raise SizeError(f"{text!r}: give one measurement and what it measures, e.g. '90 cm tall'")
    parts = list(_MEASURE.finditer(s))
    if not parts:
        if re.search(r"\d", s):
            raise SizeError(f"{text!r}: say the unit, e.g. '90 cm tall' (mm, cm, m, in, ft)")
        raise SizeError(f"{text!r}: no number found; e.g. '90 cm tall'")
    metres = 0.0
    for m in parts:  # several parts only make sense as one length: "5 ft 6 in"
        metres += float(m.group(1).replace(",", ".")) * UNITS[m.group(2).lower()]
    if len(parts) > 1 and not all(UNITS[m.group(2).lower()] in (0.3048, 0.0254) for m in parts):
        raise SizeError(f"{text!r}: give one measurement, e.g. '90 cm tall'")
    rest = _MEASURE.sub(" ", s)
    words = re.findall(r"[a-z~']+", rest)
    axes = {AXES[w] for w in words if w in AXES}
    unknown = [w for w in words if w not in AXES and w not in FILLER]
    if len(axes) > 1:
        raise SizeError(f"{text!r}: give one direction (tall, wide, deep or long)")
    if unknown:
        raise SizeError(f"{text!r}: did not understand {' '.join(unknown)!r}; e.g. '90 cm tall', '60 cm wide'")
    if not 0.001 <= metres <= 100:
        raise SizeError(f"{text!r} is {metres:g} m; objects from 1 mm to 100 m are supported")
    return Size(metres=round(metres, 6), axis=axes.pop() if axes else "longest", text=text)
