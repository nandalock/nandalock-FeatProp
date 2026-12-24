"""只读取 STEP 面级显式胶位色。其余颜色不参与分型面判断。"""
from __future__ import annotations

import mmap
import re
from pathlib import Path

_RGB = re.compile(rb"#(\d+)\s*=\s*COLOUR_RGB\s*\(\s*'(?:[^']|'')*'\s*,([^;]+?)\)\s*;")
_LINKS = (
    b"FILL_AREA_STYLE_COLOUR", b"FILL_AREA_STYLE", b"SURFACE_STYLE_FILL_AREA",
    b"SURFACE_SIDE_STYLE", b"SURFACE_STYLE_USAGE", b"PRESENTATION_STYLE_ASSIGNMENT",
)
_STYLE = re.compile(rb"#(\d+)\s*=\s*(" + b"|".join(_LINKS) + rb")\s*\(([^;]+)\)\s*;")
_ITEM = re.compile(rb"=\s*STYLED_ITEM\s*\(\s*'(?:[^']|'')*'\s*,\s*\(\s*#(\d+)\s*\)\s*,\s*#(\d+)\s*\)\s*;")


def _glue_entities(data, rgb):
    target = set()
    for hit in _RGB.finditer(data):
        try:
            values = tuple(round(255 * float(x)) for x in hit[2].split(b","))
        except (ValueError, OverflowError):
            continue
        if values == tuple(rgb):
            target.add(hit[1])
    if not target:
        return set()
    by_type = {name: [] for name in _LINKS}
    for hit in _STYLE.finditer(data):
        by_type[hit[2]].append((hit[1], re.findall(rb"#(\d+)", hit[3])))
    for name in _LINKS:
        target = {key for key, refs in by_type[name] if target.intersection(refs)}
    return {int(hit[2]) for hit in _ITEM.finditer(data) if hit[1] in target}


def glue_from_step(model, rgb):
    path = Path(model.path or "")
    if path.suffix.lower() not in {".step", ".stp"} or not path.is_file():
        return frozenset()
    with path.open("rb") as stream:
        if not stream.peek(1):
            return frozenset()
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            entities = _glue_entities(data, rgb)
    return frozenset(i for i, f in model.faces.items() if f.step_face_id in entities)
