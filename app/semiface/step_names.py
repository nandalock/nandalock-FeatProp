"""Read PowerMILL-compatible surface names from a STEP Part 21 file.

Ported from PmSurfaceInfoEditor (C#):

- Part 21 entity scan / argument parsing.
- ``SHELL_BASED_SURFACE_MODEL`` / ``OPEN_SHELL`` / ``CLOSED_SHELL`` names.
- ``ADVANCED_FACE`` boundary vertex bbox, used to verify or recover the
  correspondence between the STEP face order and the OCC face ids.

The Autodesk STEP exporter writes the PowerMILL component name on
``SHELL_BASED_SURFACE_MODEL`` (or ``OPEN_SHELL``).  That name is the same
string PowerMILL shows as the surface name, so it can be used as the stable
face identity instead of the list position.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Iterator

import numpy as np

if TYPE_CHECKING:
    from .geometry import Face, Model


class Ref(int):
    """A STEP ``#123`` reference (int subclass, easy to store in lists)."""


@dataclass
class StepFaceRecord:
    name: str
    shell_id: int
    face_id: int
    source: str                      # sbsm / shell / synth
    bbox_min: tuple[float, float, float] | None = None
    bbox_max: tuple[float, float, float] | None = None


# Entity types we need for names and bbox.  Everything else is discarded while
# scanning, so a large STEP file does not build a full 26k-entity Python graph.
_NEEDED_TYPES = {
    "SHELL_BASED_SURFACE_MODEL",
    "OPEN_SHELL",
    "CLOSED_SHELL",
    "ADVANCED_FACE",
    "FACE_OUTER_BOUND",
    "FACE_BOUND",
    "EDGE_LOOP",
    "ORIENTED_EDGE",
    "EDGE_CURVE",
    "VERTEX_POINT",
    "CARTESIAN_POINT",
}


@dataclass
class _EntityStore:
    types: dict[int, str] = field(default_factory=dict)
    args: dict[int, list] = field(default_factory=dict)
    order: dict[str, list[int]] = field(default_factory=dict)
    all_order: list[tuple[int, str]] = field(default_factory=list)
    face_positions: dict[int, int] = field(default_factory=dict)
    entity_count: int = 0

    def add(self, eid: int, etype: str, args: list) -> None:
        self.types[eid] = etype
        self.args[eid] = args
        self.order.setdefault(etype, []).append(eid)
        self.all_order.append((eid, etype))

    def get(self, eid: int, etype: str) -> list | None:
        if self.types.get(eid) != etype:
            return None
        return self.args.get(eid)


def _iter_entity_bodies(text: str) -> Iterator[tuple[int, str]]:
    """Yield ``(id, body)`` for each ``#id = body;`` record in the DATA section."""
    m = re.search(r"\bDATA\s*;", text)
    i = m.end() if m else 0
    n = len(text)
    while i < n:
        c = text[i]
        if c.isspace():
            i += 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            end = text.find("*/", i + 2)
            i = n if end < 0 else end + 2
            continue
        if text.startswith("ENDSEC", i):
            break
        if c != "#":
            i += 1
            continue

        i += 1
        j = i
        while j < n and text[j].isdigit():
            j += 1
        if j == i:
            continue
        eid = int(text[i:j])
        i = j
        while i < n and text[i].isspace():
            i += 1
        if i >= n or text[i] != "=":
            continue
        i += 1
        body_start = i
        in_string = False
        while i < n:
            ch = text[i]
            if in_string:
                if ch == "'":
                    if i + 1 < n and text[i + 1] == "'":
                        i += 2
                        continue
                    in_string = False
                i += 1
                continue
            if ch == "'":
                in_string = True
                i += 1
                continue
            if ch == ";":
                yield eid, text[body_start:i].strip()
                i += 1
                break
            i += 1


class _ArgsParser:
    """Parse a single entity's argument list."""

    def __init__(self, text: str):
        self.text = text
        self.i = 0
        self.n = len(text)

    def parse(self) -> list:
        values = []
        while self.i < self.n:
            c = self.text[self.i]
            if c.isspace() or c == ",":
                self.i += 1
                continue
            if c == ")":
                self.i += 1
                continue
            values.append(self._value())
        return values

    def _value(self):
        while self.i < self.n and self.text[self.i].isspace():
            self.i += 1
        if self.i >= self.n:
            return None
        c = self.text[self.i]

        if c == "'":
            return self._string()
        if c == "#":
            self.i += 1
            start = self.i
            while self.i < self.n and self.text[self.i].isdigit():
                self.i += 1
            return Ref(int(self.text[start:self.i]))
        if c == "(":
            self.i += 1
            out = self.parse()
            if self.i < self.n and self.text[self.i] == ")":
                self.i += 1
            return out
        if c in "$*":
            self.i += 1
            return None
        if c == ".":
            self.i += 1
            start = self.i
            while self.i < self.n and self.text[self.i] != ".":
                self.i += 1
            value = self.text[start:self.i]
            if self.i < self.n:
                self.i += 1
            return value
        if c.isdigit() or c in "+-":
            start = self.i
            self.i += 1
            while self.i < self.n and (self.text[self.i].isdigit() or
                                        self.text[self.i] in ".+-Ee"):
                self.i += 1
            try:
                return float(self.text[start:self.i])
            except ValueError:
                return None
        if c.isalpha() or c == "_":
            start = self.i
            while self.i < self.n and (self.text[self.i].isalnum() or
                                        self.text[self.i] == "_"):
                self.i += 1
            name = self.text[start:self.i]
            while self.i < self.n and self.text[self.i].isspace():
                self.i += 1
            if self.i < self.n and self.text[self.i] == "(":
                self.i += 1
                inner = self.parse()
                if self.i < self.n and self.text[self.i] == ")":
                    self.i += 1
                return inner[0] if len(inner) == 1 else inner
            return None
        self.i += 1
        return None

    def _string(self) -> str:
        self.i += 1
        out: list[str] = []
        while self.i < self.n:
            c = self.text[self.i]
            if c == "'":
                if self.i + 1 < self.n and self.text[self.i + 1] == "'":
                    out.append("'")
                    self.i += 2
                    continue
                self.i += 1
                break
            if c == "\\" and self.i + 4 <= self.n and self.text[self.i:self.i + 4].upper() == "\\X2\\":
                self.i += 4
                hexes = []
                while self.i + 4 <= self.n and self.text[self.i:self.i + 4].upper() != "\\X0\\":
                    hexes.append(self.text[self.i:self.i + 4])
                    self.i += 4
                if self.i + 4 <= self.n:
                    self.i += 4
                for h in hexes:
                    if re.fullmatch(r"[0-9A-Fa-f]{4}", h):
                        out.append(chr(int(h, 16)))
                continue
            if c == "\\" and self.i + 4 <= self.n and self.text[self.i:self.i + 4].upper() == "\\X4\\":
                self.i += 4
                hexes = []
                while self.i + 8 <= self.n and self.text[self.i:self.i + 8].upper() != "\\X0\\":
                    hexes.append(self.text[self.i:self.i + 8])
                    self.i += 8
                if self.i + 4 <= self.n:
                    self.i += 4
                for h in hexes:
                    if re.fullmatch(r"[0-9A-Fa-f]{8}", h):
                        out.append(chr(int(h, 16)))
                continue
            # Other Part 21 control sequences: drop the control token.
            if c == "\\" and self.i + 2 <= self.n:
                out.append(self.text[self.i + 1])
                self.i += 2
                continue
            out.append(c)
            self.i += 1
        return "".join(out)


def _parse_body(body: str) -> tuple[str, list] | None:
    """Return ``(type, args)`` for a simple entity body, or None for complex."""
    body = body.strip()
    if not body or body.startswith("("):
        return None
    m = re.match(r"([A-Za-z0-9_]+)\s*\(", body)
    if not m:
        return None
    etype = m.group(1)
    if etype not in _NEEDED_TYPES:
        return (etype, [])
    args_start = m.end()
    args_end = body.rfind(")")
    if args_end < args_start:
        return None
    return etype, _ArgsParser(body[args_start:args_end]).parse()


def _normalize_name(name: str) -> str:
    # STEP exporters wrap long names across lines; PowerMILL names have no
    # whitespace.  Remove all whitespace, matching the C# NameHelper.Normalize
    # plus the newline handling the exporter needs.
    return "".join((name or "").split())


def _refs(value) -> list[int]:
    if isinstance(value, Ref):
        return [int(value)]
    if isinstance(value, list):
        out = []
        for v in value:
            out.extend(_refs(v))
        return out
    return []


def _parse_entities(path: str, *, names_only: bool = False) -> _EntityStore:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    store = _EntityStore()
    needed = {"SHELL_BASED_SURFACE_MODEL", "OPEN_SHELL", "CLOSED_SHELL"} if names_only else _NEEDED_TYPES
    for position, (eid, body) in enumerate(_iter_entity_bodies(text), 1):
        store.entity_count = position
        # Cheap prefix check before parsing args.
        m = re.match(r"\s*([A-Za-z0-9_]+)\s*\(", body)
        if not m:
            continue
        entity_type = m.group(1)
        if names_only and entity_type == "ADVANCED_FACE":
            store.face_positions[eid] = position
        if entity_type not in needed:
            continue
        parsed = _parse_body(body)
        if parsed is None:
            continue
        etype, args = parsed
        store.add(eid, etype, args)
    return store


def _points(store: _EntityStore) -> dict[int, tuple[float, float, float]]:
    points: dict[int, tuple[float, float, float]] = {}
    for eid in store.order.get("CARTESIAN_POINT", []):
        args = store.args[eid]
        if len(args) < 2 or not isinstance(args[1], list) or len(args[1]) < 3:
            continue
        try:
            points[eid] = (float(args[1][0]), float(args[1][1]), float(args[1][2]))
        except (TypeError, ValueError):
            continue
    return points


def _face_bounds(store: _EntityStore, points: dict[int, tuple[float, float, float]],
                 face_id: int) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    face_args = store.get(face_id, "ADVANCED_FACE")
    if face_args is None or len(face_args) < 2:
        return None

    queue = _refs(face_args[1])
    visited: set[int] = set()
    lo = [float("inf")] * 3
    hi = [float("-inf")] * 3
    count = 0

    while queue and len(visited) < 4000:
        eid = queue.pop()
        if eid in visited:
            continue
        visited.add(eid)
        etype = store.types.get(eid)
        if etype is None:
            continue
        args = store.args[eid]

        if etype == "VERTEX_POINT":
            if len(args) >= 2 and isinstance(args[1], Ref):
                p = points.get(int(args[1]))
                if p is not None:
                    for k in range(3):
                        lo[k] = min(lo[k], p[k])
                        hi[k] = max(hi[k], p[k])
                    count += 1
            continue
        if etype == "CARTESIAN_POINT":
            p = points.get(eid)
            if p is not None:
                for k in range(3):
                    lo[k] = min(lo[k], p[k])
                    hi[k] = max(hi[k], p[k])
                count += 1
            continue
        if etype == "EDGE_CURVE":
            for idx in (1, 2):
                if len(args) > idx and isinstance(args[idx], Ref):
                    queue.append(int(args[idx]))
            continue

        if etype not in ("FACE_OUTER_BOUND", "FACE_BOUND", "EDGE_LOOP", "ORIENTED_EDGE"):
            continue
        for value in args:
            queue.extend(_refs(value))

    if count == 0:
        return None
    return (tuple(lo), tuple(hi))


def read_step_faces(path: str, compute_bounds: bool = True) -> list[StepFaceRecord]:
    """Return one record per shell face, in STEP shell/face order.

    Names come from ``SHELL_BASED_SURFACE_MODEL`` when present, otherwise from
    ``OPEN_SHELL`` / ``CLOSED_SHELL``.  Unnamed shells use the same synthesized
    ``st{shell}_{face}`` name as PowerMILL's original-CAD import.
    """
    return _face_records(_parse_entities(path, names_only=not compute_bounds), compute_bounds)


def _face_records(store: _EntityStore, compute_bounds: bool) -> list[StepFaceRecord]:
    points = _points(store) if compute_bounds else {}

    # PowerMILL names are on SHELL_BASED_SURFACE_MODEL for Autodesk exports.
    sbsm_names: dict[int, str] = {}
    for eid in store.order.get("SHELL_BASED_SURFACE_MODEL", []):
        args = store.args[eid]
        if not args:
            continue
        name = _normalize_name(args[0]) if isinstance(args[0], str) else ""
        if not name:
            continue
        for shell_id in (_refs(args[1]) if len(args) > 1 else []):
            sbsm_names.setdefault(shell_id, name)

    records: list[StepFaceRecord] = []
    seen_faces: set[int] = set()
    for shell_id, etype in store.all_order:
        if etype not in ("OPEN_SHELL", "CLOSED_SHELL"):
            continue
        args = store.args[shell_id]
        if len(args) < 2:
            continue
        shell_name = _normalize_name(args[0]) if isinstance(args[0], str) else ""
        name = sbsm_names.get(shell_id) or shell_name
        source = "sbsm" if sbsm_names.get(shell_id) else ("shell" if shell_name else "synth")
        face_ids = _refs(args[1])
        for face_id in face_ids:
            if face_id in seen_faces:
                continue
            seen_faces.add(face_id)
            face_name = name if name else f"st{shell_id}_{face_id}"
            bounds = _face_bounds(store, points, face_id) if compute_bounds else None
            records.append(StepFaceRecord(
                name=face_name,
                shell_id=shell_id,
                face_id=face_id,
                source=source,
                bbox_min=bounds[0] if bounds else None,
                bbox_max=bounds[1] if bounds else None,
            ))
    return records


def _calibrate_offset(reader, original_faces, records, store) -> int | None:
    """Calibrate the OCC-face-index -> ordered STEP-face offset from a few samples."""
    try:
        step_model = reader.StepModel()
        transfer = reader.WS().TransferReader()
    except Exception:
        return None
    if step_model is None or transfer is None:
        return None

    n = original_faces.Size()
    if n <= 0 or len(records) != n:
        return None

    # Keep the entity wrappers alive: their hash is used as the identity key.
    alive: list[object] = []
    eid_by_hash: dict[int, int] = {}
    for face_id, position in store.face_positions.items():
        try:
            entity = step_model.Entity(position)
        except Exception:
            continue
        if entity is None or entity.DynamicType().Name() != "StepShape_AdvancedFace":
            continue
        alive.append(entity)
        eid_by_hash[hash(entity)] = face_id
    if not eid_by_hash:
        return None

    position_by_eid = {rec.face_id: i for i, rec in enumerate(records)}
    candidates = {1, max(1, n // 10), max(1, n // 4), max(1, n // 2),
                  max(1, 3 * n // 4), n, 10, 100, 1000, 3000}
    samples = sorted(i for i in candidates if 1 <= i <= n)
    offsets = []
    for face_index in samples:
        try:
            entity = transfer.EntityFromShapeResult(original_faces.FindKey(face_index), 1)
        except Exception:
            continue
        eid = eid_by_hash.get(hash(entity)) if entity is not None else None
        position = position_by_eid.get(eid) if eid is not None else None
        if position is None:
            continue
        offset = face_index - position - 1
        if offset >= 0:
            offsets.append(offset)
    if not offsets:
        return None

    counts = Counter(offsets)
    best, count = counts.most_common(1)[0]
    required = 5 if len(offsets) >= 5 else len(offsets)
    if count < required or not (0 <= best < n):
        return None
    top = counts.most_common(2)
    if len(top) > 1 and top[0][1] == top[1][1]:
        return None
    return best


def read_transferred_step_faces(path: str, reader, original_faces) -> dict[int, StepFaceRecord]:
    """Map STEP face entities onto OCC face indexes before sewing.

    Only a handful of ``EntityFromShapeResult`` samples are used to calibrate
    the index offset; the full per-face exact lookup is too slow on large STEP
    files. The returned mapping is partial when prefix faces have no entity.
    """
    store = _parse_entities(path, names_only=True)
    try:
        step_model = reader.StepModel()
    except Exception:
        return {}
    if step_model is None or store.entity_count != step_model.NbEntities():
        return {}
    records = sorted(_face_records(store, compute_bounds=False), key=lambda rec: rec.face_id)
    if len(records) != original_faces.Size():
        return {}

    offset = _calibrate_offset(reader, original_faces, records, store)
    if offset is None:
        return {}

    n = original_faces.Size()
    mapped: dict[int, StepFaceRecord] = {}
    for face_id in range(1, n + 1):
        position = face_id - offset - 1
        if 0 <= position < len(records):
            mapped[face_id] = records[position]
    return mapped


def _bbox_contained(face: Face, bmin: Iterable[float], bmax: Iterable[float], tol: float) -> bool:
    """True when the STEP boundary bbox sits inside the OCC face bbox.

    The text boundary walk can miss seam/poly edges and therefore produce a
    smaller bbox than OCC.  Containment is the reliable order check; exact
    equality is not required.
    """
    try:
        lo = tuple(float(x) for x in bmin)
        hi = tuple(float(x) for x in bmax)
    except (TypeError, ValueError):
        return False
    return all(float(face.bbox_min[k]) - tol <= lo[k] and
               hi[k] <= float(face.bbox_max[k]) + tol for k in range(3))


def _bbox_score(face: Face, bmin, bmax) -> float:
    """Smaller is better: bbox size difference + center distance."""
    lo = tuple(float(x) for x in bmin)
    hi = tuple(float(x) for x in bmax)
    flo = tuple(float(x) for x in face.bbox_min)
    fhi = tuple(float(x) for x in face.bbox_max)
    size = sum(abs((hi[k] - lo[k]) - (fhi[k] - flo[k])) for k in range(3))
    center = sum(abs((hi[k] + lo[k]) * 0.5 - (fhi[k] + flo[k]) * 0.5) for k in range(3))
    return size * 10.0 + center


def attach_step_face_names(model: Model, path: str, tol: float = 0.2, *,
                           transferred: dict[int, StepFaceRecord] | None = None) -> dict:
    """Attach STEP/PowerMILL surface names to ``model.faces``.

    Prefer the STEP entities tracked by OCC during import.
    Fallback: validate STEP face order, then try bounding boxes.
    Slow path: match every named STEP face to the closest OCC face bbox.

    Returns a small statistics dict, also stored on ``model.name_info``.
    """
    stats = {"mode": "none", "records": 0, "named": 0, "matched": 0,
             "step_ids": 0, "ambiguous": 0, "bbox_checked": 0, "error": ""}
    model.step_face_map.clear()
    if transferred:
        name_counts: dict[str, int] = {}
        for rec in transferred.values():
            key = rec.name.casefold()
            name_counts[key] = name_counts.get(key, 0) + 1
        model_name = Path(path).stem
        for face_id, rec in transferred.items():
            face = model.faces[face_id]
            face.step_face_id = rec.face_id
            model.step_face_map[rec.face_id] = face_id
            if not face.name:
                # Imported CAD shells can share a name across several faces.
                # PowerMILL distinguishes those components by the STEP entity suffix.
                face.name = (f"{rec.name}_{model_name}-{rec.face_id}"
                             if name_counts[rec.name.casefold()] > 1 else rec.name)
        if len(transferred) == len(model.faces):
            named = sum(bool(face.name) for face in model.faces.values())
            stats.update(mode="transfer", records=len(transferred), named=named,
                         matched=len(transferred), step_ids=len(model.step_face_map))
            model.name_info = stats
            return stats
        # Prefix faces may have no transferred entity. Keep the exact bindings
        # and let the bbox fallback fill only the remaining faces below.
        stats.update(mode="transfer+bbox", records=len(transferred),
                     matched=len(transferred), step_ids=len(model.step_face_map))
    try:
        records = read_step_faces(path, compute_bounds=True)
    except Exception as e:                       # never break model loading
        stats["error"] = f"{type(e).__name__}: {e}"
        model.name_info = stats
        return stats

    stats["records"] = len(records)
    if not records:
        model.name_info = stats
        return stats

    faces = list(model.faces.values())
    n = len(faces)
    if not n:
        model.name_info = stats
        return stats

    # Fast path: counts equal and every parsed STEP bbox is contained in the
    # same-index OCC face bbox.  STEP boundary parsing can miss seam edges, so
    # containment (not equality) is the correct signal.
    if len(records) == n:
        ok = True
        checked = 0
        contain_tol = max(tol, 1.0)
        for idx, rec in enumerate(records):
            if rec.bbox_min is None or rec.bbox_max is None:
                continue
            if not _bbox_contained(faces[idx], rec.bbox_min, rec.bbox_max, contain_tol):
                ok = False
                break
            checked += 1
        stats["bbox_checked"] = checked
        if ok and checked >= min(5, n):
            matched = 0
            for idx, rec in enumerate(records):
                face = faces[idx]
                face.step_face_id = rec.face_id
                model.step_face_map[rec.face_id] = face.id
                if not face.name:
                    face.name = rec.name
                    matched += 1
            stats.update(mode="order", named=sum(1 for f in faces if f.name), matched=matched,
                         step_ids=len(model.step_face_map))
            model.name_info = stats
            return stats

    # Each size or center component is a lower bound on the full score.
    # Keep the extra range needed for the runner-up ambiguity test.
    face_lo = np.asarray([face.bbox_min for face in faces], dtype=float)
    face_hi = np.asarray([face.bbox_max for face in faces], dtype=float)
    face_sizes = face_hi - face_lo
    face_centers = (face_hi + face_lo) * 0.5
    center_limit = math.nextafter(tol + tol * 0.25, math.inf)
    size_limit = math.nextafter(center_limit / 10.0, math.inf)

    by_face: dict[int, list[StepFaceRecord]] = {}
    for rec in records:
        if rec.bbox_min is None or rec.bbox_max is None:
            continue
        lo, hi = np.asarray(rec.bbox_min, dtype=float), np.asarray(rec.bbox_max, dtype=float)
        sizes_match = np.all(abs(face_sizes - (hi - lo)) <= size_limit, axis=1)
        candidate_ids = np.flatnonzero(sizes_match)
        centers_match = np.all(
            abs(face_centers[candidate_ids] - (hi + lo) * 0.5) <= center_limit, axis=1
        )
        candidates = range(n) if math.isnan(tol) else candidate_ids[centers_match]
        best = None
        best_score = float("inf")
        second = float("inf")
        for face_index in candidates:
            face = faces[face_index]
            score = _bbox_score(face, rec.bbox_min, rec.bbox_max)
            if score < best_score:
                second = best_score
                best_score = score
                best = face
            elif score < second:
                second = score
        if best is None or best_score > tol:
            continue
        # Require a clear winner; adjacent/repeated faces stay ambiguous.
        if second < best_score + tol * 0.25:
            stats["ambiguous"] += 1
            continue
        by_face.setdefault(best.id, []).append(rec)

    matched = 0
    for face_id, recs in by_face.items():
        if len(recs) != 1:
            stats["ambiguous"] += 1
            continue
        face = model.faces[face_id]
        face.step_face_id = recs[0].face_id
        model.step_face_map[recs[0].face_id] = face.id
        if not face.name:
            face.name = recs[0].name
            matched += 1
    stats.update(mode="bbox", named=sum(1 for f in faces if f.name), matched=matched,
                 step_ids=len(model.step_face_map))
    model.name_info = stats
    return stats
