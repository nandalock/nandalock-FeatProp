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
        if names_only and entity_type in ("ADVANCED_FACE", "OPEN_SHELL", "CLOSED_SHELL",
                                          "SHELL_BASED_SURFACE_MODEL"):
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


def read_step_faces(path: str, compute_bounds: bool = True, *,
                    skip_bounds_for: set[int] | None = None) -> list[StepFaceRecord]:
    """Return one record per shell face, in STEP shell/face order.

    Names come from ``SHELL_BASED_SURFACE_MODEL`` when present, otherwise from
    ``OPEN_SHELL`` / ``CLOSED_SHELL``.  Unnamed shells use the same synthesized
    ``st{shell}_{face}`` name as PowerMILL's original-CAD import.
    """
    return _face_records(_parse_entities(path, names_only=not compute_bounds), compute_bounds,
                         skip_bounds_for)


def _face_records(store: _EntityStore, compute_bounds: bool,
                  skip_bounds_for: set[int] | None = None) -> list[StepFaceRecord]:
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
            bounds = None
            if compute_bounds and not (skip_bounds_for and face_id in skip_bounds_for):
                bounds = _face_bounds(store, points, face_id)
            records.append(StepFaceRecord(
                name=face_name,
                shell_id=shell_id,
                face_id=face_id,
                source=source,
                bbox_min=bounds[0] if bounds else None,
                bbox_max=bounds[1] if bounds else None,
            ))
    return records


def read_transferred_step_faces(path: str, reader, original_faces) -> dict[int, StepFaceRecord]:
    """Follow STEP -> transferred shape -> original OCC face, before sewing.

    A single entity can produce a face, a shell or a compound. Never infer a
    global offset from the order of the other faces.
    """
    from OCP.STEPConstruct import STEPConstruct
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer

    store = _parse_entities(path, names_only=True)
    records = _face_records(store, compute_bounds=False)
    step_model = reader.StepModel()
    transfer = reader.WS().TransferReader()
    if step_model is None or transfer is None:
        return {}
    process = transfer.TransientProcess()
    if process is None:
        raise RuntimeError("STEP 读取器未保留实体转换记录")

    # Validate the Part 21 label, not just its ordinal in the DATA section.
    # A STEP reader may skip records or insert auxiliary entities.
    by_label = None

    def entity_for(eid):
        nonlocal by_label
        position = store.face_positions.get(eid)
        if not position:
            return None
        if position <= step_model.NbEntities():
            ent = step_model.Entity(position)
            label = step_model.IdentLabel(ent) if ent is not None else -1
            if label == eid or (label == 0 and store.entity_count == step_model.NbEntities()):
                return ent
        if by_label is None:
            by_label = {}
            for index in range(1, process.NbMapped() + 1):
                obj = process.Mapped(index)
                if obj is not None:
                    label = step_model.IdentLabel(obj)
                    if label in store.face_positions:
                        by_label[label] = obj
        return by_label.get(eid)

    def indices(eid):
        try:
            ent = entity_for(eid)
            if ent is None:
                return set()
            # TransferReader.ShapeResult only sees recorded results for this
            # reader. Nested STEP faces are bound in the transient process.
            shape = STEPConstruct.FindShape_s(process, ent)
            if shape is None or shape.IsNull():
                return set()
            if shape.ShapeType() == TopAbs_FACE:
                return {original_faces.FindIndex(shape)} - {0}
            result = set()
            it = TopExp_Explorer(shape, TopAbs_FACE)
            while it.More():
                idx = original_faces.FindIndex(it.Current())
                if idx:
                    result.add(idx)
                it.Next()
            return result
        except (RuntimeError, ValueError, TypeError, IndexError):
            # One malformed entity must not discard other exact bindings.
            return set()

    # Shape healing can replace a face in the enclosing shell. Only a
    # single-face shell and its single-shell model can identify all its pieces.
    shell_sizes = Counter(rec.shell_id for rec in records)
    owners = {}
    for eid in store.order.get("SHELL_BASED_SURFACE_MODEL", []):
        args = store.args[eid]
        shells = _refs(args[1]) if len(args) > 1 else []
        if len(shells) == 1:
            owners.setdefault(shells[0], []).append(eid)
    mapped = {}
    conflicts = set()
    for rec in records:
        ids = indices(rec.face_id)
        if shell_sizes[rec.shell_id] == 1:
            ids.update(indices(rec.shell_id))
            for owner in owners.get(rec.shell_id, ()):
                ids.update(indices(owner))
        for idx in ids:
            if idx in mapped and mapped[idx].face_id != rec.face_id:
                conflicts.add(idx)
            else:
                mapped[idx] = rec
    result = {idx: rec for idx, rec in mapped.items() if idx not in conflicts}
    if records and original_faces.Size() and not result:
        raise RuntimeError("STEP 转换记录未命中任何几何面，已回退到包围盒匹配")
    return result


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
    """Preserve exact transfer results and recover only unbound faces."""
    stats = {"mode": "none", "records": 0, "named": 0, "matched": 0,
             "step_ids": 0, "ambiguous": 0, "bbox_checked": 0, "error": ""}
    bound = {i: r for i, r in (transferred or {}).items() if i in model.faces}
    exact_ids = {r.face_id for r in bound.values()}
    stats.update(records=len(exact_ids), transferred=len(bound))
    if bound:
        stats["mode"] = "transfer"
    faces = [f for f in model.faces.values() if f.id not in bound]
    if faces:
        try:
            records = read_step_faces(path, compute_bounds=True, skip_bounds_for=exact_ids)
        except Exception as exc:
            stats["error"] = f"{type(exc).__name__}: {exc}"
        else:
            stats["records"] = len(records)
            pending = [r for r in records if r.face_id not in exact_ids]
            if pending:
                stats["mode"] = "transfer+bbox" if bound else "bbox"
                bound.update(_recover_by_bounds(faces, pending, tol, stats))

    # Reverse lookup is single-valued only for entities that did not split.
    model.step_face_map.clear()
    groups = {}
    for idx, rec in bound.items():
        groups.setdefault(rec.face_id, []).append(idx)
    model.step_face_groups = {eid: tuple(sorted(ids)) for eid, ids in groups.items()}
    model.step_face_map.update({eid: ids[0] for eid, ids in groups.items() if len(ids) == 1})
    name_counts = Counter(bound[ids[0]].name.casefold() for ids in groups.values())
    model_name = Path(path).stem
    for idx, rec in bound.items():
        face = model.faces[idx]
        face.step_face_id = rec.face_id
        if not face.name:
            face.name = (f"{rec.name}_{model_name}-{rec.face_id}"
                         if name_counts[rec.name.casefold()] > 1 else rec.name)
    stats.update(named=sum(bool(f.name) for f in model.faces.values()), matched=len(bound),
                 step_ids=len(groups), split_entities=sum(len(ids) > 1 for ids in groups.values()))
    model.name_info = stats
    return stats


def _recover_by_bounds(faces, records, tol, stats):
    """Only unique geometric matches can fill gaps in the transfer table."""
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
        if np.array_equal(lo, hi):
            continue  # A closed curve may have only one distinct vertex.
        stats["bbox_checked"] += 1
        sizes_match = np.all(abs(face_sizes - (hi - lo)) <= size_limit, axis=1)
        candidate_ids = np.flatnonzero(sizes_match)
        centers_match = np.all(
            abs(face_centers[candidate_ids] - (hi + lo) * 0.5) <= center_limit, axis=1
        )
        candidates = range(len(faces)) if math.isnan(tol) else candidate_ids[centers_match]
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

    recovered = {}
    for face_id, recs in by_face.items():
        if len(recs) != 1:
            stats["ambiguous"] += 1
            continue
        recovered[face_id] = recs[0]
    return recovered
