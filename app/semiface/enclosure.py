"""Generic topology helper: faces/regions enclosed by a feature.

This module does not know about 虎口 or any feature type.  It only answers:

    Given a set of feature faces and a set of outside faces, which unlabeled
    connected regions cannot reach the outside without crossing the feature?

Callers decide what an enclosed region means (context/paint, wall, separate
feature, ...).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from .geometry import Model


def _components(nodes: set[int], model: Model) -> list[set[int]]:
    out: list[set[int]] = []
    seen: set[int] = set()
    for start in sorted(nodes):
        if start in seen:
            continue
        comp: set[int] = set()
        stack = [start]
        seen.add(start)
        while stack:
            f = stack.pop()
            comp.add(f)
            for n in model.neighbors(f):
                if n in nodes and n not in seen:
                    seen.add(n)
                    stack.append(n)
        out.append(comp)
    return out


def find_enclosed_faces(model: Model, feature_faces: Iterable[int],
                        outside_faces: Iterable[int] | None = None,
                        min_area: float = 0.0) -> list[int]:
    """Return unlabeled faces enclosed by ``feature_faces``.

    ``feature_faces`` are removed from the traversal graph.  Flood fill starts
    from ``outside_faces``; any remaining component that touches the feature
    is enclosed.

    If ``outside_faces`` is empty, the largest remaining component is treated
    as outside.
    """
    feature = {int(f) for f in feature_faces if int(f) in model.faces}
    unlabeled = set(model.faces) - feature
    if not unlabeled:
        return []

    outside = {int(f) for f in (outside_faces or []) if int(f) in unlabeled}
    if not outside:
        comps = _components(unlabeled, model)
        if not comps:
            return []
        outside = max(comps, key=lambda c: sum(model.faces[f].area for f in c))

    reached = set(outside)
    stack = list(outside)
    while stack:
        f = stack.pop()
        for n in model.neighbors(f):
            if n in unlabeled and n not in reached:
                reached.add(n)
                stack.append(n)

    enclosed: list[int] = []
    for comp in _components(unlabeled - reached, model):
        area = sum(model.faces[f].area for f in comp)
        if area < min_area:
            continue
        if not any(n in feature for f in comp for n in model.neighbors(f)):
            continue
        enclosed.extend(comp)
    return sorted(enclosed)
