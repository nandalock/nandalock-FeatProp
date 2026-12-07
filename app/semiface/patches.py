"""Geometry-only groups of original faces built on the sewn model."""
from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace

import numpy as np
from OCP.BRep import BRep_Tool
from shapely.geometry import Point
from shapely.ops import unary_union

from .hole_topology import _closed_loops, _loop_polygon


COPLANAR = "coplanar"
CONTINUOUS = "continuous"
WALL_RING = "wall_ring"


@dataclass(frozen=True)
class PatchBoundary:
    edge_ids: tuple[int, ...]
    adjacent_faces: tuple[int, ...]
    length: float
    projected_area: float | None = None
    closed: bool = False
    cap_faces: tuple[int, ...] = ()
    centroid: tuple[float, ...] | None = None
    role: str | None = None


@dataclass
class SmallShell:
    id: int
    kinds: tuple[str, ...]
    faces: tuple[int, ...]
    area: float
    centroid: tuple[float, ...]
    bbox_min: tuple[float, ...]
    bbox_max: tuple[float, ...]
    boundary_edge_ids: tuple[int, ...]
    adjacent_faces: tuple[int, ...]
    adjacent_shells: tuple[int, ...]
    boundaries: tuple[PatchBoundary, ...]
    direction: tuple[float, ...] | None = None
    axis_location: tuple[float, ...] | None = None
    radius: float | None = None
    section_wrap_deg: float | None = None
    length: float | None = None
    width: float | None = None
    wall_sense: str | None = None
    reference_point: tuple[float, ...] | None = None


def _basis(direction):
    x = np.cross(direction, np.eye(3)[int(np.argmin(abs(direction)))])
    x /= np.linalg.norm(x)
    return np.stack((x, np.cross(direction, x)), axis=1)


def _points(face):
    return face.tris.reshape(-1, 3) if len(face.tris) else face.samples


def _patches(model, candidates, matches):
    unseen = set(candidates)
    for root in sorted(unseen):
        if root not in unseen:
            continue
        pending = deque([root])
        unseen.remove(root)
        group = [root]
        while pending:
            current = pending.popleft()
            for neighbor in sorted(model.neighbors(current)):
                if neighbor in unseen and matches(root, current, neighbor):
                    unseen.remove(neighbor)
                    pending.append(neighbor)
                    group.append(neighbor)
        if len(group) > 1:
            yield tuple(sorted(group))


def _boundaries(model, members, emap, direction=None):
    counts = Counter(edge for face in members for edge in model.face_boundary_edges[face])
    edge_ids = tuple(sorted(edge for edge, count in counts.items()
                            if count != 2 or len(model.topology_edges[edge].faces) != 2))
    members = set(members)

    def describe(edges, closed=False, area=None):
        exterior = {f for i in edges for f in model.topology_edges[i].faces} - members
        length = sum(model.topology_edges[i].length for i in edges)
        return PatchBoundary(tuple(edges), tuple(sorted(exterior)), length, area, closed)

    records = []
    polygons = []
    remaining = set(edge_ids)
    for loop in _closed_loops(edge_ids, emap):
        edges = [i for i, _ in loop]
        projected = _loop_polygon(loop, emap, direction) if direction is not None else None
        records.append(describe(edges, True, projected[0].area if projected else None))
        polygons.append(projected[0] if projected else None)
        remaining.difference_update(edges)
    if remaining:
        records.append(describe(sorted(remaining)))
    return edge_ids, tuple(records), polygons


def _round_section_wrap(faces, axis, center):
    """Angular union of trimmed cylindrical faces at sampled normal sections."""
    basis = _basis(axis)
    local = [f.tris - center for f in faces if len(f.tris)]
    if not local:
        return None
    axial = [pts @ axis for pts in local]
    levels = sorted({float(value) for t in axial for value in (t.min(), t.max())})
    mesh = np.concatenate(local)
    z = mesh @ axis
    best = 0.0
    for lo, hi in zip(levels, levels[1:]):
        if hi - lo <= 1e-8:
            continue
        for fraction in (0.25, 0.5, 0.75):
            cut = lo + (hi - lo) * fraction
            mask = (z.min(axis=1) < cut) & (z.max(axis=1) > cut)
            pts, heights = mesh[mask], z[mask]
            if not len(pts):
                continue
            hits = np.full((len(pts), 3), np.nan)
            for i, j in ((0, 1), (1, 2), (2, 0)):
                crossing = (heights[:, i] > cut) != (heights[:, j] > cut)
                t = (cut - heights[crossing, i]) / (heights[crossing, j] - heights[crossing, i])
                xy = (pts[crossing, i] + t[:, None] * (pts[crossing, j] - pts[crossing, i])) @ basis
                hits[crossing, i] = np.degrees(np.arctan2(xy[:, 1], xy[:, 0])) % 360.0
            intervals = []
            for first, last in np.sort(hits, axis=1)[:, :2]:
                if not np.isfinite(last):
                    continue
                if last - first > 180:
                    intervals.extend(((0.0, first), (last, 360.0)))
                else:
                    intervals.append((first, last))
            end, coverage = 0.0, 0.0
            for a, b in sorted(intervals):
                coverage += max(0.0, b - max(a, end))
                end = max(end, b)
            best = max(best, coverage)
    return min(360.0, best)


def _wall_sense(faces, polygon, direction):
    basis = _basis(direction)
    contour = polygon.exterior
    step = max(1e-6, math.sqrt(polygon.area) * 1e-3)
    votes = []
    for face in faces:
        for sample, normal in zip(face.samples, face.sample_normals):
            delta = normal @ basis
            norm = np.linalg.norm(delta)
            if norm < 1e-8:
                continue
            p = contour.interpolate(contour.project(Point(sample @ basis)))
            offset = delta * (step / norm)
            xy = np.array(p.coords[0])
            forward, backward = polygon.contains(Point(xy + offset)), polygon.contains(Point(xy - offset))
            if forward != backward:
                votes.append(forward)
    if not votes:
        return None
    inward = sum(votes) / len(votes)
    return "inward" if inward >= 0.9 else "outward" if inward <= 0.1 else "mixed"


def build_small_shells(model, topo_faces, emap, params, pull):
    gp = params["geometry"]
    distance = gp.get("shell_distance_tol", 0.01)
    cosine = math.cos(math.radians(gp.get("shell_angle_tol_deg", 0.5)))
    faces = model.faces
    supports = {}

    def planar(root, current, neighbor):
        a, b = faces[root], faces[neighbor]
        return (model.edge(current, neighbor).etype == "tangent"
                and float(a.normal @ b.normal) >= cosine
                and float(np.max(abs((_points(b) - a.centroid) @ a.normal))) <= distance)

    def curved(root, current, neighbor):
        a, b = faces[root], faces[neighbor]
        if (a.stype != b.stype or a.concave != b.concave
                or model.edge(current, neighbor).etype != "tangent"):
            return False
        if a.stype == "cylinder":
            rel = b.axis_loc - a.axis_loc
            return (abs(float(a.axis_dir @ b.axis_dir)) >= cosine
                    and np.linalg.norm(rel - (rel @ a.axis_dir) * a.axis_dir) <= distance
                    and abs(a.radius - b.radius) <= distance
                    and np.max(abs(np.linalg.norm(np.cross(_points(b) - a.axis_loc, a.axis_dir), axis=1)
                                   - a.radius)) <= max(distance, gp["mesh_deflection"]))
        if a.stype == "sphere":
            return np.linalg.norm(a.axis_loc - b.axis_loc) <= distance and abs(a.radius - b.radius) <= distance
        if a.stype == "torus":
            return (abs(float(a.axis_dir @ b.axis_dir)) >= cosine
                    and np.linalg.norm(a.axis_loc - b.axis_loc) <= distance
                    and abs(a.radius - b.radius) <= distance
                    and abs(a.major_radius - b.major_radius) <= distance)
        for face in (root, neighbor):
            if face not in supports:
                supports[face] = BRep_Tool.Surface_s(topo_faces[face])
        return supports[root] == supports[neighbor]

    def wall_neighbor(_root, current, neighbor):
        # The two sides overlap in pull direction. An end-to-end joint belongs to a rim.
        a, b = spans[current], spans[neighbor]
        return min(a[1], b[1]) - max(a[0], b[0]) > distance

    groups = {}
    for group in _patches(model, (f for f, data in faces.items() if data.stype == "plane"), planar):
        groups[group] = {COPLANAR}
    for group in _patches(model, (f for f, data in faces.items() if data.stype != "plane"), curved):
        groups[group] = {CONTINUOUS}

    spans = {}
    wall_limit = math.cos(math.radians(gp.get("shell_wall_min_angle_deg", 60.0)))
    for f, data in faces.items():
        if np.mean(abs(data.sample_normals @ pull)) <= wall_limit:
            z = _points(data) @ pull
            if z.max() - z.min() > distance:
                spans[f] = (float(z.min()), float(z.max()))
    rings = {}
    for group in _patches(model, spans, wall_neighbor):
        edges, boundaries, polygons = _boundaries(model, group, emap, pull)
        if len(boundaries) != 2 or len(polygons) != 2 or any(p is None for p in polygons):
            continue
        elevations = [np.array([sum(p * v for p, v in zip(pt, pull))
                                for i in rim.edge_ids for pt in model.topology_edges[i].endpoints])
                      for rim in boundaries]
        if any(not len(levels) for levels in elevations):
            continue
        order = sorted(range(2), key=lambda i: elevations[i].mean())
        low, high = order
        length = float(elevations[high].mean() - elevations[low].mean())
        if length <= distance or elevations[high].min() < elevations[low].max() - distance:
            continue
        if polygons[low].intersection(polygons[high]).area <= distance ** 2:
            continue
        basis = _basis(pull)
        rims = []
        for i in order:
            rim, polygon = boundaries[i], polygons[i]
            center = np.array(polygon.centroid.coords[0]) @ basis.T + elevations[i].mean() * pull
            caps = tuple(f for f in rim.adjacent_faces
                         if np.mean(abs(faces[f].sample_normals @ pull)) > wall_limit
                         and all(polygon.covers(Point(pt)) for pt in faces[f].samples @ basis))
            rims.append(replace(rim, cap_faces=caps, centroid=tuple(center),
                                role="lower_rim" if i == low else "upper_rim"))
        rings[group] = (edges, tuple(rims), polygons[low], length)
        groups.setdefault(group, set()).add(WALL_RING)

    for shell_id, group in enumerate(sorted(groups), 1):
        kinds = groups[group]
        members = [faces[f] for f in group]
        ref = members[0]
        points = np.concatenate([_points(f) for f in members])
        area = sum(f.area for f in members)
        centroid = sum(f.centroid * f.area for f in members) / area if area else ref.centroid
        direction, length, width, wrap, sense = None, None, None, None, None
        if WALL_RING in kinds:
            edge_ids, boundaries, polygon, length = rings[group]
            direction = pull
            sense = _wall_sense(members, polygon, pull)
            corners = np.asarray(polygon.minimum_rotated_rectangle.exterior.coords)[:3]
            width = float(np.linalg.norm(np.diff(corners, axis=0), axis=1).min())
        else:
            direction = ref.normal if COPLANAR in kinds else ref.axis_dir
            edge_ids, boundaries, polygons = _boundaries(model, group, emap, direction)
            if COPLANAR in kinds:
                regions = sorted((p for p in polygons if p is not None), key=lambda p: -p.area)
                if regions:
                    rectangle = unary_union(regions).minimum_rotated_rectangle
                    if rectangle.geom_type == "Polygon":
                        corners = np.asarray(rectangle.exterior.coords)[:3]
                        width, length = sorted(float(s) for s in np.linalg.norm(np.diff(corners, axis=0), axis=1))
                boundaries = tuple(replace(rim, role="inner" if sum(
                    other.contains(polygons[i]) for other in regions if other is not polygons[i]) % 2 else "outer")
                    if i < len(polygons) and polygons[i] is not None else rim
                    for i, rim in enumerate(boundaries))
            elif direction is not None:
                length = float(np.ptp(points @ direction))
            elif len(points) > 1:
                _, _, axes = np.linalg.svd(points - centroid, full_matrices=False)
                direction = axes[0]
                length = float(np.ptp(points @ direction))
        if CONTINUOUS in kinds and ref.stype == "cylinder":
            wrap = _round_section_wrap(members, ref.axis_dir, ref.axis_loc)
        outside = sorted({f for boundary in boundaries for f in boundary.adjacent_faces})
        model.small_shells[shell_id] = SmallShell(
            shell_id, tuple(sorted(kinds)), group, area, tuple(centroid), tuple(points.min(axis=0)),
            tuple(points.max(axis=0)), edge_ids, tuple(outside), (), boundaries,
            tuple(direction) if direction is not None else None,
            tuple(ref.axis_loc) if ref.axis_loc is not None else None,
            ref.radius, wrap, length, width, sense,
            tuple(ref.centroid) if COPLANAR in kinds else None,
        )
        for face in members:
            face.shell_ids += (shell_id,)

    for shell in model.small_shells.values():
        shell.adjacent_shells = tuple(sorted({i for f in shell.adjacent_faces for i in faces[f].shell_ids} - {shell.id}))
