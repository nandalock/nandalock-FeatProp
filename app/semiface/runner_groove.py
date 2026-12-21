"""Recover upward-opening round grooves on open STEP shells from their geometry."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepTools import BRepTools
from OCP.Bnd import Bnd_Box
from OCP.Geom import Geom_CylindricalSurface
from OCP.GeomAbs import GeomAbs_Cylinder
from OCP.GeomConvert import GeomConvert_ConvType, GeomConvert_SurfToAnaSurf
from OCP.TopAbs import TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.gp import gp_Pnt, gp_Vec

from .geometry import _unit, _v


@dataclass(frozen=True)
class GrooveSection:
    radius: float
    axis: np.ndarray
    wrap: float
    origin: np.ndarray
    span: tuple[float, float]
    sampled: bool = False
    side: np.ndarray | None = None
    vertical: np.ndarray | None = None
    local_sections: tuple[GrooveSection, ...] = ()


def _points(face):
    return face.tris.reshape(-1, 3) if len(face.tris) else face.samples


def _groove_section(face, radius, axis, wrap, origin, *, sampled=False,
                    side=None, vertical=None):
    along = (_points(face) - origin) @ axis
    return GrooveSection(radius, axis, wrap, origin,
                         (float(along.min()), float(along.max())), sampled,
                         side, vertical)


def _section_frame(section, pull):
    if section.side is not None and section.vertical is not None:
        return section.side, section.vertical
    vertical = _unit(pull - float(section.axis @ pull) * section.axis)
    return np.cross(section.axis, vertical), vertical


def _face_arc(face, section, pull):
    """Face points in the section frame: radius, angle and covered arc."""
    side, vertical = _section_frame(section, pull)
    rel = _points(face) - section.origin
    u, v = rel @ side, rel @ vertical
    rho, theta = np.hypot(u, v), np.arctan2(v, u)
    angles = np.sort(np.mod(theta, 2 * math.pi))
    gaps = np.diff(np.r_[angles, angles[0] + 2 * math.pi])
    gap = int(np.argmax(gaps))
    start = float(angles[(gap + 1) % len(angles)])
    wrap = 2 * math.pi - float(gaps[gap])
    return rho, theta, start, wrap


def _has_lip(model, fid, origin, axis, rim, cosine, tolerance):
    for neighbor in model.neighbors(fid):
        for edge_id in model.edge(fid, neighbor).edge_ids:
            ends = np.asarray(model.topology_edges[edge_id].endpoints)
            if len(ends) != 2:
                continue
            along = ends[1] - ends[0]
            if abs(float(_unit(along) @ axis)) < cosine:
                continue
            delta = ends - origin
            radial = delta - np.outer(delta @ axis, axis)
            if any(float(_unit(v) @ rim) < cosine for v in radial):
                continue
            lip = float((radial @ rim).max())
            if float(((_points(model.faces[neighbor]) - origin) @ rim).max()) > lip + tolerance:
                return True
    return False


def _section(model, fid, pull, params, strict=True):
    face = model.faces[fid]
    if face.outer_wall or face.stype not in ("cylinder", "bspline", "torus") or fid not in model.topo_faces:
        return None
    if face.stype == "torus":
        return _curved_section(model, face, pull, params, strict)
    section = _cylinder_section(model, fid, pull, params, strict)
    if section is None and face.stype == "bspline":
        section = (_sampled_section(model, face, pull, params, strict)
                   or _curved_section(model, face, pull, params, strict))
    return section


def seed_section(model, seed, params):
    """Relaxed local section for a seed explicitly chosen by the operator."""
    key = (int(seed), str(params.get("params_version", "")),
           tuple(float(v) for v in params.get("pull_direction", (0, 0, 1))))
    cache = getattr(model, "_seed_section_cache", None)
    if cache is None:
        cache = {}
        setattr(model, "_seed_section_cache", cache)
    if key in cache:
        return cache[key]
    pull = _unit(np.asarray(params["pull_direction"], dtype=float))
    section = _section(model, seed, pull, params, strict=False)
    cache[key] = section
    return section


def runner_attachments(result):
    recovered = result.ctx.get("open_shell_groove") or {}
    return result.ctx.get("runner_attachments", recovered.get("attached_faces", {}))


def lower_runner_seeds(model, sources, params):
    """Find horizontal contacts below the largest horizontal contact of the groove."""
    gp = params["geometry"]
    tol = gp["shell_distance_tol"]
    horizontal = math.cos(math.radians(gp["shell_angle_tol_deg"]))
    contacts = {}
    for source in sources:
        for neighbor in model.neighbors(source):
            face = model.faces[neighbor]
            if face.zmax - face.zmin <= tol and abs(face.nz) >= horizontal:
                contacts.setdefault(neighbor, set()).add(source)
    if not contacts:
        return {}, set()
    reference = max(contacts, key=lambda n: (model.area_of(n), model.faces[n].centroid[2], -n))
    ref_z = model.faces[reference].centroid[2]
    rim = {n for n in contacts if model.faces[n].centroid[2] >= ref_z - tol}
    return {n: adjacent for n, adjacent in contacts.items() if n not in rim}, rim


def _face_top_z(model, fid):
    """Highest Z of a face, using the exact STEP bounds when available."""
    cache = getattr(model, "_runner_top_z", None)
    if cache is None:
        cache = model._runner_top_z = {}
    if fid in cache:
        return cache[fid]
    top = float(model.faces[fid].zmax)
    face = model.topo_faces.get(fid)
    if face is not None:
        bounds = Bnd_Box()
        BRepBndLib.AddOptimal_s(face, bounds, False, False)
        if not bounds.IsVoid():
            top = float(bounds.CornerMax().Z())
    cache[fid] = top
    return top


def low_runner_limits(model, sources, structural, passed=()):
    """Height limit and stop faces for verified groove sections.

    The limit is the highest Z of the faces where groove expansion stops, not
    the top of the groove section itself.  The returned stop faces are the
    boundary faces at that highest level; they are not collected as low-level
    faces, but a face touching one of them may be the final face of the path.
    """
    best = None
    stops = set()
    for source in sources:
        for neighbor in model.neighbors(source):
            if neighbor in structural or neighbor in passed:
                continue
            top = _face_top_z(model, neighbor)
            if best is None or top > best + 1e-9:
                best = top
                stops = {neighbor}
            elif abs(top - best) <= 1e-9:
                stops.add(neighbor)
    return best, stops


def grow_low_runner_faces(model, seeds, excluded, tol, ceilings=None, terminations=None,
                          plane_stop_at_ceiling=False, terminal_at_ceiling=False,
                          runner_radius=None, params=None):
    """Expand from lower contacts under local height limits.

    ``ceilings`` optionally supplies a per-seed limit taken from the groove's
    stop faces.  ``terminations`` optionally supplies the stop faces themselves;
    a face touching one of them is kept as the last face of that path.
    ``plane_stop_at_ceiling`` stops before a planar face whose top is at the
    ceiling, so the parting platform is not collected as a low-level face.
    ``terminal_at_ceiling`` keeps a top-level non-planar transition as the last
    low-level face of that path instead of expanding through it.

    A steep side wall rooted below the ceiling may rise above it by a small
    allowance, so runner side transitions are not cut off while unrelated
    high parting faces remain blocked.
    """
    ceilings = ceilings or {}
    terminations = terminations or {}
    starts = []
    for seed, sources in seeds.items():
        if seed not in excluded:
            source = max(sources, key=lambda fid: (_face_top_z(model, fid), -fid))
            ceiling = ceilings.get(seed)
            if ceiling is None:
                ceiling = _face_top_z(model, source)
            starts.append((-ceiling, seed, source))

    attached = {}
    # A path reached with a higher ceiling already covers everything a lower ceiling could reach.
    for negative_ceiling, seed, source in sorted(starts):
        ceiling = -negative_ceiling
        stops = terminations.get(seed, set())
        pending = deque([(seed, source)])
        visited = set()
        while pending:
            fid, parent = pending.popleft()
            if fid in visited or fid in attached or fid in excluded or fid in stops:
                continue
            visited.add(fid)
            face = model.faces[fid]
            top = _face_top_z(model, fid)
            if face.outer_wall:
                continue
            if top > ceiling + tol:
                steep_ok = False
                if runner_radius is not None:
                    rp = (params or {}).get("features", {}).get("流道", {})
                    steep_angle = math.degrees(
                        math.acos(min(1.0, abs(float(face.nz)))))
                    steep_ok = (
                        steep_angle > float(rp.get("low_level_steep_face_angle_deg", 45.0))
                        and float(face.zmin) <= ceiling + tol
                        and top <= ceiling + float(rp.get(
                            "low_level_steep_ceiling_radius_ratio", 0.10)) * runner_radius + tol
                        and float(face.area) <= float(rp.get(
                            "low_level_steep_max_area_section_ratio", 0.50))
                        * math.pi * runner_radius ** 2 + tol
                    )
                if not steep_ok:
                    continue
            if (plane_stop_at_ceiling and face.stype == "plane"
                    and abs(top - ceiling) <= tol):
                continue
            attached[fid] = {"role": "low_level", "from": parent, "source": source,
                             "seed": seed, "ceiling_z": ceiling}
            if any(n in stops for n in model.neighbors(fid)):
                continue
            if terminal_at_ceiling and abs(top - ceiling) <= tol:
                continue
            pending.extend((n, fid) for n in model.neighbors(fid) if n not in visited)
    return attached


def _cylinder_section(model, fid, pull, params, strict=True):
    face = model.faces[fid]
    gp = params["geometry"]
    rp = params["features"]["流道"]
    tolerance = gp["shell_distance_tol"]
    topo = model.topo_faces[fid]
    try:
        surface = BRep_Tool.Surface_s(topo)
        if not isinstance(surface, Geom_CylindricalSurface):
            converter = GeomConvert_SurfToAnaSurf(surface)
            converter.SetConvType(GeomConvert_ConvType.GeomConvert_Target)
            converter.SetTarget(GeomAbs_Cylinder)
            surface = converter.ConvertToAnalytical(tolerance, *BRepTools.UVBounds_s(topo))
            if surface is None:
                surface = converter.ConvertToAnalytical(tolerance)
            if not isinstance(surface, Geom_CylindricalSurface) or not 0 <= converter.Gap() <= tolerance:
                return None
    except (ValueError, RuntimeError):
        return None

    radius = surface.Radius()
    axis = _v(surface.Axis().Direction())
    axis_up = float(axis @ pull)
    if not (rp["radius_range"][0] <= radius <= rp["radius_range"][1]
            and abs(axis_up) <= rp["axis_horizontal_max_nz"]):
        return None
    origin = _v(surface.Axis().Location())
    vertical = _unit(pull - axis_up * axis)
    side = np.cross(axis, vertical)
    offsets = _points(face) - origin
    heights, lateral = offsets @ vertical, offsets @ side
    if np.max(abs(np.hypot(heights, lateral) - radius)) > tolerance:
        return None
    angles = np.sort(np.arctan2(heights, lateral))
    gaps = np.diff(np.r_[angles, angles[0] + math.tau])
    gap = int(np.argmax(gaps))
    start = angles[(gap + 1) % len(angles)]
    wrap = math.tau - float(gaps[gap])
    lo, hi = map(math.radians, rp["wrap_range_deg"])
    if not strict:
        lo = math.radians(float(rp.get("seed_min_wrap_deg", 30.0)))
    # The open side of the section must face the configured pull direction.
    if not lo <= wrap <= hi or -math.sin(start + wrap / 2) < gp["up_facing_nz"]:
        return None
    cosine = math.cos(math.radians(gp["tangent_tol_deg"]))
    lips = 0
    for angle in (start, start + wrap):
        rim = math.cos(angle) * side + math.sin(angle) * vertical
        if _has_lip(model, fid, origin, axis, rim, cosine, tolerance):
            lips += 1
    min_lips = 2 if strict else int(rp.get("seed_min_lips", 1))
    if lips < min_lips:
        return None
    return _groove_section(face, radius, axis, wrap, origin,
                           side=side, vertical=vertical)


def _cut_points(tris, axis, station):
    """Intersect the mesh with a plane normal to the length of the groove."""
    following = tris[:, [1, 2, 0]]
    distance = tris @ axis - station
    other = distance[:, [1, 2, 0]]
    i, j = np.nonzero((distance < 0) != (other < 0))
    fraction = distance[i, j] / (distance[i, j] - other[i, j])
    points = tris[i, j] + fraction[:, None] * (following[i, j] - tris[i, j])
    return np.unique(np.round(points, 7), axis=0)


def _fit_profile(cut, side, vertical, rp, gp, strict=True):
    if len(cut) < 5:
        return None
    uv = np.column_stack((cut @ side, cut @ vertical))
    mean = uv.mean(axis=0)
    local = uv - mean
    fit, _, rank, _ = np.linalg.lstsq(
        np.column_stack((2 * local, np.ones(len(cut)))),
        np.sum(local * local, axis=1), rcond=None)
    if rank < 3:
        return None
    center = fit[:2] + mean
    radial = uv - center
    distances = np.linalg.norm(radial, axis=1)
    radius = float(distances.mean())
    fit_tol = gp["mesh_deflection"] + gp["shell_distance_tol"]
    if not rp["radius_range"][0] <= radius <= rp["radius_range"][1] or np.max(abs(distances - radius)) > fit_tol:
        return None
    angles = np.arctan2(radial[:, 1], radial[:, 0])
    order = np.argsort(angles)
    angles = angles[order]
    gaps = np.diff(np.r_[angles, angles[0] + math.tau])
    gap = int(np.argmax(gaps))
    wrap = math.tau - float(gaps[gap])
    lo, hi = map(math.radians, rp["wrap_range_deg"])
    if not strict:
        lo = math.radians(float(rp.get("seed_min_wrap_deg", 30.0)))
    if not lo <= wrap <= hi or math.sin(angles[gap] + gaps[gap] / 2) < gp["up_facing_nz"]:
        return None
    return center, radius, wrap, cut[order[[gap, (gap + 1) % len(cut)]]]


def _profile_has_lips(rims, center, neighbor_cuts, tolerance, min_lips=2):
    found = 0
    for rim in rims:
        outward = _unit(rim - center)
        if any(np.linalg.norm(points - rim, axis=1).min() <= tolerance
               and float(((points - rim) @ outward).max()) > tolerance
               for points in neighbor_cuts if len(points)):
            found += 1
    return found >= min_lips


def _sampled_section(model, face, pull, params, strict=True):
    if not len(face.tris):
        return None
    rp, gp = params["features"]["流道"], params["geometry"]
    vertices = np.unique(_points(face), axis=0)
    planar = vertices - np.outer(vertices @ pull, pull)
    planar -= planar.mean(axis=0)
    _, axes = np.linalg.eigh(planar.T @ planar)
    axis = axes[:, -1]
    vertical = _unit(pull - float(axis @ pull) * axis)
    side = np.cross(axis, vertical)
    along = vertices @ axis
    stations = np.linspace(along.min(), along.max(), gp["uv_samples"] + 2)[1:-1]
    fraction = (rp["profile_support_fraction"] if strict
                else rp.get("seed_profile_support_fraction", 0.25))
    required = max(3 if strict else 1, math.ceil(len(stations) * fraction))
    neighbors = [model.faces[n].tris for n in model.neighbors(face.id)]
    touch_tol = 2 * gp["mesh_deflection"] + gp["sew_tolerance"]
    min_lips = 2 if strict else int(rp.get("seed_min_lips", 1))
    centers, radii, wraps = [], [], []
    for station in stations:
        profile = _fit_profile(_cut_points(face.tris, axis, station), side, vertical,
                               rp, gp, strict)
        if profile is None:
            continue
        uv, radius, wrap, rims = profile
        center = station * axis + uv[0] * side + uv[1] * vertical
        cuts = [_cut_points(tris, axis, station) for tris in neighbors if len(tris)]
        if _profile_has_lips(rims, center, cuts, touch_tol, min_lips):
            centers.append(center)
            radii.append(radius)
            wraps.append(wrap)
    if len(centers) < required:
        return None
    centerline = np.asarray(centers)
    origin = centerline.mean(axis=0)
    radius = float(np.median(radii))
    directions = np.diff(centerline, axis=0)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    axis = _unit(centerline[-1] - centerline[0])
    vertical = _unit(pull - float(axis @ pull) * axis)
    side = np.cross(axis, vertical)
    if (np.max(abs(np.asarray(radii) - radius)) > params["features"]["孔"]["radius_tol"]
            or abs(float(axis @ pull)) > rp["axis_horizontal_max_nz"]
            or (strict and np.any(directions @ axis < math.cos(math.radians(gp["tangent_tol_deg"]))))):
        return None
    return _groove_section(face, radius, axis, float(np.median(wraps)), origin,
                           sampled=True, side=side, vertical=vertical)


def _curved_section(model, face, pull, params, strict):
    """Fit a round trough in a moving frame along either surface direction."""
    if not len(face.tris):
        return None
    gp, rp = params["geometry"], params["features"]["流道"]
    topo = model.topo_faces[face.id]
    bounds = np.asarray(BRepTools.UVBounds_s(topo)).reshape(2, 2)
    surface = BRepAdaptor_Surface(topo)
    point, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    fraction = rp["profile_support_fraction"] if strict else rp["seed_profile_support_fraction"]
    required = max(3 if strict else 2, math.ceil(gp["uv_samples"] * fraction))
    neighbors = [model.faces[n].tris for n in model.neighbors(face.id) if len(model.faces[n].tris)]
    fit_tol = gp["mesh_deflection"] + gp["shell_distance_tol"]
    touch_tol = 2 * gp["mesh_deflection"] + gp["sew_tolerance"]
    min_lips = 2 if strict else rp["seed_min_lips"]
    tangent_cos = math.cos(math.radians(gp["tangent_tol_deg"]))

    for direction, derivative in enumerate((du, dv)):
        sections: list[GrooveSection] = []
        uv = bounds.mean(axis=1)
        for station in np.linspace(*bounds[direction], gp["uv_samples"] + 2)[1:-1]:
            uv[direction] = station
            try:
                surface.D1(*uv, point, du, dv)
            except (RuntimeError, ValueError):
                continue
            axis = _unit(_v(derivative))
            tilt = float(axis @ pull)
            if not np.any(axis) or abs(tilt) > rp["axis_horizontal_max_nz"]:
                continue
            vertical = _unit(pull - tilt * axis)
            side = np.cross(axis, vertical)
            offset = float(_v(point) @ axis)
            cut = _cut_points(face.tris, axis, offset)
            profile = _fit_profile(cut, side, vertical, rp, gp, strict)
            if profile is None:
                continue
            center, radius, wrap, rims = profile
            origin = offset * axis + center[0] * side + center[1] * vertical
            radial = cut - origin
            across = radial @ side
            # Both sides of the floor must be present in a trough section.
            if (across.min() >= -fit_tol or across.max() <= fit_tol
                    or abs(float((radial @ vertical).min()) + radius) > fit_tol):
                continue
            cuts = [_cut_points(tris, axis, offset) for tris in neighbors]
            if _profile_has_lips(rims, origin, cuts, touch_tol, min_lips):
                sections.append(_groove_section(face, radius, axis, wrap, origin,
                                                sampled=True, side=side, vertical=vertical))
        if len(sections) < required:
            continue
        radii = np.asarray([section.radius for section in sections])
        radius = float(np.median(radii))
        if np.max(abs(radii - radius)) > params["features"]["孔"]["radius_tol"]:
            continue
        axes = np.asarray([section.axis for section in sections])
        if np.all(abs(axes @ axes[0]) >= tangent_cos):
            continue
        steps = np.diff([section.origin for section in sections], axis=0)
        forward = np.sum(steps * (axes[:-1] + axes[1:]), axis=1)
        if np.any(forward <= gp["shell_distance_tol"]):
            continue
        return replace(sections[len(sections) // 2], radius=radius, local_sections=tuple(sections))
    return None


def _section_at_seam(model, a, b, section):
    if not section.local_sections:
        return section
    edges = (model.topology_edges[i] for i in model.edge(a, b).edge_ids)
    seam = max((edge for edge in edges if len(edge.endpoints) == 2),
               key=lambda edge: edge.length, default=None)
    if seam is None:
        return section
    midpoint = np.mean(seam.endpoints, axis=0)
    return min(section.local_sections, key=lambda local: np.linalg.norm(local.origin - midpoint))


def _section_seam(model, a, b, section, angle, tolerance):
    common = model.edge(a, b)
    if common.etype != "tangent":
        return False
    radius, axis, wrap = section.radius, section.axis, section.wrap
    arc, width = radius * wrap, 2 * radius * math.sin(wrap / 2)
    limit = radius * angle + tolerance
    for edge_id in common.edge_ids:
        edge = model.topology_edges[edge_id]
        if len(edge.endpoints) != 2 or abs(edge.length - arc) > limit:
            continue
        ends = np.asarray(edge.endpoints)
        chord = ends[1] - ends[0]
        if abs(float(np.linalg.norm(chord)) - width) > limit or abs(float(_unit(chord) @ axis)) > math.sin(angle):
            continue
        center = ends.mean(axis=0)
        if float((model.faces[a].centroid - center) @ axis) * float((model.faces[b].centroid - center) @ axis) < 0:
            return True
    return False


def _branch_seam(model, a, b, first, second, angle, tolerance, radius_ratio):
    if not (first.sampled or second.sampled) or abs(float(first.axis @ second.axis)) >= math.cos(angle):
        return False
    along, _, _, _ = np.linalg.lstsq(
        np.column_stack((first.axis, -second.axis)), second.origin - first.origin, rcond=None)
    points = [section.origin + t * section.axis for section, t in zip((first, second), along)]
    gap = min(first.radius, second.radius) * radius_ratio + tolerance
    if float(np.linalg.norm(points[0] - points[1])) > gap:
        return False
    if not all(section.span[0] - section.radius <= t <= section.span[1] + section.radius
               for section, t in zip((first, second), along)):
        return False
    if not any(min(abs(t - end) for end in section.span) <= section.radius
               for section, t in zip((first, second), along)):
        return False
    junction = (points[0] + points[1]) / 2
    for edge_id in model.edge(a, b).edge_ids:
        edge = model.topology_edges[edge_id]
        if edge.etype == "tangent" and len(edge.endpoints) == 2:
            midpoint = np.mean(edge.endpoints, axis=0)
            if float(np.linalg.norm(midpoint - junction)) <= max(first.radius, second.radius) + gap:
                return True
    return False


def _face_span(face, section):
    along = (_points(face) - section.origin) @ section.axis
    return float(along.min()), float(along.max())


def _edge_arc_span(model, edge, section, pull):
    """Angular span of a shared edge in the groove section frame."""
    side, vertical = _section_frame(section, pull)
    topology = getattr(model, "topology_edges", {})
    for edge_id in getattr(edge, "edge_ids", ()):
        topo = topology.get(edge_id)
        if topo is None or len(topo.endpoints) != 2:
            continue
        rel = np.asarray(topo.endpoints) - section.origin
        angles = np.arctan2(rel @ vertical, rel @ side)
        return abs((angles[1] - angles[0] + math.pi) % math.tau - math.pi)
    return 0.0


def _has_outside_tangent(model, cand, members, attached):
    """Whether a candidate also touches a face outside the groove body."""
    base_area = max(model.faces[cand].area, 1e-9)
    for neighbor in model.neighbors(cand):
        if neighbor in members or neighbor in attached:
            continue
        if model.edge(cand, neighbor).etype != "tangent":
            continue
        if model.faces[neighbor].area <= 0.01 * base_area:
            continue                    # 忽略毛刺/零面积修补面
        return True
    return False


def _is_end_cap(model, main, cand, section, edge, params, pull, tolerance_ratio=None):
    """Round cap: shares the mouth arc at a body end and closes to a point."""
    face = model.faces[cand]
    rp, gp = params["features"]["流道"], params["geometry"]
    r = section.radius
    tolerance = gp["shell_distance_tol"]
    t_lo, t_hi = _face_span(model.faces[main], section)
    c_lo, c_hi = _face_span(face, section)
    at_hi = c_lo >= t_hi - 0.25 * r
    at_lo = c_hi <= t_lo + 0.25 * r
    if not (at_hi or at_lo):
        return False

    span = _edge_arc_span(model, edge, section, pull)
    if span > 0 and edge.length > r * math.pi:
        span = math.tau - span
    arc = r * max(float(section.wrap), span)
    ratio = float(tolerance_ratio if tolerance_ratio is not None
                  else rp.get("end_cap_arc_tolerance_ratio", 0.10))
    edge_tol = max(ratio * arc, 2 * tolerance)
    if abs(edge.length - arc) > edge_tol:
        return False

    end_t = t_hi if at_hi else t_lo
    end_center = section.origin + end_t * section.axis
    distances = np.linalg.norm(_points(face) - end_center, axis=1)
    sphere_tol = float(rp.get("end_cap_sphere_radius_ratio", 1.10)) * r + tolerance
    if float(distances.max()) > sphere_tol:
        return False
    direction = 1.0 if at_hi else -1.0
    if float((face.centroid - end_center) @ section.axis) * direction <= 0:
        return False

    rho, _, _, wrap = _face_arc(face, section, pull)
    return float(rho.min()) <= 0.5 * r and wrap >= math.pi


def _wall_transition_too_wide(model, cand, section, params, pull):
    """A wall strip must stay within the runner diameter across the section."""
    rp, gp = params["features"]["流道"], params["geometry"]
    side, _ = _section_frame(section, pull)
    points = _points(model.faces[cand]) - section.origin
    width = float(np.ptp(points @ side))
    limit = (float(rp.get("wall_transition_max_width_diameter_ratio", 1.0))
             * 2.0 * section.radius + 2.0 * gp["shell_distance_tol"])
    return width > limit


def _crosses_end_section(model, main, cand, attached, params):
    """Reject a second-layer wall face that runs beyond an end cap's cross-section."""
    rp, gp = params["features"]["流道"], params["geometry"]
    info = attached.get(main) or {}
    if info.get("role") != "end_cap":
        return False
    grand = info.get("from")
    if grand is None or grand not in model.faces:
        return False
    outward = model.faces[main].centroid - model.faces[grand].centroid
    if float(np.linalg.norm(outward)) <= gp["shell_distance_tol"]:
        return False
    beyond = float((model.faces[cand].centroid - model.faces[main].centroid)
                   @ _unit(outward))
    return beyond > float(rp.get("wall_transition_end_section_tolerance", 1.0))


def _is_wall_transition(model, main, cand, section, params, pull, members):
    """Narrow wall strip: stays on the body arc and does not run into the outside."""
    rp, gp = params["features"]["流道"], params["geometry"]
    r = section.radius
    tolerance = gp["shell_distance_tol"]
    if _wall_transition_too_wide(model, cand, section, params, pull):
        return False
    main_neighbors = [n for n in model.neighbors(cand) if n in members]
    if not main_neighbors:
        return False

    lip = max(float(rp.get("attachment_lip_radius_ratio", 0.25)) * r, 2 * tolerance)
    rho, theta, _, _ = _face_arc(model.faces[cand], section, pull)
    _, _, start, wrap = _face_arc(model.faces[main], section, pull)
    inside = np.mod(theta - start, 2 * math.pi) <= wrap + math.radians(10)
    near = np.abs(rho - r) <= lip
    fraction = float(np.mean(inside & near))
    return fraction >= float(rp.get("attachment_inside_fraction", 0.80))


def _narrow_continuation(model, main, cand, section, edge, params, pull):
    """Treat a narrow tangent strip on the same arc as a continuation of the groove."""
    face = model.faces[cand]
    rp, gp = params["features"]["流道"], params["geometry"]
    if (face.outer_wall or face.stype not in ("bspline", "cylinder", "torus", "sphere")
            or edge.etype != "tangent"):
        return False
    if face.area > float(rp.get("narrow_continuation_area_ratio", 0.10)) * model.faces[main].area:
        return False
    r = section.radius
    tolerance = gp["shell_distance_tol"]
    lo, hi = _face_span(face, section)
    width_limit = float(rp.get("narrow_continuation_width_radius_ratio", 0.25)) * r + 2 * tolerance
    if hi - lo > width_limit:
        return False
    angle = math.radians(gp["tangent_tol_deg"])
    if not _section_seam(model, main, cand, section, angle, tolerance):
        return False
    rho, _, _, wrap = _face_arc(face, section, pull)
    lip = max(float(rp.get("attachment_lip_radius_ratio", 0.25)) * r, 2 * tolerance)
    if float(np.mean(np.abs(rho - r) <= lip)) < float(rp.get("attachment_inside_fraction", 0.80)):
        return False
    return abs(wrap - section.wrap) <= angle


def _low_transition_continuation(model, main, cand, section, edge, params):
    """Treat a low, small transition fragment as part of the groove bottom."""
    face = model.faces[cand]
    rp, gp = params["features"]["流道"], params["geometry"]
    if (face.outer_wall or face.stype not in ("bspline", "cylinder", "torus", "sphere")
            or edge.etype not in ("tangent", "concave")):
        return False
    main_face = model.faces[main]
    if face.area > float(rp.get("low_transition_area_ratio", 1.0)) * main_face.area:
        return False
    top = _face_top_z(model, main)
    if float(face.zmax) > top + gp["shell_distance_tol"]:
        return False
    drop = float(rp.get("low_transition_z_drop_radius_ratio", 0.5)) * section.radius
    return float(face.centroid[2]) <= top - drop + gp["shell_distance_tol"]


def _axis_junction(first, second, angle, tolerance, radius_ratio):
    """Two independently fitted sections meet near their axis ends."""
    if abs(float(first.axis @ second.axis)) >= math.cos(angle):
        return None
    along, _, _, _ = np.linalg.lstsq(
        np.column_stack((first.axis, -second.axis)), second.origin - first.origin, rcond=None)
    points = [section.origin + t * section.axis
              for section, t in zip((first, second), along)]
    gap = min(first.radius, second.radius) * radius_ratio + tolerance
    if float(np.linalg.norm(points[0] - points[1])) > gap:
        return None
    return (points[0] + points[1]) / 2


def _fit_arc(cut, normal, pull, params):
    """Fit the local section and return its bottom, circle and residual."""
    if len(cut) < 5:
        return None
    gp, rp = params["geometry"], params["features"]["流道"]
    vertical = _unit(pull - float(normal @ pull) * normal)
    side = np.cross(normal, vertical)
    uv = np.column_stack((cut @ side, cut @ vertical))
    mean = uv.mean(axis=0)
    local = uv - mean
    fit, _, rank, _ = np.linalg.lstsq(
        np.column_stack((2 * local, np.ones(len(cut)))),
        np.sum(local * local, axis=1), rcond=None)
    if rank < 3:
        return None
    center = fit[:2] + mean
    radial = uv - center
    distances = np.linalg.norm(radial, axis=1)
    radius = float(distances.mean())
    residual = float(np.max(abs(distances - radius)))
    fit_tol = gp["mesh_deflection"] + gp["shell_distance_tol"]
    if not rp["radius_range"][0] <= radius <= rp["radius_range"][1] or residual > fit_tol:
        return None

    angles = np.arctan2(radial[:, 1], radial[:, 0])
    order = np.argsort(angles)
    angles = angles[order]
    gaps = np.diff(np.r_[angles, angles[0] + math.tau])
    gap = int(np.argmax(gaps))
    wrap = math.tau - float(gaps[gap])
    if wrap < math.radians(float(rp.get("seam_min_arc_deg", 30.0))):
        return None
    open_angle = float(angles[gap] + gaps[gap] / 2)
    if math.sin(open_angle) < float(rp.get("seam_open_nz", 0.2)):
        return None
    if center[1] <= mean[1] + 0.1 * radius:
        return None

    bottom = cut[int(np.argmin(uv[:, 1]))]
    center3 = center[0] * side + center[1] * vertical
    return {"bottom": bottom, "center": center3, "radius": radius,
            "wrap": wrap, "residual": residual}


def _seam_evidence(model, current, candidate, params, pull, radius, groove_axis,
                   *, use_groove_axis=False):
    """Check the local section on both sides of a tangent seam."""
    edge = model.edge(current, candidate)
    if edge.etype != "tangent":
        return False
    ends = None
    for edge_id in edge.edge_ids:
        topo = model.topology_edges.get(edge_id)
        if topo is not None and len(topo.endpoints) == 2:
            ends = np.asarray(topo.endpoints)
            break
    if ends is None:
        return False
    chord = ends[1] - ends[0]
    if float(np.linalg.norm(chord)) < 1e-9:
        return False
    longitudinal = math.radians(float(params["features"]["流道"].get("seam_longitudinal_deg", 20.0)))
    if abs(float(_unit(chord) @ groove_axis)) >= math.cos(longitudinal):
        return True

    normal = groove_axis if use_groove_axis else np.cross(chord, pull)
    if float(np.linalg.norm(normal)) < 1e-9:
        delta = model.faces[candidate].centroid - model.faces[current].centroid
        normal = delta - float(delta @ pull) * pull
    if float(np.linalg.norm(normal)) < 1e-9:
        return False
    normal = _unit(normal)

    gp = params["geometry"]
    rp = params["features"]["流道"]
    mid = ends.mean(axis=0)
    station = float(mid @ normal)
    offset = max(2 * gp["mesh_deflection"], 0.05 * radius)

    def stations(face_id):
        face = model.faces[face_id]
        proj = _points(face) @ normal
        lo, hi = float(proj.min()), float(proj.max())
        sign = 1.0 if station <= 0.5 * (lo + hi) else -1.0
        near = min(max(station + sign * offset, lo + 1e-6), hi - 1e-6)
        far = min(max(station + sign * 2 * offset, lo + 1e-6), hi - 1e-6)
        return near, far

    def cuts(face_id, at):
        face = model.faces[face_id]
        if not len(face.tris):
            return np.empty((0, 3))
        return _cut_points(face.tris, normal, at)

    cur_at, cur_far_at = stations(current)
    nxt_at, nxt_far_at = stations(candidate)
    cur_near_cut, cur_far_cut = cuts(current, cur_at), cuts(current, cur_far_at)
    nxt_near_cut, nxt_far_cut = cuts(candidate, nxt_at), cuts(candidate, nxt_far_at)
    cur_near, cur_far = _fit_arc(cur_near_cut, normal, pull, params), _fit_arc(cur_far_cut, normal, pull, params)
    nxt_near, nxt_far = _fit_arc(nxt_near_cut, normal, pull, params), _fit_arc(nxt_far_cut, normal, pull, params)
    cur_arc = cur_near or cur_far
    nxt_arc = nxt_near or nxt_far
    if cur_arc is None or nxt_arc is None:
        return False

    bottom_tol = max(float(rp.get("seam_bottom_tolerance_radius_ratio", 0.20)) * radius,
                     2 * (gp["mesh_deflection"] + gp["shell_distance_tol"]))
    if float(np.linalg.norm(cur_arc["bottom"] - nxt_arc["bottom"])) > bottom_tol:
        return False
    radius_tol = max(params["features"]["孔"]["radius_tol"], 0.05 * radius)
    if abs(cur_arc["radius"] - nxt_arc["radius"]) > radius_tol:
        return False

    if all(item is not None for item in (cur_near, cur_far, nxt_near, nxt_far)):
        before = cur_near["bottom"] - cur_far["bottom"]
        after = nxt_far["bottom"] - nxt_near["bottom"]
        if float(np.linalg.norm(before)) > 1e-9 and float(np.linalg.norm(after)) > 1e-9:
            cosine = float(_unit(before) @ _unit(after))
            bend = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
            if bend > float(rp.get("seam_bend_tolerance_deg", 45.0)):
                return False
    return True


def _bridge_group(model, current, first, groove, profiles, sections, params, pull, labels):
    """Cross unfitted tangent faces and find the next independently fitted segment."""
    rp, gp = params["features"]["流道"], params["geometry"]
    angle = math.radians(gp["tangent_tol_deg"])
    tolerance = gp["shell_distance_tol"]
    radius_tol = params["features"]["孔"]["radius_tol"]
    radius_ratio = float(rp.get("junction_bridge_axis_gap_radius_ratio", 0.30))
    wrap_tol = math.radians(float(rp.get("junction_wrap_tolerance_deg", 45.0)))
    max_faces = int(rp.get("junction_group_max_faces", 8))
    max_path = float(rp.get("junction_max_path_radius", 15.0)) * groove.radius

    group = {first}
    parent = {first: current}
    edge_ok = {(current, first): _seam_evidence(
        model, current, first, params, pull, groove.radius, groove.axis)}
    distance = {first: 0.0}
    pending = deque([first])
    while pending:
        cur = pending.popleft()
        for neighbor in model.neighbors(cur):
            if neighbor == current or neighbor in group or neighbor in labels:
                continue
            edge = model.edge(cur, neighbor)
            if edge.etype != "tangent":
                continue
            seam_ok = _seam_evidence(model, cur, neighbor, params, pull, groove.radius, groove.axis)
            if neighbor in sections:
                fitted = sections[neighbor]
            else:
                if neighbor not in profiles:
                    profiles[neighbor] = _section(model, neighbor, pull, params)
                fitted = profiles[neighbor]
            if fitted is not None:
                local = _section_at_seam(model, cur, neighbor, fitted)
                if (abs(fitted.radius - groove.radius) > radius_tol
                        or abs(local.wrap - groove.wrap) > wrap_tol):
                    continue
                same_axis = abs(float(local.axis @ groove.axis)) >= math.cos(angle)
                if same_axis or _axis_junction(
                        groove, local, angle, tolerance, radius_ratio) is not None:
                    path = []
                    checks = [seam_ok]
                    node = cur
                    while node != current:
                        path.append(node)
                        checks.append(edge_ok.get((parent[node], node), False))
                        node = parent[node]
                    path.reverse()
                    path_area = sum(model.faces[f].area for f in path)
                    small_path = path_area <= 0.25 * model.faces[neighbor].area
                    if sum(checks) >= max(1, len(checks) - 1) or small_path:
                        return neighbor, fitted, path, group
                continue
            face = model.faces[neighbor]
            if face.outer_wall or face.stype not in ("bspline", "sphere"):
                continue
            step = float(np.linalg.norm(face.centroid - model.faces[cur].centroid))
            if len(group) >= max_faces or distance[cur] + step > max_path:
                continue
            group.add(neighbor)
            parent[neighbor] = cur
            edge_ok[(cur, neighbor)] = seam_ok
            distance[neighbor] = distance[cur] + step
            pending.append(neighbor)
    return None


def _fits_round_head(face, radius, tolerance):
    points = _points(face)
    local = points - points.mean(axis=0)
    equation = np.column_stack((2 * local, np.ones(len(local))))
    fit, _, rank, _ = np.linalg.lstsq(equation, np.sum(local * local, axis=1), rcond=None)
    if rank < 4:
        return False
    radial = np.linalg.norm(local - fit[:3], axis=1)
    return bool(np.max(abs(radial - radius)) <= tolerance)


def _narrows_to_end(model, previous, last, params, pull, radius):
    """A round head: cross-section shrinks toward the free end."""
    edge = model.edge(previous, last)
    if edge.etype != "tangent":
        return False
    ends = None
    for edge_id in edge.edge_ids:
        topo = model.topology_edges.get(edge_id)
        if topo is not None and len(topo.endpoints) == 2:
            ends = np.asarray(topo.endpoints)
            break
    if ends is None:
        return False
    chord = ends[1] - ends[0]
    normal = np.cross(chord, pull)
    if float(np.linalg.norm(normal)) < 1e-9:
        return False
    normal = _unit(normal)
    face = model.faces[last]
    proj = _points(face) @ normal
    lo, hi = float(proj.min()), float(proj.max())
    span = hi - lo
    if span < 2 * params["geometry"]["mesh_deflection"]:
        return False
    gp = params["geometry"]
    vertical = _unit(pull - float(normal @ pull) * normal)
    side = np.cross(normal, vertical)
    seam_station = float(ends.mean(axis=0) @ normal)

    def section(fraction):
        cut = _cut_points(face.tris, normal, lo + fraction * span)
        if len(cut) < 5:
            return None
        u, v = cut @ side, cut @ vertical
        return (float(np.ptp(u) + np.ptp(v)),
                cut[int(np.argmin(v))])

    near, far = section(0.2), section(0.8)
    if near is None or far is None:
        return False
    if abs(lo + 0.2 * span - seam_station) > abs(lo + 0.8 * span - seam_station):
        near, far = far, near
    width_near, bottom_near = near
    width_far, bottom_far = far
    if width_far >= 0.8 * width_near:
        return False
    fit_tol = gp["mesh_deflection"] + gp["shell_distance_tol"]
    if (_fits_round_head(face, radius, fit_tol)
            and _seam_evidence(model, previous, last, params, pull, radius, normal,
                               use_groove_axis=True)):
        return True
    # Preserve the continuity check for trimmed heads with too little spherical evidence.
    bottom_tol = max(0.5 * radius, 2 * fit_tol)
    return float(np.linalg.norm(bottom_far - bottom_near)) <= bottom_tol


def _find_round_ends(model, members, sections, params, pull, labels):
    """Find narrowing round heads beyond a validated segment's transition faces."""
    rp, gp = params["features"]["流道"], params["geometry"]
    max_faces = int(rp.get("junction_group_max_faces", 8))
    max_path = float(rp.get("junction_max_path_radius", 15.0))
    out: list[tuple[list[int], int]] = []
    for main in sorted(members):
        section = sections.get(main)
        if section is None:
            continue
        for first in model.neighbors(main):
            if first in members or first in labels:
                continue
            face = model.faces[first]
            if (face.outer_wall or face.stype not in ("bspline", "sphere")
                    or model.edge(main, first).etype != "tangent"):
                continue
            parent = {first: main}
            group = {first}
            pending = deque([first])
            leaves: list[int] = []
            while pending:
                cur = pending.popleft()
                grew = False
                for neighbor in model.neighbors(cur):
                    if neighbor in group or neighbor in members or neighbor in labels:
                        continue
                    if neighbor in sections or model.edge(cur, neighbor).etype != "tangent":
                        continue
                    candidate = model.faces[neighbor]
                    if candidate.outer_wall or candidate.stype not in ("bspline", "sphere"):
                        continue
                    if len(group) >= max_faces:
                        continue
                    step = float(np.linalg.norm(candidate.centroid - model.faces[cur].centroid))
                    path_len = sum(
                        float(np.linalg.norm(model.faces[f].centroid - model.faces[parent[f]].centroid))
                        for f in group)
                    if path_len + step > max_path * section.radius:
                        continue
                    group.add(neighbor)
                    parent[neighbor] = cur
                    pending.append(neighbor)
                    grew = True
                if not grew:
                    leaves.append(cur)
            for leaf in leaves:
                path = []
                node = leaf
                while node != main:
                    path.append(node)
                    node = parent[node]
                path.reverse()
                if _narrows_to_end(model, parent[leaf], leaf, params, pull, section.radius):
                    out.append((path, main))
    return out


def _end_cap_tolerance_ratio(model, main, cand, params, labels, members, attached):
    """Relax the cap arc tolerance when the cap opens onto a parting or large plane."""
    rp = params["features"]["流道"]
    ratio = float(rp.get("end_cap_arc_tolerance_ratio", 0.10))
    large_plane = float(rp.get("trapezoid_plane_max_area", 400.0))
    for neighbor in model.neighbors(cand):
        if neighbor == main or neighbor in members or neighbor in attached:
            continue
        face = model.faces[neighbor]
        if labels.get(neighbor) == "分型面":
            return ratio * float(rp.get("end_cap_large_plane_tolerance_factor", 1.5))
        if face.stype == "plane" and model.area_of(neighbor) > large_plane:
            return ratio * float(rp.get("end_cap_large_plane_tolerance_factor", 1.5))
    return ratio


def _find_attachments(model, members, sections, params, pull, labels):
    """One-hop attached faces: round end caps and junction/wall transitions."""
    labels = labels or {}
    attached: dict[int, dict] = {}
    for main in sorted(members):
        section = sections.get(main)
        if section is None:
            continue
        for cand in model.neighbors(main):
            if cand in members or cand in attached or cand in labels:
                continue
            face = model.faces[cand]
            if face.outer_wall or face.stype not in ("bspline", "sphere"):
                continue
            edge = model.edge(main, cand)
            if edge.etype != "tangent":
                continue
            outside = _has_outside_tangent(model, cand, members, attached)
            local = _section_at_seam(model, main, cand, section)
            ratio = _end_cap_tolerance_ratio(model, main, cand, params, labels, members, attached)
            if _is_end_cap(model, main, cand, local, edge, params, pull, ratio):
                if outside:
                    continue
                attached[cand] = {"role": "end_cap", "from": main}
            elif _is_wall_transition(model, main, cand, local, params, pull, members):
                # A narrow wall strip may border the surrounding face. Keep the strip,
                # not the parent face beyond it.
                attached[cand] = {"role": "wall_transition", "from": main}
    return attached


def _attached_section_source(model, main, attached, sections, params, pull):
    """Find the verified groove section behind an attached transition chain."""
    node = main
    seen = set()
    while node is not None and node not in seen:
        seen.add(node)
        section = sections.get(node)
        if section is None:
            section = _section(model, node, pull, params)
        if section is not None:
            return node, section
        info = attached.get(node) or {}
        node = info.get("from")
    return None, None


def _find_transition_wall_faces(model, members, attached, sections, params, pull, labels):
    """Collect one more layer of narrow wall strips around attached transitions.

    A transition face such as a junction face can sit between the main groove and
    a tiny wall strip.  Only the original attached set is used as the base, so
    this does not recurse into product/outlet faces.  If the immediate parent
    has no usable section, walk its ``from`` chain and use the verified groove
    section for the low small-face check.
    """
    labels = labels or {}
    base = list(attached.items())
    structural = set(members) | set(attached)
    out: dict[int, dict] = {}
    for main, info in base:
        if info.get("role") not in ("junction_transition", "end_cap", "wall_transition"):
            continue
        source, section = _attached_section_source(
            model, main, attached, sections, params, pull)
        if section is None:
            continue
        for cand in model.neighbors(main):
            if cand in structural or cand in out or cand in labels:
                continue
            face = model.faces[cand]
            if face.outer_wall or face.stype not in ("bspline", "sphere"):
                continue
            edge = model.edge(main, cand)
            if edge.etype != "tangent":
                continue
            if (_wall_transition_too_wide(model, cand, section, params, pull)
                    or _crosses_end_section(model, main, cand, attached, params)):
                continue
            local = _section_at_seam(model, main, cand, section)
            if _is_wall_transition(model, main, cand, local, params, pull, structural):
                out[cand] = {"role": "wall_transition", "from": main}
            elif _low_transition_continuation(model, source, cand, section, edge, params):
                out[cand] = {"role": "wall_transition", "from": main}
    return out


def recover_groove(model, seed, params, labels, relaxed_seed=False):
    """Keep verified groove sections and their tangent continuations."""
    if (model.shape is None or not model.sew_info.get("free_edges")
            or TopExp_Explorer(model.shape, TopAbs_SOLID).More()):
        return None
    pull = _unit(np.asarray(params["pull_direction"], dtype=float))
    first = _section(model, seed, pull, params, strict=not relaxed_seed)
    if first is None:
        return None

    gp = params["geometry"]
    angle = math.radians(gp["tangent_tol_deg"])
    tolerance = gp["shell_distance_tol"]
    radius_tol = params["features"]["孔"]["radius_tol"]
    radius_ratio = params["features"]["流道"]["junction_axis_gap_radius_ratio"]
    sections = {seed: first}
    profiles = {seed: first}
    references = {seed: seed}
    branch_links = set()
    transition_faces: set[int] = set()
    extra_links: set[tuple[int, int]] = set()
    parent = {seed: None}
    pending = deque([seed])
    while pending:
        current = pending.popleft()
        reference = references[current]
        groove = sections[reference]
        for neighbor in model.neighbors(current):
            face = model.faces[neighbor]
            if (neighbor in parent or neighbor in labels or face.outer_wall
                    or face.stype not in ("cylinder", "bspline", "torus")
                    or model.edge(current, neighbor).etype != "tangent"):
                continue
            if neighbor not in profiles:
                profiles[neighbor] = _section(model, neighbor, pull, params)
            fitted = profiles[neighbor]
            if fitted is not None and abs(fitted.radius - groove.radius) > radius_tol:
                continue
            local = _section_at_seam(model, current, neighbor, sections.get(current, groove))
            if fitted is not None:
                local_ok = (abs(fitted.radius - local.radius) <= radius_tol
                            and abs(fitted.wrap - local.wrap) <= angle
                            and abs(float(fitted.axis @ local.axis)) >= math.cos(angle))
                if local_ok:
                    references[neighbor] = neighbor
                    sections[neighbor] = fitted
                    parent[neighbor] = current
                    pending.append(neighbor)
                    continue
                if groove.local_sections or fitted.local_sections:
                    adjacent = _section_at_seam(model, current, neighbor, fitted)
                    other_axis = adjacent.axis if float(local.axis @ adjacent.axis) >= 0 else -adjacent.axis
                    axis = _unit(local.axis + other_axis)
                    if _seam_evidence(model, current, neighbor, params, pull, groove.radius, axis,
                                      use_groove_axis=True):
                        references[neighbor] = neighbor
                        sections[neighbor] = fitted
                        parent[neighbor] = current
                        pending.append(neighbor)
                        continue
            compatible = (face.stype == "bspline" if fitted is None else
                          abs(fitted.wrap - groove.wrap) <= angle
                          and abs(float(fitted.axis @ groove.axis)) >= math.cos(angle))
            if fitted is not None and compatible:
                references[neighbor] = reference
                sections[neighbor] = fitted
                parent[neighbor] = current
                pending.append(neighbor)
                continue
            if fitted is not None and current in sections and _branch_seam(
                    model, current, neighbor, sections[current], fitted, angle, tolerance, radius_ratio):
                references[neighbor] = neighbor
                sections[neighbor] = fitted
                parent[neighbor] = current
                branch_links.update(((current, neighbor), (neighbor, current)))
                pending.append(neighbor)
                continue
            if not relaxed_seed and _low_transition_continuation(
                    model, current, neighbor, local, model.edge(current, neighbor), params):
                references[neighbor] = reference
                sections[neighbor] = groove
                parent[neighbor] = current
                pending.append(neighbor)
                continue
            if _narrow_continuation(model, current, neighbor, local,
                                    model.edge(current, neighbor), params, pull):
                references[neighbor] = reference
                sections[neighbor] = groove
                parent[neighbor] = current
                pending.append(neighbor)
                continue

            bridge = _bridge_group(model, current, neighbor, local, profiles,
                                   sections, params, pull, labels)
            if bridge is None:
                continue
            target, target_section, path, _group = bridge
            same_segment = (not groove.local_sections and not target_section.local_sections
                            and abs(float(target_section.axis @ groove.axis)) >= math.cos(angle)
                            and abs(target_section.wrap - groove.wrap) <= angle)
            previous = current
            for fid in path:
                if fid not in parent:
                    parent[fid] = previous
                references[fid] = reference
                extra_links.update(((previous, fid), (fid, previous)))
                if not same_segment:
                    transition_faces.add(fid)
                previous = fid
            if target in sections:
                extra_links.update(((previous, target), (target, previous)))
            else:
                sections[target] = target_section
                references[target] = reference if same_segment else target
                if target not in parent:
                    parent[target] = previous
                pending.append(target)
            extra_links.update(((previous, target), (target, previous)))
            if not same_segment:
                branch_links.add((previous, target))

    # Unfitted transition faces only belong to a groove when they lead to another section.
    links = set(extra_links)
    for endpoint in sections:
        seen = set()
        while parent[endpoint] is not None and endpoint not in seen:
            seen.add(endpoint)
            previous = parent[endpoint]
            links.add((previous, endpoint))
            links.add((endpoint, previous))
            endpoint = previous
    members = sections.keys() | {a for a, _ in links} | transition_faces
    transition_links = {(a, b) for a, b in links if b in transition_faces}
    segments = {}
    for fid in members:
        ref = references.get(fid)
        if ref is None or ref not in sections:
            continue
        segments.setdefault(ref, {"axis": sections[ref].axis, "faces": set()})["faces"].add(fid)
    attached = _find_attachments(model, members, sections, params, pull, labels)
    for path, main in _find_round_ends(model, members, sections, params, pull, labels):
        if attached.get(path[-1], {}).get("role") == "end_cap":
            continue
        for index, fid in enumerate(path[:-1]):
            attached[fid] = {"role": "junction_transition",
                             "from": main if index == 0 else path[index - 1]}
        attached[path[-1]] = {"role": "end_cap",
                              "from": path[-2] if len(path) > 1 else main}
    for fid in transition_faces:
        attached[fid] = {"role": "junction_transition", "from": parent.get(fid)}
    attached.update(_find_transition_wall_faces(
        model, members, attached, sections, params, pull, labels))
    return {"radius": first.radius, "seed_only": not links, "relaxed_seed": relaxed_seed,
            "open_shell_groove": {
        "axis": first.axis, "faces": members, "section_faces": set(sections),
        "links": links, "branch_links": branch_links,
        "transition_links": transition_links,
        "segments": list(segments.values()), "attached_faces": attached,
    }}
