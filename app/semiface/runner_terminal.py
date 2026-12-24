"""Closed terminal-cap recognition for round runners.

The pass runs after main runner flow and local fragment completion.  It only
looks at faces that are tangent to the verified runner body, and requires a
stitched semicircular entrance section plus a closing curved face bounded by a
larger outer surface.  All thresholds are relative to the local runner radius
or section area and live in ``features.流道.terminal_cap``.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .geometry import _unit
from .runner_groove import seed_section


@dataclass
class _Port:
    ok: bool
    reason: str = ""
    center: np.ndarray | None = None
    radius: float | None = None
    normal: np.ndarray | None = None
    flow: np.ndarray | None = None
    source: int | None = None
    length: float = 0.0
    chord: float = 0.0
    local_radius: float | None = None
    edge_count: int = 0
    tangent: bool = False
    metrics: dict | None = None


def _points(face):
    return face.tris.reshape(-1, 3) if len(face.tris) else face.samples


def _planar_normal(points, center=None):
    pts = np.asarray(points, dtype=float)
    c = pts.mean(axis=0) if center is None else center
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    return _unit(vt[-1])


def _fit_circle(points):
    """Least-squares 3D circle fit through ordered boundary endpoints."""
    pts = np.asarray(points, dtype=float)
    c = pts.mean(axis=0)
    _, sv, vt = np.linalg.svd(pts - c, full_matrices=False)
    if len(pts) < 3 or sv[-1] > max(1e-5, sv[0] * 0.02):
        return None
    normal = _unit(vt[-1])
    e1 = _unit(vt[0])
    e2 = np.cross(normal, e1)
    xy = np.stack(((pts - c) @ e1, (pts - c) @ e2), axis=1)
    a = np.c_[2.0 * xy[:, 0], 2.0 * xy[:, 1], np.ones(len(xy))]
    b = (xy ** 2).sum(axis=1)
    try:
        sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy, k = sol
    r2 = k + cx * cx + cy * cy
    if not np.isfinite(r2) or r2 <= 0:
        return None
    radius = math.sqrt(float(r2))
    center = c + cx * e1 + cy * e2
    residual = float(np.max(np.abs(np.linalg.norm(pts - center, axis=1) - radius)))
    return center, radius, normal, residual


def _stitch_port_edges(model, edges, tolerance):
    """Stitch topology edges of one section by endpoint continuity.

    Returns ``(ordered_vertices, total_length, edge_radii, reason)``.
    """
    # Merge endpoints that coincide within tolerance.
    nodes: list[np.ndarray] = []

    def node_index(pt):
        p = np.asarray(pt, dtype=float)
        for i, q in enumerate(nodes):
            if np.linalg.norm(p - q) <= tolerance:
                return i
        nodes.append(p)
        return len(nodes) - 1

    segments = []
    radii = []
    for topo in edges:
        ends = list(topo.endpoints)
        if len(ends) != 2 or topo.closed:
            return None, 0.0, [], "port_not_open"
        u, v = node_index(ends[0]), node_index(ends[1])
        if u == v or topo.length <= 1e-9:
            return None, 0.0, [], "port_degenerate"
        segments.append((u, v, float(topo.length)))
        if topo.circle_radius is not None:
            radii.append(float(topo.circle_radius))
    if not segments:
        return None, 0.0, [], "port_empty"

    adjacency: dict[int, list[tuple[int, float, int]]] = {}
    for idx, (u, v, length) in enumerate(segments):
        adjacency.setdefault(u, []).append((v, length, idx))
        adjacency.setdefault(v, []).append((u, length, idx))
    if len(segments) != len(adjacency) - 1:
        return None, 0.0, [], "port_branched_or_closed"
    endpoints = sorted(node for node, items in adjacency.items() if len(items) == 1)
    if len(nodes) < 2 or len(endpoints) != 2 or any(len(v) > 2 for v in adjacency.values()):
        return None, 0.0, [], "port_not_open"
    # Single connected chain.
    start = endpoints[0]
    ordered = [start]
    total = 0.0
    used_edges = set()
    current = start
    previous_edge = -1
    while True:
        options = [item for item in adjacency[current] if item[2] != previous_edge]
        if not options:
            break
        nxt, length, edge_idx = options[0]
        if edge_idx in used_edges:
            return None, 0.0, [], "port_reused_edge"
        used_edges.add(edge_idx)
        total += length
        ordered.append(nxt)
        previous_edge = edge_idx
        current = nxt
        if current == start:
            return None, 0.0, [], "port_closed_loop"
    if len(used_edges) != len(segments) or len(ordered) != len(nodes):
        return None, 0.0, [], "port_disconnected"
    return [nodes[i] for i in ordered], total, radii, ""


def _frame_from_face(model, fid, point, result, params):
    """Local centreline and radius of a verified runner face near ``point``."""
    face = model.faces[fid]
    tol = params["geometry"]["shell_distance_tol"]
    if face.stype == "cylinder" and face.axis_dir is not None and face.axis_loc is not None:
        axis = _unit(np.asarray(face.axis_dir, dtype=float))
        rel = point - face.axis_loc
        dist = float(np.linalg.norm(rel - float(rel @ axis) * axis))
        radius = face.radius
        if radius:
            return {"axis": axis, "radius": float(radius), "distance": dist,
                    "kind": "cylinder", "center": face.axis_loc}
    if (face.stype == "torus" and face.axis_dir is not None and face.axis_loc is not None
            and face.major_radius and face.radius):
        axis_dir = _unit(np.asarray(face.axis_dir, dtype=float))
        delta = point - face.axis_loc
        height = float(delta @ axis_dir)
        radial = delta - height * axis_dir
        radial_len = float(np.linalg.norm(radial))
        if radial_len > tol:
            radial_unit = radial / radial_len
            # Centreline is the major circle; tangent is the local flow axis.
            axis = _unit(np.cross(axis_dir, radial_unit))
            center = face.axis_loc + float(face.major_radius) * radial_unit
            dist = math.hypot(height, radial_len - float(face.major_radius))
            return {"axis": axis, "radius": float(face.radius), "distance": dist,
                    "kind": "torus", "center": center}
    flow = result.ctx.get("round_flow")
    section = (flow.profiles.get(fid) if flow is not None else None)
    if section is None:
        section = seed_section(model, fid, params)
    if section is not None:
        axis = _unit(np.asarray(section.axis, dtype=float))
        rel = point - section.origin
        dist = float(np.linalg.norm(rel - float(rel @ axis) * axis))
        return {"axis": axis, "radius": float(section.radius), "distance": dist,
                "kind": "section", "center": section.origin}
    return None


def _entry_edges(model, group, members):
    pairs = []
    topo = []
    seen = set()
    tangent = True
    for i in sorted(group):
        for j in sorted(model.neighbors(i)):
            if j not in members:
                continue
            edge = model.edge(i, j)
            pairs.append((i, j, edge))
            if edge.etype != "tangent":
                tangent = False
            for eid in edge.edge_ids:
                if eid in seen or eid not in model.topology_edges:
                    continue
                seen.add(eid)
                topo.append(model.topology_edges[eid])
    return pairs, topo, tangent


def _port_analysis(model, result, group, members, params, approx_radius):
    cfg = params["features"]["流道"]["terminal_cap"]
    gp = params["geometry"]
    pairs, topo, tangent = _entry_edges(model, group, members)
    if not pairs:
        return _Port(False, "no_runner_port")
    if not tangent:
        return _Port(False, "entry_not_tangent")
    if any(model.edge(i, j).bend_deg > cfg["port_tangent_bend_deg"]
           and 180.0 - model.edge(i, j).bend_deg > cfg["port_tangent_bend_deg"]
           for i, j, _ in pairs):
        return _Port(False, "entry_not_tangent")
    source_ids = sorted({j for _, j, _ in pairs})
    tolerance = max(float(gp["shell_distance_tol"]),
                    float(approx_radius) * cfg["port_endpoint_tolerance_ratio"])
    ordered, total_len, edge_radii, reason = _stitch_port_edges(model, topo, tolerance)
    if ordered is None:
        return _Port(False, reason)
    if len(pairs) < int(cfg["port_min_edges"]):
        return _Port(False, "port_too_few_edges")
    chord = float(np.linalg.norm(ordered[-1] - ordered[0]))
    if chord <= 1e-9:
        return _Port(False, "port_zero_chord")
    fit = _fit_circle(ordered) if len(ordered) >= 3 else None
    if fit is not None:
        center, port_radius, normal, residual = fit
    elif edge_radii:
        port_radius = float(np.median(edge_radii))
        center = 0.5 * (ordered[0] + ordered[-1])
        normal = None
        residual = 0.0
    else:
        return _Port(False, "port_curve_unknown")
    if port_radius <= 1e-9:
        return _Port(False, "port_radius_invalid")
    radius_tol = float(cfg["port_radius_tolerance_ratio"])
    if abs(port_radius - approx_radius) > radius_tol * max(approx_radius, port_radius):
        return _Port(False, "port_radius_mismatch")

    # Fit the source runner centreline and choose the closest compatible frame.
    frames = [fr for sid in source_ids
              if (fr := _frame_from_face(model, sid, center, result, params)) is not None]
    if not frames:
        return _Port(False, "runner_frame_unknown")
    if normal is None:
        # A single circular edge still carries the local section orientation
        # through the source centreline axis.
        best_frame = min(frames, key=lambda fr: (fr["distance"], abs(fr["radius"] - port_radius)))
        cap_points = np.concatenate([_points(model.faces[i]) for i in group])
        cap_center = cap_points.mean(axis=0)
        flow = best_frame["axis"]
        if float((cap_center - center) @ flow) < 0:
            flow = -flow
        normal = flow
    else:
        cap_points = np.concatenate([_points(model.faces[i]) for i in group])
        cap_center = cap_points.mean(axis=0)
        sign = 1.0 if float((cap_center - center) @ normal) >= 0 else -1.0
        flow = _unit(sign * normal)
        best_frame = None
        for fr in frames:
            dot = abs(float(fr["axis"] @ flow))
            err = (fr["distance"], -dot, abs(fr["radius"] - port_radius))
            if best_frame is None or err < best_frame[0]:
                best_frame = (err, fr)
        best_frame = best_frame[1]
    axis_angle = math.degrees(math.acos(max(-1.0, min(1.0, abs(float(best_frame["axis"] @ flow))))))
    if axis_angle > float(cfg["port_axis_tolerance_deg"]):
        return _Port(False, "port_axis_mismatch")
    local_radius = float(best_frame["radius"])
    radius_error = abs(port_radius - local_radius)
    if radius_error > radius_tol * max(local_radius, port_radius):
        return _Port(False, "port_radius_mismatch")
    arc_angle = total_len / port_radius
    if abs(arc_angle - math.pi) > float(cfg["port_arc_tolerance_ratio"]) * math.pi:
        return _Port(False, "port_arc_mismatch")
    chord_ratio = chord / (2.0 * local_radius)
    lo, hi = cfg["port_chord_ratio_range"]
    if not (lo <= chord_ratio <= hi):
        return _Port(False, "port_chord_mismatch")
    center_tol = float(cfg["port_center_tolerance_ratio"]) * local_radius
    if best_frame["distance"] > center_tol:
        return _Port(False, "port_center_mismatch")
    if residual > float(cfg["port_circle_residual_ratio"]) * max(local_radius, port_radius):
        return _Port(False, "port_circle_fit_failed")
    metrics = {
        "edge_count": len(pairs),
        "topology_edges": len(topo),
        "arc_length": round(total_len, 4),
        "chord": round(chord, 4),
        "fit_radius": round(port_radius, 4),
        "local_radius": round(local_radius, 4),
        "arc_angle_deg": round(math.degrees(arc_angle), 2),
        "chord_radius_ratio": round(chord_ratio, 4),
        "axis_angle_deg": round(axis_angle, 2),
        "center_error": round(float(best_frame["distance"]), 4),
        "circle_residual": round(residual, 5),
        "source_kind": best_frame["kind"],
    }
    return _Port(True, "", center, port_radius, normal if normal is not None else flow,
                 flow, source_ids[0], total_len, chord, local_radius, len(pairs), True, metrics)


def _point_metrics(points, center, flow):
    rel = np.asarray(points, dtype=float) - center
    t = rel @ flow
    perp = rel - np.outer(t, flow)
    return t, np.linalg.norm(perp, axis=1)


def _slot_ok(face, seam, flow, radius, cfg):
    pts = _points(face)
    if not len(pts):
        return False
    rel = pts - seam
    t = rel @ flow
    if t.max() > float(cfg["group_max_forward_ratio"]) * radius:
        return False
    if t.min() < -float(cfg["group_behind_ratio"]) * radius:
        return False
    perp = rel - np.outer(t, flow)
    if float(np.linalg.norm(perp, axis=1).max()) > float(cfg["group_lateral_radius_ratio"]) * radius:
        return False
    if float(np.linalg.norm(rel, axis=1).max()) > float(cfg["group_reach_radius_ratio"]) * radius:
        return False
    return True


def _collect_group(model, entry, source, seam, flow, radius, members, labels, existing, params):
    cfg = params["features"]["流道"]["terminal_cap"]
    cap_types = set(cfg["cap_types"])
    section_area = math.pi * radius * radius
    group = {entry}
    parents = {entry: source}
    queue = deque([entry])
    max_faces = int(cfg["group_max_faces"])

    def allowed(fid):
        if fid in members or fid in labels or fid in existing:
            return False
        face = model.faces[fid]
        if face.outer_wall or face.facing_down or face.stype == "cone":
            return False
        if face.stype in cap_types:
            if face.area > float(cfg["group_max_area_section_ratio"]) * section_area:
                return False
            return _slot_ok(face, seam, flow, radius, cfg)
        if face.stype == "plane":
            if face.area > float(cfg["sliver_area_radius_sq_max"]) * radius * radius:
                return False
            if float(np.linalg.norm(face.bbox_max - face.bbox_min)) > float(
                    cfg["sliver_span_radius_ratio"]) * radius:
                return False
            return _slot_ok(face, seam, flow, radius, cfg)
        return False

    while queue:
        cur = queue.popleft()
        for n in sorted(model.neighbors(cur)):
            if n in group or n in members:
                continue
            if len(group) >= max_faces:
                break
            edge = model.edge(cur, n)
            if edge.etype != "tangent":
                continue
            if not allowed(n):
                continue
            group.add(n)
            parents[n] = cur
            queue.append(n)
    return group, parents


def _looks_like_runner_continuation(model, fid, radius, result, params):
    face = model.faces[fid]
    if face.stype == "cone":
        return True
    if (face.stype in ("cylinder", "torus") and face.concave and not face.outer_wall
            and not face.facing_down and face.radius
            and abs(float(face.radius) - radius) <= max(params["geometry"]["shell_distance_tol"],
                                                       radius * 0.25)):
        return True
    flow = result.ctx.get("round_flow")
    section = flow.profiles.get(fid) if flow is not None else None
    if section is None:
        section = seed_section(model, fid, params)
    return bool(section is not None and abs(float(section.radius) - radius)
                <= max(params["geometry"]["shell_distance_tol"], radius * 0.25))


def _outer_support(model, group, members, labels, radius, params):
    cfg = params["features"]["流道"]["terminal_cap"]
    section_area = math.pi * radius * radius
    direct = {n for i in group for n in model.neighbors(i)} - group - members
    protected = sorted({labels[n] for n in direct
                        if labels.get(n) not in (None, "分型面")})
    known = any(labels.get(n) == "分型面" for n in direct)
    support = set()
    seen = set(group) | set(members)
    queue = deque((n, 0) for n in sorted(direct)
                  if labels.get(n) in (None, "分型面"))
    max_faces = int(cfg["outer_group_max_faces"])
    while queue and len(support) < max_faces:
        fid, depth = queue.popleft()
        if fid in seen:
            continue
        face = model.faces[fid]
        if face.outer_wall or face.facing_down or face.stype == "cone":
            continue
        seen.add(fid)
        near_flat = abs(float(face.nz)) >= float(cfg["outer_nz_min"])
        small = face.area <= float(cfg["outer_fragment_area_section_ratio"]) * section_area
        if labels.get(fid) == "分型面":
            support.add(fid)
            continue
        if labels.get(fid) is not None:
            protected.append(labels[fid])
            continue
        if near_flat:
            support.add(fid)
        if depth >= int(cfg["outer_hops"]) or not (near_flat or small):
            continue
        for n in sorted(model.neighbors(fid)):
            if n in seen or n in group or n in members or n in labels:
                continue
            edge = model.edge(fid, n)
            if near_flat and edge.etype != "tangent":
                continue
            queue.append((n, depth + 1))
    area = sum(float(model.faces[i].area) for i in support)
    valid = bool(known or area >= float(cfg["outer_min_area_section_ratio"]) * section_area)
    return {
        "valid": valid, "known_parting": bool(known), "protected": protected,
        "faces": sorted(support), "area": round(area, 4),
        "direct_faces": sorted(direct),
        "area_section_ratio": round(area / section_area, 3) if section_area else None,
    }


def _reject_record(entry, source, group, reason, scores=None, metrics=None, score=0.0,
                   cap_faces=(), sliver_faces=()):
    return {
        "seed_face": int(entry), "source_runner": None if source is None else int(source),
        "faces": sorted(int(i) for i in group),
        "cap_faces": sorted(int(i) for i in cap_faces),
        "sliver_faces": sorted(int(i) for i in sliver_faces),
        "accepted": False, "reason": reason, "scores": dict(scores or {}),
        "score": round(float(score), 2), "metrics": metrics or {},
    }


def detect_runner_terminals(model, result, labels, params):
    """Detect closed curved terminal caps around verified runner ends.

    Returns ``(attached, candidates)``.  ``attached`` maps accepted terminal
    faces to ``{"role": "terminal_cap"|"terminal_sliver", "from": ...}``;
    ``candidates`` records every evaluated entry, including rejected ones.
    """
    rp = params["features"]["流道"]
    cfg = rp.get("terminal_cap")
    if not cfg or not cfg.get("enabled", True):
        return {}, []
    members = set(result.faces())
    if not members:
        return {}, []
    existing = dict(result.ctx.get("runner_attachments") or {})
    if not existing:
        existing.update((result.ctx.get("open_shell_groove") or {}).get("attached_faces") or {})
    weights = cfg["weights"]
    zero_scores = {key: 0 for key in weights}
    # Group tangent boundary faces by entry.
    entries = {}
    for a in sorted(members):
        for b in sorted(model.neighbors(a)):
            if b in members or b in existing or b in labels:
                continue
            edge = model.edge(a, b)
            if edge.etype != "tangent":
                continue
            bend = min(float(edge.bend_deg), 180.0 - float(edge.bend_deg))
            if bend > float(cfg["port_tangent_bend_deg"]):
                continue
            entries.setdefault(b, []).append((a, edge))
    attached, records = {}, []
    used_groups = set()
    consumed = set()
    cap_types = set(cfg["cap_types"])
    for entry in sorted(entries):
        if entry in consumed:
            continue
        links = entries[entry]
        source, edge0 = max(links, key=lambda item: (item[1].length, -item[0]))
        topo = [model.topology_edges[i] for _, e in links for i in e.edge_ids
                if i in model.topology_edges]
        seam_pts = [p for te in topo for p in te.endpoints]
        seam = np.mean(np.asarray(seam_pts, dtype=float), axis=0) if seam_pts else 0.5 * (
            model.faces[source].centroid + model.faces[entry].centroid)
        approx = _frame_from_face(model, source, seam, result, params)
        radius = (float(approx["radius"]) if approx and approx.get("radius") else
                  (float(result.ctx["radius"]) if result.ctx.get("radius") else None))
        if not radius or radius <= 1e-9:
            records.append(_reject_record(entry, source, {entry}, "runner_radius_unknown",
                                          scores=zero_scores))
            continue
        if approx is not None:
            flow0 = approx["axis"]
        else:
            flow0 = _planar_normal(_points(model.faces[entry]))
        if float((model.faces[entry].centroid - seam) @ flow0) < 0:
            flow0 = -flow0
        group, parents = _collect_group(model, entry, source, seam, flow0, radius,
                                        members, labels, existing, params)
        key = frozenset(group)
        if key in used_groups:
            continue
        used_groups.add(key)
        cap_faces = {i for i in group if model.faces[i].stype in cap_types}
        if not cap_faces:
            records.append(_reject_record(entry, source, group, "no_curved_terminal_face",
                                          scores=zero_scores))
            continue
        port = _port_analysis(model, result, group, members, params, radius)
        if not port.ok:
            records.append(_reject_record(entry, source, group, port.reason or "port_not_matched",
                                          scores=zero_scores, metrics=port.metrics or {}))
            continue
        center, flow, local_r = port.center, port.flow, port.local_radius
        section_area = math.pi * local_r * local_r
        # Validate and classify small planar closure slivers.
        valid_slivers = set()
        for fid in sorted(group - cap_faces):
            face = model.faces[fid]
            if face.stype != "plane":
                continue
            if face.area > float(cfg["sliver_area_radius_sq_max"]) * local_r * local_r:
                continue
            if float(np.linalg.norm(face.bbox_max - face.bbox_min)) > float(
                    cfg["sliver_span_radius_ratio"]) * local_r:
                continue
            if float(face.normal @ flow) > float(cfg["sliver_normal_flow_max"]):
                continue
            if not any(model.edge(fid, c).etype == "tangent" for c in cap_faces):
                continue
            if not any(n not in group and n not in members for n in model.neighbors(fid)):
                continue
            valid_slivers.add(fid)
        group = cap_faces | valid_slivers
        parents = {fid: parents.get(fid, source) for fid in group}
        cap_area = sum(float(model.faces[i].area) for i in cap_faces)
        group_area = sum(float(model.faces[i].area) for i in group)
        cap_ratio = cap_area / section_area
        group_ratio = group_area / section_area
        if cap_ratio < float(cfg["cap_min_area_section_ratio"]):
            records.append(_reject_record(entry, source, group, "terminal_face_too_small",
                                          scores=zero_scores, cap_faces=cap_faces,
                                          sliver_faces=valid_slivers))
            continue
        if group_ratio > float(cfg["group_max_area_section_ratio"]):
            records.append(_reject_record(entry, source, group, "terminal_group_too_large",
                                          scores=zero_scores, cap_faces=cap_faces,
                                          sliver_faces=valid_slivers))
            continue

        cap_points = np.concatenate([_points(model.faces[i]) for i in sorted(cap_faces)])
        group_points = np.concatenate([_points(model.faces[i]) for i in sorted(group)])
        t_vals, radial_vals = _point_metrics(cap_points, center, flow)
        t_all, _ = _point_metrics(group_points, center, flow)
        t_min, t_max = float(t_all.min()), float(t_all.max())
        span = t_max - t_min
        t_centroid = float((group_points.mean(axis=0) - center) @ flow)
        scores = {}
        # 1) tangent entrance
        scores["tangent"] = int(weights["tangent"]) if port.tangent else 0
        # 2) entrance section match
        scores["port_match"] = int(weights["port_match"]) if port.ok else 0
        # 3) forward direction
        forward_ok = (t_centroid >= float(cfg["forward_centroid_min_ratio"]) * local_r
                      and t_min >= -float(cfg["group_behind_ratio"]) * local_r
                      and t_max <= float(cfg["group_max_forward_ratio"]) * local_r)
        scores["forward"] = int(weights["forward"]) if forward_ok else 0
        # 4) concave closing surface and section shrinking toward the end
        sample_normals = np.concatenate([
            (model.faces[i].sample_normals if len(model.faces[i].sample_normals)
             else model.faces[i].normal[None, :]) for i in sorted(cap_faces)])
        dots = sample_normals @ flow
        mean_dot = float(np.mean(dots)) if len(dots) else 1.0
        oppose_fraction = float(np.mean(dots <= float(cfg["concavity_normal_flow_max"])))
        near_cut = t_min + float(cfg["closure_near_fraction"]) * max(span, 1e-9)
        far_cut = t_max - float(cfg["closure_far_fraction"]) * max(span, 1e-9)
        near = radial_vals[t_vals <= near_cut]
        far = radial_vals[t_vals >= far_cut]
        near_r = float(near.max()) if len(near) else 0.0
        far_r = float(far.max()) if len(far) else near_r
        closure_ratio = far_r / near_r if near_r > 1e-9 else 1.0
        concave_ok = (mean_dot <= float(cfg["concavity_normal_flow_max"])
                      and oppose_fraction >= float(cfg["concavity_fraction_min"])
                      and closure_ratio <= float(cfg["closure_radial_ratio_max"]))
        scores["concave_closure"] = int(weights["concave_closure"]) if concave_ok else 0
        # 5) axial length near local runner radius
        length_ratio = span / local_r if local_r else 0.0
        lo, hi = cfg["length_radius_range"]
        scores["length_match"] = int(weights["length_match"]) if lo <= length_ratio <= hi else 0
        # 6) no runner/cone continuation ahead
        outer_faces = {n for i in group for n in model.neighbors(i)} - group - members
        continuation = sorted(n for n in outer_faces
                              if _looks_like_runner_continuation(model, n, local_r, result, params))
        scores["no_continuation"] = int(weights["no_continuation"]) if not continuation else 0
        # 7) outer large flat/parting support
        outer = _outer_support(model, group, members, labels, local_r, params)
        scores["outer_support"] = int(weights["outer_support"]) if outer["valid"] else 0
        total = float(sum(scores.values()))
        metrics = {
            "port": port.metrics, "t_min": round(t_min, 4), "t_max": round(t_max, 4),
            "length_ratio": round(length_ratio, 3),
            "cap_area_section_ratio": round(cap_ratio, 3),
            "group_area_section_ratio": round(group_ratio, 3),
            "normal_flow_mean": round(mean_dot, 3),
            "normal_oppose_fraction": round(oppose_fraction, 3),
            "closure_radial_ratio": round(closure_ratio, 3),
            "continuation_faces": continuation, "outer": outer,
        }
        if outer["protected"]:
            records.append(_reject_record(entry, source, group,
                                          "protected_neighbor:" + ",".join(outer["protected"]),
                                          scores, metrics, total, cap_faces, valid_slivers))
            continue
        if continuation:
            records.append(_reject_record(entry, source, group, "runner_continues",
                                          scores, metrics, total, cap_faces, valid_slivers))
            continue
        if not outer["valid"]:
            records.append(_reject_record(entry, source, group, "no_outer_support",
                                          scores, metrics, total, cap_faces, valid_slivers))
            continue
        if total < float(cfg["min_score"]):
            records.append(_reject_record(entry, source, group, "score_below_threshold",
                                          scores, metrics, total, cap_faces, valid_slivers))
            continue
        # Commit terminal faces as attached faces; they are never added to the
        # main runner face set or used to continue ordinary runner growth.
        for fid in sorted(group):
            role = "terminal_cap" if fid in cap_faces else "terminal_sliver"
            attached[fid] = {"role": role, "from": int(parents.get(fid, source)),
                             "source": int(source), "score": round(total, 2),
                             "scores": dict(scores)}
        consumed.update(group)
        records.append({
            "seed_face": int(entry), "source_runner": int(source),
            "faces": sorted(int(i) for i in group),
            "cap_faces": sorted(int(i) for i in cap_faces),
            "sliver_faces": sorted(int(i) for i in valid_slivers),
            "accepted": True, "reason": "accepted", "scores": scores,
            "score": round(total, 2), "metrics": metrics,
        })
    # Accepted terminal caps are no longer runner-flow failures.
    flow = result.ctx.get("round_flow")
    if flow is not None and attached:
        flow.rejected.difference_update(attached)
    return attached, records
