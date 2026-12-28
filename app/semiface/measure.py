"""自动测量（属性卡）与结构完整性质量门。"""
from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.ops import polylabel, unary_union

from .features import (GateRule, POCKET_TYPES, gate_section, hole_like,
                       runner_body, up, wall_angle_to_horizontal)
from .patches import CONTINUOUS, WALL_RING
from .runner_groove import runner_attachments
from .slide_groove import analyze_slide


def _r(x, n=3):
    return None if x is None else round(float(x), n)


def xy_union(m, faces):
    polys = []
    for fid in faces:
        for t in m.faces[fid].tris:
            p = Polygon(t[:, :2])
            if p.area > 1e-9:
                polys.append(p)
    return unary_union(polys) if polys else Polygon()


def _largest(geom):
    if geom.is_empty:
        return geom
    if geom.geom_type == "MultiPolygon":
        return max(geom.geoms, key=lambda g: g.area)
    return geom


def _axis_name(d):
    for name, v in (("X", (1, 0, 0)), ("Y", (0, 1, 0)), ("Z", (0, 0, 1))):
        if abs(abs(float(np.dot(d, v))) - 1) < 1e-3:
            return name
    return [_r(x, 4) for x in d]


def common(m, faces):
    pts = np.array([[m.faces[f].bbox_min, m.faces[f].bbox_max] for f in faces]).reshape(-1, 3)
    return {"face_count": len(faces), "area": _r(sum(m.faces[f].area for f in faces)),
            "bbox_min": [_r(x) for x in pts.min(0)], "bbox_max": [_r(x) for x in pts.max(0)]}


def measure(m, ftype, result, faces, params) -> dict:
    if not faces:
        return {}
    a = common(m, faces)
    reasons = {f: result.reason.get(f, "") for f in faces}
    if ftype == "孔":
        a.update(_hole(m, result, faces, reasons))
    elif ftype == "行位槽":
        a.update(_slide(m, result, faces, params))
    elif ftype == "镶件位" and "insert_plan" in result.ctx:
        from .insert_pocket import describe
        a.update(describe(m, result.ctx, faces, params))
    elif ftype in POCKET_TYPES:
        a.update(_pocket(m, faces, params))
    elif ftype == "虎口":
        a.update(_tiger(m, faces, params, result.ctx))
    elif ftype == "流道":
        a.update(_runner(m, result, faces, params))
    elif ftype == "刻字":
        a.update(_text(result, faces))
    elif ftype == "水口":
        a.update(_gate(m, result, faces, params))
    elif ftype == "碰穿面":
        a.update(_penetration(m, result, faces))
    elif ftype == "枕位面":
        a.update(_pillow(m, result, faces))
    elif ftype == "排气口":
        vent = result.ctx["vent"]
        a.update(depth=vent["depth"], width=vent["width"], source_clearance=vent["source_clearance"],
                 source_feature=vent.get("source_feature"), floor_present=vent["seed_face"] in faces,
                 wall_faces=sorted(set(faces).intersection(vent["vent_faces"]) - {vent["seed_face"]}))
    elif ftype in ("平面排气口", "曲面排气口"):
        a.update(_vent(m, result, faces, params))
    elif ftype == "避空面":
        a.update(_clearance(m, result, faces, params))
    elif ftype == "配合位":
        a.update(_mating(m, faces))
    elif ftype == "分型面":
        a.update(_parting(m, result, faces))
    else:
        zs = [m.faces[f].zmin for f in faces] + [m.faces[f].zmax for f in faces]
        a.update({"z_range": [_r(min(zs)), _r(max(zs))]})
    return a


def _hole(m, result, faces, reasons):
    ctx = result.ctx
    if "polygonal_ring" in ctx:
        ring = ctx["polygonal_ring"]
        opening = next(rim for rim in reversed(ring.boundaries) if not rim.cap_faces)
        through = all(not rim.cap_faces for rim in ring.boundaries)
        return {"section": "多边形", "diameter": None, "opening_area": _r(opening.projected_area),
                "depth": _r(ring.length), "through": through, "wall_ring_id": ring.id,
                "wall_complete": set(ring.faces) <= set(faces),
                "bottom_complete": ctx["polygonal_bottom"] <= set(faces),
                "axis_direction": _axis_name(ring.direction), "entry_point": [_r(x) for x in opening.centroid]}
    d, loc = ctx["axis_dir"], ctx["axis_loc"]
    core = [f for f in faces if reasons[f] in ("SEED", "COAXIAL_GROUP", "DRILL_TIP", "HOLE_BOTTOM")]
    pts = np.vstack([m.faces[f].tris.reshape(-1, 3) for f in core])
    t = (pts - loc) @ d
    blind = any(reasons[f] in ("HOLE_BOTTOM", "DRILL_TIP") for f in faces)
    # 孔口：盲孔取远离孔底的一端；通孔取 +Z 方向更高的一端
    if blind:
        bot = np.vstack([m.faces[f].tris.reshape(-1, 3) for f in faces if reasons[f] in ("HOLE_BOTTOM", "DRILL_TIP")])
        tb = float(np.mean((bot - loc) @ d))
        entry_t = t.max() if abs(t.max() - tb) > abs(t.min() - tb) else t.min()
    else:
        entry_t = t.max() if d[2] >= 0 else t.min()
    entry = loc + d * entry_t
    return {"diameter": _r(2 * ctx["core_r"]), "depth": _r(t.max() - t.min()), "through": not blind,
            "axis_direction": _axis_name(d), "entry_point": [_r(x) for x in entry],
            "has_counterbore": any(reasons[f] in ("COUNTERBORE", "COUNTERBORE_STEP") for f in faces),
            "has_countersink": any(reasons[f] == "COUNTERSINK" for f in faces),
            "drill_tip": any(reasons[f] == "DRILL_TIP" for f in faces)}


def _pocket(m, faces, params):
    pp = params["features"]["坑位"]
    zmin = min(m.faces[f].zmin for f in faces)
    zmax = max(m.faces[f].zmax for f in faces)
    depth = zmax - zmin
    band = zmin + pp["floor_band_ratio"] * max(depth, 1e-6)
    floors = [f for f in faces if up(m.faces[f], params) and not m.faces[f].fillet and m.faces[f].zmax <= band]
    fillets = [f for f in faces if m.faces[f].fillet]
    walls = [f for f in faces if f not in floors and f not in fillets]
    floor_xy = xy_union(m, floors)
    open_xy = xy_union(m, faces)
    fl = _largest(floor_xy)
    insc = 0.0
    if not fl.is_empty and fl.area > 1e-6:
        c = polylabel(fl, tolerance=0.01)
        insc = 2 * fl.exterior.distance(c) if not fl.interiors else 2 * fl.boundary.distance(c)
    floor_flat = bool(floors) and all(m.faces[f].stype == "plane" and m.faces[f].nz > 0.9998 for f in floors)
    vt = pp["vertical_wall_tol_deg"]
    all_vertical = bool(walls) and all(float(np.mean(m.faces[f].slope_alpha)) <= vt for f in walls)
    wall_set = set(walls)
    closed_wall = (any((m.faces[f].wrap_deg or 0) >= 300 for f in walls)
                   or any(set(s.faces) <= wall_set for f in walls for s in m.shells_for(f, WALL_RING)))
    ratio = open_xy.area / floor_xy.area if floor_xy.area > 1e-9 else None
    rect = shapely.minimum_rotated_rectangle(open_xy) if not open_xy.is_empty else None
    length = width = None
    if rect is not None and rect.geom_type == "Polygon":
        xy = np.array(rect.exterior.coords)[:4]
        s = sorted([np.linalg.norm(xy[1] - xy[0]), np.linalg.norm(xy[2] - xy[1])])
        width, length = s
    # 用户确认的坑位判定顺序
    if all_vertical:
        pit, why = False, "围壁全垂直 → 不是坑位"
    elif not floor_flat:
        pit, why = True, "底部不平 → 坑位"
    elif insc < pp["tool_diameter"]:
        pit, why = True, f"Ø{pp['tool_diameter']:g} 刀够不到底 → 坑位"
    elif ratio is not None and ratio > 1 + pp["ratio_tol"]:
        pit, why = True, "开口/底部面积比 > 1 → 坑位"
    else:
        pit, why = False, "未满足坑位条件"
    aspect = (length / width) if width and width > 1e-6 else None
    if pit:
        rec = "坑位"
    elif aspect is not None and aspect >= params["features"]["行位槽"]["min_aspect"]:
        rec = "行位槽"
    else:
        rec = "镶件位"
    neighbors_outer = any(m.faces[n].outer_wall for f in faces for n in m.neighbors(f))
    return {"depth": _r(depth), "floor_faces": floors, "wall_faces": walls, "fillet_faces": fillets,
            "wall_count": len(walls), "closed_wall": closed_wall, "floor_flat": floor_flat,
            "all_walls_vertical": all_vertical, "floor_area_xy": _r(floor_xy.area), "opening_area_xy": _r(open_xy.area),
            "opening_floor_ratio": _r(ratio), "floor_max_inscribed_diameter": _r(insc),
            "length": _r(length), "width": _r(width), "aspect": _r(aspect),
            "open_to_outer": neighbors_outer, "is_pit": pit, "pit_reason": why, "suggested_type": rec}


def _slide(m, result, faces, params):
    attrs = analyze_slide(m, result, faces, params)
    sp = params["features"]["行位槽"]
    attrs.setdefault("suggested_type", "行位槽")
    attrs["max_face_count"] = int(sp.get("max_face_count", 200))
    attrs["min_guide_walls"] = int(sp.get("min_guide_walls", 2))
    attrs["aspect"] = _r((attrs.get("length") or 0.0) / (attrs.get("width") or 1.0), 4)
    return attrs


def _tiger(m, faces, params, ctx):
    tops = ([f for f in faces if f in ctx["tops"]] if "tops" in ctx else
            [f for f in faces if m.faces[f].slope_class == "平坦面" and not m.faces[f].fillet])
    walls = [f for f in faces if f not in tops and not m.faces[f].fillet]
    angs = [wall_angle_to_horizontal(m.faces[f]) for f in walls]
    wall_set = set(walls)
    rings = sorted({s.id for f in walls for s in m.shells_for(f, WALL_RING) if set(s.faces) <= wall_set})
    top_z = max(m.faces[f].zmax for f in tops) if tops else None
    female = bool(ctx.get("female", False))
    center = (np.mean([m.faces[f].centroid for f in tops], axis=0)
              if tops else np.zeros(3))
    directions = set()
    for f in walls:
        vector = np.asarray(m.faces[f].centroid, dtype=float)[:2] - center[:2]
        if float(np.linalg.norm(vector)) <= params["geometry"]["shell_distance_tol"]:
            continue
        axis = int(np.argmax(np.abs(vector)))
        directions.add(("+X" if vector[axis] >= 0 else "-X") if axis == 0 else
                       ("+Y" if vector[axis] >= 0 else "-Y"))
    vertical = [f for f in walls if m.faces[f].slope_class == "垂直面"]
    face_set, top_set = set(faces), set(tops)
    non_top = [f for f in faces if f not in top_set]
    base_z, height_source = None, "none"
    if non_top:
        target = (max(m.faces[f].zmax for f in non_top) if female
                  else min(m.faces[f].zmin for f in non_top))
        hp = params["features"]["虎口"].get("height", {})
        z_tol = float(hp.get("base_plane_z_tolerance", 1.0))
        min_area = float(hp.get("base_plane_min_area", 1.0))
        bases = {}
        for f in non_top:
            for n in m.neighbors(f):
                if n in face_set or n in top_set:
                    continue
                candidate = m.faces[n]
                if candidate.outer_wall or n in m.hole_support_faces:
                    continue
                if candidate.slope_class != "平坦面" or abs(float(candidate.nz)) < 0.98:
                    continue
                z = candidate.zmax if female else candidate.zmin
                if abs(float(z) - target) > z_tol or candidate.area < min_area:
                    continue
                shared = sum(m.edge(f, n).length for f in non_top if n in m.neighbors(f))
                bases[n] = (shared, candidate.area, float(z))
        if bases:
            best = max(bases, key=lambda n: (bases[n][0], bases[n][1], -abs(bases[n][2] - target)))
            base_z, height_source = bases[best][2], "base_plane"
        else:
            base_z, height_source = target, "wall_range"
    if base_z is None or top_z is None:
        height = None
    elif female:
        height = max(0.0, base_z - top_z)
    else:
        height = max(0.0, top_z - base_z)
    return {"male": not female, "top_faces": tops, "wall_faces": walls, "wall_count": len(walls),
            "wall_ring_ids": rings, "wall_directions": sorted(directions),
            "wall_direction_count": len(directions),
            "vertical_wall_faces": vertical,
            "bottom_chamfer_faces": sorted(set(ctx.get("bottom_chamfer_faces", ())).intersection(faces)),
            "bottom_fillet_faces": sorted(set(ctx.get("bottom_fillet_faces", ())).intersection(faces)),
            "height": _r(height), "base_z": _r(base_z), "height_source": height_source,
            "side_wall_angle_min": _r(min(angs) if angs else None), "side_wall_angle_max": _r(max(angs) if angs else None),
            "top_area": _r(sum(m.faces[f].area for f in tops))}


def _runner(m, result, faces, params):
    channel = result.ctx.get("fragment_channel")
    if channel:
        attached = sorted(runner_attachments(result))
        return {"section": "分片 U 形槽", "width": _r(channel.width), "depth": _r(channel.depth),
                "verified_sections": channel.sections, "flow_steps": channel.advances,
                "runner_faces": sorted(channel.faces.intersection(faces)),
                "bridged_holes": [], "attached_faces": attached, "attached_face_count": len(attached),
                "attached_area": _r(sum(m.faces[i].area for i in attached)), "seed_only": False}
    recovered = result.ctx.get("open_shell_groove")
    flow = result.ctx.get("round_flow")
    stats = flow.stats(set(faces)) if flow is not None else {}
    attached = sorted(runner_attachments(result))
    attachment_attrs = {"attached_faces": attached, "attached_face_count": len(attached),
                        "attached_area": _r(sum(m.faces[f].area for f in attached))}
    if "runner_terminal_candidates" in result.ctx:
        attachment_attrs["terminal_candidates"] = result.ctx["runner_terminal_candidates"]
    if recovered is not None:
        rf = sorted(recovered["faces"].intersection(faces))
        bridged = [f for f in result.passed() if f not in attached]
        length = 0.0
        for segment in recovered["segments"]:
            spans = []
            for fid in segment["faces"].intersection(faces):
                face = m.faces[fid]
                points = face.tris.reshape(-1, 3) if len(face.tris) else face.samples
                axis_coords = points @ segment["axis"]
                spans.append((float(axis_coords.min()), float(axis_coords.max())))
            end = -float("inf")
            for lo, hi in sorted(spans):
                length += max(0.0, hi - max(lo, end))
                end = max(end, hi)
        return {**stats, "radius": _r(result.ctx["radius"]), "section": "圆形/半圆", "runner_faces": rf,
                "length_approx": _r(length), "bridged_holes": bridged,
                "end_or_trapezoid_faces": [], **attachment_attrs,
                "seed_only": bool(result.ctx.get("seed_only")) and len(faces) <= 1}

    rf = [f for f in faces if runner_body(m.faces[f], params)
          or (flow is not None and flow.ports.get(f))]
    if result.ctx.get("seed_only") and not rf:
        # A trusted seed may be a spline face that runner_body() cannot classify.
        rf = list(faces)
    length = 0.0
    remaining = set(rf)
    for f in rf:
        if f not in remaining:
            continue
        F = m.faces[f]
        if F.stype == "cylinder" and len(F.tris):
            # Fragments that overlap along the axis represent one channel length.
            section = m.shell_component(f, CONTINUOUS, lambda n: n in remaining)
            remaining.difference_update(section)
            points = np.concatenate([m.faces[n].tris.reshape(-1, 3) for n in section])
            t = points @ F.axis_dir
            length += float(t.max() - t.min())
    planes = [f for f in faces if m.faces[f].stype == "plane"]
    return {**stats, "radius": _r(result.ctx.get("radius")), "section": "圆形/半圆" if rf else "梯形",
            "runner_faces": rf, "length_approx": _r(length), "bridged_holes": result.passed(),
            "end_or_trapezoid_faces": planes, **attachment_attrs,
            "seed_only": bool(result.ctx.get("seed_only")) and len(faces) <= 1}


def _text(result, faces):
    floors = result.ctx.get("floor_depths", {})
    depths = [floors[i] for i in faces if i in floors]
    return {"depth": _r(max(depths, default=None)), "engraved": bool(depths),
            "stroke_floor_faces": len(depths)}


def _boundary(m, faces):
    fs = set(faces)
    return sorted({n for f in fs for n in m.neighbors(f)} - fs)


def _labels(result):
    session = (result.ctx or {}).get("session")
    return session.labels if session is not None else {}


def _gate(m, result, faces, params):
    ctx = result.ctx or {}
    labels = _labels(result)
    b = _boundary(m, faces)
    source_runner = ctx.get("source_runner")
    runner_faces = ctx["runner_faces"]
    rule = GateRule(params)
    outlets = rule.outlets(m, faces, ctx, labels)
    platforms = rule.end_platforms(m, faces, ctx, labels)
    seeds = sorted(outlets, key=lambda n: (labels.get(n) != "胶位面", -m.faces[n].area, n))
    seed = max(faces, key=lambda n: m.faces[n].area)
    direction = ctx["direction"]
    w, d = gate_section(m.faces[seed], direction)
    pts = np.array([[m.faces[f].bbox_min, m.faces[f].bbox_max] for f in faces]).reshape(-1, 3)
    length = float(np.ptp(pts @ direction))
    return {"width": _r(max(w, d)), "depth": _r(min(w, d)), "length": _r(length),
            "source_runner": source_runner,
            "connects_runner": bool(runner_faces & set(b)),
            "connects_glue": any(labels.get(n) == "胶位面" for n in outlets),
            "outlet_faces": seeds, "glue_seeds": seeds,
            "end_platform_faces": platforms,
            "product_transition_by_outlet": {n: sorted(outlets[n]) for n in seeds if outlets[n]},
            "parting_suspect_outlets": []}


def _penetration(m, result, faces):
    labels = _labels(result)
    b = _boundary(m, faces)
    zs = [m.faces[f].zmin for f in faces] + [m.faces[f].zmax for f in faces]
    return {"surrounded_by_glue": bool(b) and all(labels.get(n) in ("胶位面", "孔") for n in b),
            "boundary_faces": b,
            "z_range": [_r(min(zs)), _r(max(zs))],
            "outer_edge": any(m.faces[n].outer_wall for n in b)}


def _pillow(m, result, faces):
    ctx = result.ctx or {}
    main = ctx.get("main")
    labels = _labels(result)
    b = _boundary(m, faces)
    zs = [m.faces[f].zmin for f in faces] + [m.faces[f].zmax for f in faces]
    return {"main_parting_face": main.id if main is not None else None,
            "adjacent_to_glue": any(labels.get(n) == "胶位面" for n in b),
            "adjacent_to_main_parting": bool(set(b) & ctx.get("main_faces", set())),
            "height_to_main_parting": _r(main.zmax - min(zs)) if main is not None else None,
            "boundary_faces": b}


def _vent(m, result, faces, params):
    ctx = result.ctx or {}
    ref = ctx.get("reference")
    labels = _labels(result)
    b = _boundary(m, faces)
    depth = None
    if ref is not None:
        offs = [float(np.dot(m.faces[f].centroid - ref.centroid, ref.normal)) for f in faces]
        depth = max(0.0, -min(offs))
    pts = np.array([[m.faces[f].bbox_min, m.faces[f].bbox_max] for f in faces]).reshape(-1, 3)
    d = pts.max(0) - pts.min(0)
    dr = params["features"]["排气口"].get("depth_range")
    return {"depth": _r(depth), "width": _r(min(d[0], d[1])), "length": _r(max(d[0], d[1])),
            "connects_glue": any(labels.get(n) == "胶位面" for n in b),
            "vents_outside": any(m.faces[n].outer_wall for n in b),
            "reference_face": ref.id if ref is not None else None,
            "depth_in_range": None if (dr is None or depth is None) else (dr[0] <= depth <= dr[1])}


def _clearance(m, result, faces, params):
    ctx = result.ctx or {}
    if "roles" in ctx:
        roles = ctx["roles"]
        attrs = {key + "_faces": sorted(f for f in faces if roles.get(f, "manual") == key)
                 for key in ("body", "wall", "chamfer", "manual")}
        attrs.update({k: ctx[k] for k in (
            "groups", "reference_faces", "slide_neighbors", "slide_seed_faces",
            "slide_instances", "slide_face_basis", "pending_chamfer_faces",
            "transition_faces", "connector_faces", "reliable_seed_faces",
            "manual_seed_faces", "removed_seed_faces", "include_local_relief",
            "vent_seed_faces", "vent_auto_seed_faces", "vent_evidence",
            "primary_vent_candidates", "vent_diagnostics",
            "vent_stop_faces", "stop_reasons",
            "tangent_transition_rejections") if k in ctx})
        if "local_relief_faces" in ctx:
            attrs["local_relief_faces"] = sorted(set(faces).intersection(ctx["local_relief_faces"]))
        return attrs
    n = ctx.get("normal")
    p = ctx.get("point")
    offs = [float(np.dot(m.faces[f].centroid - p, n)) for f in faces] if n is not None else []
    sink = max(0.0, -min(offs)) if offs else None
    rng = params["features"]["避空面"].get("offset_range")
    return {"offset": _r(max(offs) - min(offs)) if offs else None,
            "sink": _r(sink),
            "offset_in_range": None if (rng is None or sink is None) else (rng[0] <= sink <= rng[1])}


def _mating(m, faces):
    f = m.faces[faces[0]]
    return {"face_type": f.stype,
            "diameter": _r(2 * f.radius) if f.radius is not None else None}


def _parting(m, result, faces):
    labels = _labels(result)
    zs = [m.faces[f].zmin for f in faces] + [m.faces[f].zmax for f in faces]
    return {"glue_face_count": result.ctx.get("glue_face_count", sum(v == "胶位面" for v in labels.values())),
            "glue_source": result.ctx.get("glue_source", "session"),
            "parting_seeds": result.ctx.get("parting_seeds", result.start),
            "runner_side_reviews": result.ctx.get("runner_side_reviews", []),
            "runner_side_barriers": result.ctx.get("runner_side_barriers", {}),
            "recess_seeds": [i for i, kind in result.ctx.get("seed_profiles", {}).items() if kind == "recess"],
            "raised_seeds": [i for i, kind in result.ctx.get("seed_profiles", {}).items() if kind == "raised"],
            "z_range": [_r(min(zs)), _r(max(zs))]}


def quality_gate(m, ftype, attrs) -> list[str]:
    errs = []
    if not attrs:
        return ["特征没有任何面"]
    if ftype == "行位槽":
        if not attrs.get("floor_faces"):
            errs.append("缺槽底/导向底面")
        if attrs.get("wall_count", 0) < attrs.get("min_guide_walls", 2):
            errs.append(f"导向侧壁不足：需要至少 {attrs.get('min_guide_walls', 2)} 个导向壁（当前 {attrs.get('wall_count', 0)} 个）")
        if not attrs.get("motion_direction"):
            errs.append("无法确定行位槽运动方向")
        if attrs.get("section_consistent") is False:
            errs.append(
                f"截面不一致：宽度变异 {attrs.get('section_width_cv')}，高度变异 {attrs.get('section_height_cv')}，"
                f"双侧壁比例 {attrs.get('section_wall_side_ratio')}")
        if attrs.get("sliding_space_ok") is False:
            detail = "槽口被端壁封住" if attrs.get("exit_blocked") else "内部截面大于槽口或存在横向阻挡"
            errs.append(f"滑动空间不足：{detail}")
        limit = attrs.get("max_face_count")
        if limit and attrs.get("face_count", 0) > limit:
            errs.append(f"行位槽面数异常：{attrs.get('face_count')} > {limit}")
    elif ftype == "镶件位" and attrs.get("through_seat"):
        if not attrs.get("seat_supported"):
            errs.append("贯穿安装位的台肩、背面围壁和主体截面不完整或不连通")
    elif ftype in POCKET_TYPES:
        if not attrs.get("floor_faces") and not (ftype == "镶件位" and attrs.get("confirmed_faces")):
            errs.append("缺底面")
        if ftype == "镶件位" and attrs.get("pusher_conflict"):
            errs.append(f"底部有居中贯穿孔，请复核是否为推块（镶件位 {attrs['insert_score']} 分，"
                        f"推块 {attrs['pusher_score']} 分）")
        if ftype == "镶件位" and attrs.get("open_directions"):
            if not attrs.get("seat_supported"):
                errs.append("开放安装位缺少有效安装壁或外侧开口证据")
            elif attrs.get("slide_conflict"):
                errs.append("存在连续导向截面，可能属于行位槽，请复核")
            elif attrs.get("confidence") != "high":
                errs.append("开放安装位的固定证据或竞争分差不足，请复核")
        elif (attrs.get("wall_direction_count", attrs.get("wall_count", 0))
                < attrs.get("min_wall_directions", 3) and not attrs.get("closed_wall")):
            required = attrs.get("min_wall_directions", 3)
            count = attrs.get("wall_direction_count", attrs.get("wall_count", 0))
            errs.append(f"围壁不足：需要底面和至少 {required} 个围壁方向（当前 {count} 个）")
        if (ftype == "镶件位" and attrs.get("seat_supported") is False
                and not attrs.get("open_directions") and "effective_coverage" in attrs):
            errs.append(f"安装支撑不足，原底面有效覆盖率 {attrs['effective_coverage']:.2%}")
        if ftype == "镶件位" and attrs.get("boundary_checked") and attrs.get("confidence") != "high":
            errs.append(attrs.get("review_reason") or "安装证据不足，请复核分型、避空及虎口边界")
    elif ftype == "虎口":
        if not attrs.get("top_faces"):
            errs.append("缺台顶（或底面）")
        if attrs.get("male", True):
            if attrs.get("wall_count", 0) < 3 and not attrs.get("wall_ring_ids"):
                errs.append(f"侧壁不足：需要顶＋≥3 个壁（当前 {attrs.get('wall_count', 0)} 个）")
        elif attrs.get("wall_direction_count", 0) < 3:
            errs.append(
                f"凹虎口侧壁方向不足：需要至少 3 个方向（当前 {attrs.get('wall_direction_count', 0)} 个）")
    elif ftype == "孔":
        if attrs.get("section") == "多边形":
            if not attrs.get("wall_complete") or not attrs.get("bottom_complete"):
                errs.append("多边形孔的围壁或孔底不完整")
        elif not attrs.get("diameter"):
            errs.append("缺孔壁")
    elif ftype == "流道":
        if not attrs.get("runner_faces"):
            errs.append("没有流道主体面")
    elif ftype == "水口":
        if not attrs.get("connects_runner"):
            errs.append("水口未连接流道（请先标注流道）")
        if not attrs.get("outlet_faces") and not attrs.get("end_platform_faces"):
            errs.append("水口没有找到型腔出口或水平终止面")
    elif ftype == "碰穿面":
        if not attrs.get("surrounded_by_glue"):
            errs.append("碰穿面外围必须全部是胶位面或孔")
    elif ftype == "枕位面":
        if not attrs.get("adjacent_to_glue"):
            errs.append("枕位面未邻接胶位面")
        if not attrs.get("adjacent_to_main_parting"):
            errs.append("枕位面未邻接主分型面")
    elif ftype == "排气口":
        if not attrs.get("floor_present"):
            errs.append("排气口缺少一级浅台")
    elif ftype in ("平面排气口", "曲面排气口"):
        if not attrs.get("connects_glue"):
            errs.append("排气口未连接胶位面")
        if attrs.get("depth_in_range") is False:
            errs.append("排气深度超出范围")
    elif ftype == "避空面":
        if attrs.get("offset_in_range") is False:
            errs.append("避空下沉量超出范围")
    elif ftype == "分型面":
        if not attrs.get("glue_face_count"):
            errs.append("请先标注胶位面")
    return errs
