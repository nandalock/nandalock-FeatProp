"""自动测量（属性卡）与结构完整性质量门。"""
from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.ops import polylabel, unary_union

from .features import POCKET_TYPES, runner_like, up, wall_angle_to_horizontal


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
    elif ftype in POCKET_TYPES:
        a.update(_pocket(m, faces, params))
    elif ftype == "虎口":
        a.update(_tiger(m, faces, params, result.ctx))
    elif ftype == "流道":
        a.update(_runner(m, result, faces, params))
    elif ftype == "刻字":
        a.update(_text(m, faces))
    else:
        zs = [m.faces[f].zmin for f in faces] + [m.faces[f].zmax for f in faces]
        a.update({"z_range": [_r(min(zs)), _r(max(zs))]})
    return a


def _hole(m, result, faces, reasons):
    ctx = result.ctx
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
    closed_wall = any((m.faces[f].wrap_deg or 0) >= 300 for f in walls)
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


def _tiger(m, faces, params, ctx):
    tops = [f for f in faces if up(m.faces[f], params) and not m.faces[f].fillet]
    walls = [f for f in faces if f not in tops and not m.faces[f].fillet]
    angs = [wall_angle_to_horizontal(m.faces[f]) for f in walls]
    zs = [m.faces[f].zmin for f in faces]
    top_z = max(m.faces[f].zmax for f in tops) if tops else None
    return {"male": not ctx.get("female", False), "top_faces": tops, "wall_faces": walls, "wall_count": len(walls),
            "height": _r((top_z - min(zs)) if top_z is not None else None),
            "side_wall_angle_min": _r(min(angs) if angs else None), "side_wall_angle_max": _r(max(angs) if angs else None),
            "top_area": _r(sum(m.faces[f].area for f in tops))}


def _runner(m, result, faces, params):
    rf = [f for f in faces if runner_like(m.faces[f], params)]
    length = 0.0
    for f in rf:
        F = m.faces[f]
        if F.stype == "cylinder":
            t = F.tris.reshape(-1, 3) @ F.axis_dir
            length += float(t.max() - t.min())
    planes = [f for f in faces if m.faces[f].stype == "plane"]
    return {"radius": _r(result.ctx.get("radius")), "section": "圆形/半圆" if rf else "梯形",
            "runner_faces": rf, "length_approx": _r(length), "bridged_holes": result.passed(),
            "end_or_trapezoid_faces": planes}


def _text(m, faces):
    verts = [m.faces[f] for f in faces if abs(m.faces[f].nz) < 0.05]
    hors = [m.faces[f] for f in faces if m.faces[f].nz > 0.99]
    depth = max(v.zmax for v in verts) - min(v.zmin for v in verts) if verts else None
    floor_z = min(h.zmax for h in hors) if hors else None
    top_z = max(v.zmax for v in verts) if verts else None
    return {"depth": _r(depth), "engraved": bool(hors and verts and floor_z < top_z - 1e-6), "stroke_floor_faces": len(hors)}


def quality_gate(m, ftype, attrs) -> list[str]:
    errs = []
    if not attrs:
        return ["特征没有任何面"]
    if ftype in POCKET_TYPES:
        if not attrs.get("floor_faces"):
            errs.append("缺底面")
        if attrs.get("wall_count", 0) < 3 and not attrs.get("closed_wall"):
            errs.append(f"围壁不足：需要底面＋≥3 个围壁（当前 {attrs.get('wall_count', 0)} 个）")
    elif ftype == "虎口":
        if not attrs.get("top_faces"):
            errs.append("缺台顶（或底面）")
        if attrs.get("wall_count", 0) < 3:
            errs.append(f"侧壁不足：需要顶＋≥3 个壁（当前 {attrs.get('wall_count', 0)} 个）")
    elif ftype == "孔":
        if not attrs.get("diameter"):
            errs.append("缺孔壁")
    elif ftype == "流道":
        if not attrs.get("runner_faces"):
            errs.append("没有流道主体面")
    return errs
