"""有底安装位的端面密封、底孔用途与推块竞争。坐标均沿当前安装轴。"""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import shapely

from .insert_through import _clear_fraction
from .slide_groove import points_of


def _ring(m, ids, tol):
    """允许一整圈壁被 STEP 沿周向拆分。拒绝锥面、偏心壁和缺口。"""
    from .chamfer import _fit_circle
    if not ids:
        return None
    xy = np.vstack([points_of(m.faces[i])[:, :2] for i in ids])
    c = _fit_circle(xy)
    if c and c["radius"] > tol and c["residual"] <= tol:
        return c
    return None


def _neighbors(m, ids):
    return {n for i in ids for n in m.neighbors(i)} - set(ids)


def _contact(m, a, b, radius, roundness):
    length = sum(m.edge(i, j).length for i in a for j in m.neighbors(i) if j in b)
    return roundness <= length / (2 * math.pi * radius) <= 1 / roundness


def seal_grooves(m, floor, openings, params):
    """从支撑面的内环向下、向内再回到原高度，核实中央台面另有同心孔。"""
    from .chamfer import _fit_circle
    gp = params["geometry"]
    p = params["features"]["镶件位"]
    cfg = p["retention"]
    tol = gp["shell_distance_tol"]
    radial = max(tol, gp["mesh_deflection"])
    z = m.faces[floor].zmin
    roundness = p["min_roundness"]
    for op in openings:
        outer = set(op.wall_faces)
        if op.support_faces != {floor} or not outer:
            continue
        # 壁底只能接到槽底。普通沉孔接内孔壁后继续向下，无法回到支撑高度。
        bottom = _neighbors(m, outer) - {floor}
        if not bottom:
            continue
        low = min(m.faces[i].zmin for i in bottom)
        if (z - low <= tol or any(m.faces[i].zmax > low + tol for i in bottom)
                or any(abs(m.faces[i].zmax-z) > tol or abs(m.faces[i].zmin-low) > tol
                       for i in outer)):
            continue
        inner = _neighbors(m, bottom) - outer
        if not inner or any(abs(m.faces[i].zmax-z) > tol or abs(m.faces[i].zmin-low) > tol
                            for i in inner):
            continue
        land = _neighbors(m, inner) - bottom
        if (not land or floor in land or any(abs(m.faces[i].zmin-z) > tol
                or abs(m.faces[i].zmax-z) > tol or not len(m.faces[i].tris) for i in land)):
            continue
        out, inside = _ring(m, outer, radial), _ring(m, inner, radial)
        if not out or not inside:
            continue
        r, s = out["radius"], inside["radius"]
        width = r - s
        if (width <= radial or width > r * cfg["max_seal_width_ratio"]
                or z-low > width * cfg["max_seal_depth_ratio"]
                or np.linalg.norm(out["center"] - inside["center"]) > radial):
            continue
        if not all(_contact(m, a, b, radius, roundness) for a, b, radius in (
                ({floor}, outer, r), (outer, bottom, r), (bottom, inner, s), (inner, land, s))):
            continue
        # 中央台面必须有独立、闭合的孔口，保留无孔壁的裸内环。
        try:
            polygons = [shapely.polygons(m.faces[i].tris[:, :, :2]) for i in land]
            shape = shapely.union_all(polygons)
            if shape.geom_type != "Polygon" or len(shape.interiors) != 1:
                # 网格坐标精确合并失败时再按容差吸附；避免吸附反而把同一张
                # 台面的三角片裂缝拆成 MultiPolygon 而漏掉整圈胶圈槽。
                snapped = shapely.union_all(polygons, grid_size=tol)
                if snapped.geom_type == "Polygon" and len(snapped.interiors) == 1:
                    shape = snapped
        except shapely.errors.GEOSException:
            continue
        if shape.geom_type != "Polygon" or len(shape.interiors) != 1:
            continue
        rim = shape.interiors[0]
        hole = _fit_circle(np.asarray(rim.coords)[:-1])
        if (not hole or hole["residual"] > radial or hole["radius"] + radial >= s
                or np.linalg.norm(hole["center"] - out["center"]) > radial
                or rim.length < 2 * math.pi * hole["radius"] * roundness):
            continue
        yield dict(floor=floor, faces=sorted(outer | inner | bottom), land_faces=sorted(land),
                   center=out["center"].tolist(), width=round(width, 4), depth=round(z-low, 4),
                   hole_diameter=round(2 * hole["radius"], 4))


def _outlet(m, ids, z, tol, hole_index):
    """只有同一组孔壁确实接到下方另一道内环，才提供贯穿证据。"""
    for i in ids:
        for op in hole_index.get(i, ()):
            if (op.support_faces and op.wall_faces <= ids
                    and all(m.faces[n].zmax < z - tol for n in op.support_faces)
                    and not ids.intersection(op.support_faces)):
                return True
    return False


def _draft(m, main, cfg, threshold):
    """用相对底面外向的法向统一斜度符号。内收壁和单侧斜壁不能证明脱出。"""
    angles = []
    for direction, i, _, _ in main:
        normal = m.faces[i].normal
        sign = 1 if direction @ normal[:2] >= 0 else -1
        angles.append(math.degrees(math.atan2(-sign * normal[2], np.linalg.norm(normal[:2]))))
    pair = any(a[0] @ b[0] <= -threshold for a, b in combinations(main, 2))
    vertical = bool(angles and max(map(abs, angles)) <= cfg["vertical_tol_deg"])
    draft = bool(pair and min(angles) >= cfg["min_draft_deg"]
                 and max(angles) - min(angles) <= cfg["draft_spread_deg"])
    return vertical, draft, angles


def _clearance(m, base, z, tol):
    """只对有居中贯穿孔的座检查向上可通行的投影，避免每个种子全模布尔运算。"""
    profile = shapely.union_all(shapely.polygons(np.concatenate(
        [f.tris[:, :, :2] for f in base])), grid_size=tol)
    if profile.is_empty or profile.area <= tol**2:
        return 0.
    x0, y0, x1, y1 = profile.bounds
    above = (f for f in m.faces.values() if f.zmax > z + tol and
             f.bbox_max[0] >= x0 and f.bbox_min[0] <= x1 and
             f.bbox_max[1] >= y0 and f.bbox_min[1] <= y1)
    return _clear_fraction(above, profile, z, tol)


def retention(m, ctx, params, floors, main, holes, mouths, seals, supported, opposed):
    """返回单独可解释的运动证据。孔的几何归层与固定用途分开。"""
    p = params["features"]["镶件位"]
    cfg = p["retention"]
    gp = params["geometry"]
    tol = gp["shell_distance_tol"]
    radial = max(tol, gp["mesh_deflection"])
    width = max(tol, ctx["floor_width"])
    z = m.faces[ctx["floor"]].zmin
    base = [m.faces[i] for i in floors if len(m.faces[i].tris)]
    if base:
        xy = np.vstack([points_of(f)[:, :2] for f in base])
        center = np.asarray(shapely.minimum_rotated_rectangle(shapely.multipoints(xy)).centroid.coords[0])
    else:
        center = m.faces[ctx["floor"]].centroid[:2]

    rows, fixed_centers = [], []
    for anchor in holes:
        ids = set(ctx.get("fixing_groups", {}).get(anchor, [anchor]))
        low = min(m.faces[i].zmin for i in ids)
        # 带孔口倒角时只用底下的直壁拟合，不把锥面当成孔径。
        walls = [i for i in ids if m.faces[i].zmin <= low + tol]
        circle = _ring(m, walls, radial)
        if not circle and len(ids) == 1 and abs(m.faces[anchor].zmax-low) <= tol:
            xy = m.faces[anchor].centroid[:2]
        elif circle:
            xy = circle["center"]
        else:
            xy = None
        offset = float(np.linalg.norm(xy-center) / width) if xy is not None else None
        through = bool(circle and low < z-tol and _outlet(m, ids, z, tol, ctx.get("outlets", {})))
        rod = bool(through and offset <= cfg["max_center_offset"])
        if not rod and xy is not None:
            fixed_centers.append(xy)
        rows.append(dict(face=anchor, offset=offset, through_confirmed=through,
                         role="rod_candidate" if rod else "mount_candidate"))
    center_through = any(row["role"] == "rod_candidate" for row in rows)
    spread = max((float(np.linalg.norm(a-b) / width)
                  for a, b in combinations(fixed_centers, 2)), default=0.)
    fixing = bool(any(row["role"] == "mount_candidate" for row in rows)
                  or any(op.kind != "step" for _, op in mouths))
    vertical, draft, angles = _draft(m, main, cfg, math.cos(math.radians(p["min_wall_separation_deg"])))
    clear = None
    if center_through and base and supported:
        try:
            clear = _clearance(m, base, z, tol)
        except shapely.errors.GEOSException:
            pass  # 无法测量时不给运动空间加分
    motion = dict(support=bool(supported), opposed=bool(opposed), center_through=center_through,
                  draft=draft, clear=clear is not None and clear >= cfg["min_clear_fraction"],
                  seal=bool(seals))
    pusher = max(0, sum(cfg["pusher_weights"][k] for k, flag in motion.items() if flag))
    return dict(seal_grooves=seals, seal_count=len(seals), hole_roles=rows,
                seal_offsets=sorted(float(np.linalg.norm(np.asarray(s["center"])-center) / width)
                                    for s in seals),
                fixing_spread=round(spread, 4), mounting_hole=fixing,
                repeated_fixing=spread >= cfg["min_hole_spacing"], vertical_support=vertical,
                wall_drafts_deg=[round(a, 3) for a in angles],
                axial_clear_fraction=None if clear is None else round(clear, 4),
                pusher_evidence=motion, pusher_score=pusher)
