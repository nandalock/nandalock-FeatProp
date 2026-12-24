"""有底镶件位的外部开口、安装支撑及运动空间证据。只读模型拓扑。"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math

import numpy as np
import shapely

from .slide_groove import _slice_face, points_of, unit


def seat_width(faces, floors, tol):
    xy = np.vstack([points_of(faces[i])[:, :2] for i in floors])
    rect = shapely.minimum_rotated_rectangle(shapely.multipoints(xy))
    if rect.geom_type != "Polygon":
        return tol
    return max(tol, float(min(np.linalg.norm(np.diff(rect.exterior.coords, axis=0), axis=1))))


def exterior_edges(m, floors, holes, width, params):
    """只认直达外壁、或经一片向外下落的修边到达外壁的边。裸边不算开口。"""
    p = params["features"]["镶件位"]["open_seat"]
    tol = params["geometry"]["shell_distance_tol"]
    reach = width * p["exit_reach"]
    band = min((m.bbox_max - m.bbox_min)[:2]) * p["outside_band"]
    cos = math.cos(math.radians(p["normal_tolerance"]))
    sides = defaultdict(dict)
    for a in sorted(floors):
        f = m.faces[a]
        for j in m.neighbors(a):
            if j in holes or j in floors:
                continue
            link = m.faces[j]
            if link.zmin >= f.zmin - tol:
                continue
            for axis in (0, 1):
                for sign in (-1, 1):
                    bound = (m.bbox_max if sign > 0 else m.bbox_min)[axis]
                    gap = sign * (bound - (f.bbox_max if sign > 0 else f.bbox_min)[axis])
                    if gap > reach + tol:
                        continue
                    # 开放边应沿外壁延伸，不能只在某个角点靠近外框。
                    edge = m.edge(a, j)
                    ends = [x for k in edge.edge_ids for x in m.topology_edges[k].endpoints]
                    if not ends or max(abs(x[axis] - bound) for x in ends) > reach + tol:
                        continue
                    for b in [j, *m.neighbors(j)]:
                        wall = m.faces[b]
                        if b in floors or b in holes or abs(wall.normal[axis]) < cos:
                            continue
                        if wall.zmin >= f.zmin - tol:
                            continue
                        if max(abs(wall.bbox_min[axis] - bound),
                               abs(wall.bbox_max[axis] - bound)) > band + tol:
                            continue
                        if b != j and (link.zmax > f.zmax + reach or
                                       abs(link.normal[axis]) < math.sin(math.radians(p["normal_tolerance"]))):
                            continue
                        sides[(axis, sign)][a, j] = edge.length
                        break
    return {j: direction for direction, edges in sides.items()
            if sum(edges.values()) >= width * p["min_exit_span"] for _, j in edges}


@dataclass(frozen=True)
class FloorOpening:
    diameter: float
    faces: tuple[int, ...]
    kind: str
    anchor: int | None = None  # 有实际孔壁才可生成关联孔
    free_edges: tuple[int, ...] = ()


def floor_openings(m, floor, openings, labels, params):
    """由完整内环核实分片孔壁。缺孔壁时只保留几何证据，不创建孔记录。"""
    from .chamfer import _fit_circle

    gp = params["geometry"]
    cfg = params["features"]["镶件位"]
    tol = gp["shell_distance_tol"]
    radial_tol = max(tol, gp["mesh_deflection"])
    base = m.faces[floor]
    vertical = math.sin(math.radians(gp["shell_angle_tol_deg"]))

    def below(ids):
        return ids and all(labels.get(i) in (None, "孔") and not m.faces[i].outer_wall
                           and m.faces[i].zmax <= base.zmax + tol
                           and m.faces[i].zmin < base.zmin - tol
                           and len(m.faces[i].sample_normals) and len(m.faces[i].tris) for i in ids)

    def full_ring(length, radius):
        return (radius > tol and
                cfg["min_roundness"] <= length / (2 * math.pi * radius) <= 1 / cfg["min_roundness"])

    def free_circle(xy, owners):
        circle = _fit_circle(xy)
        if not circle or circle["residual"] > radial_tol:
            return None
        radius = circle["radius"]
        area = math.pi * radius**2
        if area > (base.area + area) * cfg["max_opening_fraction"]:
            return None
        # 仅允许整圈裸边。不能将外轮廓上的缺口或未缝合的半圈当孔。
        ids, vertices = [], Counter()
        for i in owners:
            for k in m.face_boundary_edges.get(i, ()):
                edge = m.topology_edges[k]
                if len(edge.faces) != 1 or len(edge.vertex_ids) != 2:
                    continue
                dist = np.linalg.norm(np.asarray(edge.endpoints)[:, :2] - circle["center"], axis=1)
                if np.all(np.abs(dist - radius) <= radial_tol):
                    ids.append(k)
                    vertices.update(edge.vertex_ids)
        if (not ids or any(n != 2 for n in vertices.values())
                or not full_ring(sum(m.topology_edges[k].length for k in ids), radius)):
            return None
        return circle, tuple(sorted(ids))

    if len(base.tris) and any(op.support_faces == {floor} and not op.wall_faces for op in openings):
        # 内环可能是无解析半径的单条 B 样条闭边，也可能由多条边拼成。
        footprint = shapely.union_all(shapely.polygons(base.tris[:, :, :2]))
        for polygon in shapely.get_parts(footprint):
            for ring in polygon.interiors:
                if 4 * math.pi * shapely.Polygon(ring).area < cfg["min_roundness"] * ring.length**2:
                    continue
                match = free_circle(np.asarray(ring.coords)[:-1], [floor])
                if match:
                    circle, ids = match
                    yield FloorOpening(round(2 * circle["radius"], 3), (), "bare", free_edges=ids)

    for op in openings:
        rim = set(op.wall_faces)
        if (op.support_faces != {floor} or not rim.issubset(m.neighbors(floor))
                or not below(rim)):
            continue
        pts = np.vstack([points_of(m.faces[i]) for i in rim])
        circle = _fit_circle(pts[np.abs(pts[:, 2] - base.zmin) <= tol, :2])
        if (not circle or circle["residual"] > radial_tol
                or not full_ring(sum(m.edge(floor, i).length for i in rim), circle["radius"])):
            continue
        walls, entry = rim, {floor}
        if any(np.max(np.abs(m.faces[i].sample_normals[:, 2])) > vertical for i in rim):
            if base.zmin - pts[:, 2].min() > cfg["bridge_width"]:
                continue
            walls = {n for i in rim for n in m.neighbors(i)} - rim - {floor}
            entry = rim
            if not walls:
                # 仅剩孔口修边。下沿须闭合、同心且缩径，整圈面都位于两环之间。
                z = pts[:, 2].min()
                match = free_circle(pts[np.abs(pts[:, 2] - z) <= tol, :2], rim)
                if match:
                    lower, _ = match
                    r = lower["radius"]
                    radii = np.linalg.norm(pts[:, :2] - circle["center"], axis=1)
                    if (np.linalg.norm(lower["center"] - circle["center"]) <= radial_tol
                            and radial_tol < circle["radius"] - r <= cfg["bridge_width"] + tol
                            and radii.min() >= r - radial_tol and radii.max() <= circle["radius"] + radial_tol):
                        yield FloorOpening(round(2 * r, 3), tuple(sorted(rim)), "chamfer")
                continue
            if not below(walls):
                continue
        if math.pi * circle["radius"]**2 > base.area * cfg["max_fixing_area_ratio"]:
            continue
        if any(not len(m.faces[i].sample_normals) or
               np.max(np.abs(m.faces[i].sample_normals[:, 2])) > vertical for i in walls):
            continue
        xy = np.vstack([points_of(m.faces[i])[:, :2] for i in walls])
        radii = np.linalg.norm(xy - circle["center"], axis=1)
        radius = float(np.median(radii))
        length = sum(m.edge(i, n).length for i in walls for n in m.neighbors(i) if n in entry)
        if (radius <= circle["radius"] + radial_tol and full_ring(length, radius)
                and np.max(np.abs(radii - radius)) <= radial_tol):
            yield FloorOpening(round(2 * radius, 3), tuple(sorted(rim | walls)), "wall", min(rim))


def side_fixings(m, walls, openings, labels, params):
    """孔口必须在安装壁内环上，圆片和圆柱只作安装证据，不据此判定螺纹。"""
    p = params["features"]["镶件位"]
    tol = params["geometry"]["shell_distance_tol"]
    holes = {}
    for i in sorted(walls):
        w = m.faces[i]
        for op in openings.get(i, ()):
            if op.support_faces != {i} or len(op.wall_faces) != 1:
                continue
            j = next(iter(op.wall_faces))
            if labels.get(j) not in (None, "孔") or j in walls:
                continue
            f = m.faces[j]
            if j not in m.neighbors(i):
                continue
            edge = m.edge(i, j)
            if edge.length <= tol:
                continue
            if len(m.neighbors(j)) == 1 and len(f.tris):
                pts = points_of(f)
                if np.max(np.abs((pts-w.centroid) @ w.normal)) > tol:
                    continue
                if 4 * math.pi * f.area / edge.length ** 2 < p["min_roundness"]:
                    continue
                diameter = math.sqrt(4 * f.area / math.pi)
            elif (f.stype == "cylinder" and f.radius and f.axis_dir is not None
                  and f.concave and abs(float(f.axis_dir @ w.normal)) >= params["geometry"]["up_facing_nz"]
                  and edge.length >= 2 * math.pi * f.radius * p["min_roundness"]):
                diameter = 2 * f.radius
            else:
                continue
            if math.pi * diameter**2 / 4 <= w.area * p["max_fixing_area_ratio"]:
                holes[j] = round(diameter, 3)
    return holes


def wall_metrics(m, walls, seed, width, params):
    """沿各主壁取截面，中位高度对局部裁口和缺角较稳定。圆弧不算独立方向。"""
    cfg = params["features"]["镶件位"]["open_seat"]
    cos = math.cos(math.radians(cfg["normal_tolerance"]))
    z = seed.zmin
    up = np.array([0., 0., 1.])
    primary = []
    for i in sorted(walls, key=lambda i: (-m.faces[i].area, i)):
        f = m.faces[i]
        normal = unit(f.normal)
        if len(f.sample_normals) and np.min(np.abs(f.sample_normals @ normal)) < cos:
            continue
        axis = unit(normal[:2])
        if axis @ (f.centroid[:2] - seed.centroid[:2]) < 0:
            axis = -axis
        if any(axis @ other[0] >= cos for other in primary):
            continue
        tangent = np.array([-axis[1], axis[0], 0.])
        projected = points_of(f) @ tangent
        if not len(projected) or np.ptp(projected) < width * cfg["min_wall_span"]:
            continue
        n = max(1, int(cfg["height_samples"]))
        heights = []
        for station in projected.min() + (np.arange(n)+0.5) * np.ptp(projected)/n:
            cut = _slice_face(f, tangent, station, normal, up)
            if cut:
                lo, hi = np.min(cut, axis=0)[1], np.max(cut, axis=0)[1]
                heights.append(max(0., float(hi - max(lo, z))))
        height = float(np.median(heights)) if heights else max(0., f.zmax - max(z, f.zmin))
        if height >= width * cfg["min_depth_ratio"]:
            primary.append((axis, i, height, abs(float(normal[2]))))
    return primary


def wall_support(m, walls, seed, width, params):
    """整体侧壁支撑：有效壁数、有效高度、侧壁方向分布分散度。

    不要求侧壁平行，也不要求与某个开口方向匹配；12° 方向聚类只保留在
    ``wall_metrics`` / ``slide_competition`` 中用于行位槽竞争评分。
    """
    p = params["features"]["镶件位"]
    cfg = p["side_support"]
    tol = params["geometry"]["shell_distance_tol"]
    floor = m.faces[seed]
    z = floor.zmin
    center = floor.centroid[:2]
    min_height = max(tol, width * p["open_seat"]["min_depth_ratio"])
    effective, heights = [], []
    vector = np.zeros(2)
    total = 0.0
    for i in sorted(walls):
        f = m.faces[i]
        height = max(0.0, float(f.zmax - max(z, f.zmin)))
        if height < min_height or height <= tol:
            continue
        effective.append(i)
        heights.append(height)
        axis = unit(f.normal[:2]) if f.normal is not None else np.zeros(2)
        if float(np.linalg.norm(axis)) < 1e-6:
            axis = unit(f.centroid[:2] - center)
        if float(np.linalg.norm(axis)) < 1e-6:
            continue
        if float(axis @ (f.centroid[:2] - center)) < 0:
            axis = -axis
        weight = max(float(f.area), 1e-9)
        vector += weight * axis
        total += weight
    dispersion = 0.0
    if total > 0:
        dispersion = max(0.0, min(1.0, 1.0 - float(np.linalg.norm(vector)) / total))
    median_height = float(np.median(heights)) if heights else 0.0
    min_wall_height = float(min(heights)) if heights else 0.0
    ratio = float(median_height / width) if width > 0 else 0.0
    return {
        "wall_count": len(effective), "walls": sorted(effective),
        "height_ratio": round(ratio, 4),
        "min_height_ratio": round(float(min_wall_height / width), 4) if width > 0 else 0.0,
        "direction_dispersion": round(dispersion, 4),
        "min_effective_walls": int(cfg["min_effective_walls"]),
        "min_direction_dispersion": float(cfg["min_direction_dispersion"]),
        "min_height_ratio": float(cfg["min_height_ratio"]),
    }


def _slice_xy(f, z):
    """水平截面与三角网格的交点（只用于装载截面检查）。"""
    tris = np.asarray(f.tris, dtype=float)
    if not len(tris):
        return np.empty((0, 2))
    zs = tris[:, :, 2]
    above = zs > z
    rows, cols = np.nonzero(above != np.roll(above, -1, axis=1))
    if not len(rows):
        return np.empty((0, 2))
    a, b = tris[rows, cols], tris[rows, (cols + 1) % 3]
    delta = b[:, 2] - a[:, 2]
    mask = np.abs(delta) > 1e-12
    if not np.any(mask):
        return np.empty((0, 2))
    t = (z - a[mask, 2]) / delta[mask]
    return a[mask, :2] + t[:, None] * (b[mask, :2] - a[mask, :2])


def insertability(m, walls, seed, width, params):
    """以底面法向为装入轴，检查各高度截面的外扩、内收和倒扣。

    装入可行性只作为评分证据，不用作镶件位硬门槛；贯穿挂台走独立规则，
    背面装入或带挂台的特殊结构仍按固定证据与竞争评分处理。
    """
    p = params["features"]["镶件位"]
    cfg = p["insertability"]
    tol = params["geometry"]["shell_distance_tol"]
    floor = m.faces[seed]
    z0 = float(floor.zmin)
    center = floor.centroid[:2]
    fractions = [float(x) for x in cfg["section_fractions"]]
    input_tol = float(cfg["inward_tolerance_ratio"]) * width
    outward_tol = float(cfg["outward_tolerance_ratio"]) * width
    sections, undercut, expansion = [], [], []
    inward_max = 0.0
    outward_max = 0.0
    for i in sorted(walls):
        f = m.faces[i]
        zlo, zhi = max(z0, float(f.zmin)), float(f.zmax)
        if zhi - zlo <= tol:
            continue
        axis = unit(f.normal[:2]) if f.normal is not None else np.zeros(2)
        if float(np.linalg.norm(axis)) < 1e-6:
            axis = unit(f.centroid[:2] - center)
        if float(np.linalg.norm(axis)) < 1e-6:
            continue
        if float(axis @ (f.centroid[:2] - center)) < 0:
            axis = -axis
        positions = []
        for fraction in fractions:
            z = zlo + fraction * (zhi - zlo)
            pts = _slice_xy(f, z)
            if len(pts):
                positions.append(float(np.median(pts @ axis)))
        if len(positions) < int(cfg["min_sections"]):
            continue
        deltas = np.diff(positions)
        inward = max(0.0, float(np.max(-deltas))) if len(deltas) else 0.0
        outward = max(0.0, float(np.max(deltas))) if len(deltas) else 0.0
        net = positions[-1] - positions[0]
        inward_ratio = inward / width if width > 0 else 0.0
        outward_ratio = outward / width if width > 0 else 0.0
        inward_max = max(inward_max, inward_ratio)
        outward_max = max(outward_max, outward_ratio)
        bad = inward > input_tol
        if bad:
            undercut.append(i)
        elif net > outward_tol:
            expansion.append(i)
        sections.append({
            "face": i, "height": round(zhi - zlo, 3),
            "positions": [round(x, 3) for x in positions],
            "inward_ratio": round(inward_ratio, 4),
            "outward_ratio": round(outward_ratio, 4),
            "net_ratio": round((net / width) if width > 0 else 0.0, 4),
            "undercut": bool(bad),
        })
    measured = len(sections)
    containment = (1.0 - len(undercut) / measured) if measured else 0.0
    feasible = bool(measured and not undercut)
    return {
        "feasible": feasible, "score": round(max(0.0, min(1.0, containment)), 4),
        "containment": round(containment, 4), "measured_walls": measured,
        "undercut_faces": sorted(undercut), "expansion_faces": sorted(expansion),
        "inward_ratio": round(inward_max, 4), "outward_ratio": round(outward_max, 4),
        "sections": sections,
    }


def slide_competition(m, ctx, main, direction, params):
    """仅在开口两侧存在相向导壁时调用行位槽自身的截面和滑动检查。"""
    cfg = params["features"]["镶件位"]["open_seat"]
    cos = math.cos(math.radians(cfg["normal_tolerance"]))
    guide_axis = 1 - direction[0]
    if not all(any(sign * d[guide_axis] >= cos for d, *_ in main) for sign in (-1, 1)):
        return 0, {}
    evidence = dict(guide_pair=True, section=False, guide_step=False, sliding=False)
    from .slide_search import _grow, _signature
    try:
        seed = ctx["floor"]
        result = _grow(m, seed, params, dict.fromkeys(ctx["blocked"], "已标注"))
        data = _signature(m, seed, result, params)
        if abs(data["axis"][direction[0]]) >= cos:
            evidence["section"] = bool(data["section_consistent"])
            evidence["guide_step"] = bool(data["step_heights"] and data["attributes"]["guide_wall_faces"])
            evidence["sliding"] = bool(data["sliding_space_ok"] and not data["attributes"].get("exit_blocked"))
    except ValueError:
        pass
    return sum(cfg["slide_weights"][k] for k, v in evidence.items() if v), evidence


def similarity(ref, cand, retention=None):
    """开口类型、安装比例与孔分布均与世界 XY 的旋转和镜像无关。"""
    if ref["seat_type"] != cand["seat_type"]:
        return 0.
    def ratio(a, b):
        return min(a, b) / max(a, b) if max(a, b) else 1.
    shape = float(np.mean([
        ratio(ref["floor_aspect"], cand["floor_aspect"]),
        ratio(ref["depth_ratio"], cand["depth_ratio"]),
        ratio(ref["main_wall_count"], cand["main_wall_count"]),
        ratio(ref.get("floor_fixing_count", len(ref["floor_fixing_faces"])),
              cand.get("floor_fixing_count", len(cand["floor_fixing_faces"]))),
        ratio(len(ref["side_fixing_faces"]), len(cand["side_fixing_faces"])),
    ]))
    if not retention or ref.get("through_seat"):
        return round(shape, 3)

    # 比较距安装中心的相对距离，镜像、旋转或整体缩放不改变分布。
    def distribution(a, b):
        if not a or not b:
            return float(not a and not b)
        return sum(max(0., 1. - abs(x-y)) for x, y in zip(sorted(a), sorted(b))) / max(len(a), len(b))

    def offsets(item):
        return [row["offset"] for row in item["hole_roles"] if row["offset"] is not None]

    left, right = ref["wall_drafts_deg"], cand["wall_drafts_deg"]
    cues = [ref["pusher_evidence"]["center_through"] == cand["pusher_evidence"]["center_through"],
            ref["pusher_evidence"]["draft"] == cand["pusher_evidence"]["draft"]]
    if left and right and retention["draft_spread_deg"] > 0:
        cues.append(max(0., 1. - abs(float(np.median(left) - np.median(right)))
                        / retention["draft_spread_deg"]))
    if ref["seal_count"] or cand["seal_count"]:
        cues.extend([ratio(ref["seal_count"], cand["seal_count"]),
                     distribution(ref["seal_offsets"], cand["seal_offsets"])])
    if offsets(ref) or offsets(cand):
        cues.append(distribution(offsets(ref), offsets(cand)))
    if ref["fixing_spread"] or cand["fixing_spread"]:
        cues.append(ratio(ref["fixing_spread"], cand["fixing_spread"]))
    weight = retention["similarity_weight"]
    return round((1. - weight) * shape + weight * float(np.mean(cues)), 3)
