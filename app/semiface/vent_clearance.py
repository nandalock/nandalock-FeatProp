"""第四阶段：排气关联二级避空槽（二级排气槽）的几何识别。

候选槽底从已识别避空区域的边界出发，或由工程师直接点击槽底触发。
判断针对整条槽体：窄长槽底、两侧低立壁、稳定的横向截面、相对周边
支承面的下沉量，以及另一端通往更浅一级排气浅台的深度突变。
所有尺寸阈值都是相对比例，集中在 params.yaml 的
features.避空面.vent_linkage。
"""
from __future__ import annotations

import numpy as np

from .slide_groove import points_of, unit


# ------------------------------------------------------------------ 基础几何

def vent_config(params: dict) -> dict:
    return (params.get("features", {}).get("避空面", {}) or {}).get("vent_linkage") or {}


def _edge_points(model, a: int, b: int):
    edge = model.edge(a, b)
    pts = []
    for eid in edge.edge_ids:
        item = model.topology_edges.get(eid)
        if item is None:
            continue
        pts.extend(np.asarray(p, dtype=float) for p in item.endpoints)
    if not pts:
        return edge, None
    return edge, np.asarray(pts, dtype=float)


def _plane_pca(faces):
    pts = np.vstack([points_of(f) for f in faces])
    centre = pts.mean(axis=0)
    if len(pts) < 3:
        return None
    _, _, vt = np.linalg.svd(pts - centre, full_matrices=False)
    normal = unit(vt[-1])
    mean_normal = unit(sum(float(f.area) * np.asarray(f.normal, dtype=float)
                           for f in faces))
    if float(np.dot(normal, mean_normal)) < 0.0:
        normal = -normal
    d = vt[0] - float(vt[0] @ normal) * normal
    if float(np.linalg.norm(d)) <= 1e-9:
        return None
    d = unit(d)
    a = unit(np.cross(normal, d))
    return {
        "points": pts,
        "centre": centre,
        "normal": normal,
        "D": d,
        "A": a,
        "d_min": float(np.min(pts @ d)),
        "d_max": float(np.max(pts @ d)),
        "a_min": float(np.min(pts @ a)),
        "a_max": float(np.max(pts @ a)),
    }


def _fold(edge) -> float:
    return min(float(edge.bend_deg), 180.0 - float(edge.bend_deg))


def _signed_height(floor_pts, outer_pts, B) -> float:
    """槽底共边中点到外侧共边中点沿局部高度方向 B 的投影。

    结果为正在当前几何中表示槽底比外侧更下沉；负值说明外侧属于
    另一个更深的凹陷结构，不能作为本槽的浅壁或支承面。
    """
    return float(np.dot(np.mean(floor_pts, axis=0) - np.mean(outer_pts, axis=0), B))


def _parallel_dot(normal_a, normal_b) -> float:
    return abs(float(np.dot(unit(normal_a), unit(normal_b))))


def _far_parallel(model, wall: int, inner_faces: set[int], normal,
                  threshold: float):
    """槽壁另一侧法向与槽底接近平行的面，取共边最长的一侧。"""
    candidates = []
    for other in model.neighbors(wall):
        if other in inner_faces:
            continue
        face = model.faces[other]
        if _parallel_dot(face.normal, normal) < threshold:
            continue
        edge, pts = _edge_points(model, wall, other)
        if pts is None:
            continue
        candidates.append({
            "face": other, "length": float(edge.length),
            "points": pts, "edge": edge,
        })
    if not candidates:
        return None
    candidates.sort(key=lambda item: -item["length"])
    return candidates[0]


def _floor_component(model, seed: int, available: set[int], cfg: dict):
    seed_face = model.faces.get(seed)
    if seed_face is None or seed not in available:
        return None
    max_faces = int(cfg["floor_group_max_faces"])
    fold_limit = float(cfg["floor_group_fold_deg"])
    normal_limit = float(cfg["floor_group_normal_dot"])
    seed_normal = unit(seed_face.normal)
    group = [seed]
    seen = {seed}
    queue = [seed]
    while queue and len(group) < max_faces:
        current = queue.pop(0)
        for nb in model.neighbors(current):
            if nb in seen or nb not in available:
                continue
            face = model.faces[nb]
            edge = model.edge(current, nb)
            if _fold(edge) > fold_limit:
                continue
            if _parallel_dot(face.normal, seed_normal) < normal_limit:
                continue
            seen.add(nb)
            group.append(nb)
            queue.append(nb)
    return group


def _slice_width(faces, D, A, station: float):
    values = []
    for face in faces:
        tris = np.asarray(face.tris, dtype=float)
        if len(tris):
            signed = tris @ D - station
            mask = (signed.min(axis=1) <= 0.0) & (signed.max(axis=1) >= 0.0)
            for tri, dist in zip(tris[mask], signed[mask]):
                for i, j in ((0, 1), (1, 2), (2, 0)):
                    a, b = float(dist[i]), float(dist[j])
                    if a == b:
                        continue
                    if (a <= 0.0 <= b) or (b <= 0.0 <= a):
                        point = tri[i] + (a / (a - b)) * (tri[j] - tri[i])
                        values.append(float(point @ A))
        else:
            pts = np.asarray(face.samples, dtype=float)
            near = pts[np.abs(pts @ D - station) <= 1e-3]
            values.extend(float(p @ A) for p in near)
    if len(values) < 2:
        return None
    width = max(values) - min(values)
    return width if width > 0.0 else None


def _profile(inner_pts, outer_pts, D, B):
    """用拓扑边精确端点建立沿 D 的壁高插值；直线边端点即精确值。"""
    if inner_pts is None or outer_pts is None:
        return None
    if len(inner_pts) < 2 or len(outer_pts) < 2:
        return None
    pi = inner_pts[np.argsort(inner_pts @ D)]
    po = outer_pts[np.argsort(outer_pts @ D)]
    a0, a1 = pi[0], pi[-1]
    b0, b1 = po[0], po[-1]
    lo = max(float(a0 @ D), float(b0 @ D))
    hi = min(float(a1 @ D), float(b1 @ D))
    if hi - lo <= 1e-7:
        return None

    def interpolate(p0, p1, d):
        t0, t1 = float(p0 @ D), float(p1 @ D)
        if abs(t1 - t0) <= 1e-12:
            return p0
        return p0 + ((d - t0) / (t1 - t0)) * (p1 - p0)

    def value(d, signed=True):
        if d < lo - 1e-6 or d > hi + 1e-6:
            return None
        inner = interpolate(a0, a1, d)
        outer = interpolate(b0, b1, d)
        val = float(np.dot(inner - outer, B))
        return val if signed else abs(val)

    return {"lo": lo, "hi": hi, "value": value}


def _merge_intervals(intervals):
    if not intervals:
        return []
    ordered = sorted((float(a), float(b)) for a, b in intervals if b >= a)
    merged = [list(ordered[0])]
    for a, b in ordered[1:]:
        if a <= merged[-1][1] + 1e-6:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def _coverage(intervals) -> float:
    return float(sum(b - a for a, b in _merge_intervals(intervals)))


def _shallow_depth(model, shallow: int, deep_floor: set[int], deep_boundary: set[int],
                   deep_normals: dict[int, np.ndarray], B, cfg: dict, labels: dict,
                   removed: set[int]):
    """测量一级排气浅台相对支承面的下沉。优先用浅台小侧壁拓扑边的精确落差。"""
    shallow_face = model.faces[shallow]
    shallow_normal = unit(shallow_face.normal)
    threshold = float(cfg["support_normal_dot"])
    wall_limit = float(cfg["wall_width_ratio_max"])
    heights = []
    walls = []
    supports = []
    for nb in model.neighbors(shallow):
        if nb in deep_floor or nb in deep_boundary:
            continue
        if nb in labels or nb in removed or model.faces[nb].outer_wall:
            continue
        face = model.faces[nb]
        edge, pts = _edge_points(model, shallow, nb)
        if pts is None or edge.length <= 1e-9:
            continue
        strip = float(face.area) / max(float(edge.length), 1e-9)
        # 浅台侧壁只允许很窄的小台阶；大面是外侧壁或相邻主结构。
        if strip > wall_limit * max(_shallow_width(shallow_face, deep_normals.get("A")), 1e-9):
            continue
        far = _far_parallel(model, nb, {shallow}, shallow_normal, threshold)
        if far is None:
            continue
        if far["face"] in deep_floor or far["face"] in deep_boundary:
            continue
        height = _signed_height(pts, far["points"], B)
        if height <= 1e-7:
            continue
        heights.append(height)
        walls.append(nb)
        supports.append(far["face"])
    if not heights:
        return None
    return {
        "depth": float(np.median(heights)),
        "side_walls": sorted(set(walls)),
        "support_faces": sorted(set(supports)),
    }


def _shallow_width(face, A) -> float:
    if A is None:
        return 0.0
    pts = points_of(face)
    if len(pts) == 0:
        return 0.0
    return float(np.ptp(pts @ np.asarray(A, dtype=float)))


def _bevel_compatible(model, face_id: int, depth: float, cfg: dict,
                      bevel_angles) -> bool:
    """与槽壁相邻、尺寸和折角与倒角兼容的窄关联面。"""
    face = model.faces[face_id]
    edges = [model.edge(face_id, nb) for nb in model.neighbors(face_id)]
    if not edges:
        return False
    longest = max(float(edge.length) for edge in edges)
    width_limit = depth * float(cfg["chamfer_width_depth_factor"])
    if width_limit <= 0.0 or float(face.area) > width_limit * max(longest, 1e-9):
        return False
    lo, hi = float(bevel_angles[0]), float(bevel_angles[1])
    folds = [edge for edge in edges
             if lo <= _fold(edge) <= hi and float(edge.length) > 1e-7]
    if len(folds) < 2:
        return False
    return max(float(edge.length) for edge in folds) >= longest / 2.0


def quick_vent_prefilter(model, params: dict, face_id: int, available: set[int]) -> bool:
    """廉价预筛：窄长面 + 至少两条侧向共边的窄邻面候选。"""
    if face_id not in available:
        return False
    face = model.faces.get(face_id)
    if face is None or face.outer_wall:
        return False
    cfg = vent_config(params)
    if not cfg:
        return False
    pts = points_of(face)
    if len(pts) < 3:
        return False
    centre = pts.mean(axis=0)
    try:
        _, _, vt = np.linalg.svd(pts - centre, full_matrices=False)
    except np.linalg.LinAlgError:
        return False
    spans = np.ptp((pts - centre) @ vt.T, axis=0)
    if spans[1] <= 1e-9:
        return False
    aspect = float(spans[0] / max(spans[1], 1e-9))
    if not (float(cfg["floor_min_aspect"]) <= aspect <= float(cfg["floor_max_aspect"])):
        return False
    D = unit(vt[0])
    W = float(spans[1])
    side_ratio = float(cfg["side_direction_ratio"])
    side_min = float(cfg["side_min_edge_ratio"])
    wall_limit = float(cfg["wall_width_ratio_max"])
    L = float(spans[0])
    side_like = 0
    for nb in model.neighbors(face_id):
        edge, edge_pts = _edge_points(model, face_id, nb)
        if edge_pts is None or edge.length <= 1e-9:
            continue
        dspan = float(np.ptp(edge_pts @ D))
        strip = float(model.faces[nb].area) / max(float(edge.length), 1e-9)
        if (edge.length >= side_min * L and dspan >= side_ratio * float(edge.length)
                and strip <= wall_limit * W):
            side_like += 1
    return side_like >= 2


# ------------------------------------------------------------------ 主识别

def analyze_vent_groove(model, params: dict, seed: int, *,
                        known_roles=(),
                        role_owners: dict[int, set[int] | tuple[int, ...]] | None = None,
                        available: set[int] | None = None,
                        labels: dict | None = None,
                        removed=None,
                        source: str = "known_clearance_boundary"):
    """分析 seed 所在的整条二级排气槽。

    返回 (result, diagnostic)。result 为 None 时 diagnostic 给出拒绝原因。
    """
    cfg = vent_config(params)
    diagnostic = {"seed": int(seed), "source": source, "reason_code": None}
    if not cfg or not bool(cfg.get("enabled", True)):
        diagnostic["reason_code"] = "VENT_DISABLED"
        return None, diagnostic
    labels = labels or {}
    removed = {int(x) for x in (removed or ())}
    known = {int(x) for x in (known_roles or ()) if int(x) in model.faces}
    role_owners = role_owners or {}
    if available is None:
        available = {
            fid for fid, face in model.faces.items()
            if fid not in labels and fid not in removed and not face.outer_wall
        }
    available = {int(x) for x in available if int(x) in model.faces}
    if seed not in model.faces:
        diagnostic["reason_code"] = "SEED_NOT_FOUND"
        return None, diagnostic
    if seed in removed:
        diagnostic["reason_code"] = "MANUAL_REMOVED_SEED"
        return None, diagnostic
    if seed in labels and labels.get(seed) != "避空面":
        diagnostic["reason_code"] = f"LABELED:{labels[seed]}"
        return None, diagnostic
    if seed not in available and seed not in known:
        diagnostic["reason_code"] = "SEED_BLOCKED"
        return None, diagnostic

    floor_faces = _floor_component(model, seed, available | (known & {seed}), cfg)
    if not floor_faces:
        diagnostic["reason_code"] = "NO_FLOOR_COMPONENT"
        return None, diagnostic
    floor_set = set(floor_faces)
    frame = _plane_pca([model.faces[f] for f in floor_faces])
    if frame is None:
        diagnostic["reason_code"] = "DEGENERATE_FLOOR"
        return None, diagnostic
    floor_obj = [model.faces[f] for f in floor_faces]
    floor_area = float(sum(f.area for f in floor_obj))
    D, A = frame["D"], frame["A"]
    n_floor = frame["normal"]
    C = frame["centre"]
    L = max(frame["d_max"] - frame["d_min"], 1e-9)
    W_pca = max(frame["a_max"] - frame["a_min"], 1e-9)
    aspect = L / W_pca
    diagnostic.update({"floor_faces": sorted(floor_faces), "length": round(L, 3),
                       "pca_width": round(W_pca, 3)})
    if not (float(cfg["floor_min_aspect"]) <= aspect <= float(cfg["floor_max_aspect"])):
        diagnostic["reason_code"] = "FLOOR_ASPECT_OUT"
        return None, diagnostic

    tol = max(1e-5, float(params.get("geometry", {}).get("sew_tolerance", 0.01)))

    # 1. 汇总槽底全部边界邻面
    boundary: dict[int, dict] = {}
    for floor_id in floor_faces:
        for nb in model.neighbors(floor_id):
            if nb in floor_set:
                continue
            edge, pts = _edge_points(model, floor_id, nb)
            if pts is None:
                continue
            item = boundary.get(nb)
            if item is None:
                item = boundary[nb] = {
                    "face": nb, "points": [], "length": 0.0,
                    "edges": [], "floor_faces": [],
                }
            item["points"].append(pts)
            item["edges"].append(edge)
            item["length"] += float(edge.length)
            item["floor_faces"].append(floor_id)
    if not boundary:
        diagnostic["reason_code"] = "NO_BOUNDARY"
        return None, diagnostic

    records = {}
    for nb, item in boundary.items():
        pts = np.vstack(item["points"])
        length = max(float(item["length"]), 1e-9)
        face = model.faces[nb]
        edges = item["edges"]
        bend = float(np.mean([float(edge.bend_deg) for edge in edges]))
        dspan = float(np.ptp(pts @ D))
        aspan = float(np.ptp(pts @ A))
        records[nb] = {
            "face": nb, "points": pts, "length": length, "area": float(face.area),
            "strip": float(face.area) / length,
            "bend_deg": bend, "edge_type": edges[0].etype if len(edges) == 1 else "mixed",
            "dspan": dspan, "aspan": aspan,
            "mid": np.mean(pts, axis=0),
            "normal": unit(face.normal),
            "label": labels.get(nb),
            "known": nb in known,
            "available": nb in available,
        }

    contact_lo, contact_hi = [float(x) for x in cfg["contact_angle_deg"]]
    side_ratio = float(cfg["side_direction_ratio"])
    side_min = float(cfg["side_min_edge_ratio"])
    sidewall_limit = float(cfg["sidewall_width_ratio_max"])
    wall_limit = float(cfg["wall_width_ratio_max"])
    parallel_tol = float(cfg["support_normal_dot"])
    height_lo, height_hi = [float(x) for x in cfg["wall_height_depth_ratio"]]

    # 2. 初步找侧壁：长边、窄条带、另一侧为与槽底近似平行的面
    side_pre = []
    for nb, rec in records.items():
        if not (contact_lo <= rec["bend_deg"] <= contact_hi):
            continue
        if not (rec["dspan"] >= side_ratio * rec["length"]
                and rec["length"] >= side_min * L
                and rec["dspan"] >= rec["aspan"]):
            continue
        if rec["strip"] > sidewall_limit * W_pca:
            continue
        far = _far_parallel(model, nb, floor_set, n_floor, parallel_tol)
        if far is None:
            continue
        rec["far"] = far
        rec["side_like"] = True
        side_pre.append(nb)
    if not side_pre:
        diagnostic["reason_code"] = "NO_SIDEWALLS"
        return None, diagnostic

    support_normals = []
    for nb in side_pre:
        far_face = model.faces[records[nb]["far"]["face"]]
        support_normals.append((float(far_face.area), unit(far_face.normal)))
    total_support_area = sum(area for area, _ in support_normals)
    B = unit(sum(area * normal for area, normal in support_normals))
    if float(np.dot(B, n_floor)) < 0.0:
        B = -B
    signed_pre = []
    for nb in side_pre:
        rec = records[nb]
        signed_pre.append(_signed_height(rec["points"], rec["far"]["points"], B))
    if np.median(signed_pre) < 0.0:
        B = -B

    # 局部坐标：B 来自周边支承面法向；A 由槽底边界主方向给出（投影到 B 的
    # 正交平面）；D 由 A、B 叉积并按原延伸方向和开口端确定正负。
    A = unit(A - float(A @ B) * B)
    if float(np.linalg.norm(A)) <= 1e-9:
        diagnostic["reason_code"] = "DEGENERATE_LOCAL_FRAME"
        return None, diagnostic
    D_new = unit(np.cross(A, B))
    if float(D_new @ D) < 0.0:
        D_new = -D_new
    D = D_new
    frame["D"], frame["A"], frame["normal"] = D, A, n_floor
    frame["d_min"] = float(np.min(frame["points"] @ D))
    frame["d_max"] = float(np.max(frame["points"] @ D))
    frame["a_min"] = float(np.min(frame["points"] @ A))
    frame["a_max"] = float(np.max(frame["points"] @ A))
    L = max(frame["d_max"] - frame["d_min"], 1e-9)

    # 3. 计算所有槽壁/端壁候选的精确落差，筛选侧壁并确定槽深
    wall_infos = {}
    for nb, rec in records.items():
        if nb in side_pre:
            far = rec["far"]
        else:
            far = _far_parallel(model, nb, floor_set, n_floor, parallel_tol)
            if far is not None:
                rec["far"] = far
        if far is None:
            continue
        height = _signed_height(rec["points"], far["points"], B)
        far_face = model.faces[far["face"]]
        wall_infos[nb] = {
            "height": height,
            "far": far,
            "far_area_ratio": float(far_face.area) / max(floor_area, 1e-9),
            "far_parallel": _parallel_dot(far_face.normal, n_floor),
        }

    side_infos = {}
    side_support = set()
    side_depth_values = []
    for nb in side_pre:
        info = wall_infos.get(nb)
        if info is None:
            continue
        height = info["height"]
        if height <= tol:
            continue
        if info["far_area_ratio"] < float(cfg["support_area_ratio_min"]):
            continue
        a_off = float((records[nb]["mid"] - C) @ A)
        if abs(a_off) <= tol:
            continue
        side_sign = 1 if a_off > 0.0 else -1
        rec = records[nb]
        profiles = []
        outer_pts = info["far"]["points"]
        # 共享边可能由多段组成，profile 使用最外侧端点包络
        inner_pts = rec["points"]
        profile = _profile(inner_pts, outer_pts, D, B)
        if profile is not None:
            profiles.append(profile)
        side_infos.setdefault(side_sign, []).append({
            "face": nb, "height": height, "strip": rec["strip"],
            "strip_ratio": rec["strip"] / max(W_pca, 1e-9),
            "support_face": info["far"]["face"],
            "profiles": profiles,
            "d_interval": (float(np.min(rec["points"] @ D)),
                           float(np.max(rec["points"] @ D))),
        })
        side_support.add(info["far"]["face"])
        side_depth_values.append(height)
    if len(side_infos) < 2 or not side_depth_values:
        diagnostic["reason_code"] = "MISSING_OPPOSITE_SIDEWALL"
        return None, diagnostic
    depth = float(np.median(side_depth_values))
    if depth <= tol:
        diagnostic["reason_code"] = "ZERO_DEPTH"
        return None, diagnostic

    # 过滤掉高度与槽深不一致的侧壁面；例如把端壁误算进侧壁
    for sign in list(side_infos):
        kept = []
        for item in side_infos[sign]:
            ratio = item["height"] / depth
            if height_lo <= ratio <= height_hi:
                kept.append(item)
            else:
                records[item["face"]].setdefault("reject", []).append("SIDEWALL_HEIGHT_OUT")
        side_infos[sign] = kept
        if not kept:
            side_infos.pop(sign)
    if len(side_infos) < 2:
        diagnostic["reason_code"] = "SIDEWALL_HEIGHT_OUT"
        return None, diagnostic
    side_faces = {item["face"] for items in side_infos.values() for item in items}
    side_depth_values = [item["height"] for items in side_infos.values() for item in items]
    depth = float(np.median(side_depth_values))
    support_faces = sorted({item["support_face"] for items in side_infos.values()
                            for item in items})
    diagnostic.update({"depth": round(depth, 4), "support_faces": support_faces})

    # 重新以最终 B（仍来自周边支承面法向）计算侧壁高度/落差方向
    for sign, items in side_infos.items():
        kept = []
        for item in items:
            nb = item["face"]
            rec = records[nb]
            info = wall_infos.get(nb)
            if info is None:
                continue
            height = _signed_height(rec["points"], info["far"]["points"], B)
            ratio = height / depth
            if height > tol and height_lo <= ratio <= height_hi:
                item["height"] = height
                kept.append(item)
            else:
                rec.setdefault("reject", []).append("SIDEWALL_HEIGHT_OUT")
        side_infos[sign] = kept
        if not kept:
            side_infos.pop(sign)
    if len(side_infos) < 2:
        diagnostic["reason_code"] = "SIDEWALL_HEIGHT_OUT"
        return None, diagnostic
    side_faces = {item["face"] for items in side_infos.values() for item in items}
    side_depth_values = [item["height"] for items in side_infos.values() for item in items]
    depth = float(np.median(side_depth_values))

    # 每侧沿 D 的覆盖范围：允许同一侧由多张窄壁面拆分组成
    side_coverage = {}
    for sign, items in side_infos.items():
        intervals = [item["d_interval"] for item in items]
        side_coverage[sign] = _coverage(intervals) / L
    cover_min = float(cfg["sidewall_coverage_min"])
    if min(side_coverage.values()) < cover_min:
        diagnostic["reason_code"] = "SIDEWALL_COVERAGE_LOW"
        diagnostic["side_coverage"] = {str(k): round(v, 3) for k, v in side_coverage.items()}
        return None, diagnostic

    # 4. 识别端壁/一级排气浅台/开口拆分壁
    floor_d_mid = 0.5 * (frame["d_min"] + frame["d_max"])
    wall_candidates = {}
    for nb, rec in records.items():
        if nb in side_faces:
            continue
        if rec["label"] is not None and not rec["known"]:
            continue
        if not (contact_lo <= rec["bend_deg"] <= contact_hi):
            continue
        if rec["strip"] > wall_limit * W_pca:
            continue
        info = wall_infos.get(nb)
        if info is None:
            continue
        height = info["height"]
        if height <= tol:
            if height < -tol:
                rec.setdefault("reject", []).append("RECESSED_OUTER_STRUCTURE")
            continue
        ratio = height / depth
        if not (height_lo <= ratio <= height_hi):
            continue
        wall_candidates[nb] = info

    # 先把所有候选外侧平行面分组，确认哪些是更浅的一级排气浅台
    far_groups: dict[int, list[int]] = {}
    for nb, info in wall_candidates.items():
        far_groups.setdefault(info["far"]["face"], []).append(nb)
    primary_groups = {}
    shallow_lo, shallow_hi = [float(x) for x in cfg["shallow_width_ratio"]]
    shallow_area_max = float(cfg["shallow_area_ratio_max"])
    shallow_share_min = float(cfg["shallow_edge_share_min"])
    shallow_ratio_max = float(cfg["shallow_depth_ratio_max"])
    for far_id, walls in far_groups.items():
        far_face = model.faces[far_id]
        if far_id in floor_set:
            continue
        if _parallel_dot(far_face.normal, n_floor) < parallel_tol:
            continue
        far_area_ratio = float(far_face.area) / max(floor_area, 1e-9)
        if far_area_ratio > shallow_area_max:
            continue
        best_share = max(float(wall_infos[w]["far"]["length"]) / max(W_pca, 1e-9)
                         for w in walls)
        if best_share < shallow_share_min:
            continue
        normal_a = A
        shallow_meas = _shallow_depth(
            model, far_id, floor_set, set(records.keys()), {"A": normal_a},
            B, cfg, labels, removed)
        if shallow_meas is None:
            continue
        shallow_ratio = shallow_meas["depth"] / depth
        if shallow_ratio > shallow_ratio_max:
            continue
        shallow_width = _shallow_width(far_face, A) / max(W_pca, 1e-9)
        if not (shallow_lo <= shallow_width <= shallow_hi):
            continue
        primary_groups[far_id] = {
            "face": far_id,
            "transition_walls": sorted(walls),
            "depth": float(shallow_meas["depth"]),
            "depth_ratio": float(shallow_ratio),
            "width_ratio": float(shallow_width),
            "side_walls": shallow_meas["side_walls"],
            "support_faces": shallow_meas["support_faces"],
            "best_edge_share": float(best_share),
            "label": labels.get(far_id),
        }
    primary_faces = set(primary_groups)

    # 分类剩余的合法槽壁：端壁（连接浅台或封端）与开口拆分壁
    endwall_faces = set()
    open_boundary_faces = set()
    for nb, info in wall_candidates.items():
        far_id = info["far"]["face"]
        if far_id in primary_faces:
            endwall_faces.add(nb)
            continue
        if info["far_area_ratio"] >= float(cfg["support_area_ratio_min"]):
            # 外侧为支承/已识别结构同一层面的面，可作为端壁或开口拆分壁
            endwall_faces.add(nb)
        else:
            # 一级浅台验证不成立时，只要该壁外侧是法向平行且不比槽底更深的
            # 结构，仍可作为封闭端壁保留二级槽体；只停止吸收外侧结构。
            endwall_faces.add(nb)

    # 如果没有一级浅台，至少要有封闭端壁；所有槽都需要明确的封闭端证据
    if not primary_faces and not endwall_faces:
        diagnostic["reason_code"] = "NO_CLOSED_END"
        return None, diagnostic

    # 判定浅台/封闭端方向，用于区分端壁和开口端拆分壁
    closed_sign = None
    if primary_groups:
        wall_d = []
        for group in primary_groups.values():
            for w in group["transition_walls"]:
                wall_d.append(float(records[w]["mid"] @ D))
        if wall_d:
            closed_sign = 1 if float(np.mean(wall_d)) > floor_d_mid else -1
    if closed_sign is not None:
        open_boundary_faces = {
            nb for nb in endwall_faces
            if (1 if records[nb]["mid"] @ D > floor_d_mid else -1) != closed_sign
            and not (wall_candidates.get(nb, {}).get("far", {}).get("face")
                     in primary_faces)
        }
        endwall_primary = set()
        for group in primary_groups.values():
            endwall_primary.update(group["transition_walls"])
        endwall_faces = endwall_faces - open_boundary_faces
    else:
        endwall_primary = set(endwall_faces)

    # 5. 多截面采样：沿扩展方向测量宽度、左右壁高、槽深及稳定性
    section_count = int(cfg["section_count"])
    margin = float(cfg["section_margin_ratio"])
    d_lo = frame["d_min"] + margin * L
    d_hi = frame["d_max"] - margin * L
    if d_hi - d_lo <= tol:
        diagnostic["reason_code"] = "TOO_SHORT_FOR_SECTIONS"
        return None, diagnostic
    stations = np.linspace(d_lo, d_hi, max(section_count, 2))

    def height_at(sign, station):
        values = []
        for item in side_infos.get(sign, ()):
            for profile in item["profiles"]:
                value = profile["value"](float(station), signed=True)
                if value is not None:
                    values.append(value)
        if not values:
            return None
        return float(np.median(values))

    sections = []
    for station in stations:
        width = _slice_width(floor_obj, D, A, float(station))
        left = height_at(1, station)
        right = height_at(-1, station)
        if width is None or left is None or right is None:
            continue
        if left <= tol or right <= tol:
            continue
        sections.append({
            "d": round(float(station - floor_d_mid), 3),
            "fraction": round(float((station - frame["d_min"]) / L), 3),
            "width": round(width, 3),
            "depth": round(0.5 * (left + right), 3),
            "left_height": round(left, 3),
            "right_height": round(right, 3),
        })
    valid_ratio = len(sections) / max(len(stations), 1)
    if valid_ratio < float(cfg["section_valid_ratio_min"]):
        diagnostic["reason_code"] = "SECTIONS_MISSING"
        diagnostic["section_valid_ratio"] = round(valid_ratio, 3)
        return None, diagnostic

    widths = np.asarray([item["width"] for item in sections], dtype=float)
    depths = np.asarray([item["depth"] for item in sections], dtype=float)
    lefts = np.asarray([item["left_height"] for item in sections], dtype=float)
    rights = np.asarray([item["right_height"] for item in sections], dtype=float)
    width_mean = float(widths.mean())
    depth_mean = float(depths.mean())
    if width_mean <= tol or depth_mean <= tol:
        diagnostic["reason_code"] = "ZERO_DIMENSION"
        return None, diagnostic
    width_cv = float(widths.std() / width_mean)
    depth_cv = float(depths.std() / depth_mean)
    side_balance = float(np.max(np.abs(lefts - rights) / np.maximum(
        0.5 * (lefts + rights), 1e-9)))
    if width_cv > float(cfg["section_width_cv_max"]):
        diagnostic["reason_code"] = "SECTION_WIDTH_UNSTABLE"
        diagnostic["width_cv"] = round(width_cv, 3)
        return None, diagnostic
    if depth_cv > float(cfg["section_depth_cv_max"]):
        diagnostic["reason_code"] = "SECTION_DEPTH_UNSTABLE"
        diagnostic["depth_cv"] = round(depth_cv, 3)
        return None, diagnostic
    if side_balance > float(cfg["side_height_balance_max"]):
        diagnostic["reason_code"] = "SIDEWALL_UNBALANCED"
        diagnostic["side_balance"] = round(side_balance, 3)
        return None, diagnostic

    depth_width = depth_mean / width_mean
    length_width = L / width_mean
    dw_lo, dw_hi = [float(x) for x in cfg["depth_width_ratio_range"]]
    lw_lo, lw_hi = [float(x) for x in cfg["length_width_ratio_range"]]
    if not (dw_lo <= depth_width <= dw_hi):
        diagnostic["reason_code"] = "DEPTH_WIDTH_RATIO_OUT"
        diagnostic["depth_width_ratio"] = round(depth_width, 4)
        return None, diagnostic
    if not (lw_lo <= length_width <= lw_hi):
        diagnostic["reason_code"] = "LENGTH_WIDTH_RATIO_OUT"
        diagnostic["length_width_ratio"] = round(length_width, 4)
        return None, diagnostic

    # 6. 与已识别避空面的接触证据（自动候选要求有真实共边）
    contact_faces = []
    contact_length = 0.0
    parent_seeds = set()
    for nb, rec in records.items():
        if nb in known or rec["label"] == "避空面":
            eligible = contact_lo <= rec["bend_deg"] <= contact_hi
            if eligible:
                contact_faces.append(nb)
                contact_length += rec["length"]
                for owner in role_owners.get(nb, ()) or ():
                    parent_seeds.add(int(owner))
    contact_ratio = contact_length / max(width_mean, 1e-9)
    if source == "known_clearance_boundary" and contact_ratio < float(
            cfg["open_contact_min_width_ratio"]):
        diagnostic["reason_code"] = "WEAK_CLEARANCE_CONTACT"
        diagnostic["contact_ratio"] = round(contact_ratio, 3)
        return None, diagnostic

    # 7. 汇总逐面纳入/排除结果
    roles: dict[int, str] = {fid: "body" for fid in floor_faces}
    basis: dict[int, dict] = {}
    face_details = {}
    floor_seed = max(sorted(floor_faces), key=lambda fid: (model.faces[fid].area, -fid))
    for fid in floor_faces:
        basis[fid] = {
            "source": "auto" if source != "manual_seed" else "manual",
            "category": "vent_floor", "reason_code": "VENT_GROOVE_FLOOR",
            "region_seed": floor_seed,
            "length": round(L, 3), "width": round(width_mean, 3),
            "depth": round(depth_mean, 3),
        }
        face_details[str(fid)] = {
            "action": "include", "role": "body", "category": "vent_floor",
            "reason_code": "VENT_GROOVE_FLOOR",
        }

    def add_face(fid, role, category, reason, extra=None):
        if fid in roles or fid not in available:
            return False
        roles[fid] = role
        item = {
            "source": "auto" if source != "manual_seed" else "manual",
            "category": category, "reason_code": reason,
            "parent": floor_seed,
        }
        if extra:
            item.update(extra)
        basis[fid] = item
        face_details[str(fid)] = {
            "action": "include", "role": role, "category": category,
            "reason_code": reason, **(extra or {}),
        }
        return True

    sidewall_faces = []
    for sign, items in side_infos.items():
        for item in items:
            nb = item["face"]
            sidewall_faces.append(nb)
            add_face(nb, "wall", "vent_sidewall", "VENT_SIDEWALL", {
                "side": "positive" if sign > 0 else "negative",
                "height": round(item["height"], 3),
                "strip_ratio": round(item["strip_ratio"], 3),
                "support_face": item["support_face"],
            })
    end_wall_added = []
    for nb in sorted(endwall_faces):
        info = wall_infos[nb]
        is_primary = info["far"]["face"] in primary_faces
        code = "VENT_PRIMARY_TRANSITION_WALL" if is_primary else "VENT_ENDWALL"
        extra = {
            "height": round(info["height"], 3),
            "outer_face": info["far"]["face"],
            "edge_share": round(info["far"]["length"] / max(W_pca, 1e-9), 3),
        }
        if add_face(nb, "wall", "vent_endwall", code, extra):
            end_wall_added.append(nb)
    open_added = []
    for nb in sorted(open_boundary_faces):
        info = wall_infos[nb]
        extra = {
            "height": round(info["height"], 3),
            "outer_face": info["far"]["face"],
        }
        if add_face(nb, "wall", "vent_open_boundary",
                    "VENT_OPEN_BOUNDARY_SPLIT", extra):
            open_added.append(nb)

    # 与槽体相邻、尺寸/折角兼容的倒角保留多标签能力
    bevels = cfg.get("bevel_angle_deg") or params.get("features", {}).get(
        "避空面", {}).get("bevel_angle_deg", [28, 62])
    chamfer_added = []
    core = set(roles)
    for fid in sorted({nb for f in list(core) for nb in model.neighbors(f)}):
        if fid in roles or fid not in available:
            continue
        if fid in records or fid in primary_faces:
            continue
        face = model.faces[fid]
        if face.outer_wall or fid in labels or fid in removed:
            continue
        if any(fid in group["side_walls"] for group in primary_groups.values()):
            continue
        if _bevel_compatible(model, fid, depth_mean, cfg, bevels):
            if add_face(fid, "chamfer", "vent_chamfer",
                        "VENT_COMPATIBLE_CHAMFER"):
                chamfer_added.append(fid)

    # 逐面排除原因：槽底边界上未被纳入的面
    stop_faces = {}
    for nb, rec in records.items():
        if nb in roles or nb in side_faces:
            continue
        reasons = []
        if nb in primary_faces:
            if rec["label"] in ("排气口", "平面排气口", "曲面排气口"):
                reasons.append("CONFIRMED_VENT_BARRIER")
            else:
                reasons.append("PRIMARY_VENT_FLOOR")
        elif any(nb == w for group in primary_groups.values()
                 for w in group["side_walls"]):
            reasons.append("PRIMARY_VENT_SIDEWALL")
        elif rec.get("label") is not None and not rec["known"]:
            reasons.append(f"LABELED:{rec['label']}")
        elif rec["face"] in support_faces:
            reasons.append("SUPPORT_FACE")
        elif rec["face"] in {group["face"] for group in primary_groups.values()}:
            reasons.append("PRIMARY_VENT_FLOOR")
        elif rec.get("reject"):
            reasons.extend(rec["reject"])
        elif rec["known"] or rec["label"] == "避空面":
            reasons.append("EXISTING_CLEARANCE")
        elif model.faces[rec["face"]].outer_wall:
            reasons.append("OUTER_WALL")
        else:
            reasons.append("CLEARANCE_BOUNDARY")
        reason = reasons[0]
        stop_faces[str(nb)] = {
            "action": "stop", "reason_code": reason,
            "reasons": reasons,
            "edge_length": round(rec["length"], 3),
            "bend_deg": round(rec["bend_deg"], 1),
        }
        face_details.setdefault(str(nb), {
            "action": "stop", "reason_code": reason,
        })
    # 一级浅台及小侧壁、外侧停止面：明确记录排除原因，避免扩展到一级排气口
    for group in primary_groups.values():
        shallow_face = group["face"]
        barrier_reason = ("CONFIRMED_VENT_BARRIER"
                          if labels.get(shallow_face) in ("排气口", "平面排气口", "曲面排气口")
                          else "PRIMARY_VENT_FLOOR")
        stop_faces.setdefault(str(shallow_face), {
            "action": "stop", "reason_code": barrier_reason,
        })
        face_details.setdefault(str(shallow_face), {
            "action": "stop", "reason_code": barrier_reason,
        })
        for sw in group["side_walls"]:
            stop_faces.setdefault(str(sw), {
                "action": "stop", "reason_code": "PRIMARY_VENT_SIDEWALL",
            })
            face_details.setdefault(str(sw), {
                "action": "stop", "reason_code": "PRIMARY_VENT_SIDEWALL",
            })
        for support in group["support_faces"]:
            stop_faces.setdefault(str(support), {
                "action": "stop", "reason_code": "SUPPORT_FACE",
            })
    for nb in endwall_faces:
        far_id = wall_infos[nb]["far"]["face"]
        if far_id in roles or far_id in primary_faces:
            continue
        stop_faces.setdefault(str(far_id), {
            "action": "stop", "reason_code": "OUTER_BOUNDARY_STOP",
        })

    primary_evidence = None
    if primary_groups:
        all_faces = sorted(primary_groups)
        all_transition = sorted({w for group in primary_groups.values()
                                 for w in group["transition_walls"]})
        all_shallow_walls = sorted({w for group in primary_groups.values()
                                    for w in group["side_walls"]})
        all_supports = sorted({s for group in primary_groups.values()
                               for s in group["support_faces"]})
        primary_evidence = {
            "faces": all_faces,
            "transition_faces": all_transition,
            "side_walls": all_shallow_walls,
            "support_faces": all_supports,
            "depth": round(float(np.median([group["depth"] for group in
                                            primary_groups.values()])), 4),
            "depth_ratio": round(float(np.median([group["depth_ratio"] for group in
                                                  primary_groups.values()])), 4),
            "width_ratio": round(float(np.median([group["width_ratio"] for group in
                                                  primary_groups.values()])), 4),
            "location": "closed_end",
            "profiles": list(primary_groups.values()),
            "confirmed_barrier": any(labels.get(fid) in ("排气口", "平面排气口", "曲面排气口")
                                     for fid in all_faces),
        }
    else:
        # 没有更浅浅台时也记录封闭端事实，便于后续排气识别联动
        primary_evidence = None

    evidence = {
        "source": source,
        "floor_faces": sorted(floor_faces),
        "seed": int(floor_seed),
        "requested_seed": int(seed),
        "sidewall_faces": sorted(set(sidewall_faces)),
        "end_wall_faces": sorted(set(end_wall_added)),
        "open_boundary_faces": sorted(set(open_added)),
        "chamfer_faces": sorted(set(chamfer_added)),
        "support_faces": support_faces,
        "open_contact_faces": sorted(set(contact_faces)),
        "open_contact_length": round(float(contact_length), 3),
        "parent_region_seeds": sorted(parent_seeds),
        "basis": {
            "A": [round(float(x), 6) for x in A],
            "B": [round(float(x), 6) for x in B],
            "D": [round(float(x), 6) for x in D],
            "frame_source": "support_normals+floor_boundary",
            "origin": [round(float(x), 6) for x in C],
        },
        "sections": sections,
        "length": round(L, 3),
        "width": round(width_mean, 3),
        "depth": round(depth_mean, 3),
        "depth_width_ratio": round(depth_width, 4),
        "length_width_ratio": round(length_width, 4),
        "width_cv": round(width_cv, 4),
        "depth_cv": round(depth_cv, 4),
        "side_balance": round(side_balance, 4),
        "side_coverage": {("positive" if k > 0 else "negative"): round(v, 3)
                          for k, v in side_coverage.items()},
        "section_valid_ratio": round(valid_ratio, 3),
        "primary_vent": primary_evidence,
        "faces": face_details,
        "stop_faces": stop_faces,
    }
    result = {
        "seed": int(floor_seed),
        "floor_faces": sorted(floor_faces),
        "roles": roles,
        "basis": basis,
        "evidence": evidence,
    }
    diagnostic.update({
        "reason_code": "ACCEPTED",
        "width": round(width_mean, 3),
        "depth": round(depth_mean, 3),
        "depth_width_ratio": round(depth_width, 4),
        "primary_faces": sorted(primary_faces),
        "included_faces": sorted(roles),
        "stop_faces": {k: v["reason_code"] for k, v in stop_faces.items()},
    })
    return result, diagnostic


def short_vent(model, params, seed, known, owners, available, labels, removed):
    """短槽长宽接近时，用开口边定宽，要求成对侧壁、共指浅台的端壁及独立浅壁。"""
    cfg = vent_config(params)
    f = model.faces[seed]
    near = set(model.neighbors(seed))
    contacts = near & known
    if not contacts or f.outer_wall or seed not in available:
        return
    mouth = max(contacts, key=lambda n: model.edge(seed, n).length)
    edge, pts = _edge_points(model, seed, mouth)
    width = edge.length
    if (pts is None or len(pts) < 2 or width <= 0 or
            _parallel_dot(f.normal, model.faces[mouth].normal) < cfg["support_normal_dot"] or
            not cfg["short_floor_fill_min"] <= f.area / width**2 <= cfg["floor_min_aspect"]):
        return
    across = unit(pts[-1] - pts[0])
    if np.linalg.norm(across) < .5:
        return
    by_target, sides = {}, {}
    for i in near & available:
        if i in known or i in labels or i in removed:
            continue
        link, inner = _edge_points(model, seed, i)
        lo, hi = cfg["contact_angle_deg"]
        if inner is None or not lo <= link.bend_deg <= hi:
            continue
        if model.faces[i].area > cfg["wall_width_ratio_max"] * width * link.length:
            continue
        far = _far_parallel(model, i, {seed}, f.normal, cfg["support_normal_dot"])
        if far is None:
            continue
        target = far["face"]
        if target == mouth:
            if abs(model.faces[i].normal @ across) >= cfg["side_direction_ratio"]:
                sides[np.sign((model.faces[i].centroid - f.centroid) @ across)] = i
        elif target in available and target not in labels and target not in removed:
            height = _signed_height(inner, far["points"], unit(f.normal))
            by_target.setdefault(target, []).append((i, height, link.length))
    if not {-1, 1} <= sides.keys():
        return
    for target, entries in by_target.items():
        if len(entries) < 2 or sum(n for _, _, n in entries) < width:
            continue
        drop = float(np.median([h for _, h, _ in entries]))
        shallow = _shallow_depth(model, target, {seed}, near, {"A": across},
                                 unit(f.normal), cfg, labels, removed)
        if not shallow or len(shallow["side_walls"]) < 2 or drop <= 0:
            continue
        depth = drop + shallow["depth"]
        lo, hi = cfg["depth_width_ratio_range"]
        wlo, whi = cfg["shallow_width_ratio"]
        ratio = _shallow_width(model.faces[target], across) / width
        if (not lo <= depth / width <= hi or not wlo <= ratio <= whi or
                shallow["depth"] > depth * cfg["shallow_depth_ratio_max"]):
            continue
        ends = sorted(i for i, _, _ in entries)
        walls = sorted(sides.values())
        roles = {seed: "body", **dict.fromkeys(walls + ends, "wall")}
        profile = dict(shallow, face=target, transition_walls=ends, width_ratio=ratio,
                       depth_ratio=shallow["depth"]/depth)
        primary = dict(shallow, faces=[target], transition_faces=ends, profiles=[profile],
                       width_ratio=ratio, depth_ratio=profile["depth_ratio"])
        stops = {str(i): {"reason_code":"PRIMARY_VENT_SIDEWALL"} for i in shallow["side_walls"]}
        stops[str(target)] = {"reason_code":"PRIMARY_VENT_FLOOR"}
        evidence = dict(source="short_mouth", seed=seed, floor_faces=[seed],
                        sidewall_faces=walls, end_wall_faces=ends, open_contact_faces=[mouth],
                        parent_region_seeds=sorted(owners.get(mouth, ())), primary_vent=primary,
                        depth=depth, width=width, length=f.area/width, depth_width_ratio=depth/width,
                        length_width_ratio=f.area/width**2, stop_faces=stops)
        basis = {i: dict(source="auto", reason_code="SHORT_VENT", region_seed=seed) for i in roles}
        return dict(seed=seed, floor_faces=[seed], roles=roles, basis=basis, evidence=evidence)

def primary_candidates(model, evidence, selected, labels, params):
    """只沿仍在选区内的二级槽底和端壁找一级浅台，不穿越到支承平台。"""
    selected = set(selected)
    occupied = set(labels) | selected
    cfg = vent_config(params)
    result = []
    for region in evidence.values():
        primary = region.get("primary_vent") or {}
        floors = selected.intersection(region["floor_faces"])
        if not floors:
            continue
        for profile in primary.get("profiles", ()):
            seed = int(profile["face"])
            if seed in occupied or model.faces[seed].outer_wall:
                continue
            ends = [i for i in profile["transition_walls"] if i in selected
                    and seed in model.neighbors(i) and floors.intersection(model.neighbors(i))]
            if not ends:
                continue
            depth = float(profile["depth"])
            axis = unit(model.faces[seed].normal)
            # 按浅台法向量侧壁高度，排除深槽的端壁和倾斜分型面。
            max_drop = depth * cfg["wall_height_depth_ratio"][1] + params["geometry"]["shell_distance_tol"]
            walls = []
            for i in profile["side_walls"]:
                if i in occupied or i not in model.neighbors(seed) or model.faces[i].outer_wall:
                    continue
                pts = points_of(model.faces[i])
                if len(pts) and np.ptp(pts @ axis) <= max_drop:
                    walls.append(i)
            if not walls:
                continue
            result.append(dict(feature_type="排气口", seed_face=seed, source_clearance=region["seed"],
                               transition_faces=ends, vent_faces=[seed, *walls], depth=round(depth, 5),
                               width=round(float(region["width"] * profile["width_ratio"]), 3),
                               confidence="high", reason=f"二级避空槽端部浅台，实测深度 {depth:.4f} mm"))
            occupied.update([seed, *walls])
    return result


def vent_profile_similarity(ref: dict, candidate: dict, cfg: dict) -> bool:
    """按无量纲截面/相对深度/宽长形状/邻接结构比较两条槽。"""
    sim = cfg.get("similarity") or {}

    def ratio(a, b):
        a, b = float(a), float(b)
        if a <= 0.0 or b <= 0.0:
            return float("inf")
        return max(a, b) / min(a, b)

    if ratio(ref.get("width"), candidate.get("width")) > float(sim["width_ratio"]):
        return False
    if ratio(ref.get("depth_width_ratio"), candidate.get("depth_width_ratio")) > float(
            sim["depth_width_ratio"]):
        return False
    if ratio(ref.get("length_width_ratio"), candidate.get("length_width_ratio")) > float(
            sim["length_width_ratio"]):
        return False
    shape_tol = float(sim["shape_abs_tol"])
    if abs(float(ref.get("width_cv", 0.0)) - float(candidate.get("width_cv", 0.0))) > shape_tol:
        return False
    if abs(float(ref.get("depth_cv", 0.0)) - float(candidate.get("depth_cv", 0.0))) > shape_tol:
        return False
    if abs(float(ref.get("side_balance", 0.0)) - float(candidate.get("side_balance", 0.0))) > shape_tol:
        return False
    # 邻接关系：比较端部结构（浅台/封闭端）与开口边数量；孤立槽也可与
    # 已关联外围带的同类槽匹配，因此不因缺少已识别区域接触而排除。
    ref_primary = ref.get("primary_vent") is not None
    cand_primary = candidate.get("primary_vent") is not None
    if ref_primary != cand_primary:
        return False
    return True
