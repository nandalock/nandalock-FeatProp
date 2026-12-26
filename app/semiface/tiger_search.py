"""虎口种子搜索。按局部结构评分，限量试扩散，并独立识别同规格镜像对。"""
from __future__ import annotations

import copy
import math

import numpy as np

from .insert_pocket import competes_with_tiger
from .features import TigerRule, is_transition, wall_angle_to_horizontal
from .geometry import Model
from .tiger_cap import cap_member, complete_cap, connected_seeds
from .grow import grow
from .measure import measure, quality_gate


class _LabelView:
    def __init__(self, labels):
        self.labels = labels


def _cap_faces(m: Model, params: dict, labels: dict, text_faces: set[int],
                min_area: float = 0.0, max_area: float | None = None) -> list[int]:
    """台顶拆片只在组合后做尺寸评分。"""
    hp = params["features"]["虎口"]
    allow_hole = bool(hp.get("allow_hole_support_seed", True))
    large = float(hp.get("large_flat_area_ratio", 0.08)) * m.total_area
    floor = max(float(min_area), float(hp.get("seed_search_min_area", 0.5)))
    return sorted(
        f.id for f in m.faces.values()
        if cap_member(f, hp)
        and f.id not in text_faces
        and labels.get(f.id) is None
        and (allow_hole or f.id not in m.hole_support_faces)
        and f.area >= floor
        and f.area <= large
        and (max_area is None or f.area <= max_area)
    )


def _has_hole(m: Model, seed: int) -> bool:
    if seed in m.hole_support_faces:
        return True
    return any(seed in opening.support_faces for opening in m.hole_openings)


def _local_structure(m: Model, seed: int, params: dict, female: bool | None, ctx: dict) -> dict:
    """Inspect the seed and one transition layer; merge fragmented walls."""
    rule = TigerRule(params)
    direct: list[int] = []
    transitions: list[int] = []
    for neighbor in (() if "cap_walls" in ctx else m.neighbors(seed)):
        face = m.faces[neighbor]
        if face.outer_wall:
            continue
        if rule.wall_ok(face):
            direct.append(neighbor)
            continue
        kind = rule._bottom_transition_kind(m, face)
        if kind or is_transition(m, face, params) or face.fillet:
            transitions.append(neighbor)

    behind: list[int] = []
    for transition in transitions:
        for neighbor in m.neighbors(transition):
            if neighbor == seed or neighbor in direct or neighbor in transitions:
                continue
            face = m.faces[neighbor]
            if face.outer_wall:
                continue
            if rule.wall_ok(face) and neighbor not in behind:
                behind.append(neighbor)

    if "cap_walls" in ctx:
        behind = sorted(ctx["cap_walls"])
        transitions = sorted(ctx["cap_bridges"])
    walls = sorted(set(direct + behind))
    groups: dict[str, list[int]] = {}
    for wall in walls:
        direction = rule._wall_direction(m, m.faces[wall], ctx)
        if direction is not None:
            groups.setdefault(direction, []).append(wall)
    angles = [wall_angle_to_horizontal(m.faces[wall]) for wall in walls]
    angle = float(np.median(angles)) if angles else None
    draft = (90.0 - angle) if angle is not None else None
    included = sorted(set(walls + transitions))
    if female is None:
        height = 0.0
        base_z = m.faces[seed].zmax
    elif female:
        base_z = (max(m.faces[f].zmax for f in included)
                  if included else m.faces[seed].zmax)
        height = base_z - ctx["top_z"]
    else:
        base_z = (min(m.faces[f].zmin for f in included)
                  if included else m.faces[seed].zmin)
        height = ctx["top_z"] - base_z
    return {
        "direct_walls": sorted(direct),
        "transitions": sorted(transitions),
        "behind_transitions": sorted(behind),
        "walls": walls,
        "wall_groups": {key: sorted(value) for key, value in groups.items()},
        "directions": sorted(groups),
        "wall_count": len(groups),
        "wall_face_count": len(walls),
        "wall_angle": angle,
        "draft_angle": draft,
        "base_z": base_z,
        "height": max(0.0, height),
        "vertical_walls": [f for f in walls
                           if m.faces[f].slope_class == "垂直面"],
        "chamfers": [f for f in transitions
                     if TigerRule(params)._bottom_transition_kind(m, m.faces[f]) == "chamfer"],
        "fillets": [f for f in transitions
                    if TigerRule(params)._bottom_transition_kind(m, m.faces[f]) == "fillet"
                    or m.faces[f].fillet],
    }


def _feature(m, picked, params, view):
    tops, ctx = TigerRule(params).normalize(m, picked, view)
    seed = tops[0]
    female = ctx["female"]
    structure = _local_structure(m, seed, params, female, ctx)
    low = np.min([m.faces[i].bbox_min for i in tops], axis=0)
    high = np.max([m.faces[i].bbox_max for i in tops], axis=0)
    span = high - low
    lo = np.asarray(m.bbox_min, dtype=float)
    hi = np.asarray(m.bbox_max, dtype=float)
    edge_distance = min(
        float(low[0] - lo[0]), float(hi[0] - high[0]),
        float(low[1] - lo[1]), float(hi[1] - high[1]))
    return {
        **structure,
        "face": seed, "seed_faces": tops,
        "wall_components": len(connected_seeds(m, structure["walls"])),
        "relief": float(span[2]) / max(float(max(span[:2])), params["geometry"]["shell_distance_tol"]),
        "female": female,
        "area": sum(float(m.faces[i].area) for i in tops),
        "center": ctx["top_center"],
        "bbox_min": low, "bbox_max": high,
        "length": float(max(span[:2])),
        "width": float(min(span[:2])),
        "base_z": ctx["top_z"],
        "support_z": float(structure["base_z"]),
        "height": float(structure["height"]),
        "wall_count": structure["wall_count"],
        "wall_face_count": structure["wall_face_count"],
        "wall_directions": structure["directions"],
        "wall_angle": structure["wall_angle"],
        "draft_angle": structure["draft_angle"],
        "has_hole": any(_has_hole(m, i) for i in tops),
        "distance_to_outer": edge_distance,
    }


def _ratio(a: float, b: float) -> float:
    if a <= 0 or b <= 0:
        return 0.0
    return min(float(a), float(b)) / max(float(a), float(b))


def _exp_similarity(a: float, b: float, tolerance: float) -> float:
    if tolerance <= 0:
        return 1.0 if abs(a - b) <= 1e-9 else 0.0
    return math.exp(-abs(float(a) - float(b)) / float(tolerance))


def _flip_direction(direction: str, mode: str) -> str:
    if mode in ("mirror_x", "rot180") and direction.endswith("X"):
        return {"+X": "-X", "-X": "+X"}.get(direction, direction)
    if mode in ("mirror_y", "rot180") and direction.endswith("Y"):
        return {"+Y": "-Y", "-Y": "+Y"}.get(direction, direction)
    return direction


def _direction_overlap(ref_dirs: list[str], cand_dirs: list[str]) -> float:
    ref = set(ref_dirs)
    cand = set(cand_dirs)
    if not ref or not cand:
        return 0.0
    best = 0.0
    for mode in ("identity", "mirror_x", "mirror_y", "rot180"):
        transformed = {_flip_direction(direction, mode) for direction in cand}
        union = ref | transformed
        if union:
            best = max(best, len(ref & transformed) / len(union))
    return best


def _wall_similarity(ref: dict, cand: dict) -> float:
    # 保留方向和数量原有的 2:1 比例。角度只在拔模角项计一次。
    directions = _direction_overlap(ref["wall_directions"], cand["wall_directions"])
    count = _ratio(ref["wall_count"], cand["wall_count"])
    score = (2 * directions + count) / 3
    if len(ref.get("seed_faces", ())) > 1 or len(cand.get("seed_faces", ())) > 1:
        coherence = _ratio(ref["wall_components"], cand["wall_components"])
        relief = _ratio(ref["relief"], cand["relief"]) if max(ref["relief"], cand["relief"]) > 0 else 1.
        score *= (coherence + relief) / 2
    return score


def _size_confidence(ref: dict, cand: dict, cfg: dict) -> float:
    """按原始参考面的尺度折算，配对仅影响结构分。"""
    # 面积比开方后与长、宽、高同为线性比例。缺失的尺寸不作为零分项。
    ratios = []
    for key in ("area", "length", "width", "height"):
        if ref[key] > 0 and cand[key] > 0:
            ratio = _ratio(ref[key], cand[key])
            ratios.append(math.sqrt(ratio) if key == "area" else ratio)
    if not ratios:
        return 0.0
    exponent = max(0.0, float(cfg["size_confidence_exponent"]))
    return (sum(ratios) / len(ratios)) ** exponent


def _symmetry_score(center, predictions: list[dict], hp: dict) -> float:
    sym = hp.get("seed_scoring", {}).get("symmetry", {})
    if not sym.get("enabled", True) or not predictions:
        return 0.0
    pos_tol = float(sym.get("position_tolerance", 3.0))
    radius = float(sym.get("search_radius", 30.0))
    distance = min(
        math.hypot(float(center[0]) - item["x"], float(center[1]) - item["y"])
        for item in predictions)
    if distance <= pos_tol:
        return 1.0
    if distance >= radius:
        return 0.0
    return 1.0 - (distance - pos_tol) / max(1e-9, radius - pos_tol)


def _draft_similarity(ref: dict, cand: dict, params: dict) -> float | None:
    if ref["draft_angle"] is None or cand["draft_angle"] is None:
        return None
    hp = params["features"]["虎口"]
    tolerance = float(hp.get("seed_scoring", {}).get("draft_tolerance_deg", 5.0))
    return max(0.0, 1.0 - abs(float(ref["draft_angle"]) - float(cand["draft_angle"])) / tolerance)


def _score(ref: dict, cand: dict, params: dict, predictions: list[dict],
           hp: dict | None = None) -> tuple[float, dict, list[str]]:
    hp = hp or params["features"]["虎口"]
    scoring = hp.get("seed_scoring", {})
    weights = scoring.get("weights", {})
    height_tol = float(scoring.get("height_tolerance", 2.0))
    edge_tol = float(scoring.get("edge_distance_tolerance", 20.0))
    lock_edge = float(hp.get("lock_edge_dist", 50.0))

    area_ratio = _ratio(ref["area"], cand["area"])
    aspect_ref = _ratio(ref["length"], ref["width"])
    aspect_cand = _ratio(cand["length"], cand["width"])
    outline = 0.7 * area_ratio + 0.3 * _ratio(aspect_ref, aspect_cand)
    edge_similarity = max(0.0, 1.0 - abs(
        float(ref["distance_to_outer"]) - float(cand["distance_to_outer"])) / edge_tol)
    if cand["distance_to_outer"] > lock_edge:
        edge_similarity *= 0.3

    sims = {
        "wall_structure": _wall_similarity(ref, cand),
        "gender": 1.0 if ref["female"] is not None and cand["female"] == ref["female"] else 0.0,
        "symmetry": _symmetry_score(cand["center"], predictions, hp),
        "height": (_exp_similarity(ref["height"], cand["height"], height_tol)
                   if cand["height"] > 0 else 0.0),
        "outline": outline,
        "draft_angle": _draft_similarity(ref, cand, params),
        "edge_position": edge_similarity,
    }
    available = [key for key in weights if key != "base_z" and sims.get(key) is not None]
    total_weight = sum(float(weights[key]) for key in available)
    details: dict[str, float] = {"base_z": 0.0}
    if total_weight <= 0:
        return 0.0, details, []
    scale = 100.0 / total_weight
    for key in available:
        details[key] = round(float(weights[key]) * (sims[key] or 0.0) * scale, 1)
    score = round(sum(details.values()), 1)

    reasons: list[str] = []
    if sims["wall_structure"] >= 0.75:
        reasons.append("侧壁结构一致")
    elif cand["wall_count"] == 0:
        reasons.append("无有效侧壁")
    else:
        reasons.append(f"侧壁结构差异（方向 {cand['wall_directions']}）")
    if sims["gender"] >= 1.0:
        reasons.append("凹凸类型一致")
    else:
        reasons.append("凹凸类型不一致")
    if sims["symmetry"] >= 0.8:
        reasons.append("对称位置匹配")
    if sims["height"] >= 0.8:
        reasons.append("特征高度接近")
    if area_ratio < 0.5:
        reasons.append(f"面积差异大（{area_ratio:.0%}）")
    if cand["has_hole"]:
        reasons.append("底面存在孔")
    return score, details, reasons


def _validate(cand: dict, params: dict) -> tuple[bool, str]:
    hp = params["features"]["虎口"]
    if cand["female"] is None:
        return False, "无法判定凸凹类型"
    if cand["has_hole"] and not bool(hp.get("allow_hole_support_seed", True)):
        return False, "孔支撑面未允许作为种子"
    if cand["wall_count"] < 2:
        return False, f"有效侧壁方向不足（{cand['wall_count']}）"
    if cand["height"] <= 0:
        return False, "特征高度为 0"
    return True, ""


def _predictions(ref: dict, high: list[dict], params: dict, center_xy,
                 bounds=None) -> list[dict]:
    hp = params["features"]["虎口"]
    sym = hp.get("seed_scoring", {}).get("symmetry", {})
    if not sym.get("enabled", True):
        return []
    cx, cy = float(center_xy[0]), float(center_xy[1])
    points: list[dict] = []

    def add(kind: str, x: float, y: float, source: int) -> None:
        if bounds is not None:
            lo, hi = bounds
            margin = 2.0 * max(ref["length"], ref["width"])
            if not (lo[0] - margin <= x <= hi[0] + margin and
                    lo[1] - margin <= y <= hi[1] + margin):
                return
        if any(abs(x - item["x"]) <= 1e-6 and abs(y - item["y"]) <= 1e-6
               for item in points):
            return
        points.append({"kind": kind, "x": float(x), "y": float(y),
                       "source_face": source})

    for item in [ref] + high:
        x, y = float(item["center"][0]), float(item["center"][1])
        if sym.get("mirror_x", True):
            add("mirror_x", 2 * cx - x, y, item["face"])
        if sym.get("mirror_y", True):
            add("mirror_y", x, 2 * cy - y, item["face"])
        if sym.get("rotation_180", True):
            add("rotation_180", 2 * cx - x, 2 * cy - y, item["face"])
    if sym.get("rectangle_completion", True):
        # 镜像和旋转适用全部已通过的候选，组合补点只取最靠前的几处。
        centers = [ref] + high[:int(sym.get("rectangle_max_peers", 4))]
        for i in range(len(centers)):
            for j in range(i + 1, len(centers)):
                for k in range(j + 1, len(centers)):
                    a, b, c = centers[i], centers[j], centers[k]
                    ax, ay = float(a["center"][0]), float(a["center"][1])
                    bx, by = float(b["center"][0]), float(b["center"][1])
                    dx, dy = float(c["center"][0]), float(c["center"][1])
                    add("rectangle", ax + bx - dx, ay + by - dy, a["face"])
                    add("rectangle", ax + dx - bx, ay + dy - by, a["face"])
                    add("rectangle", bx + dx - ax, by + dy - ay, a["face"])
    return points


def _probe(m, feature, params, view):
    """复用正式扩散的结构测量，只持有本次搜索的局部结果。"""
    rule = TigerRule(params)
    seed = feature["seed_faces"]
    try:
        start, ctx = rule.normalize(m, seed, view)
        result = grow(m, rule, start, ctx, view.labels, rule.passable)
        faces = result.faces()
        attrs = measure(m, "虎口", result, faces, params)
        errors = quality_gate(m, "虎口", attrs)
    except ValueError as exc:
        return {"errors": [str(exc)]}
    height = attrs.get("height") or 0.0
    if height <= 0:
        errors.append("试扩散未测得有效高度")
    return {"errors": errors, "height": height, "faces": faces,
            "wall_directions": attrs.get("wall_directions", []),
            "wall_count": attrs.get("wall_count", 0)}


def _pair_matches(verified, probes, params, hp, center_xy):
    """在有限的合格候选内找独立镜像对。每个面只使用一组配对证据。"""
    cfg = hp["seed_scoring"]
    sym = cfg.get("symmetry", {})
    if not sym.get("enabled", True):
        return {}
    min_ratio = float(cfg["pair_min_ratio"])
    pairs = []
    for i, a in enumerate(verified):
        targets = _predictions(a, [], params, center_xy)
        if not targets:
            continue
        for b in verified[i + 1:]:
            x, y = a["face"], b["face"]
            pa, pb = probes[x], probes[y]
            if a["female"] != b["female"] or not set(pa["faces"]).isdisjoint(pb["faces"]):
                continue
            similarity = min(_ratio(a[k], b[k]) for k in ("area", "length", "width"))
            similarity = min(similarity, _ratio(pa["height"], pb["height"]))
            directions = _direction_overlap(pa["wall_directions"], pb["wall_directions"])
            if (similarity < min_ratio
                    or min(directions, _wall_similarity(a, b)) < cfg["pair_min_wall_similarity"]):
                continue
            # 只能使用这一对自身预测的位置，且两者不能位于同一侧的相邻小面。
            diag = min(math.hypot(f["length"], f["width"]) for f in (a, b))
            tol = max(float(sym["position_tolerance"]), diag * float(cfg["pair_position_ratio"]))
            distances = [math.hypot(b["center"][0] - p["x"], b["center"][1] - p["y"])
                         for p in targets
                         if math.hypot(a["center"][0] - p["x"], a["center"][1] - p["y"]) > tol]
            if not distances or min(distances) > tol:
                continue
            pairs.append((min(distances) / max(tol, 1e-9), -similarity, x, y))
    matches = {}
    for _, _, x, y in sorted(pairs):
        if x not in matches and y not in matches:
            matches[x], matches[y] = y, x
    return matches


def _candidate_record(feature: dict, score: float, details: dict,
                      reasons: list[str], confidence: str, source: str) -> dict:
    attributes = {
        "face_count": len(feature["seed_faces"]),
        "area": round(float(feature["area"]), 4),
        "wall_count": feature["wall_count"],
        "wall_face_count": feature["wall_face_count"],
        "wall_directions": feature["wall_directions"],
        "wall_angle": round(float(feature["wall_angle"]), 3) if feature["wall_angle"] is not None else None,
        "draft_angle": round(float(feature["draft_angle"]), 3) if feature["draft_angle"] is not None else None,
        "height": round(float(feature["height"]), 3),
        "base_z": round(float(feature["base_z"]), 3),
        "support_z": round(float(feature["support_z"]), 3),
        "has_hole": bool(feature["has_hole"]),
        "vertical_wall_faces": feature["vertical_walls"],
        "bottom_chamfer_faces": feature["chamfers"],
        "bottom_fillet_faces": feature["fillets"],
    }
    return {
        "face": feature["face"],
        "seed_faces": feature["seed_faces"],
        "faces": feature["seed_faces"],
        "female": feature["female"],
        "score": score,
        "confidence": confidence,
        "source": source,
        "has_hole": bool(feature["has_hole"]),
        "score_details": details,
        "reasons": reasons,
        "wall_count": feature["wall_count"],
        "wall_face_count": feature["wall_face_count"],
        "wall_directions": feature["wall_directions"],
        "wall_direction_count": len(feature["wall_directions"]),
        "vertical_wall_faces": feature["vertical_walls"],
        "bottom_chamfer_faces": feature["chamfers"],
        "bottom_fillet_faces": feature["fillets"],
        "attributes": attributes,
        "feature": {
            "area": round(float(feature["area"]), 4),
            "center": [round(float(v), 4) for v in feature["center"]],
            "base_z": round(float(feature["base_z"]), 4),
            "support_z": round(float(feature["support_z"]), 4),
            "height": round(float(feature["height"]), 4),
            "wall_count": feature["wall_count"],
            "wall_directions": feature["wall_directions"],
            "wall_angle": round(float(feature["wall_angle"]), 3) if feature["wall_angle"] is not None else None,
            "draft_angle": round(float(feature["draft_angle"]), 3) if feature["draft_angle"] is not None else None,
            "has_hole": bool(feature["has_hole"]),
            "distance_to_outer": round(float(feature["distance_to_outer"]), 4),
            "length": round(float(feature["length"]), 4),
            "width": round(float(feature["width"]), 4),
        },
        "gate_errors": [],
    }


def find_tiger_seeds(m: Model, seed_face: int, params: dict,
                     labels=None, text_groups=None, seed_faces=()) -> dict:
    """选区按共边分组。每组独立找同类，按整个台面合并重复命中。"""
    picked = connected_seeds(m, [seed_face, *seed_faces])
    results = [_search(m, group, params, labels or {}, text_groups) for group in picked]
    result = results[0]
    refs = [r["reference"]["seed_faces"] for r in results]
    taken = {i for group in refs for i in group}
    merged = {}
    for key in ("candidates", "pending", "skipped"):
        items = sorted((item for r in results for item in r[key]),
                       key=lambda item: (-item["score"], item["face"]))
        merged[key] = []
        for item in items:
            members = item.get("seed_faces", [item["face"]])
            if taken.isdisjoint(members):
                merged[key].append(item)
                taken.update(members)
    result.update(merged)
    result["selected_groups"] = picked
    result["seed_groups"] = refs + [item["seed_faces"] for item in result["candidates"]]
    counts = result["counts"]
    counts["high"] = result["count"] = len(result["candidates"])
    counts["review"] = result["pending_count"] = len(result["pending"])
    counts["rejected"] = result["rejected_count"] = len(result["skipped"])
    counts["symmetry"] = sum("symmetry" in item["source"] for item in result["candidates"] + result["pending"])
    return result


def _search(m, picked, params, labels, text_groups):
    text_faces = {f for group in (text_groups or ()) for f in group}
    view = _LabelView(labels)
    seed_face = picked[0]
    hp = copy.deepcopy(params["features"]["虎口"])
    ref = _feature(m, picked, params, view)
    if ref["female"] is None:
        raise ValueError("虎口参考面局部无法判型")
    if ref["wall_count"] < 2:
        raise ValueError("虎口参考面局部侧壁不足，无法作为参考")

    lo = np.asarray(m.bbox_min, dtype=float)
    hi = np.asarray(m.bbox_max, dtype=float)
    center_xy = ((lo[:2] + hi[:2]) / 2.0)
    sym = hp.get("seed_scoring", {}).get("symmetry", {})
    ref_diag = math.hypot(ref["length"], ref["width"])
    sym["search_radius"] = float(sym.get("search_radius_ratio", 1.5)) * max(1.0, ref_diag)

    max_area = ref["area"] * hp["seed_max_area_ratio"]
    faces = _cap_faces(m, params, labels, text_faces, 0.0, max_area)
    features = {}
    predictions = _predictions(ref, [], params, center_xy, (lo, hi))
    seen = set(ref["seed_faces"])
    for face in faces:
        if face in seen:
            continue
        members = complete_cap(m, [face], hp, labels)
        seen.update(members)
        if text_faces.intersection(members) or sum(m.faces[i].area for i in members) > max_area:
            continue
        # 平面优先作为兼容旧接口的代表面；评分、测量、试扩散使用完整组合。
        members.sort(key=lambda i: (m.faces[i].slope_class != "平坦面", -m.faces[i].area, i))
        try:
            features[members[0]] = _feature(m, members, params, view)
        except ValueError:
            continue

    cfg = hp["seed_scoring"]
    auto = float(cfg["auto_accept_score"])
    review = float(cfg["review_score"])
    min_area_ratio = float(cfg["min_auto_area_ratio"])
    rejected, provisional = [], []
    ranked = []
    size_factors = {}
    for face, feature in features.items():
        score, details, reasons = _score(ref, feature, params, predictions, hp)
        factor = size_factors[face] = _size_confidence(ref, feature, cfg)
        valid, why = _validate(feature, params)
        if not valid:
            rejected.append({"face": face, "score": round(score * factor, 1),
                             "raw_score": score, "size_confidence": round(factor, 6),
                             "score_details": details,
                             "reasons": reasons + [why]})
            continue
        ranked.append((score, face))
    ranked.sort(key=lambda item: (-item[0], item[1]))

    # 先廉价评分，再做有预算的局部试扩散。所有试算共用只读标签。
    probes = {}
    verified = []
    high = []
    for score, face in ranked:
        if score < review - cfg["probe_margin"] or len(probes) >= cfg["probe_limit"]:
            break
        feature = features[face]
        if feature["female"] != ref["female"] or feature["area"] < ref["area"] * min_area_ratio:
            continue
        probe = probes[face] = _probe(m, feature, params, view)
        if probe["errors"]:
            continue
        if competes_with_tiger(m, face, params, labels):
            probe["insert_review"] = True
            continue
        verified.append(feature)
        if round(score * size_factors[face], 1) >= auto:
            high.append(feature)

    matches = _pair_matches(verified, probes, params, hp, center_xy)
    predictions = _predictions(ref, high, params, center_xy, (lo, hi))
    for _, face in ranked:
        feature = features[face]
        # 自身的镜像点不能当作自己的佐证。
        targets = [p for p in predictions if p["source_face"] != face]
        score, details, reasons = _score(ref, feature, params, targets, hp)
        reference_score = score
        symmetry = _symmetry_score(feature["center"], targets, hp)
        source = "search+symmetry" if symmetry >= 0.8 else "search"
        partner = matches.get(face)
        probe = probes.get(face)
        if partner is not None:
            # 同规格的两处可以互为参考。配对分和原分取高，不叠加奖励分。
            peer = dict(features[partner], height=probes[partner]["height"])
            local = dict(feature, height=probe["height"])
            pair_targets = _predictions(peer, [], params, center_xy)
            paired, parts, evidence = _score(peer, local, params, pair_targets, hp)
            if paired > score:
                score, details, reasons = paired, parts, evidence
                source = "pair+symmetry"
            reasons.append(f"与面 {partner} 独立配对，原参考分 {reference_score}")
        # 最终只乘一次。两块相似的小碎面互相配对也不能绕过尺寸折算。
        factor = size_factors[face]
        raw_score = score
        score = round(raw_score * factor, 1)
        extra = {"reference_score": reference_score, "paired_face": partner, "probe": probe,
                 "raw_score": raw_score, "size_confidence": round(factor, 6)}
        if score < raw_score:
            reasons.append(f"结构分 {raw_score:.1f}，尺寸系数 {factor:.3f}，最终 {score:.1f} 分")
        if feature["female"] != ref["female"]:
            reasons.append("与参考虎口凹凸类型不同")
        elif feature["area"] < ref["area"] * min_area_ratio:
            reasons.append("相对参考面过小，不自动入队")
        elif probe is None:
            reasons.append("未进入本轮试扩散范围")
        elif probe["errors"]:
            reasons.extend(probe["errors"])
        else:
            reasons.append("试扩散结构完整")

        if score < review or (probe is not None and probe["errors"]):
            rejected.append({"face": face, "score": score, "score_details": details,
                             "reasons": reasons, **extra})
            continue
        confidence = "high" if score >= auto and probe is not None else "review"
        if (len(feature["seed_faces"]) > 1 or feature["relief"] > 0) and (
                feature["wall_components"] > ref["wall_components"]):
            reasons.append(f"定位壁分为 {feature['wall_components']} 段，比参考结构分散，待确认")
            confidence = "review"
        if probe and probe.get("insert_review"):
            reasons.append("底面存在固定孔和安装围壁，可能是镶件位，请人工确认")
            confidence = "review"
        record = _candidate_record(feature, score, details, reasons, confidence, source)
        provisional.append({**record, **extra})

    candidates = [item for item in provisional if item["confidence"] == "high"]
    pending = [item for item in provisional if item["confidence"] == "review"]
    candidates.sort(key=lambda item: (-item["score"], item["face"]))
    pending.sort(key=lambda item: (-item["score"], item["face"]))
    rejected.sort(key=lambda item: (-item["score"], item["face"]))

    return {
        "seed_face": seed_face,
        "reference": {
            "face": seed_face,
            "area": round(ref["area"], 4), "seed_faces": ref["seed_faces"],
            "female": ref["female"],
            "bbox_min": [round(float(v), 4) for v in ref["bbox_min"]],
            "bbox_max": [round(float(v), 4) for v in ref["bbox_max"]],
            "feature": {
                "area": round(float(ref["area"]), 4),
                "center": [round(float(v), 4) for v in ref["center"]],
                "base_z": round(float(ref["base_z"]), 4),
                "support_z": round(float(ref["support_z"]), 4),
                "height": round(float(ref["height"]), 4),
                "wall_count": ref["wall_count"],
                "wall_directions": ref["wall_directions"],
                "wall_angle": round(float(ref["wall_angle"]), 3) if ref["wall_angle"] is not None else None,
                "draft_angle": round(float(ref["draft_angle"]), 3) if ref["draft_angle"] is not None else None,
                "has_hole": bool(ref["has_hole"]),
                "distance_to_outer": round(float(ref["distance_to_outer"]), 4),
                "length": round(float(ref["length"]), 4),
                "width": round(float(ref["width"]), 4),
            },
        },
        "count": len(candidates),
        "candidates": candidates,
        "pending": pending,
        "pending_count": len(pending),
        "rejected_count": len(rejected),
        "skipped": rejected,
        "counts": {"high": len(candidates), "review": len(pending),
                   "rejected": len(rejected),
                   "symmetry": sum(1 for item in provisional
                                   if "symmetry" in item["source"])},
        "symmetry_predictions": predictions,
    }
