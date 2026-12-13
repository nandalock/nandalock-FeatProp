"""Find tiger-mouth seed faces by local geometry scoring and symmetry.

The search is intentionally loose in the first pass: area, Z, holes, wall
fragmentation and symmetry are scoring dimensions rather than hard filters.
Only outer walls, labeled/text faces and faces without any usable wall
structure are excluded.  A candidate must still pass a local geometric
validation before it enters the high-confidence queue.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from .features import TigerRule, is_transition, wall_angle_to_horizontal
from .geometry import Model


class _LabelView:
    def __init__(self, labels):
        self.labels = labels


def _flat_faces(m: Model, params: dict, labels: dict, text_faces: set[int],
                min_area: float = 0.0, max_area: float | None = None) -> list[int]:
    """Single flat faces; hole-support faces are kept for scoring."""
    hp = params["features"]["虎口"]
    allow_hole = bool(hp.get("allow_hole_support_seed", True))
    large = float(hp.get("large_flat_area_ratio", 0.08)) * m.total_area
    floor = max(float(min_area), float(hp.get("seed_search_min_area", 0.5)))
    return sorted(
        f.id for f in m.faces.values()
        if f.slope_class == "平坦面" and not f.outer_wall
        and f.id not in text_faces
        and labels.get(f.id) is None
        and (allow_hole or f.id not in m.hole_support_faces)
        and f.area >= floor
        and f.area <= large
        and (max_area is None or f.area <= max_area)
    )


def _wall_direction(m: Model, seed: int, wall: int) -> str | None:
    center = m.faces[seed].centroid
    vector = m.faces[wall].centroid[:2] - center[:2]
    if float((vector ** 2).sum()) <= 1e-12:
        return None
    axis = int(abs(vector[0]) >= abs(vector[1]))
    return ("+X" if vector[axis] >= 0 else "-X") if axis == 0 else \
           ("+Y" if vector[axis] >= 0 else "-Y")


def _seed_type(m: Model, seed: int, params: dict, view: _LabelView) -> bool | None:
    try:
        _, ctx = TigerRule(params).normalize(m, seed, view)
        return bool(ctx.get("female"))
    except ValueError:
        return None


def _has_hole(m: Model, seed: int) -> bool:
    if seed in m.hole_support_faces:
        return True
    return any(seed in opening.support_faces for opening in m.hole_openings)


def _local_structure(m: Model, seed: int, params: dict, female: bool | None) -> dict:
    """Inspect the seed and one transition layer; merge fragmented walls."""
    rule = TigerRule(params)
    direct: list[int] = []
    transitions: list[int] = []
    for neighbor in m.neighbors(seed):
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

    walls = sorted(set(direct + behind))
    groups: dict[str, list[int]] = {}
    for wall in walls:
        direction = _wall_direction(m, seed, wall)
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
        height = base_z - m.faces[seed].zmax
    else:
        base_z = (min(m.faces[f].zmin for f in included)
                  if included else m.faces[seed].zmin)
        height = m.faces[seed].zmax - base_z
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


def _bbox_span(face, axis: int) -> float:
    return float(face.bbox_max[axis] - face.bbox_min[axis])


def _feature(m: Model, seed: int, params: dict, view: _LabelView) -> dict:
    face = m.faces[seed]
    female = _seed_type(m, seed, params, view)
    structure = _local_structure(m, seed, params, female)
    lo = np.asarray(m.bbox_min, dtype=float)
    hi = np.asarray(m.bbox_max, dtype=float)
    edge_distance = min(
        float(face.bbox_min[0] - lo[0]), float(hi[0] - face.bbox_max[0]),
        float(face.bbox_min[1] - lo[1]), float(hi[1] - face.bbox_max[1]))
    return {
        **structure,
        "face": seed,
        "female": female,
        "area": float(face.area),
        "center": np.asarray(face.centroid, dtype=float),
        "bbox_min": np.asarray(face.bbox_min, dtype=float),
        "bbox_max": np.asarray(face.bbox_max, dtype=float),
        "length": max(_bbox_span(face, 0), _bbox_span(face, 1)),
        "width": min(_bbox_span(face, 0), _bbox_span(face, 1)),
        "base_z": float(face.zmax),
        "support_z": float(structure["base_z"]),
        "height": float(structure["height"]),
        "wall_count": structure["wall_count"],
        "wall_face_count": structure["wall_face_count"],
        "wall_directions": structure["directions"],
        "wall_angle": structure["wall_angle"],
        "draft_angle": structure["draft_angle"],
        "has_hole": _has_hole(m, seed),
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


def _wall_similarity(ref: dict, cand: dict, params: dict) -> float:
    hp = params["features"]["虎口"]
    weights = hp.get("seed_scoring", {}).get("weights", {})
    angle_tol = float(hp.get("seed_scoring", {}).get("wall_angle_tolerance_deg", 10.0))
    directions = _direction_overlap(ref["wall_directions"], cand["wall_directions"])
    count = _ratio(ref["wall_count"], cand["wall_count"])
    if ref["wall_angle"] is None or cand["wall_angle"] is None:
        angle = 0.0
    else:
        angle = max(0.0, 1.0 - abs(float(ref["wall_angle"]) - float(cand["wall_angle"])) / angle_tol)
    return 0.5 * directions + 0.25 * count + 0.25 * angle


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
    z_tol = float(scoring.get("z_tolerance", 1.0))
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
        "wall_structure": _wall_similarity(ref, cand, params),
        "gender": 1.0 if ref["female"] is not None and cand["female"] == ref["female"] else 0.0,
        "symmetry": _symmetry_score(cand["center"], predictions, hp),
        "base_z": _exp_similarity(ref["base_z"], cand["base_z"], z_tol),
        "height": (_exp_similarity(ref["height"], cand["height"], height_tol)
                   if cand["height"] > 0 else 0.0),
        "outline": outline,
        "draft_angle": _draft_similarity(ref, cand, params),
        "edge_position": edge_similarity,
    }
    available = [key for key in weights if sims.get(key) is not None]
    total_weight = sum(float(weights[key]) for key in available)
    details: dict[str, float] = {}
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
    if sims["base_z"] >= 0.8:
        reasons.append("Z 高度接近")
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
        centers = [ref] + high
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


def _candidate_record(feature: dict, score: float, details: dict,
                      reasons: list[str], confidence: str, source: str) -> dict:
    attributes = {
        "face_count": 1,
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
        "seed_faces": [feature["face"]],
        "faces": [feature["face"]],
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
                     labels=None, text_groups=None) -> dict:
    """Score flat faces against the reference tiger; add symmetry candidates."""
    labels = labels or {}
    text_faces = {f for group in (text_groups or ()) for f in group}
    if seed_face not in m.faces:
        raise ValueError(f"面号不存在：{seed_face}")
    seed = m.faces[seed_face]
    if seed.slope_class != "平坦面":
        raise ValueError("虎口种子搜索的参考面必须是平坦面")
    if seed.outer_wall:
        raise ValueError("虎口参考面位于模具外壁")

    hp = copy.deepcopy(params["features"]["虎口"])
    view = _LabelView(labels)
    ref = _feature(m, seed_face, params, view)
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

    max_area = float(seed.area) * float(hp.get("seed_max_area_ratio", 3.0)) + 1e-6
    faces = _flat_faces(m, params, labels, text_faces, 0.0, max_area)
    features: dict[int, dict] = {}
    predictions = _predictions(ref, [], params, center_xy, (lo, hi))
    for face in faces:
        if face == seed_face:
            continue
        feature = _feature(m, face, params, view)
        features[face] = feature

    # First pass: score against reference symmetry only.
    scored: dict[int, tuple[float, dict, list[str]]] = {}
    for face, feature in features.items():
        scored[face] = _score(ref, feature, params, predictions, hp)

    auto = float(hp.get("seed_scoring", {}).get("auto_accept_score", 80.0))
    review = float(hp.get("seed_scoring", {}).get("review_score", 60.0))
    high = [features[face] for face in features
            if scored[face][0] >= auto and _validate(features[face], params)[0]]
    final_predictions = _predictions(ref, high, params, center_xy, (lo, hi))
    if final_predictions:
        predictions = final_predictions

    # Second pass: re-score with predictions from all high-confidence seeds.
    provisional: list[dict] = []
    rejected: list[dict] = []
    for face, feature in features.items():
        score, details, reasons = _score(ref, feature, params, predictions, hp)
        valid, why = _validate(feature, params)
        if not valid:
            rejected.append({"face": face, "score": score,
                             "reasons": reasons + [why]})
            continue
        symmetry = _symmetry_score(feature["center"], predictions, hp)
        source = "search+symmetry" if symmetry >= 0.8 else "search"
        if score >= auto:
            confidence = "high"
        elif score >= review:
            confidence = "review"
        else:
            rejected.append({"face": face, "score": score, "reasons": reasons})
            continue
        provisional.append(_candidate_record(feature, score, details, reasons,
                                             confidence, source))

    candidates = [item for item in provisional if item["confidence"] == "high"]
    pending = [item for item in provisional if item["confidence"] == "review"]
    candidates.sort(key=lambda item: (-item["score"], item["face"]))
    pending.sort(key=lambda item: (-item["score"], item["face"]))
    rejected.sort(key=lambda item: (-item["score"], item["face"]))

    return {
        "seed_face": seed_face,
        "reference": {
            "face": seed_face,
            "area": round(float(seed.area), 4),
            "female": ref["female"],
            "bbox_min": [round(float(v), 4) for v in seed.bbox_min],
            "bbox_max": [round(float(v), 4) for v in seed.bbox_max],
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


def find_tiger_start(m: Model, params: dict, labels=None,
                     text_groups=None) -> int:
    """Locate one local tiger start face for the automatic seed-search button."""
    labels = labels or {}
    text_faces = {f for group in (text_groups or ()) for f in group}
    view = _LabelView(labels)
    faces = _flat_faces(m, params, labels, text_faces)
    faces.sort(key=lambda face: (m.faces[face].area, face))
    for face in faces[:200]:
        feature = _feature(m, face, params, view)
        if feature["female"] is None or feature["wall_count"] < 2:
            continue
        if feature["height"] <= 0:
            continue
        return int(face)
    raise ValueError("没有找到可用的虎口起始面，请手动点击一个平坦台面或凹虎口底面")
