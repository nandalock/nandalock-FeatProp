"""Find tiger-mouth seed faces by checking only their local neighbourhood."""
from __future__ import annotations

from .features import TigerRule, is_transition
from .geometry import Model


class _LabelView:
    def __init__(self, labels):
        self.labels = labels


def _flat_faces(m: Model, params: dict, labels: dict, text_faces: set[int],
                min_area: float = 0.0, max_area: float | None = None) -> list[int]:
    """Single flat faces; no coplanar merging in this search."""
    return sorted(
        f.id for f in m.faces.values()
        if f.slope_class == "平坦面" and not f.outer_wall
        and f.id not in text_faces and f.id not in m.hole_support_faces
        and labels.get(f.id) is None
        and f.area >= min_area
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


def _local_structure(m: Model, seed: int, params: dict) -> dict:
    """Inspect only the faces directly touching the seed; never grow."""
    rule = TigerRule(params)
    walls: list[int] = []
    chamfers: list[int] = []
    fillets: list[int] = []
    for neighbor in m.neighbors(seed):
        face = m.faces[neighbor]
        if rule.wall_ok(face):
            walls.append(neighbor)
            continue
        kind = rule._bottom_transition_kind(m, face)
        if kind == "chamfer":
            chamfers.append(neighbor)
        elif kind == "fillet" or face.fillet:
            fillets.append(neighbor)
        elif is_transition(m, face, params):
            (chamfers if face.stype == "plane" else fillets).append(neighbor)
    directions = sorted({
        direction for wall in walls
        for direction in [_wall_direction(m, seed, wall)]
        if direction is not None
    })
    return {
        "chamfers": chamfers,
        "fillets": fillets,
        "walls": walls,
        "directions": directions,
        "vertical_walls": [f for f in walls
                           if m.faces[f].slope_class == "垂直面"],
    }


def _seed_type(m: Model, seed: int, params: dict, view: _LabelView) -> bool | None:
    try:
        _, ctx = TigerRule(params).normalize(m, seed, view)
        return bool(ctx.get("female"))
    except ValueError:
        return None


def _candidate(m: Model, face: int, params: dict, view: _LabelView,
               female: bool) -> tuple[dict | None, str | None]:
    structure = _local_structure(m, face, params)
    counts = (len(structure["chamfers"]), len(structure["fillets"]),
              len(structure["walls"]))
    if max(counts) < 3:
        return None, (f"预检不足：倒角 {counts[0]}，圆角 {counts[1]}，"
                      f"侧壁 {counts[2]}")
    candidate_female = _seed_type(m, face, params, view)
    if candidate_female is None:
        return None, "种子局部无法判型"
    if candidate_female != female:
        return None, "凸凹类型与参考面不一致"
    return {
        "face": face,
        "seed_faces": [face],
        "faces": [face],
        "female": candidate_female,
        "wall_count": len(structure["walls"]),
        "wall_directions": structure["directions"],
        "wall_direction_count": len(structure["directions"]),
        "vertical_wall_faces": structure["vertical_walls"],
        "bottom_chamfer_faces": structure["chamfers"],
        "bottom_fillet_faces": structure["fillets"],
        "attributes": {
            "face_count": 1,
            "wall_count": len(structure["walls"]),
            "wall_directions": structure["directions"],
            "vertical_wall_faces": structure["vertical_walls"],
            "bottom_chamfer_faces": structure["chamfers"],
            "bottom_fillet_faces": structure["fillets"],
        },
        "gate_errors": [],
    }, None


def find_tiger_seeds(m: Model, seed_face: int, params: dict,
                     labels=None, text_groups=None) -> dict:
    """Return candidate flat faces using local structure only, without growth."""
    labels = labels or {}
    text_faces = {f for group in (text_groups or ()) for f in group}
    if seed_face not in m.faces:
        raise ValueError(f"面号不存在：{seed_face}")
    seed = m.faces[seed_face]
    if seed.slope_class != "平坦面":
        raise ValueError("虎口种子搜索的参考面必须是平坦面")
    if seed.outer_wall:
        raise ValueError("虎口参考面位于模具外壁")

    view = _LabelView(labels)
    ref_female = _seed_type(m, seed_face, params, view)
    if ref_female is None:
        raise ValueError("虎口参考面局部无法判型")

    hp = params["features"]["虎口"]
    min_ratio = float(hp.get("seed_search_min_area_ratio", 0.70))
    same_z_ratio = float(hp.get("seed_search_same_z_min_area_ratio", 0.5))
    same_z_tol = float(hp.get("seed_search_same_z_tolerance", 0.5))
    max_area = float(seed.area) * float(hp.get("seed_max_area_ratio", 1.5)) + 1e-6
    min_area = float(seed.area) * min_ratio
    same_z_min_area = float(seed.area) * same_z_ratio

    candidates: list[dict] = []
    skipped: list[dict] = []
    for face in _flat_faces(m, params, labels, text_faces, 0.0, max_area):
        if face == seed_face:
            continue
        candidate_face = m.faces[face]
        same_z = abs(float(candidate_face.zmax) - float(seed.zmax)) <= same_z_tol
        lower = same_z_min_area if same_z else min_area
        if candidate_face.area < lower:
            skipped.append({
                "face": face,
                "reason": (f"面积低于参考面的 {same_z_ratio if same_z else min_ratio:.2f} 倍"
                           + ("（同 Z）" if same_z else "（Z 不同）")),
            })
            continue
        candidate, reason = _candidate(m, face, params, view, ref_female)
        if candidate is None:
            skipped.append({"face": face, "reason": reason})
        else:
            candidates.append(candidate)

    candidates.sort(key=lambda item: (-m.faces[item["face"]].area, item["face"]))
    return {
        "seed_face": seed_face,
        "reference": {
            "face": seed_face,
            "area": round(float(seed.area), 4),
            "female": ref_female,
            "bbox_min": [round(float(v), 4) for v in seed.bbox_min],
            "bbox_max": [round(float(v), 4) for v in seed.bbox_max],
        },
        "count": len(candidates),
        "candidates": candidates,
        "skipped": skipped,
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
        structure = _local_structure(m, face, params)
        if max(len(structure["chamfers"]), len(structure["fillets"]),
               len(structure["walls"])) < 3:
            continue
        if _seed_type(m, face, params, view) is not None:
            return int(face)
    raise ValueError("没有找到可用的虎口起始面，请手动点击一个平坦台面或凹虎口底面")
