"""行位槽全局相似搜索：以人工种子槽为参照，扫描其它同形状导槽。

自动候选先按“平坦槽底 + 两侧反向侧壁”做几何预筛，再实际跑一遍行位槽规则，
按运动方向、截面宽度/高度、台阶、槽底面积、截面一致性和导向壁数量评分。
所有阈值来自 ``params.yaml`` 的 ``features.行位槽.search_*``。
"""
from __future__ import annotations

from collections import deque
from math import exp, log
from types import SimpleNamespace

import numpy as np

from .features import make_rule
from .grow import grow
from .measure import measure
from .slide_groove import normal_of, points_of, unit


def _grow(m, seed: int, params: dict, labels: dict):
    rule = make_rule("行位槽", params)
    start, ctx = rule.normalize(m, seed, SimpleNamespace(labels=labels))
    blocked = next((f for f in start if f in labels), None)
    if blocked is not None:
        raise ValueError(f"种子面已被标注为「{labels[blocked]}」")
    return grow(m, rule, start, ctx, labels, rule.passable)


def _signature(m, seed: int, result, params: dict) -> dict:
    faces = result.faces()
    attrs = measure(m, "行位槽", result, faces, params)
    frame = result.ctx.get("slide_frame")
    if frame is None:
        raise ValueError("行位槽缺少坐标系")
    included = set(faces)
    return {
        "seed": seed,
        "faces": faces,
        "width": float(attrs.get("width") or frame.width),
        "depth": float(attrs.get("depth") or frame.height),
        "length": float(attrs.get("length") or frame.length),
        "floor_area": float(sum(m.faces[f].area for f in faces
                                if f in frame.floor_faces)) or float(
                                    sum(m.faces[f].area for f in frame.floor_faces)),
        "step_heights": list(attrs.get("step_heights") or []),
        "wall_count": int(attrs.get("wall_count") or 0),
        "section_consistent": attrs.get("section_consistent"),
        "sliding_space_ok": attrs.get("sliding_space_ok"),
        "axis": np.asarray(frame.D, dtype=float),
        "axis_source": attrs.get("axis_source"),
        "mode": frame.mode,
        "attributes": attrs,
    }


def _flat_support(f, normal, tolerance: float) -> bool:
    """只在全局找种子时检查平面度。弧面平均法向也可能恰好朝上。"""
    if f.stype == "plane":
        return True
    if f.stype in ("cone", "cylinder", "sphere", "torus"):
        return False
    # CAD 平面也可能以 B 样条表示。沿面自身法向测厚，兼容斜置和翻面。
    pts = points_of(f)
    if len(pts) < 3:
        return False
    offsets = pts @ normal
    if len(f.samples):
        offsets = np.concatenate((offsets, f.samples @ normal))
    return float(np.ptp(offsets)) <= tolerance


def _side_pair_ok(m, fid, floor_n, pull, sp, min_height):
    floor = m.faces[fid]
    walls = []
    for nb in m.neighbors(fid):
        wall = m.faces[nb]
        if wall.area < float(sp.get("wall_min_area", 2.0)):
            continue
        n = normal_of(wall)
        if abs(float(n @ pull)) > 0.60 or abs(float(n @ floor_n)) > 0.40:
            continue
        if min_height > 0:
            pts = points_of(wall)
            if len(pts) and float(np.ptp(pts @ floor_n)) < min_height:
                continue
        # 有效的两侧壁应从槽底向同一侧延伸，不把上下台阶各一壁配成一对。
        height = float((wall.centroid - floor.centroid) @ floor_n)
        if any(height * h > 0 and float(n @ other) <= -0.50 for h, other in walls):
            return True
        walls.append((height, n))
    return False


def _floor_candidates(m, params: dict, labels: dict, ref: dict | None):
    sp = params["features"]["行位槽"]
    pull = unit(params.get("pull_direction", [0, 0, 1]))
    hor = float(sp.get("horizontal_n_tol", 0.90))
    flatness = float(sp.get("search_floor_flatness", params["geometry"]["shell_distance_tol"]))
    # 与参考槽的第一层比较，避免带薄边的分型面或浅槽触发整套推断。
    min_height = 0.0
    if ref:
        first_level = min(ref["step_heights"], default=ref["depth"])
        min_height = first_level * float(sp.get("search_min_wall_height_ratio", 0.0))
    min_area = float(sp.get("search_min_area", 5.0))
    max_area = float(sp.get("search_max_floor_area_ratio", 0.01)) * m.total_area
    ref_area = float(ref["floor_area"]) if ref else None
    out = []
    for fid, f in m.faces.items():
        if fid in labels or f.outer_wall or f.area < min_area or f.area > max_area:
            continue
        if ref_area and not (0.25 * ref_area <= float(f.area) <= 4.0 * ref_area):
            continue
        n = normal_of(f)
        if abs(float(n @ pull)) < hor or not _flat_support(f, n, flatness):
            continue
        if not _side_pair_ok(m, fid, n, pull, sp, min_height):
            continue
        out.append(fid)
    # 合并同一平面上相邻的候选（共面分割的槽底）。
    def same_plane(a, b):
        fa, fb = m.faces[a], m.faces[b]
        return (abs(float(normal_of(fa) @ normal_of(fb))) >= 0.999 and
                abs(float(np.asarray(fa.centroid - fb.centroid, dtype=float) @ normal_of(fa))) <= 0.5)
    remaining = set(out)
    seeds = []
    for start in sorted(out, key=lambda x: (-m.faces[x].area, x)):
        if start not in remaining:
            continue
        remaining.remove(start)
        seeds.append(start)
        queue = deque([start])
        while queue:
            f = queue.popleft()
            for nb in m.neighbors(f):
                if nb in remaining and same_plane(f, nb):
                    remaining.remove(nb)
                    queue.append(nb)
    return seeds[: int(sp.get("search_max_candidates", 80))]


def _step_score(ref_steps, cand_steps, tolerance: float, weight: float) -> float:
    if not ref_steps and not cand_steps:
        return weight
    if not ref_steps or not cand_steps:
        return 0.0
    used = set()
    matched = 0
    for r in ref_steps:
        best = None
        for i, c in enumerate(cand_steps):
            if i in used:
                continue
            diff = abs(float(c) - float(r))
            if best is None or diff < best[0]:
                best = (diff, i)
        if best is not None and best[0] <= tolerance:
            used.add(best[1])
            matched += 1
    return weight * matched / max(len(ref_steps), len(cand_steps))


def _score(ref: dict, cand: dict, params: dict):
    sp = params["features"]["行位槽"]
    scoring = sp["search_scoring"]
    w = scoring["weights"]
    tol = float(sp.get("search_signature_tolerance", 0.30))
    dw = abs(cand["width"] - ref["width"]) / max(ref["width"], 1e-6)
    dh = abs(cand["depth"] - ref["depth"]) / max(ref["depth"], 1e-6)
    reasons = []
    if dw > tol:
        reasons.append(f"宽度差异 {dw:.0%} > {tol:.0%}")
    if reasons:
        return None, reasons
    axis_parallel = abs(float(cand["axis"] @ ref["axis"]))
    width_score = float(w["width"]) * exp(-dw / 0.20)
    height_score = float(w["height"]) * exp(-dh / 0.20)
    axis_score = float(w["axis_parallel"]) * (max(0.0, axis_parallel) ** 4)
    step_score = _step_score(ref["step_heights"], cand["step_heights"],
                             float(sp.get("step_level_tol", 0.5)), float(w["step"]))
    ratio = max(cand["floor_area"], 1.0) / max(ref["floor_area"], 1.0)
    floor_score = float(w["floor_area"]) * exp(-abs(log(ratio)) / 0.35)
    if cand["section_consistent"] is True:
        section_score = float(w["section"])
    elif cand["section_consistent"] is None:
        section_score = float(w["section"]) * 0.3
    else:
        section_score = 0.0
    wall_score = float(w["walls"]) if cand["wall_count"] >= 2 else 0.0
    total = width_score + height_score + axis_score + step_score + floor_score + \
        section_score + wall_score
    if cand["sliding_space_ok"] is False and cand["section_consistent"] is not True:
        total *= 0.5
        reasons.append("滑动空间证据不足")
    return round(total, 2), reasons


def find_slide_seeds(m, manual_seed: int | None, params: dict, labels: dict | None = None) -> dict:
    labels = labels or {}
    if manual_seed is None:
        ref = _auto_reference(m, params, labels)
    else:
        ref = _signature(m, manual_seed, _grow(m, manual_seed, params, labels), params)
    ref_faces = set(ref["faces"])
    candidates, pending, skipped = [], [], []
    covered = set(ref_faces)
    seen_sets = {frozenset(ref_faces)}
    tolerance = float(params["features"]["行位槽"].get("search_signature_tolerance", 0.30))
    for seed in _floor_candidates(m, params, labels, ref):
        if seed in covered:
            continue
        try:
            result = _grow(m, seed, params, labels)
            # 槽型和深度由局部坐标系确定，沿用评分门限，失败时无需切截面。
            frame = result.ctx["slide_frame"]
            depth = round(frame.depth, 3) or frame.height
            dh = abs(depth - ref["depth"]) / max(ref["depth"], 1e-6)
            if frame.mode != ref["mode"]:
                raise ValueError(f"槽型不同：{ref['mode']} / {frame.mode}")
            if dh > tolerance:
                raise ValueError(f"高度差异 {dh:.0%} > {tolerance:.0%}")
            sig = _signature(m, seed, result, params)
        except ValueError as exc:
            skipped.append({"face": seed, "score": 0.0, "message": str(exc)})
            continue
        faces = set(sig["faces"])
        if not faces:
            skipped.append({"face": seed, "score": 0.0, "message": "没有生成面"})
            continue
        overlap = len(faces & ref_faces) / max(len(faces), 1)
        if overlap >= 0.5:
            skipped.append({"face": seed, "score": 0.0, "message": "与参照槽重叠",
                            "overlap": round(overlap, 3)})
            continue
        key = frozenset(faces)
        if key in seen_sets:
            skipped.append({"face": seed, "score": 0.0, "message": "与已有候选相同"})
            continue
        seen_sets.add(key)
        score, reasons = _score(ref, sig, params)
        if score is None:
            skipped.append({"face": seed, "score": 0.0, "message": "；".join(reasons)})
            continue
        confidence = ("high" if score >= float(scoring_auto(params))
                      else "review" if score >= float(scoring_review(params))
                      else "low")
        item = {
            "face": seed,
            "score": score,
            "confidence": confidence,
            "source": "similar",
            "faces": sorted(faces),
            "feature": {
                "mode": sig["mode"],
                "width": round(sig["width"], 3),
                "depth": round(sig["depth"], 3),
                "length": round(sig["length"], 3),
                "floor_area": round(sig["floor_area"], 3),
                "step_heights": [round(float(x), 3) for x in sig["step_heights"]],
                "wall_count": sig["wall_count"],
                "section_consistent": sig["section_consistent"],
                "sliding_space_ok": sig["sliding_space_ok"],
                "motion_direction": [round(float(x), 4) for x in sig["axis"]],
                "axis_source": sig["axis_source"],
            },
            "reasons": reasons,
        }
        if confidence == "low":
            skipped.append({"face": seed, "score": score,
                            "message": "；".join(reasons) or "相似度不足"})
        else:
            candidates.append(item)
            covered.update(faces)
            if confidence == "review":
                pending.append(item)
    candidates.sort(key=lambda x: (-x["score"], x["face"]))
    pending.sort(key=lambda x: (-x["score"], x["face"]))
    return {
        "reference": {
            "face": ref["seed"],
            "faces": sorted(ref_faces),
            "feature_type": "行位槽",
            "feature": {
                "mode": ref["mode"],
                "width": round(ref["width"], 3),
                "depth": round(ref["depth"], 3),
                "length": round(ref["length"], 3),
                "floor_area": round(ref["floor_area"], 3),
                "step_heights": [round(float(x), 3) for x in ref["step_heights"]],
                "wall_count": ref["wall_count"],
                "section_consistent": ref["section_consistent"],
                "sliding_space_ok": ref["sliding_space_ok"],
                "motion_direction": [round(float(x), 4) for x in ref["axis"]],
                "axis_source": ref["axis_source"],
            },
            "attributes": ref["attributes"],
        },
        "candidates": candidates,
        "pending": pending,
        "skipped": skipped[:40],
        "counts": {"candidates": len(candidates), "high": len(candidates) - len(pending),
                   "review": len(pending), "skipped": len(skipped)},
    }


def scoring_auto(params: dict) -> float:
    return float(params["features"]["行位槽"]["search_scoring"].get("auto_accept_score", 80.0))


def scoring_review(params: dict) -> float:
    return float(params["features"]["行位槽"]["search_scoring"].get("review_score", 60.0))


def _auto_reference(m, params: dict, labels: dict) -> dict:
    for seed in _floor_candidates(m, params, labels, None):
        if seed in labels:
            continue
        try:
            result = _grow(m, seed, params, labels)
            ref = _signature(m, seed, result, params)
            attrs = ref["attributes"]
        except ValueError:
            continue
        if attrs.get("section_consistent") is not True:
            continue
        if attrs.get("sliding_space_ok") is not True:
            continue
        if float(attrs.get("floor_area") or 0.0) > \
                float(params["features"]["行位槽"].get("search_max_floor_area_ratio", 0.01)) * m.total_area:
            continue
        return ref
    raise ValueError("没有找到可用的行位槽起始面")


def find_slide_start(m, params: dict, labels: dict | None = None) -> int:
    return _auto_reference(m, params, labels or {})["seed"]
