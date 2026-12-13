"""Find other runner seed faces from one engineer-selected runner face."""
from __future__ import annotations

import math

import numpy as np

from .features import runner_body
from .geometry import Model
from .runner_groove import seed_section


def find_runner_start(m: Model, params: dict, labels=None) -> int:
    """Locate one runner body face for the automatic seed-search button."""
    labels = labels or {}
    candidates = [f for f in m.faces.values()
                  if f.id not in labels and runner_body(f, params)]
    if not candidates:
        raise ValueError("没有找到可用流道起始面，请手动点击一个流道面")
    return int(max(candidates, key=lambda f: (f.area, -f.id)).id)


def _bbox_spans(face) -> tuple[float, float]:
    spans = np.asarray(face.bbox_max) - np.asarray(face.bbox_min)
    return float(min(spans[0], spans[1])), float(spans[2])


def _close(value: float, reference: float, ratio: float, absolute: float) -> bool:
    """候选与参考值的差是否在 max(绝对容差, 参考值×相对容差) 内。"""
    return abs(float(value) - float(reference)) <= max(
        float(absolute), float(ratio) * abs(float(reference)))


def _params(m: Model, face, params: dict):
    """Return (radius, wrap_deg, axis) using analytic data or one cylinder fit."""
    if (face.stype == "cylinder" and face.radius is not None
            and face.axis_dir is not None and face.wrap_deg is not None):
        return float(face.radius), float(face.wrap_deg), np.asarray(face.axis_dir, dtype=float)
    section = seed_section(m, face.id, params)
    if section is None:
        return None
    return float(section.radius), math.degrees(float(section.wrap)), np.asarray(section.axis, dtype=float)


def find_runner_seeds(m: Model, seed_face: int, params: dict, labels=None,
                      include_labeled: bool = False) -> dict:
    """Two-pass runner seed search: bbox first, cylinder geometry second."""
    labels = labels or {}
    if seed_face not in m.faces:
        raise ValueError(f"面号不存在：{seed_face}")
    seed = m.faces[seed_face]
    seed_width, seed_height = _bbox_spans(seed)
    seed_params = _params(m, seed, params)
    if seed_params is None:
        raise ValueError("选中面无法拟合为圆柱流道")
    seed_radius, seed_wrap, seed_axis = seed_params
    rp = params["features"]["流道"]
    if abs(float(seed_axis[2])) > float(rp.get("axis_horizontal_max_nz", 0.26)):
        raise ValueError("选中圆柱轴线不接近 XY 平面")

    bbox_ratio = float(rp.get("seed_search_bbox_ratio", 0.15))
    bbox_abs = float(rp.get("seed_search_bbox_tolerance", 0.10))
    radius_ratio = float(rp.get("seed_search_radius_ratio", 0.05))
    radius_abs = float(rp.get("seed_search_radius_tolerance", 0.10))
    wrap_tol = float(rp.get("seed_search_wrap_tolerance_deg", 15.0))

    candidates = []
    for fid, face in m.faces.items():
        if fid == seed_face:
            continue
        if not include_labeled and labels.get(fid) is not None:
            continue
        width, height = _bbox_spans(face)
        if not (_close(width, seed_width, bbox_ratio, bbox_abs)
                and _close(height, seed_height, bbox_ratio, bbox_abs)):
            continue
        if face.stype not in ("cylinder", "bspline"):
            continue
        fitted = _params(m, face, params)
        if fitted is None:
            continue
        radius, wrap, axis = fitted
        norm = float(np.linalg.norm(axis))
        if norm <= 1e-9:
            continue
        axis = axis / norm
        if abs(float(axis[2])) > float(rp.get("axis_horizontal_max_nz", 0.26)):
            continue
        if not _close(radius, seed_radius, radius_ratio, radius_abs):
            continue
        if abs(float(wrap) - float(seed_wrap)) > wrap_tol:
            continue
        candidates.append({
            "face": fid,
            "type": face.stype,
            "radius": round(float(radius), 6),
            "radius_diff": round(float(radius - seed_radius), 6),
            "wrap_deg": round(float(wrap), 3),
            "wrap_diff_deg": round(float(wrap - seed_wrap), 3),
            "axis_dir": [round(float(v), 6) for v in axis],
            "width": round(float(width), 3),
            "height": round(float(height), 3),
            "bbox_min": [round(float(v), 4) for v in face.bbox_min],
            "bbox_max": [round(float(v), 4) for v in face.bbox_max],
            "name": face.name,
            "label": labels.get(fid),
        })

    candidates.sort(key=lambda item: item["face"])
    return {
        "seed_face": seed_face,
        "reference": {
            "type": seed.stype,
            "radius": round(float(seed_radius), 6),
            "wrap_deg": round(float(seed_wrap), 3),
            "axis_dir": [round(float(v), 6) for v in seed_axis],
            "width": round(float(seed_width), 3),
            "height": round(float(seed_height), 3),
            "bbox_min": [round(float(v), 4) for v in seed.bbox_min],
            "bbox_max": [round(float(v), 4) for v in seed.bbox_max],
        },
        "count": len(candidates),
        "candidates": candidates,
    }
