"""避空面。先验证局部结构，再限定区域做拓扑扩散。仅使用预处理过的几何。"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
import numpy as np

from .chamfer import ROUND, _fit_circle, measure_chamfer_face
from .slide_groove import (SlideFrame, _hole_opening, chamfer_area_limit, chamfer_width_limit,
                           frame_from_dict, frame_scale, frame_spans, slide_link_config, unit)
from .vent_clearance import (_edge_points, analyze_vent_groove, quick_vent_prefilter, short_vent,
                             vent_config, vent_profile_similarity)


@dataclass
class Region:
    kind: str
    seed: int
    roles: dict[int, str]
    scale: float
    references: tuple[int, ...] = ()
    slides: tuple[int, ...] = ()
    auto: bool = False
    slide_id: str | None = None
    basis: dict[int, dict] = field(default_factory=dict)
    reliable_seeds: tuple[int, ...] = ()
    pending_seeds: tuple[int, ...] = ()
    transition_faces: tuple[int, ...] = ()
    connector_faces: tuple[int, ...] = ()
    removed_seeds: tuple[int, ...] = ()
    pending_review: dict[str, dict] = field(default_factory=dict)
    relief_evidence: dict = field(default_factory=dict)
    vent_evidence: dict = field(default_factory=dict)
    parting_evidence: dict = field(default_factory=dict)

    @property
    def dimension(self):
        if self.relief_evidence:
            return "relief_depth"
        if self.vent_evidence:
            return "vent_depth"
        return "bevel_width" if self.kind in ("行位槽口窄边", "行位槽连续倒角") else "step_height"


def _fold(edge):
    return min(edge.bend_deg, 180 - edge.bend_deg)


def _side_cylinder(face, cfg):
    """从采样法向求轴，再在轴的正交平面上拟合圆，兼容裁剪的 B 样条面。"""
    n = np.asarray(face.sample_normals)
    if n.ndim != 2 or len(n) < 5:
        return
    values, basis = np.linalg.eigh(n.T @ n)
    axis = basis[:, 0]
    if abs(axis[2]) > cfg["axis_max_nz"] or values[1] < 0.05 * len(n):
        return
    q = (np.asarray(face.samples) - face.centroid) @ basis[:, 1:]
    fit = np.linalg.lstsq(np.c_[2*q, np.ones(len(q))], (q*q).sum(axis=1), rcond=None)[0]
    radii = np.linalg.norm(q - fit[:2], axis=1)
    radius = float(radii.mean())
    if radius <= 0 or radii.std() > cfg["cylinder_error_ratio"] * radius:
        return
    center = face.centroid + basis[:, 1:] @ fit[:2]
    return radius, center, np.cross(axis, [0., 0., 1.])


def _edge_normal(face, points):
    """取靠近共边的采样法向，避免大曲面平均法向掩盖局部走向。"""
    if not len(face.samples):
        return unit(face.normal)
    distances = np.linalg.norm(face.samples - points.mean(axis=0), axis=1)
    return unit(face.sample_normals[distances.argmin()])


def _drop(model, strip, wall, support, tol, *, frame=None):
    """在上下共边重叠段切立壁网格。默认量 Z 差，有分型基准时量局部法向落差。"""
    _, a = _edge_points(model, wall, strip)
    _, b = _edge_points(model, wall, support)
    tris = np.asarray(model.faces[wall].tris)
    if a is None or b is None or not len(tris):
        return
    if frame is not None:
        a, b, tris = a @ frame, b @ frame, tris @ frame
    axis = np.ptp(a[:, :2], axis=0).argmax()
    lo = max(a[:, axis].min(), b[:, axis].min())
    hi = min(a[:, axis].max(), b[:, axis].max())
    if hi - lo <= tol:
        return
    u, w = tris.reshape(-1, 3), np.roll(tris, 1, axis=1).reshape(-1, 3)
    # 分型边被拆短时，下沿两端可能都在重叠区外。此时反过来验证分型边位于上沿。
    use_top = frame is not None and not np.any((a[:, axis] >= lo - tol) & (a[:, axis] <= hi + tol))
    drops = []
    for point in (b if use_top else a):
        x = point[axis]
        if not lo - tol <= x <= hi + tol:
            continue
        x = np.clip(x, lo + tol / 4, hi - tol / 4)
        cross = (u[:, axis] > x) != (w[:, axis] > x)
        p, delta = u[cross], (w[cross] - u[cross])
        if len(p) < 2:
            continue
        z = p[:, 2] + (x - p[:, axis]) * delta[:, 2] / delta[:, axis]
        target = z.max() if use_top else z.min()
        if abs(point[2] - target) <= max(2*tol, np.ptp(z)*0.15):
            drops.append(np.ptp(z))
    return float(np.median(drops)) if drops else None


class ClearanceIndex:
    def __init__(self, model, params, labels, slide_seeds=(), slide_instances=(),
                 removed_seeds=()):
        self.model, self.faces = model, model.faces
        self.params = params
        self.cfg = params["features"]["避空面"]
        self.link_cfg = slide_link_config(params)
        self.tol = max(1e-5, params["geometry"]["sew_tolerance"])
        self.short = float(min((model.bbox_max - model.bbox_min)[:2]))
        self.labels = labels
        self.removed_seeds = {int(i) for i in (removed_seeds or ()) if int(i) in self.faces}
        self.slide_seeds = tuple(sorted({int(i) for i in slide_seeds if int(i) in self.faces}))
        self.slide_instances = self._prepare_instances(slide_instances)
        self.auto_seed_faces: list[int] = []
        self.pending_chamfer_faces: list[int] = []
        self.slide_results: list[dict] = []
        self._chamfer_cache: dict[int, dict | None] = {}
        self.transition_blocked: dict[int, dict] = {}
        self.vent_diagnostics: dict = {
            "candidate_source": "known_clearance_boundary",
            "evaluated": 0, "prefiltered": 0, "accepted": 0,
            "rejected": [], "elapsed_s": 0.0,
        }
        self._vent_similar_scanned = False
        self.free = {i for i, f in self.faces.items() if i not in labels and i not in self.removed_seeds and not f.outer_wall
                     and f.zmin > model.bbox_min[2] + self.tol}
        self.regions = []
        self._bands()
        self._slide_seeds()
        self._slide_rims()
        self._expand_region_transitions()
        self._vent_linked_clearances()
        self._local_reliefs()
        self._additional_vent_clearances()

    def _prepare_instances(self, instances) -> list[dict]:
        out = []
        for item in instances or ():
            if not isinstance(item, dict):
                continue
            frame = item.get("frame")
            if isinstance(frame, dict) and frame:
                frame = frame_from_dict(frame)
            if not isinstance(frame, SlideFrame):
                continue
            slide_id = str(item.get("slide_id") or item.get("feature_id") or "")
            body = tuple(sorted({int(x) for x in (item.get("body_faces") or ())
                                 if int(x) in self.faces}))
            reliable = tuple(sorted({int(x) for x in (item.get("reliable_seeds") or ())
                                      if int(x) in self.faces}))
            pending = tuple(sorted({int(x) for x in (item.get("pending_seeds") or ())
                                     if int(x) in self.faces}))
            if not reliable:
                continue
            out.append({
                "slide_id": slide_id, "frame": frame, "body_faces": body,
                "reliable_seeds": reliable, "pending_seeds": pending,
                "details": item.get("details") or {},
            })
        out.sort(key=lambda x: x["slide_id"])
        return out

    def _strict_metric(self, fid: int) -> dict | None:
        if fid not in self._chamfer_cache:
            self._chamfer_cache[fid] = measure_chamfer_face(
                self.model, self.params, fid, include_outer=False)
        return self._chamfer_cache[fid]

    def _seed_width(self, fid: int, frame: SlideFrame, details: dict | None = None) -> float:
        raw = (details or {}).get(str(fid)) or (details or {}).get(fid) or {}
        if raw.get("width"):
            return max(float(raw["width"]), 1e-6)
        metric = self._strict_metric(fid)
        if metric and metric.get("width"):
            return max(float(metric["width"]), 1e-6)
        face = self.faces[fid]
        longest = max((self.model.edge(fid, n).length for n in self.model.neighbors(fid)),
                      default=0.0)
        min_scale, _, _ = frame_scale(frame)
        lo = min_scale * float(self.link_cfg["seed_width_min_ratio"])
        hi = min_scale * float(self.link_cfg["seed_width_max_ratio"])
        width = face.area / max(longest, 1e-9) if longest > 1e-9 else lo
        return max(lo, min(hi, width))

    def _frame_bounds_ok(self, frame: SlideFrame, face, width: float) -> bool:
        link = self.link_cfg
        d0, d1, a0, a1, b0, b1 = frame.coords(face)
        d0, d1 = sorted((d0, d1))
        a0, a1 = sorted((a0, a1))
        b0, b1 = sorted((b0, b1))
        ext_d = max(float(link["extension_length_width_factor"]) * width,
                    float(link["extension_length_ratio"]) * frame.length)
        ext_a = max(float(link["extension_cross_width_factor"]) * width,
                    float(link["extension_width_ratio"]) * frame.width)
        ext_b = max(float(link["extension_cross_width_factor"]) * width,
                    float(link["extension_depth_ratio"]) * frame.depth)
        tol = self.tol
        return (d0 >= frame.d_min - ext_d - tol and d1 <= frame.d_max + ext_d + tol
                and a0 >= frame.a_min - ext_a - tol and a1 <= frame.a_max + ext_a + tol
                and b0 >= frame.b_floor - ext_b - tol and b1 <= frame.b_top + ext_b + tol)

    def _clearance_stop(self, frame: SlideFrame, fid: int, width: float,
                        body_all: set[int]) -> str | None:
        if fid in body_all or fid in frame.floor_faces:
            return "SLIDE_BODY"
        if fid in self.removed_seeds:
            return "MANUAL_REMOVED_SEED"
        face = self.faces[fid]
        label = self.labels.get(fid)
        if label is not None:
            return f"LABELED:{label}"
        if _hole_opening(self.model, face, frame, self.params):
            return "HOLE_CHAMFER"
        if face.outer_wall:
            return "OUTER_WALL"
        if face.stype in ("cylinder", "cone") and getattr(face, "concave", False) and not face.fillet:
            try:
                from .features import hole_like
                if hole_like(self.model, face, self.params):
                    return "HOLE_WALL"
            except Exception:
                pass
        link = self.link_cfg
        min_scale, max_scale, cross = frame_scale(frame)
        if face.area > cross * float(link["max_main_face_area_ratio"]):
            return "LARGE_MAIN_FACE"
        spans = frame_spans(frame, face)
        if max(spans) > float(link["max_face_span_ratio"]) * max_scale:
            return "LARGE_SPAN"
        normal = unit(face.normal)
        guide_axis = frame.D if frame.mode == "blind" else frame.B
        if abs(float(normal @ guide_axis)) >= float(link["horizontal_n_tol"]):
            proj = (abs(float(normal @ frame.D)), abs(float(normal @ frame.A)),
                    abs(float(normal @ frame.B)))
            order = sorted(range(3), key=lambda i: proj[i])
            dims = (frame.length, frame.width, frame.depth)
            ratios = (float(link["large_horizontal_length_ratio"]),
                      float(link["large_horizontal_width_ratio"]),
                      float(link["large_horizontal_width_ratio"]))
            width_factor = float(link["large_horizontal_width_factor"])
            pair = order[:2]
            large = all(spans[i] > max(width_factor * width, ratios[i] * dims[i])
                        for i in pair)
            if large:
                return "LARGE_HORIZONTAL"
        if not self._frame_bounds_ok(frame, face, width):
            return "OUT_OF_FRAME"
        return None

    def _expand_slide_instance(self, inst: dict, body_all: set[int]) -> dict | None:
        frame: SlideFrame = inst["frame"]
        link = self.link_cfg
        min_scale, _, cross = frame_scale(frame)
        slide_id = inst["slide_id"]
        reliable = [f for f in inst["reliable_seeds"]
                    if f not in self.removed_seeds and f not in body_all
                    and self.labels.get(f) in (None, "行位槽")
                    and not _hole_opening(self.model, self.faces[f], frame, self.params)]
        if not reliable:
            return None
        strong = set(reliable)
        widths: dict[int, float] = {}
        basis: dict[int, dict] = {}
        for f in reliable:
            w = self._seed_width(f, frame, inst.get("details"))
            widths[f] = w
            detail = (inst.get("details") or {}).get(str(f)) or {}
            basis[f] = {
                "source": "auto", "category": "reliable_seed", "slide_id": slide_id,
                "reason_code": detail.get("reason_code") or "SLIDE_CHAMFER_SEED",
                "type": detail.get("type"),
                "width": round(w, 3),
            }
        from collections import deque
        queue = deque(sorted(strong))
        pending_weak: dict[int, dict] = {}
        diagnostics: dict[int, str] = {}
        while queue:
            f = queue.popleft()
            w = widths.get(f, min_scale * float(link["seed_width_min_ratio"]))
            for nb in sorted(self.model.neighbors(f)):
                if nb in strong or nb in pending_weak:
                    continue
                stop = self._clearance_stop(frame, nb, w, body_all)
                metric = None
                if stop == "LARGE_MAIN_FACE":
                    # 圆倒角是曲面过渡；几何拟合确认是窄圆倒角时，允许略高于
                    # 普通主体面的面积上限，避免把行位槽边界的圆倒角当作大主体面截断。
                    metric = self._strict_metric(nb)
                    if (metric and metric.get("type") == ROUND
                            and metric.get("width") is not None
                            and float(metric["width"]) <= chamfer_width_limit(metric, min_scale, link)
                            and self.faces[nb].area <= chamfer_area_limit(metric, cross, link)):
                        stop = None
                if stop:
                    diagnostics[nb] = stop
                    continue
                if metric is None:
                    metric = self._strict_metric(nb)
                if (metric and metric.get("width") is not None
                        and float(metric["width"]) <= chamfer_width_limit(metric, min_scale, link)):
                    nw = float(metric["width"])
                    normal = unit(self.faces[nb].normal)
                    guide_axis = frame.D if frame.mode == "blind" else frame.B
                    if (abs(float(normal @ guide_axis)) >= float(link["horizontal_flat_n_tol"])
                            and nw > float(link["horizontal_width_jump_ratio"]) * w):
                        diagnostics[nb] = "BROAD_HORIZONTAL_TRANSITION"
                        continue
                    if not self._frame_bounds_ok(frame, self.faces[nb], nw):
                        diagnostics[nb] = "OUT_OF_FRAME"
                        continue
                    strong.add(nb)
                    widths[nb] = nw
                    basis[nb] = {
                        "source": "auto", "category": "continuous_chamfer",
                        "slide_id": slide_id, "parent": f,
                        "reason_code": "CONTINUOUS_CHAMFER",
                        "type": metric.get("type"), "width": round(nw, 3),
                        "length": round(float(metric.get("length") or 0.0), 3),
                        "fit_quality": round(float(metric.get("fit_quality") or 0.0), 3),
                    }
                    queue.append(nb)
                    continue
                spans = frame_spans(frame, self.faces[nb])
                edge = self.model.edge(f, nb)
                max_span = max(spans) if spans else 0.0
                edge_share = float(link["transition_edge_share_ratio"]) * max_span
                small = max_span <= max(
                    float(link["transition_scale_factor"]) * w,
                    float(link["transition_small_ratio"]) * min_scale)
                ordered = sorted(spans)
                narrow = (ordered[0] <= max(
                    float(link["transition_narrow_width_factor"]) * w,
                    float(link["transition_narrow_ratio"]) * min_scale)
                    and ordered[1] <= max(
                    float(link["transition_narrow_long_factor"]) * w,
                    float(link["transition_narrow_long_ratio"]) * min_scale))
                if small or (narrow and (edge.length >= edge_share or edge.etype == "tangent")):
                    pending_weak[nb] = {
                        "parent": f, "width": w,
                        "spans": [round(float(x), 3) for x in spans],
                        "edge": {"type": edge.etype, "length": round(edge.length, 3),
                                 "bend_deg": round(edge.bend_deg, 1)},
                    }
                else:
                    diagnostics[nb] = "NOT_TRANSITION"
        accepted_weak: dict[int, dict] = {}
        for nb in sorted(pending_weak):
            info = pending_weak[nb]
            strong_nb = sorted(s for s in self.model.neighbors(nb) if s in strong)
            if not strong_nb:
                continue
            w = float(info["width"])
            spans = frame_spans(frame, self.faces[nb])
            max_span = max(spans) if spans else 0.0
            touch_slide = any(s in body_all for s in self.model.neighbors(nb))
            longest = max((self.model.edge(nb, s).length for s in self.model.neighbors(nb)),
                          default=0.0)
            ratio = self.faces[nb].area / max(longest, 1e-9)
            has_tangent = any(self.model.edge(nb, s).etype == "tangent" for s in strong_nb)
            if len(strong_nb) >= 2:
                category, reason = "connector", "RELIABLE_CHAMFER_CONNECTOR"
            elif (max_span <= float(link["weak_corner_width_factor"]) * w
                  and (touch_slide or has_tangent)):
                category, reason = "transition", "WEAK_TRANSITION_CONFIRMED"
            elif touch_slide and ratio <= float(link["weak_slide_area_width_factor"]) * w:
                category, reason = "transition", "SLIDE_MOUTH_TRANSITION"
            else:
                continue
            accepted_weak[nb] = {
                "source": "auto", "category": category, "slide_id": slide_id,
                "parent": info["parent"], "strong_neighbors": strong_nb,
                "reason_code": reason, "spans": info["spans"], "edge": info["edge"],
                "width": round(w, 3),
            }
        network = strong | set(accepted_weak)
        basis.update(accepted_weak)
        metric_faces = [f for f in strong
                        if basis.get(f, {}).get("category") in ("reliable_seed", "continuous_chamfer")]
        scale_values = [widths[f] for f in metric_faces if f in widths]
        scale = float(np.median(scale_values)) if scale_values else min_scale * float(
            link["seed_width_min_ratio"])
        transition_faces = tuple(sorted(f for f, b in basis.items()
                                        if b.get("category") == "transition"))
        connector_faces = tuple(sorted(f for f, b in basis.items()
                                       if b.get("category") == "connector"))
        pending_review = {str(f): info for f, info in pending_weak.items()
                          if f not in accepted_weak}
        return {
            "slide_id": slide_id, "frame": frame, "body_faces": inst["body_faces"],
            "reliable_seeds": sorted(reliable),
            "pending_seeds": list(inst["pending_seeds"]),
            "network_faces": sorted(network),
            "continuous_faces": sorted(strong - set(reliable)),
            "transition_faces": transition_faces,
            "connector_faces": connector_faces,
            "pending_review": pending_review,
            "basis": basis, "widths": widths, "scale": scale,
            "diagnostics": diagnostics,
        }



    def _neighbors(self, ids):
        return {j for i in ids for j in self.model.neighbors(i)} - set(ids)

    def _expand_region_transitions(self, *, local_start=None):
        """Extend existing clearance regions across split-band continuations,
        compact corner connectors and interior tangent transition strips."""
        cfg = self.cfg.get("region_expansion") or {}
        normal_tol = float(cfg.get("continuation_normal_tol", 0.95))
        cont_max_nz = float(cfg.get("continuation_max_nz", 0.85))
        cont_width_factor = float(cfg.get("continuation_max_width_factor", 1.30))
        max_fold = float(cfg.get("tangent_max_fold_deg", 8.0))
        strip_width_factor = float(cfg.get("tangent_strip_width_factor", 1.10))
        trans_max_nz = float(cfg.get("tangent_transition_max_nz", 0.90))
        tangent_long_edge_ratio_min = float(cfg["tangent_long_edge_min_ratio"])
        tangent_long_perimeter_share = float(cfg["tangent_long_edge_perimeter_share"])
        tangent_short_contact_max = float(cfg["tangent_short_contact_max_ratio"])
        tangent_support_area_ratio_min = float(cfg["tangent_support_area_ratio_min"])
        tangent_relief_fold_min = float(cfg["tangent_relief_fold_min_deg"])
        edge_margin = float(cfg.get("interior_edge_margin_ratio", 0.04)) * self.short
        min_conn_chamfers = int(cfg.get("connector_min_chamfer_neighbors", 2))
        conn_size_factor = float(cfg.get("connector_max_size_factor", 2.50))
        conn_max_aspect = float(cfg.get("connector_max_aspect", 4.0))
        band_width = self.short * float(self.cfg.get("max_step_ratio", 0.015))
        if band_width <= self.tol:
            return
        groups = self.regions[local_start:]
        protected = {i for group in groups for i in group.references}
        occupied = {i for group in self.regions for i in group.roles} | protected
        free = getattr(self, "free", self.faces)
        role_map = {}
        region_of = {}
        for ri, region in enumerate(groups, start=local_start or 0):
            for fid, role in region.roles.items():
                role_map.setdefault(fid, []).append(role)
                region_of.setdefault(fid, []).append(ri)
        recognized_roles = set(role_map)
        blocked = dict(getattr(self, "transition_blocked", {}) or {})

        def extents(face):
            box = np.asarray(face.bbox_max, dtype=float) - np.asarray(face.bbox_min, dtype=float)
            hi = float(box.max())
            positive = [float(x) for x in box if float(x) > self.tol]
            lo = min(positive) if positive else 0.0
            width = float(face.area) / max(hi, self.tol)
            return hi, lo, width

        def near_outer_edge(face):
            bmin = getattr(self.model, "bbox_min", None)
            bmax = getattr(self.model, "bbox_max", None)
            if bmin is None or bmax is None:
                return False
            c = np.asarray(face.centroid, dtype=float)
            d = min(float(np.min(c[:2] - np.asarray(bmin, dtype=float)[:2])),
                    float(np.min(np.asarray(bmax, dtype=float)[:2] - c[:2])))
            return d <= edge_margin

        def fold(edge):
            return min(float(edge.bend_deg), 180.0 - float(edge.bend_deg))

        def review_tangent_transition(fid, src, region_faces):
            """Check the two main long edges and their side supports for a
            tangent transition strip. A smooth fillet attached only by a short
            end edge must not pull main parting faces into clearance.
            """
            face = self.faces[fid]
            adjacent = []
            for nb in sorted(self.model.neighbors(fid)):
                other = self.faces.get(nb)
                if other is None:
                    continue
                edge = self.model.edge(fid, nb)
                adjacent.append({
                    "face": int(nb),
                    "length": float(edge.length),
                    "etype": edge.etype,
                    "bend_deg": round(float(edge.bend_deg), 3),
                    "fold_deg": round(float(fold(edge)), 3),
                    "area": float(other.area),
                    "in_clearance": int(nb) in region_faces,
                    "is_parent": int(nb) == int(src),
                })
            if len(adjacent) < 2:
                return True, {"review": "TANGENT_INSUFFICIENT_EDGES"}
            adjacent.sort(key=lambda item: (-item["length"], item["face"]))
            longest = adjacent[0]["length"]
            if longest <= self.tol:
                return True, {"review": "TANGENT_ZERO_EDGE"}
            top = adjacent[:2]
            second_ratio = top[1]["length"] / longest
            perimeter = sum(item["length"] for item in adjacent)
            long_share = ((top[0]["length"] + top[1]["length"])
                          / max(perimeter, self.tol))
            contacts = [item for item in adjacent if item["in_clearance"]]
            contact_ratio = (max((item["length"] for item in contacts), default=0.0)
                             / longest)
            top_faces = {item["face"] for item in top}
            long_contact = any(item["face"] in top_faces for item in contacts)
            supports = []
            for item in top:
                supports.append({
                    "face": item["face"],
                    "length": round(item["length"], 3),
                    "ratio_to_longest": round(item["length"] / longest, 3),
                    "edge_type": item["etype"],
                    "fold_deg": item["fold_deg"],
                    "area_ratio": round(item["area"] / max(float(face.area), self.tol), 3),
                    "in_clearance": bool(item["in_clearance"]),
                })
            max_fold = max((item["fold_deg"] for item in adjacent), default=0.0)
            min_support_ratio = min((item["area_ratio"] for item in supports), default=0.0)
            long_support_region_count = sum(
                1 for item in top if item["in_clearance"])
            detail = {
                "long_edges": supports,
                "long_edge_ratio": round(second_ratio, 3),
                "long_edge_perimeter_share": round(long_share, 3),
                "short_contact_ratio": round(contact_ratio, 3),
                "long_support_region_count": int(long_support_region_count),
                "support_area_ratio_min": round(min_support_ratio, 3),
                "max_fold_deg": round(max_fold, 3),
                "relief_fold_min_deg": tangent_relief_fold_min,
            }
            if (second_ratio < tangent_long_edge_ratio_min
                    or long_share < tangent_long_perimeter_share):
                detail["review"] = "TANGENT_NOT_TWO_LONG_EDGES"
                return True, detail
            if long_contact:
                detail["review"] = "LONG_EDGE_CLEARANCE_SUPPORT"
                return True, detail
            if contact_ratio > tangent_short_contact_max:
                detail["review"] = "CONTACT_EDGE_NOT_SHORT"
                return True, detail
            if long_support_region_count == 2:
                detail["review"] = "BOTH_LONG_SUPPORTS_CLEARANCE"
                return True, detail
            if min_support_ratio < tangent_support_area_ratio_min:
                detail["review"] = "LONG_SUPPORT_NOT_MAIN_FACE"
                return True, detail
            if max_fold >= tangent_relief_fold_min:
                detail["review"] = "RELIEF_STRUCTURE_FOLD"
                detail["relief_fold_deg"] = round(max_fold, 3)
                return True, detail
            detail["review"] = "SHORT_EDGE_ONLY_BRIDGE"
            detail["reason_code"] = "TANGENT_SHORT_EDGE_BRIDGE"
            return False, detail

        def add_face(ri, fid, role, item):
            region = self.regions[ri]
            region.roles[fid] = role
            region.basis.setdefault(fid, item)
            if rid := region_of.get(fid):
                if ri not in rid:
                    rid.append(ri)
            else:
                region_of[fid] = [ri]
            if fid in role_map:
                role_map[fid].append(role)
            else:
                role_map[fid] = [role]

        # A/C: per-region boundary continuation and interior tangent transitions.
        added = set()
        # 局部退让仅补倒角间的连接片，不再向外延伸带状面。
        for ri, region in enumerate(self.regions if local_start is None else ()):
            region_roles = dict(region.roles)
            candidates = {}
            for src, src_role in region_roles.items():
                for fid in self.model.neighbors(src):
                    if (fid not in free or fid in occupied or fid in added
                            or fid in candidates or fid in blocked):
                        continue
                    face = self.faces.get(fid)
                    if face is None or face.outer_wall:
                        continue
                    edge = self.model.edge(src, fid)
                    nf = np.asarray(face.normal, dtype=float)
                    nsrc = np.asarray(self.faces[src].normal, dtype=float)
                    dot = float(nf @ nsrc)
                    is_tangent = edge.etype == "tangent" and fold(edge) <= max_fold
                    if not is_tangent:
                        continue
                    hi, lo, width = extents(face)
                    if width > band_width * cont_width_factor:
                        continue
                    if (abs(float(nf[2])) < cont_max_nz and dot >= normal_tol
                            and width <= band_width * cont_width_factor):
                        candidates[fid] = {
                            "kind": "split_continuation", "src": src,
                            "role": src_role, "width": width, "edge": edge,
                        }
                        continue
                    if (abs(float(nf[2])) < trans_max_nz
                            and width <= band_width * strip_width_factor
                            and not near_outer_edge(face)):
                        candidates[fid] = {
                            "kind": "tangent_transition", "src": src,
                            "role": src_role, "width": width, "edge": edge,
                        }
            for fid, info in sorted(candidates.items()):
                if fid in added or fid in blocked:
                    continue
                review = None
                if info["kind"] == "tangent_transition":
                    allowed, review = review_tangent_transition(
                        fid, info["src"], recognized_roles)
                    if not allowed:
                        detail = dict(review)
                        detail.update({
                            "face": int(fid), "region_index": ri,
                            "parent": int(info["src"]), "role": info["role"],
                            "width": round(float(info["width"]), 3),
                        })
                        blocked[fid] = detail
                        continue
                added.add(fid)
                face = self.faces[fid]
                role = info["role"] if info["kind"] in ("split_continuation",) else (
                    info["role"] if info["role"] == "wall" else "chamfer")
                code = ("SAME_NORMAL_TANGENT_CONTINUATION"
                        if info["kind"] == "split_continuation"
                        else "INTERIOR_TANGENT_TRANSITION")
                item = {
                    "source": "auto", "category": info["kind"],
                    "region_index": ri, "parent": info["src"],
                    "reason_code": code,
                    "width": round(float(info["width"]), 3),
                    "edge": {"type": info["edge"].etype,
                             "length": round(float(info["edge"].length), 3),
                             "bend_deg": round(float(info["edge"].bend_deg), 1)},
                    "normal_dot": round(float(np.asarray(face.normal) @
                                              np.asarray(self.faces[info["src"]].normal)), 3),
                }
                if review is not None:
                    item["tangent_review"] = review
                add_face(ri, fid, role, item)

        # B: compact corner connectors touching at least two existing chamfer faces.
        occupied = {i for group in self.regions for i in group.roles} | protected
        external = self._neighbors(role_map) - occupied
        for fid in sorted(external):
            if fid not in free or fid in blocked:
                continue
            face = self.faces[fid]
            if face.outer_wall:
                continue
            nbs = self.model.neighbors(fid)
            chamfer_regions = []
            chamfer_parents = []
            for nb in nbs:
                roles_here = role_map.get(nb, ())
                if "chamfer" not in roles_here:
                    continue
                chamfer_parents.append(nb)
                for ri in region_of.get(nb, ()):
                    if ri not in chamfer_regions:
                        chamfer_regions.append(ri)
            if len(chamfer_parents) < min_conn_chamfers or not chamfer_regions:
                continue
            hi, lo, width = extents(face)
            if hi > band_width * conn_size_factor:
                continue
            if lo > self.tol and hi / lo > conn_max_aspect:
                continue
            if float(face.area) / max((self.model.edge(fid, nb).length for nb in nbs),
                                      default=1e-9) > band_width * conn_size_factor:
                continue
            for ri in chamfer_regions:
                add_face(ri, fid, "chamfer", {
                    "source": "auto", "category": "connector",
                    "region_index": ri, "parent": chamfer_parents[0],
                    "parents": sorted(chamfer_parents),
                    "reason_code": "COMPACT_CHAMFER_CONNECTOR",
                    "width": round(float(width), 3),
                    "bbox": [round(float(x), 3) for x in
                             (np.asarray(face.bbox_max, dtype=float)
                              - np.asarray(face.bbox_min, dtype=float))],
                })
        self.transition_blocked = blocked

    def _register(self, kind, body, walls, width, scale, refs=(), *, protected=()):
        core = body | walls
        roles = dict.fromkeys(body, "body")
        roles.update(dict.fromkeys(walls, "wall"))
        excluded = set(refs).union(protected)
        # 只收一圈有两个折边的窄面，倒角不作通往另一结构的桥。
        for i in (self._neighbors(core) & self.free) - excluded:
            if self._bevel(i, width):
                roles[i] = "chamfer"
        # 两个倒角之间可能是独立的窄过渡片，只补两端都已确定的片段。
        bevels = {i for i in roles if roles[i] == "chamfer"}
        for i in (self._neighbors(bevels) & self.free) - roles.keys() - excluded:
            nbs = set(self.model.neighbors(i))
            if len(nbs) == 2 and nbs <= bevels:
                lengths = [self.model.edge(i, j).length for j in nbs]
                if self.faces[i].area <= width * max(lengths):
                    roles[i] = "chamfer"
        slides = sorted(i for i in self._neighbors(roles) if self.labels.get(i) == "行位槽")
        seed = max(sorted(body), key=lambda i: self.faces[i].area)
        region = Region(kind, seed, roles, scale, tuple(refs), tuple(slides))
        self.regions.append(region)
        return region

    def _bevel(self, i, width):
        lo, hi = self.cfg["bevel_angle_deg"]
        edges = [self.model.edge(i, j) for j in self.model.neighbors(i)]
        longest = max(e.length for e in edges)
        if self.faces[i].area > width * longest:
            return False
        folds = [e for e in edges if lo <= _fold(e) <= hi and e.length > self.tol]
        return len(folds) >= 2 and max(e.length for e in folds) >= longest / 2

    def _slide_seeds(self):
        """行位槽确认记录带来的自动种子；有槽坐标系时做连续倒角多源扩散。"""
        instances = getattr(self, "slide_instances", ())
        if instances:
            self._slide_seeds_from_instances(instances)
            return
        removed = getattr(self, "removed_seeds", set())
        active = [f for f in self.slide_seeds if f not in removed and f not in self.labels]
        self.auto_seed_faces = sorted(active)
        self._group_legacy_slide_seeds(active)

    def _slide_seeds_from_instances(self, instances):
        body_all = set()
        for inst in instances:
            body_all.update(inst.get("body_faces") or ())
        covered = set()
        self.slide_results = []
        auto_seeds, pending = set(), set()
        for inst in instances:
            pending.update(inst.get("pending_seeds") or ())
            result = self._expand_slide_instance(inst, body_all)
            if not result:
                continue
            network = result["network_faces"]
            if not network:
                continue
            covered.update(network)
            auto_seeds.update(result["reliable_seeds"])
            pending.update(result["pending_seeds"])
            self.slide_results.append(result)
            roles = {f: "chamfer" for f in network}
            seed_face = max(sorted(result["reliable_seeds"]),
                            key=lambda f: (self.faces[f].area, -f))
            self.regions.append(Region(
                kind="行位槽连续倒角", seed=seed_face, roles=roles,
                scale=float(result["scale"]), references=(),
                slides=tuple(sorted(result["body_faces"])), auto=True,
                slide_id=result["slide_id"], basis=result["basis"],
                reliable_seeds=tuple(result["reliable_seeds"]),
                pending_seeds=tuple(result["pending_seeds"]),
                transition_faces=result["transition_faces"],
                connector_faces=result["connector_faces"],
                removed_seeds=tuple(sorted(self.removed_seeds)),
                pending_review=result["pending_review"]))
        leftover = [f for f in self.slide_seeds if f not in covered
                    and f not in self.removed_seeds and f not in self.labels]
        if leftover:
            self._group_legacy_slide_seeds(leftover)
        self.auto_seed_faces = sorted(auto_seeds)
        self.pending_chamfer_faces = sorted(pending)

    def _group_legacy_slide_seeds(self, seeds):
        """仅按拓扑连通对已有自动种子分组；单面也成立。"""
        seeds = [int(i) for i in (seeds or ()) if int(i) in self.faces]
        if not seeds:
            return
        removed = getattr(self, "removed_seeds", set())
        occupied = {i for group in self.regions for i in group.roles}
        pool = {i for i in seeds if i not in occupied and i not in removed}
        if not pool:
            return
        slide = {i for i, label in self.labels.items() if label == "行位槽"}
        while pool:
            start = min(pool)
            pool.remove(start)
            chain = [start]
            for i in chain:
                for j in self.model.neighbors(i):
                    if j in pool and self.model.edge(i, j).length > self.tol:
                        chain.append(j)
                        pool.remove(j)
            seed = max(chain, key=lambda i: (self.faces[i].area, -i))
            widths = []
            for i in chain:
                lengths = [self.model.edge(i, j).length for j in self.model.neighbors(i)]
                if lengths:
                    widths.append(self.faces[i].area / max(max(lengths), self.tol))
            adjacent = tuple(sorted({j for i in chain for j in self.model.neighbors(i)
                                     if j in slide}))
            self.regions.append(Region("行位槽口窄边", seed,
                                       dict.fromkeys(sorted(chain), "chamfer"),
                                       float(np.median(widths)) if widths else 0.0,
                                       slides=adjacent, auto=True))

    def _slide_rims(self):
        """仅已确认行位的窄折边可成组，槽底和侧壁都不作为扩散通道。"""
        slide = {i for i, label in self.labels.items() if label == "行位槽"}
        if not slide:
            return
        width = self.short * self.cfg["max_step_ratio"]
        lo, hi = self.cfg["bevel_angle_deg"]
        occupied = {i for group in self.regions for i in group.roles}
        continuous = {i for group in self.regions if group.kind == "行位槽连续倒角"
                      for i in group.roles}
        legacy_occupied = occupied - continuous
        pool = {i for i in (self._neighbors(slide) & self.free) - legacy_occupied
                if self._bevel(i, width) and any(
                    lo <= _fold(self.model.edge(i, j)) <= hi
                    for j in self.model.neighbors(i) if j in slide)}
        while pool:
            start = min(pool)
            pool.remove(start)
            chain = [start]
            for i in chain:
                for j in self.model.neighbors(i):
                    if j in pool and self.model.edge(i, j).length > self.tol:
                        chain.append(j)
                        pool.remove(j)
            # 连续窄面链已作为成组证据；去掉已由连续倒角网络覆盖的面。
            if len(chain) < 2:
                continue
            remaining = [i for i in chain if i not in occupied]
            if not remaining:
                continue
            seed = max(remaining, key=lambda i: self.faces[i].area)
            widths = [self.faces[i].area / max(self.model.edge(i, j).length
                      for j in self.model.neighbors(i)) for i in remaining]
            adjacent = tuple(sorted(slide & self._neighbors(remaining)))
            region = Region("行位槽口窄边", seed, dict.fromkeys(remaining, "chamfer"),
                            float(np.median(widths)), slides=adjacent)
            self.regions.append(region)
            occupied.update(remaining)

    def _hole_rim_circle(self, platforms, rim, z):
        """用内环相邻面的网格边界恢复孔口，允许锥口拆成几张 B 样条面。"""
        m, F, tol = self.model, self.faces, self.tol
        points, length = [], 0.0
        for i in rim:
            face = F[i]
            if face.zmin >= z - tol or abs(face.zmax - z) > tol:
                return
            vertices = np.asarray(face.tris).reshape(-1, 3)
            points.extend(vertices[np.abs(vertices[:, 2] - z) <= tol, :2])
            length += sum(m.edge(i, p).length for p in m.neighbors(i) if p in platforms)
        if not points:
            return
        fit = _fit_circle(np.unique(points, axis=0))
        if not fit or fit["radius"] <= tol:
            return
        radius = fit["radius"]
        error = max(tol, radius * self.cfg["cylinder_error_ratio"])
        # 同时检查整圈长度，不能只凭局部圆弧把侧开槽当作闭合孔。
        if fit["residual"] <= error and abs(length / (2 * np.pi) - radius) <= error:
            return fit["center"], radius

    def _hole_reliefs(self, flats, residual, limit):
        """先核实孔周退让，再限定到平台、外弧及直接连接的倒角。"""
        F, m, tol = self.faces, self.model, self.tol
        cfg = self.cfg["local_relief"]
        available = residual.copy()
        for opening in getattr(m, "hole_openings", ()):
            platforms, rim = set(opening.support_faces), set(opening.wall_faces)
            if not platforms or not rim or not platforms <= flats or not platforms <= available:
                continue
            lo = np.min([F[i].bbox_min for i in platforms], axis=0)
            hi = np.max([F[i].bbox_max for i in platforms], axis=0)
            z, span = float(lo[2]), max((hi - lo)[:2])
            if hi[2] - z > tol or span > limit:
                continue
            circle = self._hole_rim_circle(platforms, rim, z)
            if circle is None:
                continue
            center, radius = circle
            border = self._neighbors(platforms) - rim
            arcs = {}
            for i in sorted(border & available):
                face = F[i]
                if (abs(face.zmin - z) > tol or face.zmax <= z + tol
                        or not len(face.sample_normals)
                        or np.max(np.abs(face.sample_normals[:, 2])) > self.cfg["wall_nz"]):
                    continue
                fit = _fit_circle(np.asarray(face.samples)[:, :2])
                if not fit:
                    continue
                r = fit["radius"]
                rlo, rhi = cfg["hole_wall_radius_ratio"]
                if (not rlo * radius <= r <= rhi * radius
                        or span > cfg["hole_span_radius"] * r
                        or fit["residual"] > max(tol, self.cfg["cylinder_error_ratio"] * r)
                        or np.linalg.norm(fit["center"] - center) > max(tol, cfg["hole_center_ratio"] * radius)):
                    continue
                arcs[i] = r
            if not arcs:
                continue
            walls = set(arcs)
            sweep = sum(m.edge(i, p).length / r for i, r in arcs.items()
                        for p in m.neighbors(i) if p in platforms)
            amin, amax = cfg["hole_wall_arc_deg"]
            if not amin <= np.degrees(sweep) <= amax:
                continue
            depth = float(np.median([F[i].zmax - z for i in walls]))
            width = min(depth * cfg["max_bevel_depth"], self.short * self.cfg["max_step_ratio"])
            core = platforms | walls
            # 限定为直接相接的窄倒角，不从倒角继续相切搜索。
            bevels = {i for i in (self._neighbors(core) & available) - rim
                      if abs(F[i].nz) < self.cfg["min_band_nz"] and self._bevel(i, width)}
            crest = self._neighbors(walls) - core - rim
            beyond = (crest | self._neighbors(crest & bevels)) - core - rim - bevels
            supports = sorted(i for i in beyond
                              if self.labels.get(i) in (None, "分型面", "避空面")
                              and abs(F[i].nz) >= self.cfg["min_band_nz"]
                              and F[i].zmax > z + tol)
            if not supports:
                continue
            # 只取从孔口向下收窄的短斜面。直孔壁、深锥孔及孔底均不入队。
            low, high = self.cfg["bevel_angle_deg"]
            mouth = set()
            for i in rim & available:
                face = F[i]
                if z - face.zmin > cfg["hole_bevel_radius"] * radius:
                    continue
                if not any(low <= _fold(m.edge(i, j)) <= high
                           for j in m.neighbors(i) if j in platforms):
                    continue
                pts = np.asarray(face.tris).reshape(-1, 3)
                bottom = pts[pts[:, 2] <= face.zmin + tol, :2]
                if len(bottom) and np.max(np.linalg.norm(bottom - center, axis=1)) < radius - tol:
                    mouth.add(i)
            roles = dict.fromkeys(platforms, "body")
            roles.update(dict.fromkeys(walls, "wall"))
            roles.update(dict.fromkeys(bevels | mouth, "chamfer"))
            seed = max(sorted(platforms), key=lambda i: F[i].area)
            region = Region("孔周局部退让", seed, roles, depth)
            region.relief_evidence = {
                "platform_faces": sorted(platforms), "wall_faces": sorted(walls),
                "upper_supports": supports, "hole_rim_faces": sorted(rim),
                "hole_chamfer_faces": sorted(mouth), "hole_radius": float(radius),
                "wall_radius": float(np.median(list(arcs.values()))),
                "wall_arc_deg": float(np.degrees(sweep)),
            }
            self.regions.append(region)
            available.difference_update(roles)
        return residual - available

    def _local_reliefs(self):
        """最后复核未归类的平台和围壁。侧孔只用于在已验证区域上反查。"""
        from .features import hole_like
        F, m, tol = self.faces, self.model, self.tol
        cfg = self.cfg["local_relief"]
        limit = self.short * cfg["max_span_ratio"]
        occupied = {i for region in self.regions for i in region.roles}
        residual = self.free - occupied - set(getattr(self, "transition_blocked", {}) or {})
        # 一次建图，先找从同一台面向上延伸的壁。禁止借圆柱、倒角或其他
        # 已确认的面连接两处独立开口。拆分平台和共用后壁自然落在同一分量。
        flats = {i for i in residual if F[i].zmax - F[i].zmin <= tol
                 and abs(F[i].nz) >= self.cfg["min_band_nz"]}
        # 孔周组不参与普通凹台的连接片补选，避免经孔口进入孔内部。
        hole_faces = self._hole_reliefs(flats, residual, limit)
        occupied.update(hole_faces)
        residual -= hole_faces
        flats -= hole_faces
        local_start = len(self.regions)
        walls = {i for i in residual - flats if abs(F[i].nz) <= self.cfg["wall_nz"]
                 and F[i].zmax - F[i].zmin > tol
                 and max((F[i].bbox_max - F[i].bbox_min)[:2]) <= limit
                 and not hole_like(m, F[i], self.params)
                 and len(F[i].sample_normals)
                 and np.max(np.abs(F[i].sample_normals[:, 2])) <= self.cfg["wall_nz"]}
        pool = flats | walls
        for root in sorted(flats):
            if root not in pool:
                continue
            queue = [root]
            pool.remove(root)
            z = F[root].zmin
            for i in queue:
                for j in m.neighbors(i):
                    if j not in pool or abs(F[j].zmin - z) > tol:
                        continue
                    if m.edge(i, j).length <= tol:
                        continue
                    queue.append(j)
                    pool.remove(j)
            core = set(queue)
            sides = core & walls
            if len(sides) < 2:
                continue
            self._check_relief(core - sides, sides, occupied, z, limit)
        if len(self.regions) > local_start:
            self._expand_region_transitions(local_start=local_start)

    def _check_relief(self, platforms, walls, occupied, z, limit):
        F, m, tol = self.faces, self.model, self.tol
        cfg = self.cfg["local_relief"]
        core = platforms | walls
        lo = np.min([F[i].bbox_min for i in core], axis=0)
        hi = np.max([F[i].bbox_max for i in core], axis=0)
        depth = float(np.median([F[i].zmax - z for i in walls]))
        if max((hi - lo)[:2]) > min(limit, depth * cfg["max_span_depth"]) + tol:
            return
        # 两片共面的拆分壁不构成围壁。比较绝对夹角，允许 STEP 面朝向反转。
        normals = np.array([F[i].normal[:2] for i in sorted(walls)], dtype=float)
        # 方向按 180° 周期展开，避免在碎面很多时分配 N×N 矩阵。
        angles = np.sort(np.mod(np.arctan2(normals[:, 1], normals[:, 0]), np.pi))
        spread = np.pi - np.max(np.diff(angles, append=angles[0] + np.pi))
        if spread < np.radians(cfg["min_wall_turn_deg"]):
            return

        width = min(depth * cfg["max_bevel_depth"], self.short * self.cfg["max_step_ratio"])
        boundary = self._neighbors(core)
        bevels = {i for i in boundary & self.free if self._bevel(i, width)}

        def beyond(ids):
            direct = self._neighbors(ids) - core
            return (direct | self._neighbors(direct & bevels)) - core - bevels

        # 下沿须真正接外侧，或接到有标注依据的开放边界。
        # 上沿须另有较高的支承面，防止仅凭接近外框就接受封闭内腔。
        foot = beyond(platforms)
        crest = beyond(walls)
        edge_tol = max(tol, self.params["geometry"]["mesh_deflection"])

        def exterior(f):
            return any(f.bbox_max[k] <= m.bbox_min[k] + edge_tol or
                       f.bbox_min[k] >= m.bbox_max[k] - edge_tol for k in (0, 1))

        exits = sorted(i for i in foot if exterior(F[i]) or
                       (self.labels.get(i) in ("行位槽", "避空面") and F[i].zmin < z - tol))
        if not exits:
            return
        platform_area = sum(F[j].area for j in platforms)
        supporting = sorted(i for i in crest if F[i].zmin > z + tol
                            and abs(F[i].nz) >= self.cfg["min_band_nz"]
                            and self.labels.get(i) in (None, "分型面", "避空面")
                            and (i in occupied or i in self.labels or
                                 F[i].area >= platform_area))
        if not supporting:
            return

        # 在结构成立后再找定位面，圆柱不能成为避空的主体或扩散桥梁。
        refs = []
        for i in sorted(self._neighbors(platforms) & self._neighbors(walls) & boundary):
            if self.labels.get(i) not in (None, "孔") or i in occupied or i in self.removed_seeds:
                continue
            if F[i].zmin < z - tol and _side_cylinder(F[i], self.cfg) is not None:
                refs.append(i)
        region = self._register("局部退让", platforms, walls, width, depth, refs)
        region.relief_evidence = {
            "platform_faces": sorted(platforms), "wall_faces": sorted(walls),
            "open_neighbors": exits, "upper_supports": supporting,
            "clearance_neighbors": sorted(i for i in boundary if i in occupied
                                          or self.labels.get(i) == "避空面"),
            "reference_faces": refs,
        }

    def _parting_bands(self, parting, lower, upper, min_area, near_edge):
        """从分型边界找真正连接上下两侧的短立壁，再合并同一低台上的碎面。"""
        m, F = self.model, self.faces
        cfg = self.cfg["parting_band"]
        pull = unit(self.params["pull_direction"])
        parallel = np.cos(np.radians(cfg["max_normal_deg"]))
        min_fold = cfg["min_wall_angle_deg"]
        max_wall_width = upper / np.sin(np.radians(min_fold))
        slide_seeds = set(self.slide_seeds)
        hits = {}
        for high in sorted(parting):
            for wall in m.neighbors(high):
                if wall not in self.free or wall in slide_seeds:
                    continue
                top = m.edge(high, wall)
                if _fold(top) < min_fold or top.length <= self.tol:
                    continue
                _, points = _edge_points(m, wall, high)
                if points is None:
                    continue
                up = _edge_normal(F[high], points)
                if abs(up @ pull) < self.cfg["min_band_nz"]:
                    continue
                if up @ pull < 0:
                    up = -up
                # 以局部分型切平面为基准。下沿必须在退让侧，不能隔着立壁反向上台。
                chord = points[-1] - points[0]
                along = unit(chord - (chord @ up) * up)
                if not along.any():
                    continue
                frame = np.column_stack((along, np.cross(up, along), up))
                for low in m.neighbors(wall):
                    if low not in self.free or low in slide_seeds:
                        continue
                    bottom = m.edge(wall, low)
                    if _fold(bottom) < min_fold or bottom.length <= self.tol:
                        continue
                    # 用长边估算壁宽，避免只因局部共边很短而否决拆分平台。
                    if F[wall].area > max(top.length, bottom.length) * max_wall_width:
                        continue
                    _, base = _edge_points(m, wall, low)
                    if base is None or abs(_edge_normal(F[low], base) @ up) < parallel:
                        continue
                    depth = _drop(m, low, wall, high, self.tol, frame=frame)
                    if depth is not None and lower <= depth <= upper:
                        hits.setdefault(low, []).append((wall, high, depth))

        # 只从有截面证据的下沿起步，沿同一平台扩展。分型面和已标功能面不在 free 中。
        visited = set()
        blocked = slide_seeds | {w for rows in hits.values() for w, _, _ in rows}
        protected = blocked.union(hits)
        weights = cfg["weights"]
        typical_min, typical_max = cfg["typical_drop_mm"]
        for start in sorted(hits):
            if start in visited or start in blocked:
                continue
            queue = [start]
            visited.add(start)
            for i in queue:
                for j in m.neighbors(i):
                    if j in visited or j in blocked or j not in self.free:
                        continue
                    if _fold(m.edge(i, j)) > self.cfg["max_turn_deg"]:
                        continue
                    if j not in hits and abs(np.mean(F[j].sample_normals @ pull)) < self.cfg["min_band_nz"]:
                        continue
                    if abs(F[i].normal @ F[j].normal) < parallel:
                        continue
                    visited.add(j)
                    queue.append(j)
            body = set(queue)
            links = [(i, w, h, d) for i in queue for w, h, d in hits.get(i, ())]
            walls = {w for _, w, _, _ in links}
            high_faces = {h for _, _, h, _ in links}
            area = sum(F[i].area for i in queue)
            if area < min_area * cfg["min_area_factor"]:
                continue
            # 四周全为回到分型面的短壁时先留给封闭凹槽。窄长排气结构留给排气联动。
            boundary = self._neighbors(body)
            if not boundary - walls:
                continue
            depth = float(np.median([d for _, _, _, d in links]))
            perimeter = sum(m.edge(i, j).length for i in queue for j in m.neighbors(i)
                            if j not in body)
            if 2 * area < perimeter * depth * cfg["min_width_step_ratio"]:
                continue
            evidence = {
                "typical_drop": typical_min <= depth <= typical_max,
                "near_edge": any(near_edge(F[i]) for i in queue),
                "continuous": len(walls) > 1,
                "broad": area >= min_area,
            }
            score = sum(weights[key] for key, present in evidence.items() if present)
            region = self._register("外围退让带", body, walls, upper, depth, protected=protected)
            region.parting_evidence = {
                "source": "PARTING_SHORT_WALL", "score": score,
                "parting_faces": sorted(high_faces), "wall_faces": sorted(walls),
                "lower_faces": sorted(body & hits.keys()), "step_height": round(depth, 3),
                "signals": {k: bool(v) for k, v in evidence.items()},
            }
        self.regions.sort(key=lambda r: (-r.parting_evidence["score"], r.seed))

    def _bands(self):
        F, cfg, m = self.faces, self.cfg, self.model
        margin = self.short * cfg["edge_band_ratio"]
        width = self.short * cfg["max_step_ratio"]
        lower, upper = cfg["offset_range"] or (self.tol, width)
        def near_edge(f):
            return (min((f.bbox_min-m.bbox_min)[:2]) <= margin or
                    min((m.bbox_max-f.bbox_max)[:2]) <= margin)

        min_area = cfg["min_band_area_ratio"] * self.short**2
        parting = {i for i, label in self.labels.items() if label == "分型面" and i in F}
        if parting:
            self._parting_bands(parting, lower, upper, min_area, near_edge)
        # 兼容无分型面和只确认了部分分型面的会话。已定位区域不能重复成为外沿种子。
        occupied = {i for r in self.regions for i in r.roles}
        available = self.free - occupied
        pool = {i for i in available if abs(F[i].nz) >= cfg["min_band_nz"]
                and near_edge(F[i])}
        while pool:
            start = min(pool)
            pool.remove(start)
            queue = [start]
            for i in queue:
                for j in m.neighbors(i):
                    if (j in pool and _fold(m.edge(i, j)) <= cfg["max_turn_deg"]
                            and (F[i].zmax-F[i].zmin <= self.tol) == (F[j].zmax-F[j].zmin <= self.tol)):
                        queue.append(j)
                        pool.remove(j)
            if max(F[i].area for i in queue) < min_area:
                continue
            body = set(queue)
            walls = {}
            for i in queue:
                for j in m.neighbors(i):
                    if j not in available or abs(F[j].nz) > cfg["wall_nz"] or j in walls:
                        continue
                    span = max((F[j].bbox_max-F[j].bbox_min)[:2])
                    if span <= self.tol or F[j].area > span * upper:
                        continue
                    for k in m.neighbors(j):
                        if k in body or k in occupied or abs(F[k].nz) < cfg["min_band_nz"]:
                            continue
                        if self.labels.get(k) not in (None, "分型面"):
                            continue
                        if F[i].zmax-F[i].zmin <= self.tol and F[k].zmax-F[k].zmin > self.tol:
                            continue
                        drop = _drop(m, i, j, k, self.tol)
                        if drop is not None and lower <= drop <= upper:
                            walls[j] = drop
                            break
            if walls:
                # 同一条退让带也会被局部平台截断。只附加共边的薄立壁，不跨到平台。
                rim = set(walls)
                for j in self._neighbors(body) & available:
                    if abs(F[j].nz) > cfg["wall_nz"]:
                        continue
                    span = max((F[j].bbox_max-F[j].bbox_min)[:2])
                    if span > self.tol and F[j].area <= span * width:
                        rim.add(j)
                self._register("外围退让带", body, rim, width,
                               float(np.median(list(walls.values()))), protected=occupied)

    def _vent_contact_context(self):
        owners: dict[int, set[int]] = {}
        for region in self.regions:
            for fid in region.roles:
                owners.setdefault(int(fid), set()).add(int(region.seed))
        confirmed = {int(fid) for fid, label in self.labels.items()
                     if label == "避空面"}
        known = set(owners) | confirmed
        return owners, known

    def _add_vent_region(self, result: dict, *, auto: bool = False):
        seed = int(result["seed"])
        for region in self.regions:
            if getattr(region, "vent_evidence", None) and region.seed == seed:
                return region
        evidence = dict(result["evidence"])
        region = Region(
            kind="排气关联避空", seed=seed, roles=dict(result["roles"]),
            scale=float(evidence.get("depth") or 0.0), references=(), slides=(),
            auto=bool(auto), basis=dict(result["basis"]),
            reliable_seeds=tuple(sorted(int(x) for x in result["floor_faces"])),
            vent_evidence=evidence,
        )
        self.regions.append(region)
        return region

    def _vent_linked_clearances(self):
        """第四阶段：从已识别避空区域的边界发现关联二级排气槽。"""
        cfg = vent_config(self.params)
        if not cfg or not bool(cfg.get("enabled", True)):
            return
        started = time.perf_counter()
        owners, known = self._vent_contact_context()
        occupied = {int(f) for region in self.regions for f in region.roles}
        available = set(self.free) - occupied - set(getattr(self, "transition_blocked", {}) or {})
        candidates = set()
        for fid in known:
            for nb in self.model.neighbors(fid):
                if nb in available:
                    candidates.add(nb)
        diag = self.vent_diagnostics
        diag["candidate_source"] = "known_clearance_boundary"
        diag["source_faces"] = sorted(known)
        diag["boundary_candidates"] = len(candidates)
        seen_floors = set()
        for cand in sorted(candidates):
            if cand not in available:
                continue
            if not quick_vent_prefilter(self.model, self.params, cand, available):
                continue
            diag["prefiltered"] += 1
            result, detail = analyze_vent_groove(
                self.model, self.params, cand,
                known_roles=known, role_owners=owners,
                available=available, labels=self.labels,
                removed=self.removed_seeds,
                source="known_clearance_boundary")
            diag["evaluated"] += 1
            if result is None:
                diag["rejected"].append(detail)
                continue
            key = frozenset(int(x) for x in result["floor_faces"])
            if key in seen_floors:
                continue
            region = self._add_vent_region(result, auto=True)
            seen_floors.add(key)
            available.difference_update(int(x) for x in result["roles"])
            diag["accepted"] += 1
            diag.setdefault("accepted_regions", []).append({
                "seed": region.seed,
                "floor_faces": list(result["floor_faces"]),
                "parent_region_seeds": list(region.vent_evidence.get(
                    "parent_region_seeds") or ()),
                "width": region.vent_evidence.get("width"),
                "depth": region.vent_evidence.get("depth"),
                "primary_faces": (region.vent_evidence.get("primary_vent") or {}).get(
                    "faces", []),
            })
        diag["elapsed_s"] = round(time.perf_counter() - started, 4)

    def _additional_vent_clearances(self):
        """局部避空完成后再查一次短槽和隔壁槽，不沿排气槽自身向外递推。"""
        refs = [r.vent_evidence for r in self.regions if r.vent_evidence.get("primary_vent")]
        if not refs:
            return
        cfg = vent_config(self.params)
        started = time.perf_counter()
        diag = self.vent_diagnostics
        owners, known = self._vent_contact_context()
        known -= {i for r in self.regions if r.vent_evidence for i in r.roles}
        available = self.free - owners.keys() - self.transition_blocked.keys()
        candidates = {n for i in known for n in self.model.neighbors(i) if n in available}
        if candidates:
            def comparable(ev):
                def close(a, b):
                    return min(a, b) > 0 and max(a, b) <= min(a, b) * cfg["similarity_ratio"]
                return any(close(ev["width"], ref["width"]) and close(ev["depth"], ref["depth"])
                           and close(ev["primary_vent"]["depth"], ref["primary_vent"]["depth"])
                           for ref in refs)

            via = {}
            for wall in candidates & available:
                if abs(self.faces[wall].nz) > self.params["geometry"]["up_facing_nz"]:
                    continue
                for n in self.model.neighbors(wall):
                    if n in available and n not in candidates:
                        via.setdefault(n, set()).add(wall)
            for cand in sorted(candidates | via.keys()):
                if cand not in available:
                    continue
                if cand in candidates:
                    extra = short_vent(self.model, self.params, cand, known, owners, available,
                                       self.labels, self.removed_seeds)
                else:
                    if not quick_vent_prefilter(self.model, self.params, cand, available):
                        continue
                    extra, _ = analyze_vent_groove(
                        self.model, self.params, cand, known_roles=known, role_owners=owners,
                        available=available, labels=self.labels, removed=self.removed_seeds,
                        source="across_end_wall")
                    if extra and extra["evidence"].get("primary_vent"):
                        ev = extra["evidence"]
                        lo, hi = cfg["contact_angle_deg"]
                        links = [w for w in via[cand] if w in available and w not in extra["roles"]
                                 and lo <= self.model.edge(cand,w).bend_deg <= hi
                                 and self.model.edge(cand,w).length >= ev["width"] * cfg["sidewall_coverage_min"]]
                        parents = {p for w in links for n in self.model.neighbors(w) if n in known
                                   for p in owners.get(n, ())}
                        if not parents:
                            continue
                        ev["parent_region_seeds"] = sorted(parents)
                        ev["bridge_walls"] = sorted(links)
                if not extra or not extra["evidence"].get("primary_vent") or not comparable(extra["evidence"]):
                    continue
                self._add_vent_region(extra, auto=True)
                available.difference_update(extra["roles"])
                diag["accepted"] += 1
                diag.setdefault("accepted_regions", []).append({
                    "seed": extra["seed"], "floor_faces": extra["floor_faces"],
                    "primary_faces": extra["evidence"]["primary_vent"]["faces"],
                    "source": extra["evidence"]["source"]})
        diag["elapsed_s"] = round(diag["elapsed_s"] + time.perf_counter() - started, 4)

    def _vent_from_seed(self, seed: int, source: str = "manual_seed"):
        if not hasattr(self, "model") or seed not in self.faces:
            return None
        cfg = vent_config(self.params)
        if not cfg or not bool(cfg.get("enabled", True)):
            return None
        owners, known = self._vent_contact_context()
        occupied = {int(f) for region in self.regions for f in region.roles}
        available = set(self.free) - occupied - set(getattr(self, "transition_blocked", {}) or {})
        if seed not in available:
            return None
        result, _ = analyze_vent_groove(
            self.model, self.params, seed, known_roles=known,
            role_owners=owners, available=available, labels=self.labels,
            removed=self.removed_seeds, source=source)
        if result is None:
            return None
        return self._add_vent_region(result, auto=False)

    def _discover_similar_vents(self, ref):
        """直接点击二级槽底时，在全模补找尚未与已识别区域连接的同类槽。"""
        if getattr(self, "_vent_similar_scanned", False):
            return
        self._vent_similar_scanned = True
        cfg = vent_config(self.params)
        if not cfg or not bool(cfg.get("enabled", True)):
            return
        ref_evidence = getattr(ref, "vent_evidence", None) or {}
        owners, known = self._vent_contact_context()
        occupied = {int(f) for region in self.regions for f in region.roles}
        blocked = set(getattr(self, "transition_blocked", {}) or {})
        available = set(self.free) - occupied - blocked
        seen_floors = {
            frozenset(int(x) for x in (getattr(region, "vent_evidence", {}) or {}).get(
                "floor_faces", ()))
            for region in self.regions
            if getattr(region, "vent_evidence", None)
        }
        for fid in sorted(list(self.free - occupied - blocked)):
            if fid not in available:
                continue
            if not quick_vent_prefilter(self.model, self.params, fid, available):
                continue
            result, _ = analyze_vent_groove(
                self.model, self.params, fid, known_roles=known,
                role_owners=owners, available=available, labels=self.labels,
                removed=self.removed_seeds, source="seed_similarity_scan")
            if result is None:
                continue
            key = frozenset(int(x) for x in result["floor_faces"])
            if key in seen_floors:
                continue
            if not vent_profile_similarity(ref_evidence, result["evidence"], cfg):
                continue
            self._add_vent_region(result, auto=True)
            seen_floors.add(key)
            available.difference_update(int(x) for x in result["roles"])

    def match(self, i):
        for r in self.regions:
            if i in r.roles or i in r.references:
                return r
        if hasattr(self, "model") and hasattr(self, "faces"):
            region = self._vent_from_seed(int(i))
            if region is not None:
                return region
        raise ValueError(f"面 {i} 未找到避空结构，请点外沿低台阶、局部退让平台、立壁或排气关联槽底")

    def search(self, seed=None):
        regions = self.regions
        if seed is not None:
            if self.labels.get(seed) == "行位槽":
                regions = [r for r in regions if seed in r.slides]
            else:
                ref = self.match(seed)
                if getattr(ref, "vent_evidence", None):
                    self._discover_similar_vents(ref)
                    cfg = vent_config(self.params)
                    removed = set(getattr(self, "removed_seeds", ()) or ())
                    vents = []
                    for r in self.regions:
                        evidence = getattr(r, "vent_evidence", None)
                        if not evidence:
                            continue
                        if r.seed in removed or (
                                set(getattr(r, "reliable_seeds", ()) or ()) & removed):
                            continue
                        if r is ref or vent_profile_similarity(
                                ref.vent_evidence, evidence, cfg):
                            vents.append(r)
                    vents.sort(key=lambda r: r is not ref)
                    regions = vents
                else:
                    ratio = self.cfg["similarity_ratio"]
                    base = [r for r in regions if r.kind == ref.kind
                            and ref.scale / ratio <= r.scale <= ref.scale * ratio]
                    selected_seeds = {r.seed for r in base}
                    seed_kind = {}
                    for region in self.regions:
                        seed_kind.setdefault(int(region.seed), region.kind)
                    linked = []
                    for r in self.regions:
                        evidence = getattr(r, "vent_evidence", None)
                        if not evidence:
                            continue
                        parents = set(evidence.get("parent_region_seeds") or ())
                        if parents & selected_seeds or (
                                ref.kind != "排气关联避空"
                                and any(seed_kind.get(int(p)) == ref.kind
                                        for p in parents)):
                            linked.append(r)
                    regions = base + [r for r in linked if r not in base]
                    regions.sort(key=lambda r: r is not ref)
        candidates = []
        for r in regions:
            item = {
                "face": r.seed, "kind": r.kind,
                "reference_faces": list(r.references),
                "slide_neighbors": list(r.slides),
                "face_count": len(r.roles),
                "auto": bool(r.auto),
                "slide_id": getattr(r, "slide_id", None),
                "reliable_seeds": list(getattr(r, "reliable_seeds", ())),
                "pending_seed_faces": list(getattr(r, "pending_seeds", ())),
                "transition_face_count": len(getattr(r, "transition_faces", ())),
                "connector_face_count": len(getattr(r, "connector_faces", ())),
                "vent_width": (getattr(r, "vent_evidence", None) or {}).get("width"),
                "vent_depth": (getattr(r, "vent_evidence", None) or {}).get("depth"),
            }
            if getattr(r, "parting_evidence", None):
                item["parting_evidence"] = r.parting_evidence
            if getattr(r, "relief_evidence", None):
                item["relief_evidence"] = r.relief_evidence
            if getattr(r, "vent_evidence", None):
                item["vent_evidence"] = r.vent_evidence
                item["primary_vent"] = r.vent_evidence.get("primary_vent")
            item[r.dimension] = round(r.scale, 3)
            candidates.append(item)
        return {"seeds": [r.seed for r in regions], "candidates": candidates}

    def plan(self, seeds, *, include_local_relief=None, removed_seeds=()):
        # 单处生成只处理指定区域。全局扩散先保留前三阶段，再按开关补入局部组。
        selected = {}
        matched = {i: self.match(i) for i in dict.fromkeys(seeds)}
        for region in matched.values():
            if include_local_relief is not None and region.relief_evidence:
                continue
            selected.setdefault(region.seed, region)

        if include_local_relief:
            excluded = set(removed_seeds) - {r.seed for r in matched.values()}
            for region in self.regions:
                if region.relief_evidence and region.seed not in excluded:
                    selected.setdefault(region.seed, region)

        # 第四阶段不依赖局部避空开关：选中的常规区域自动合并其关联二级排气槽。
        excluded_seeds = {int(x) for x in (removed_seeds or ())}
        persisted_removed = set(getattr(self, "removed_seeds", ()) or ())
        parent_seeds = {r.seed for r in selected.values()
                        if not getattr(r, "vent_evidence", None)}
        parent_kind = {}
        for region in self.regions:
            parent_kind.setdefault(int(region.seed), region.kind)
        include_outer_band_vents = any(
            parent_kind.get(int(seed)) == "外围退让带" for seed in parent_seeds)
        if parent_seeds:
            for region in self.regions:
                evidence = getattr(region, "vent_evidence", None)
                if not evidence:
                    continue
                members = set(getattr(region, "reliable_seeds", ()) or ()) | {region.seed}
                if (members & excluded_seeds) or (members & persisted_removed):
                    continue
                parents = set(evidence.get("parent_region_seeds") or ())
                linked = bool(parents & parent_seeds)
                if not linked and include_outer_band_vents:
                    linked = any(parent_kind.get(int(p)) == "外围退让带" for p in parents)
                if linked:
                    selected.setdefault(region.seed, region)
        if not selected and seeds and include_local_relief is False:
            raise ValueError("当前只有局部退让种子，请勾选局部避空或选择常规种子")

        roles, refs, slides, groups = {}, set(), set(), []
        starts, chosen = list(selected), list(selected.values())
        extra = set()
        for r in chosen:
            if r.relief_evidence and include_local_relief:
                extra.update(r.roles.keys() - roles.keys())
            roles.update(r.roles)
            refs.update(r.references)
            slides.update(r.slides)
            groups.append({
                "kind": r.kind, "seed": r.seed, "auto": bool(r.auto),
                "slide_id": getattr(r, "slide_id", None),
                "reliable_seeds": list(getattr(r, "reliable_seeds", ())),
                "pending_seeds": list(getattr(r, "pending_seeds", ())),
                "transition_faces": list(getattr(r, "transition_faces", ())),
                "connector_faces": list(getattr(r, "connector_faces", ())),
                "removed_seeds": list(getattr(r, "removed_seeds", ())),
                **({"relief_evidence": r.relief_evidence} if r.relief_evidence else {}),
                **({"parting_evidence": r.parting_evidence} if getattr(r, "parting_evidence", None) else {}),
                **({"vent_evidence": r.vent_evidence} if getattr(r, "vent_evidence", None) else {}),
                r.dimension: round(r.scale, 3),
            })
        if not starts:
            raise ValueError("请先选择避空面种子")
        basis = {}
        pending = set()
        transition, connector = set(), set()
        instance_summaries = []
        for r in chosen:
            for face, item in (getattr(r, "basis", {}) or {}).items():
                basis.setdefault(int(face), dict(item))
            pending.update(getattr(r, "pending_seeds", ()) or ())
            pending.update(int(k) for k in (getattr(r, "pending_review", {}) or {}))
            transition.update(getattr(r, "transition_faces", ()) or ())
            connector.update(getattr(r, "connector_faces", ()) or ())
            if getattr(r, "slide_id", None):
                instance_summaries.append({
                    "slide_id": r.slide_id,
                    "reliable_seeds": list(getattr(r, "reliable_seeds", ())),
                    "pending_seeds": list(getattr(r, "pending_seeds", ())),
                    "transition_faces": list(getattr(r, "transition_faces", ())),
                    "connector_faces": list(getattr(r, "connector_faces", ())),
                    "face_count": len(r.roles),
                })
        auto = set(getattr(self, "auto_seed_faces", ()) or ()) | set(self.slide_seeds)
        auto_in_roles = sorted(f for f in auto if f in roles and f not in getattr(self, "removed_seeds", set()))
        vent_regions = [r for r in chosen if getattr(r, "vent_evidence", None)]
        vent_evidence = {str(r.seed): r.vent_evidence for r in vent_regions}
        primary_candidates = [
            r.vent_evidence.get("primary_vent") for r in vent_regions
            if r.vent_evidence.get("primary_vent")
        ]
        stop_reasons = {}
        for evidence in vent_evidence.values():
            for fid, info in (evidence.get("stop_faces") or {}).items():
                try:
                    key = int(fid)
                except (TypeError, ValueError):
                    continue
                stop_reasons.setdefault(key, info.get("reason_code") or "CLEARANCE_BOUNDARY")
        for fid, label in getattr(self, "labels", {}).items():
            if label in ("排气口", "平面排气口", "曲面排气口"):
                stop_reasons.setdefault(int(fid), "CONFIRMED_VENT_BARRIER")
        # 其他区域的相切补面可能再次选中槽口。浅台与浅壁保留给排气口。
        reserved = {fid for fid, reason in stop_reasons.items()
                    if reason in ("PRIMARY_VENT_FLOOR", "PRIMARY_VENT_SIDEWALL", "CONFIRMED_VENT_BARRIER")}
        if reserved:
            starts = [i for i in starts if i not in reserved]
            if not starts:
                raise ValueError("所选面属于一级排气口，请点相连的二级避空槽")
            for i in reserved:
                roles.pop(i, None)
            extra -= reserved
            transition -= reserved
            connector -= reserved
        transition_rejections = {
            str(int(fid)): dict(detail) for fid, detail in
            sorted((getattr(self, "transition_blocked", {}) or {}).items())
        }
        for fid, detail in (getattr(self, "transition_blocked", {}) or {}).items():
            stop_reasons.setdefault(int(fid),
                                    detail.get("reason_code") or "TANGENT_SHORT_EDGE_BRIDGE")
        return starts, {
            "roles": roles, "groups": groups, "reference_faces": sorted(refs),
            "selected_seeds": [i for i, r in matched.items() if r.seed in selected],
            "local_additions": sorted(extra),
            "slide_neighbors": sorted(slides),
            "slide_seed_faces": auto_in_roles,
            "slide_instances": instance_summaries,
            "slide_face_basis": {str(f): item for f, item in sorted(basis.items())},
            "pending_chamfer_faces": sorted(x for x in pending if x not in roles),
            "transition_faces": sorted(transition),
            "connector_faces": sorted(connector),
            "removed_seed_faces": sorted(getattr(self, "removed_seeds", ()) or ()),
            "vent_seed_faces": sorted(r.seed for r in vent_regions),
            "vent_auto_seed_faces": sorted(r.seed for r in vent_regions if r.auto),
            "vent_evidence": vent_evidence,
            "primary_vent_candidates": primary_candidates,
            "vent_diagnostics": dict(getattr(self, "vent_diagnostics", {}) or {}),
            "vent_stop_faces": sorted(stop_reasons),
            "stop_reasons": stop_reasons,
            "tangent_transition_rejections": transition_rejections,
        }
