"""倒角面半自动识别与加工归层。

公共检测能力独立于任何人工颜色/面号：

1. 从面边界寻找两条主要支撑侧边，合并共面/连续支撑面组；
2. 沿局部棱边切向取多个横截面，用两侧支撑面拟合还原原始锐边；
3. 横截面近直线判为斜倒角，近圆弧判为圆倒角，测量退让量/
   真实带宽/角度或半径/残差；
4. 沿连续倒角带分组，主体确定后补转角连接面；
5. 按当前功能标注、人工增删和区域策略给出默认归属、待确认原因
   与最终写层面。
"""
from __future__ import annotations

import math
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field

import numpy as np

from .geometry import Model
from .patches import CONTINUOUS, COPLANAR

SLANT = "斜倒角"
ROUND = "圆倒角"
CONNECTOR = "连接面"
ORDINARY = "普通功能面"
CHAMFER_TYPES = (SLANT, ROUND)

DEFAULT_PARAMS = {
    "min_face_area": 0.02,
    "max_face_area_ratio": 0.02,
    "min_support_edge_length": 0.5,
    "support_edge_ratio": 0.25,
    "max_side_edge_skew_deg": 35.0,
    "min_side_opposition": 0.15,
    "max_width_length_ratio": 3.0,
    "min_length": 0.5,
    "inside_width_margin_ratio": 0.05,
    "min_inside_ratio": 0.5,
    "section_count": 5,
    "section_margin_ratio": 0.12,
    "line_residual_abs": 0.08,
    "line_residual_width_ratio": 0.06,
    "round_residual_abs": 0.08,
    "round_residual_radius_ratio": 0.06,
    "round_improvement_ratio": 0.35,
    "round_max_radius_chord_ratio": 25.0,
    "min_radius": 0.05,
    "min_boundary_bend_deg": 3.0,
    "max_setback_width_ratio": 8.0,
    "min_section_ratio": 0.5,
    "dimension_rel_tol": 0.35,
    "dimension_abs_tol": 0.5,
    "angle_abs_tol_deg": 8.0,
    "radius_rel_tol": 0.35,
    "radius_abs_tol": 0.5,
    "seed_rel_tol": 0.30,
    "seed_abs_tol": 0.5,
    "seed_angle_tol_deg": 8.0,
    "decision_min_fit_quality": 0.6,
    "decision_max_width_cv": 0.8,
    "exposure_samples": 7,
    "exposure_min_distance": 1.5,
    "exposure_max_distance": 25.0,
    "exposure_width_factor": 2.5,
    "exposed_open_ratio": 0.5,
    "exposure_epsilon": 1e-3,
    "outer_bbox_tolerance": 0.1,
    "outer_support_bbox_tolerance": 0.1,
    "connector_max_width_factor": 3.0,
    "connector_max_area_ratio": 1.0,
    "connector_min_shared_ratio": 0.25,
}


def load_chamfer_context(model):
    """Optional test fixture keyed by STEP entity, never a source of chamfer answers."""
    import hashlib
    import json
    from pathlib import Path

    path = Path(model.path)
    if path.suffix.lower() not in (".stp", ".step"):
        return {}
    context = path.with_suffix(".chamfer-context.json")
    if not context.is_file():
        return {}
    if context.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("倒角测试标签文件过大")
    data = json.loads(context.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or data.get("format") != "FeatProp.chamfer.context.v1":
        raise ValueError("倒角测试标签格式不正确")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != data.get("sha256"):
            raise ValueError("倒角测试标签与 STEP 不匹配，请检查同名 .chamfer-context.json")
    labels = data.get("labels")
    allowed = {"胶位面", "分型面", "行位槽", "镶件位", "避空面", "虎口"}
    if not isinstance(labels, dict) or labels.keys() - allowed:
        raise ValueError("倒角测试仅支持预先给定的功能面标签")
    by_step = {}
    for label, entities in labels.items():
        if not isinstance(entities, list):
            raise ValueError("功能面标签需提供 STEP 实体号列表")
        for entity in entities:
            if type(entity) is not int or entity <= 0 or entity in by_step:
                raise ValueError("倒角测试标签的 STEP 实体号无效或重复")
            by_step[entity] = label
    return {i: by_step[f.step_face_id] for i, f in model.faces.items()
            if f.step_face_id in by_step}


def _cp(params: dict) -> dict:
    out = dict(DEFAULT_PARAMS)
    out.update(params.get("chamfer") or {})
    return out


def chamfer_config(params: dict) -> dict:
    """Merged chamfer thresholds for callers reusing face measurement."""
    return _cp(params)


def _cross3(a, b):
    # Both vectors are 3D here. Avoid numpy.cross axis dispatch per section.
    return np.array([a[1] * b[2] - a[2] * b[1],
                     a[2] * b[0] - a[0] * b[2],
                     a[0] * b[1] - a[1] * b[0]])


def _unit(v):
    n = float(np.linalg.norm(v))
    return np.asarray(v, dtype=float) / n if n > 1e-12 else np.zeros(3)


def _face_normal(f) -> np.ndarray:
    n = np.asarray(f.normal, dtype=float)
    length = float(np.linalg.norm(n))
    return n / length if length > 1e-12 else np.zeros(3)


def _points(f) -> np.ndarray:
    return f.tris.reshape(-1, 3) if len(f.tris) else np.asarray(f.samples, dtype=float)


def _support_group(m: Model, fid: int) -> tuple[int, ...]:
    """Merge coplanar / continuous fragments of a support face."""
    members = {fid}
    for kind in (COPLANAR, CONTINUOUS):
        for shell in m.shells_for(fid, kind):
            members.update(shell.faces)
    return tuple(sorted(members))


def _median(values, default=None):
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return default
    return float(np.median(vals))


def _close(a, b, rel, ab) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= max(float(ab), float(rel) * max(abs(float(a)), abs(float(b))))


# ------------------------------------------------------------------ 边界与截面
@dataclass
class _SideCluster:
    primary: int
    faces: tuple[int, ...]
    length: float
    edge_dir: np.ndarray
    edge_mid: np.ndarray
    side_vec: np.ndarray
    etype: str
    bend: float
    segments: int = 1


def _neighbor_records(m: Model, fid: int):
    """Boundary neighbour clusters of face ``fid``, grouped by side."""
    face = m.faces[fid]
    raw = []
    for nb in m.neighbors(fid):
        edge = m.edge(fid, nb)
        lens, dirs, mids = [], [], []
        for ei in edge.edge_ids:
            te = m.topology_edges.get(ei)
            if te is None or len(te.endpoints) < 2:
                continue
            p0 = np.asarray(te.endpoints[0], dtype=float)
            p1 = np.asarray(te.endpoints[1], dtype=float)
            delta = p1 - p0
            dist = float(np.linalg.norm(delta))
            if dist < 1e-7:
                # Closed circle / seam: cannot use as a long straight side.
                continue
            L = float(te.length or dist)
            lens.append(L)
            dirs.append(delta / dist * L)
            mids.append((p0 + p1) * 0.5 * L)
        if not lens:
            continue
        total = sum(lens)
        if total <= 0:
            continue
        edir = _unit(np.sum(dirs, axis=0))
        if not np.any(edir):
            continue
        emid = np.sum(mids, axis=0) / total
        sv = emid - face.centroid
        sv = sv - float(np.dot(sv, edir)) * edir
        sv = _unit(sv)
        if not np.any(sv):
            continue
        raw.append({
            "primary": nb,
            "faces": _support_group(m, nb),
            "length": total,
            "edge_dir": edir,
            "edge_mid": emid,
            "side_vec": sv,
            "etype": edge.etype,
            "bend": edge.bend_deg,
        })
    # Cluster coplanar side fragments that sit on the same side of the face.
    clusters: list[_SideCluster] = []
    cos_dir = math.cos(math.radians(25.0))
    for rec in raw:
        matched = False
        for c in clusters:
            if (abs(float(c.edge_dir @ rec["edge_dir"])) >= cos_dir
                    and float(c.side_vec @ rec["side_vec"]) >= 0.65
                    and abs(c.length - rec["length"]) <= max(c.length, rec["length"])):
                # Weighted direction (orient rec to cluster direction sign).
                sign = 1.0 if float(c.edge_dir @ rec["edge_dir"]) >= 0 else -1.0
                d = c.edge_dir * c.length + rec["edge_dir"] * rec["length"] * sign
                if np.any(d):
                    c.edge_dir = _unit(d)
                c.edge_mid = (c.edge_mid * c.length + rec["edge_mid"] * rec["length"]) / (c.length + rec["length"])
                c.side_vec = _unit(c.side_vec * c.length + rec["side_vec"] * rec["length"])
                c.length += rec["length"]
                c.faces = tuple(sorted(set(c.faces) | set(rec["faces"])))
                c.segments += 1
                if rec["etype"] != "tangent":
                    c.etype = rec["etype"]
                    c.bend = rec["bend"]
                matched = True
                break
        if not matched:
            clusters.append(_SideCluster(
                rec["primary"], rec["faces"], rec["length"], rec["edge_dir"],
                rec["edge_mid"], rec["side_vec"], rec["etype"], rec["bend"]))
    clusters.sort(key=lambda c: (-c.length, c.primary))
    return clusters


def _slice_points(face, origin, T, W, N, t):
    """Intersect a face mesh with a section plane, returning 2D (u, v) points."""
    tris = face.tris
    if len(tris):
        s = (tris - origin) @ T - t
        crossing = (s.min(axis=1) <= 1e-9) & (s.max(axis=1) >= -1e-9)
        if not np.any(crossing):
            return []
        # Process dense section cuts in a single array operation. Flatten in
        # triangle, edge order to retain the same endpoint and grouping choices.
        if np.count_nonzero(crossing) > 8:
            cut = s[crossing]
            left, edge = np.nonzero(((cut <= 0) & (cut[:, [1, 2, 0]] >= 0)) |
                                    ((cut >= 0) & (cut[:, [1, 2, 0]] <= 0)))
            if not len(left):
                return []
            other = (edge + 1) % 3
            d = cut[left, edge] - cut[left, other]
            u = np.divide(cut[left, edge], d, out=np.zeros_like(d), where=np.abs(d) >= 1e-12)
            mesh = tris[crossing]
            a = mesh[left, edge]
            points = a + u[:, None] * (mesh[left, other] - a) - origin
            uv = np.column_stack((points @ W, points @ N))
            _, unique = np.unique(np.round(uv, 6), axis=0, return_index=True)
            return uv[np.sort(unique)]
        out = []
        for tri, ss in zip(tris[crossing], s[crossing]):
            for i, j in ((0, 1), (1, 2), (2, 0)):
                a, b = float(ss[i]), float(ss[j])
                if (a <= 0.0 <= b) or (b <= 0.0 <= a):
                    if abs(a - b) < 1e-12:
                        p = tri[i]
                    else:
                        p = tri[i] + (a / (a - b)) * (tri[j] - tri[i])
                    rel = p - origin
                    out.append((float(rel @ W), float(rel @ N)))
        # Deduplicate shared mesh vertices.
        uniq = []
        seen = set()
        for u, v in out:
            key = (round(u, 6), round(v, 6))
            if key not in seen:
                seen.add(key)
                uniq.append((u, v))
        return uniq
    pts = np.asarray(face.samples, dtype=float)
    if not len(pts):
        return []
    rel = pts - origin
    sel = np.abs(rel @ T - t) <= 0.5
    return [(float(p @ W), float(p @ N)) for p in rel[sel]]


def _fit_line(pts):
    arr = np.asarray(pts, dtype=float)
    mean = arr.mean(axis=0)
    centered = arr - mean
    if len(arr) < 2:
        return None
    try:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    direction = vt[0]
    normal = np.array([-direction[1], direction[0]])
    dist = np.abs(centered @ normal)
    return {"mean": mean, "dir": direction, "residual": float(dist.max()),
            "rms": float(np.sqrt(np.mean(dist ** 2))), "n": len(arr)}


def _fit_circle(pts):
    arr = np.asarray(pts, dtype=float)
    if len(arr) < 3:
        return None
    if np.linalg.matrix_rank(arr - arr.mean(axis=0), tol=1e-7) < 2:
        return None
    A = np.column_stack((2.0 * arr[:, 0], 2.0 * arr[:, 1], np.ones(len(arr))))
    b = (arr ** 2).sum(axis=1)
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy = float(sol[0]), float(sol[1])
    r2 = float(sol[2]) + cx * cx + cy * cy
    if not math.isfinite(r2) or r2 <= 0:
        return None
    radius = math.sqrt(r2)
    if not math.isfinite(radius) or radius <= 0:
        return None
    d = np.linalg.norm(arr - np.array([cx, cy]), axis=1)
    res = np.abs(d - radius)
    return {"center": np.array([cx, cy]), "radius": radius,
            "residual": float(res.max()), "rms": float(np.sqrt(np.mean(res ** 2))),
            "n": len(arr)}


def _support_normal_near(face, point3, fallback):
    samples = face.samples
    if len(samples) and len(face.sample_normals):
        idx = int(np.argmin(np.linalg.norm(samples - point3, axis=1)))
        return _unit(face.sample_normals[idx])
    return _unit(fallback)


def _intersect_2d(pa, da, pb, db):
    det = float(da[0] * db[1] - da[1] * db[0])
    if abs(det) < math.sin(math.radians(3.0)):
        return None
    delta = pb - pa
    s = float((delta[0] * db[1] - delta[1] * db[0]) / det)
    return pa + s * da


def _evaluate_section(m: Model, fid: int, side_a: _SideCluster, side_b: _SideCluster,
                      T: np.ndarray, W: np.ndarray, N: np.ndarray, origin: np.ndarray,
                      t: float, cp: dict, mesh_deflection: float):
    face = m.faces[fid]
    pts = _slice_points(face, origin, T, W, N, t)
    if len(pts) < 2:
        return None
    arr = np.asarray(pts, dtype=float)
    pa = arr[int(np.argmin(arr[:, 0]))]
    pb = arr[int(np.argmax(arr[:, 0]))]
    chord = float(np.linalg.norm(pb - pa))
    if chord <= max(1e-4, 2.0 * mesh_deflection):
        return None
    # Support lines in section: plane containing T and support normal.
    pa3 = origin + pa[0] * W + pa[1] * N + t * T
    pb3 = origin + pb[0] * W + pb[1] * N + t * T
    nsa = _support_normal_near(m.faces[side_a.primary], pa3, m.faces[side_a.primary].normal)
    nsb = _support_normal_near(m.faces[side_b.primary], pb3, m.faces[side_b.primary].normal)
    da3 = _unit(_cross3(nsa, T))
    db3 = _unit(_cross3(nsb, T))
    da2 = np.array([float(da3 @ W), float(da3 @ N)])
    db2 = np.array([float(db3 @ W), float(db3 @ N)])
    if not np.any(np.abs(da2) > 1e-7) or not np.any(np.abs(db2) > 1e-7):
        return None
    da2 = _unit(np.array([da2[0], da2[1], 0.0]))[:2]
    db2 = _unit(np.array([db2[0], db2[1], 0.0]))[:2]
    corner = _intersect_2d(pa, da2, pb, db2)
    if corner is None:
        return None
    setback_a = float(np.linalg.norm(corner - pa))
    setback_b = float(np.linalg.norm(corner - pb))
    if max(setback_a, setback_b) > cp["max_setback_width_ratio"] * max(chord, 1e-6):
        return None
    line = _fit_line(arr)
    circle = _fit_circle(arr)
    if line is None:
        return None
    line_tol = max(cp["line_residual_abs"], cp["line_residual_width_ratio"] * chord)
    line_ok = line["residual"] <= line_tol
    circle_ok = False
    circle_tol = 0.0
    if circle is not None and circle["radius"] >= cp["min_radius"]:
        circle_tol = max(cp["round_residual_abs"],
                         cp["round_residual_radius_ratio"] * max(circle["radius"], chord))
        circle_ok = circle["residual"] <= circle_tol
    if not line_ok and not circle_ok:
        return None
    # Prefer the fit with the clearly smaller normalized residual.
    kind = SLANT
    if circle_ok and circle is not None:
        radius_ratio = circle["radius"] / max(chord, 1e-6)
        clearly_arc = (circle["residual"] <= cp["round_improvement_ratio"] * max(line["residual"], 1e-9)
                       and radius_ratio <= cp["round_max_radius_chord_ratio"])
        if not line_ok or clearly_arc:
            kind = ROUND
    radius = circle["radius"] if kind == ROUND and circle is not None else None
    residual = (circle["residual"] if kind == ROUND and circle is not None
                else line["residual"])
    # Convex / concave from boundary types, or circle centre for tangent fillets.
    etypes = {m.edge(fid, side_a.primary).etype, m.edge(fid, side_b.primary).etype}
    convex = None
    if "convex" in etypes and "concave" not in etypes:
        convex = True
    elif "concave" in etypes and "convex" not in etypes:
        convex = False
    elif kind == ROUND and circle is not None:
        center3 = origin + circle["center"][0] * W + circle["center"][1] * N + t * T
        mid2 = arr.mean(axis=0)
        mid3 = origin + mid2[0] * W + mid2[1] * N + t * T
        convex = bool(float(_face_normal(face) @ (center3 - mid3)) < 0)
    if convex is None:
        # Fallback: adjacent boundary bend sign.
        convex = m.edge(fid, side_a.primary).etype == "convex"
    # Interior angles between the fitted section and the support planes.
    line_dir = line["dir"]
    angle_a = math.degrees(math.acos(min(1.0, abs(float(line_dir @ da2)))))
    angle_b = math.degrees(math.acos(min(1.0, abs(float(line_dir @ db2)))))
    tangent_a = tangent_b = None
    if kind == ROUND and circle is not None:
        c = circle["center"]
        ta = _unit(np.array([-(pa[1] - c[1]), pa[0] - c[0], 0.0]))[:2]
        tb = _unit(np.array([-(pb[1] - c[1]), pb[0] - c[0], 0.0]))[:2]
        tangent_a = math.degrees(math.acos(min(1.0, abs(float(ta @ da2)))))
        tangent_b = math.degrees(math.acos(min(1.0, abs(float(tb @ db2)))))
        arc_angle = math.degrees(math.acos(max(-1.0, min(1.0, float(
            np.dot(_unit(np.array([pa[0] - c[0], pa[1] - c[1]])),
                   _unit(np.array([pb[0] - c[0], pb[1] - c[1]]))))))))
    else:
        arc_angle = None
    return {
        "type": kind, "width": chord, "setbacks": [setback_a, setback_b],
        "angles_deg": [angle_a, angle_b], "radius": radius,
        "arc_angle_deg": arc_angle,
        "tangent_errors_deg": ([tangent_a, tangent_b]
                               if tangent_a is not None else None),
        "residual": residual, "convex": bool(convex),
        "line_residual": line["residual"], "circle_residual": circle["residual"] if circle else None,
    }


def _evaluate_pair(m: Model, fid: int, side_a: _SideCluster, side_b: _SideCluster,
                   cp: dict, gp: dict):
    face = m.faces[fid]
    T = _unit(side_a.edge_dir * side_a.length + side_b.edge_dir * side_b.length
              * (1.0 if float(side_a.edge_dir @ side_b.edge_dir) >= 0 else -1.0))
    if not np.any(T):
        return None
    delta = side_b.edge_mid - side_a.edge_mid
    W = delta - float(np.dot(delta, T)) * T
    W = _unit(W)
    if not np.any(W):
        return None
    n0 = _face_normal(face)
    N = n0 - float(np.dot(n0, T)) * T - float(np.dot(n0, W)) * W
    if float(np.linalg.norm(N)) < 1e-6:
        N = np.cross(T, W)
    N = _unit(N)
    origin = np.asarray(face.centroid, dtype=float)
    pts = _points(face)
    rel = pts - origin
    ts = rel @ T
    tmin, tmax = float(ts.min()), float(ts.max())
    length = tmax - tmin
    width = float(np.linalg.norm(delta - float(np.dot(delta, T)) * T))
    if length <= cp["min_length"] or width <= 1e-6:
        return None
    if width > cp["max_width_length_ratio"] * max(length, 1e-6):
        return None
    # Face must lie between the two support sides in the width direction.
    # The width frame is anchored at the support edge midpoints, not at the
    # area centroid, so compare projections relative to the centroid offset.
    u_a = float((side_a.edge_mid - origin) @ W)
    u_b = float((side_b.edge_mid - origin) @ W)
    lo_u, hi_u = min(u_a, u_b), max(u_a, u_b)
    us = rel @ W
    margin = max(cp["inside_width_margin_ratio"] * width, 0.5)
    inside = ((us >= lo_u - margin) & (us <= hi_u + margin)).mean() if len(us) else 0.0
    if inside < cp["min_inside_ratio"]:
        return None
    count = max(1, int(cp["section_count"]))
    margin_t = min(0.35, max(0.0, float(cp["section_margin_ratio"])))
    if tmax - tmin > 2.0 * cp["min_length"]:
        params_t = np.linspace(tmin + margin_t * length, tmax - margin_t * length, count)
    else:
        params_t = np.array([0.5 * (tmin + tmax)])
    sections = []
    for t in params_t:
        s = _evaluate_section(m, fid, side_a, side_b, T, W, N, origin, float(t),
                              cp, float(gp.get("mesh_deflection", 0.05)))
        if s is not None:
            sections.append(s)
    need = max(1, int(math.ceil(len(params_t) * cp["min_section_ratio"])))
    if len(sections) < need:
        return None
    kinds = Counter(s["type"] for s in sections)
    kind = kinds.most_common(1)[0][0]
    good = [s for s in sections if s["type"] == kind]
    if not good:
        return None
    if kind == SLANT:
        # A planar/slanted chamfer must break away from at least one support
        # face. Smoothly split product patches have tangent long edges on both
        # sides and are not sharp-edge deletion candidates.
        boundary_bends = []
        for side in (side_a, side_b):
            bend = float(side.bend)
            boundary_bends.append(min(bend, 180.0 - bend))
        if max(boundary_bends) < cp["min_boundary_bend_deg"]:
            return None
    widths = [s["width"] for s in good]
    setbacks = [s["setbacks"] for s in good]
    angles = [s["angles_deg"] for s in good]
    radii = [s["radius"] for s in good if s["radius"] is not None]
    residuals = [s["residual"] for s in good]
    convex_votes = sum(1 for s in good if s["convex"])
    convex = convex_votes * 2 >= len(good)
    width_med = _median(widths, width)
    width_cv = (float(np.std(widths) / np.mean(widths))
                if len(widths) > 1 and np.mean(widths) > 1e-9 else 0.0)
    tangent_errors = [e for s in good if s["tangent_errors_deg"]
                      for e in s["tangent_errors_deg"]]
    return {
        "type": kind,
        "width": width_med,
        "width_cv": width_cv,
        "length": length,
        "setbacks": [_median([s[j] for s in setbacks]) for j in (0, 1)],
        "angles_deg": [_median([s[j] for s in angles]) for j in (0, 1)],
        "radius": _median(radii) if kind == ROUND else None,
        "arc_angle_deg": _median([s["arc_angle_deg"] for s in good if s["arc_angle_deg"] is not None])
        if kind == ROUND else None,
        "residual": _median(residuals, 0.0),
        "residual_max": max(residuals) if residuals else None,
        "tangent_errors_deg": [_median([s["tangent_errors_deg"][j] for s in good
                                        if s["tangent_errors_deg"]]) for j in (0, 1)]
        if tangent_errors else None,
        "convex": convex,
        "fit_quality": len(good) / max(1, len(params_t)),
        "section_count": len(good),
        "sections": good,
        "T": T, "W": W, "N": N, "origin": origin,
        "side_a": side_a, "side_b": side_b,
    }


# ------------------------------------------------------------------ 外露探测
def _ray_hits_triangles(origin, direction, tris, max_t, eps=1e-7):
    """One Möller–Trumbore test per aligned ray/triangle pair."""
    v0 = tris[:, 0]
    e1 = tris[:, 1] - v0
    e2 = tris[:, 2] - v0
    pvec = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, pvec)
    mask = np.abs(det) > eps
    inv = np.divide(1.0, det, out=np.zeros_like(det), where=mask)
    tvec = origin - v0
    u = np.einsum("ij,ij->i", tvec, pvec) * inv
    qvec = np.cross(tvec, e1)
    v = np.einsum("ij,ij->i", direction, qvec) * inv
    t = np.einsum("ij,ij->i", e2, qvec) * inv
    return (mask & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1.0 + 1e-6)
            & (t > 1e-5) & (t <= max_t))


def _blocked_rays(model, samples, directions, distances, eps, excludes):
    """Transient XY index over small 3D triangle blocks. Never cache a mesh copy."""
    import shapely

    blocked = np.zeros(len(samples), dtype=bool)
    faces = [f for f in model.faces.values() if len(f.tris)]
    # Rechecking a single slide or insert must not index the entire mold.
    if faces and 0 < len(samples) < 128:
        reach = distances[:, None] + eps
        lower, upper = (samples - reach).min(axis=0), (samples + reach).max(axis=0)
        mask = ((np.asarray([f.bbox_min for f in faces]) <= upper) &
                (np.asarray([f.bbox_max for f in faces]) >= lower)).all(axis=1)
        faces = [f for f, use in zip(faces, mask) if use]
    if not faces or not len(samples):
        return blocked
    sizes = np.array([len(f.tris) for f in faces])
    stops = sizes.cumsum()
    # Block boundaries never cross faces, so a support can be skipped before
    # expanding a block. Keep the index much smaller than one box per triangle.
    starts = np.concatenate([np.arange(end - n, end, 16) for end, n in zip(stops, sizes)])
    owners = np.searchsorted(stops, starts, side="right")
    counts = np.diff(np.append(starts, stops[-1]))
    ids = np.array([f.id for f in faces], dtype=np.int64)
    tris = np.concatenate([f.tris for f in faces])
    low = np.minimum.reduceat(tris.reshape(-1, 3), 3 * starts, axis=0)
    high = np.maximum.reduceat(tris.reshape(-1, 3), 3 * starts, axis=0)
    # Allow the same edge tolerance as the barycentric intersection test.
    pad = 2e-6 * (high - low) + 1e-9
    low -= pad
    high += pad
    tree = shapely.STRtree(shapely.box(low[:, 0], low[:, 1], high[:, 0], high[:, 1]))
    face_lo = np.array([f.bbox_min for f in faces])
    face_hi = np.array([f.bbox_max for f in faces])
    origins = samples + eps * directions
    ends = origins + distances[:, None] * directions
    lo, hi = np.minimum(origins, ends), np.maximum(origins, ends)
    stride = int(ids.max()) + 1
    for start in range(0, len(samples), 128):
        stop = min(start + 128, len(samples))
        lower, upper = lo[start:stop], hi[start:stop]
        ray, block = tree.query(shapely.box(lower[:, 0], lower[:, 1], upper[:, 0], upper[:, 1]))
        ok = (lower[ray, 2] <= high[block, 2]) & (upper[ray, 2] >= low[block, 2])
        ray, block = ray[ok] + start, block[ok]
        owner = owners[block]
        skip = [i * stride + f for i in range(start, stop) for f in excludes[i]]
        ok = ~np.isin(ray * stride + ids[owner], skip, kind="sort")
        gap = np.maximum(0, np.maximum(face_lo[owner] - samples[ray], samples[ray] - face_hi[owner]))
        ok &= np.linalg.norm(gap, axis=1) <= distances[ray] + eps
        ray, block = ray[ok], block[ok]
        for j in range(0, len(block), 2048):
            b = block[j:j + 2048]
            r = np.repeat(ray[j:j + 2048], counts[b])
            offsets = np.arange(len(r)) - np.repeat(counts[b].cumsum() - counts[b], counts[b])
            tri = tris[np.repeat(starts[b], counts[b]) + offsets]
            hit = _ray_hits_triangles(origins[r], directions[r], tri, distances[r])
            blocked[r[hit]] = True
    return blocked


def measure_chamfer_face(model: Model, params: dict, fid: int, *,
                         cp_override: dict | None = None,
                         include_outer: bool = True) -> dict | None:
    """Independent geometric measurement for one face.

    Reuses the same support-pair and section fitting as ChamferGeometry,
    without requiring the whole-model detection or exposure pass.
    """
    cp = dict(cp_override) if cp_override is not None else _cp(params)
    gp = params.get("geometry", {})
    face = model.faces[fid]
    if face.area < cp["min_face_area"]:
        return None
    if face.area > cp["max_face_area_ratio"] * max(model.total_area, 1e-9):
        return None
    clusters = _neighbor_records(model, fid)
    if len(clusters) < 2:
        return None
    longest = clusters[0].length
    if longest < cp["min_support_edge_length"]:
        return None
    best = None
    best_score = None
    for i in range(len(clusters)):
        a = clusters[i]
        if a.length < cp["min_support_edge_length"]:
            continue
        if a.length < cp["support_edge_ratio"] * longest:
            continue
        for j in range(i + 1, len(clusters)):
            b = clusters[j]
            if b.length < cp["min_support_edge_length"]:
                continue
            if b.length < cp["support_edge_ratio"] * longest:
                continue
            if float(a.side_vec @ b.side_vec) > -cp["min_side_opposition"]:
                continue
            cos_skew = abs(float(a.edge_dir @ b.edge_dir))
            if cos_skew < math.cos(math.radians(cp["max_side_edge_skew_deg"])):
                continue
            res = _evaluate_pair(model, fid, a, b, cp, gp)
            if res is None:
                continue
            score = (res["fit_quality"], min(a.length, b.length), -res["residual"])
            if best_score is None or score > best_score:
                best, best_score = res, score
    if best is None:
        return None
    best["fid"] = fid
    best["stype"] = face.stype
    if include_outer:
        outer_tol = float(cp.get("outer_bbox_tolerance", 0.1))
        support_tol = float(cp.get("outer_support_bbox_tolerance", 0.1))

        def near_box(nf, tol):
            return any(
                abs(float(nf.bbox_min[i]) - float(model.bbox_min[i])) <= tol
                or abs(float(nf.bbox_max[i]) - float(model.bbox_max[i])) <= tol
                for i in (0, 1, 2))

        support_near_outer = any(
            near_box(model.faces[n], support_tol)
            for side in (best["side_a"].faces, best["side_b"].faces)
            for n in side if n in model.faces)
        best["outer"] = bool(
            face.outer_wall
            or any(model.faces[n].outer_wall for n in model.neighbors(fid))
            or near_box(face, outer_tol)
            or support_near_outer)
    else:
        best["outer"] = bool(face.outer_wall)
    best["support_a"] = tuple(sorted(set(best["side_a"].faces)))
    best["support_b"] = tuple(sorted(set(best["side_b"].faces)))
    return best


class ChamferGeometry:
    """Geometry-only chamfer detection result, reusable across label changes."""

    def __init__(self, model: Model, params: dict, only_faces=None):
        self.m = model
        self.params = params
        self.cp = _cp(params)
        self.gp = params.get("geometry", {})
        self.face_metrics: dict[int, dict] = {}
        self.rejected: dict[int, str] = {}
        self.geometry_groups: list[dict] = []
        self.elapsed = 0.0
        self._all_ids = sorted(model.faces)
        if only_faces is None:
            self._face_ids = list(self._all_ids)
        else:
            wanted = {int(f) for f in only_faces}
            self._face_ids = [f for f in self._all_ids if f in wanted]
        self._detect()

    # -------------------------------------------------------------- 检测主流程
    def _detect(self):
        t0 = time.time()
        m = self.m
        for fid in self._face_ids:
            best = measure_chamfer_face(m, self.params, fid, cp_override=self.cp)
            if best is None:
                continue
            self.face_metrics[fid] = best
        self._measure_exposure()
        self._build_groups()
        self.elapsed = time.time() - t0

    def _measure_exposure(self):
        cp = self.cp
        eps = max(float(cp["exposure_epsilon"]), 1e-5)
        positions, directions, distances, excludes = [], [], [], []
        spans = {}
        for fid, metric in self.face_metrics.items():
            f = self.m.faces[fid]
            if not len(f.samples) or not len(f.sample_normals):
                metric.update(exposed=bool(f.outer_wall), open_ratio=0.0)
                continue
            count = min(len(f.samples), max(1, int(cp["exposure_samples"])))
            dist = min(float(cp["exposure_max_distance"]),
                       max(float(cp["exposure_min_distance"]),
                           float(cp["exposure_width_factor"]) * max(metric["width"], 0.1)))
            exclude = {fid, *metric["support_a"], *metric["support_b"]}
            start = len(positions)
            for i in np.linspace(0, len(f.samples) - 1, count).astype(int):
                n = _unit(f.sample_normals[i])
                if np.any(n):
                    positions.append(f.samples[i])
                    directions.append(n)
                    distances.append(dist)
                    excludes.append(exclude)
            spans[fid] = slice(start, len(positions))
        if not positions:
            blocked = np.empty(0, dtype=bool)
        else:
            blocked = _blocked_rays(self.m, np.asarray(positions), np.asarray(directions),
                                    np.asarray(distances), eps, excludes)
        for fid, span in spans.items():
            hits = blocked[span]
            ratio = (len(hits) - int(hits.sum())) / len(hits) if len(hits) else 0.0
            self.face_metrics[fid].update(exposed=ratio >= cp["exposed_open_ratio"], open_ratio=ratio)

    # -------------------------------------------------------------- 连续带
    def _compatible(self, a: dict, b: dict) -> bool:
        if a["type"] != b["type"] or a["convex"] != b["convex"]:
            return False
        cp = self.cp
        if not _close(a["width"], b["width"], cp["dimension_rel_tol"], cp["dimension_abs_tol"]):
            return False
        if a["type"] == ROUND:
            if not _close(a.get("radius"), b.get("radius"), cp["radius_rel_tol"], cp["radius_abs_tol"]):
                return False
        else:
            aa = sorted(a["angles_deg"])
            bb = sorted(b["angles_deg"])
            if any(abs(x - y) > cp["angle_abs_tol_deg"] for x, y in zip(aa, bb)):
                return False
        return True

    def _build_groups(self):
        m = self.m
        cand = set(self.face_metrics)
        unseen = set(cand)
        components = []
        while unseen:
            root = min(unseen)
            unseen.remove(root)
            pending = deque([root])
            group = [root]
            while pending:
                cur = pending.popleft()
                for nb in m.neighbors(cur):
                    if nb in unseen and self._compatible(self.face_metrics[cur], self.face_metrics[nb]):
                        unseen.remove(nb)
                        pending.append(nb)
                        group.append(nb)
            components.append(sorted(group))
        # Absorb corner/end connector fragments (one hop, never propagate).
        used_connectors: dict[int, int] = {}
        band_supports = []
        for gi, faces in enumerate(components):
            support = set()
            for f in faces:
                support.update(self.face_metrics[f]["support_a"])
                support.update(self.face_metrics[f]["support_b"])
            band_supports.append(support)
        for gi, faces in enumerate(components):
            faces_set = set(faces)
            width = _median([self.face_metrics[f]["width"] for f in faces], 0.0)
            area_limit = self.cp["connector_max_area_ratio"] * max(
                sum(m.faces[f].area for f in faces), 1e-6)
            candidates = {}
            for f in faces:
                for nb in m.neighbors(f):
                    if nb in cand or nb in band_supports[gi] or nb in used_connectors:
                        continue
                    nf = m.faces[nb]
                    dims = [float(np.linalg.norm(nf.bbox_max - nf.bbox_min))]
                    # Only accept compact transition fragments near the band.
                    if max(dims) > self.cp["connector_max_width_factor"] * max(width, 1e-3):
                        continue
                    if nf.area > area_limit:
                        continue
                    shared = sum(m.edge(nb, other).length for other in m.neighbors(nb)
                                 if other in faces_set)
                    if shared <= 0:
                        continue
                    candidates[nb] = max(candidates.get(nb, 0.0), shared)
            # A connector must not be a side support of the band.
            connectors = []
            for nb, shared in sorted(candidates.items()):
                # At least one adjacent band face; do not pull ordinary support faces.
                if nb in band_supports[gi]:
                    continue
                connectors.append(nb)
                used_connectors[nb] = gi
            self.geometry_groups.append({
                "faces": faces,
                "connector_faces": sorted(connectors),
            })
        # Stable geometry group ids ordered by minimum face id.
        self.geometry_groups.sort(key=lambda g: min(g["faces"]))
        for idx, g in enumerate(self.geometry_groups, start=1):
            g["geometry_group_id"] = f"CG-{min(g['faces']):06d}"
            metrics = [self.face_metrics[f] for f in g["faces"]]
            widths = [x["width"] for x in metrics]
            lengths = [x["length"] for x in metrics]
            radii = [x["radius"] for x in metrics if x.get("radius") is not None]
            residuals = [x["residual"] for x in metrics]
            kinds = Counter(x["type"] for x in metrics)
            g["type"] = kinds.most_common(1)[0][0]
            g["width"] = _median(widths)
            g["length"] = float(sum(lengths))
            g["radius"] = _median(radii) if g["type"] == ROUND else None
            g["residual"] = _median(residuals)
            if g["type"] == SLANT:
                g["angles_deg"] = [_median([x["angles_deg"][i] for x in metrics]) for i in (0, 1)]
            else:
                g["angles_deg"] = None
            g["convex"] = sum(1 for x in metrics if x["convex"]) * 2 >= len(metrics)
            g["exposed"] = sum(1 for x in metrics if x["exposed"]) * 2 >= len(metrics)
            g["open_ratio"] = _median([x["open_ratio"] for x in metrics], 0.0)
            g["outer"] = any(x["outer"] for x in metrics)
            g["support_a"] = sorted({f for x in metrics for f in x["support_a"]})
            g["support_b"] = sorted({f for x in metrics for f in x["support_b"]})
            g["width_cv_max"] = max((x.get("width_cv", 0.0) for x in metrics), default=0.0)
            g["fit_quality"] = _median([x["fit_quality"] for x in metrics], 0.0)
            g["connector_faces"] = sorted(g["connector_faces"])
            g["face_ids"] = sorted(set(g["faces"]) | set(g["connector_faces"]))
        self.geometry_groups.sort(key=lambda g: min(g["faces"]))

    # -------------------------------------------------------------- 对外几何信息
    def subset(self, ids):
        """Regroup a confirmed feature using its original per-face measurements."""
        from copy import copy
        view = copy(self)
        view._face_ids = sorted(set(ids))
        view.face_metrics = {f: self.face_metrics[f] for f in view._face_ids if f in self.face_metrics}
        view.geometry_groups = []
        view._build_groups()
        return view

    def similar_to(self, ref_group: dict, group: dict) -> bool:
        cp = self.cp
        if group["type"] != ref_group["type"] or group["convex"] != ref_group["convex"]:
            return False
        if not _close(group["width"], ref_group["width"], cp["seed_rel_tol"], cp["seed_abs_tol"]):
            return False
        if group["type"] == ROUND:
            return _close(group.get("radius"), ref_group.get("radius"),
                          cp["seed_rel_tol"], cp["seed_abs_tol"])
        ra = sorted(ref_group.get("angles_deg") or [])
        ga = sorted(group.get("angles_deg") or [])
        return all(abs(x - y) <= cp["seed_angle_tol_deg"] for x, y in zip(ra, ga))

    # -------------------------------------------------------------- 归层评估
    def build_result(self, labels=None, multi_labels=None, records=None, *,
                     include_glue: bool = False, types=None, seed_face: int | None = None,
                     manual: dict | None = None) -> dict:
        maps = _collect_maps(self.m, labels, multi_labels, records)
        fctx = _feature_context(maps[2])
        manual = manual or {}
        type_set = set(types or CHAMFER_TYPES)
        allowed = type_set | {CONNECTOR}
        ref_geom = None
        if seed_face is not None:
            ref_geom = next((g for g in self.geometry_groups if seed_face in g["face_ids"]), None)
            if ref_geom is None:
                raise ValueError("请点击倒角带上的面作为参考种子；当前面不是倒角候选面")
        # Avoid materialising thousands of unrelated previews on a seed click.
        all_segments = []
        for gg in self.geometry_groups:
            if gg is not ref_geom:
                if gg["type"] not in allowed:
                    continue
                if ref_geom is not None and not self.similar_to(ref_geom, gg):
                    continue
            all_segments.extend(self._segments_for_group(gg, maps, fctx, include_glue, manual))
        if ref_geom is not None:
            ref_seg = next((s for s in all_segments
                            if seed_face in s["candidate_faces"]), None)
            ref_support = None
            if ref_seg is not None:
                ref_support = {"side_a": ref_seg["supports"]["side_a"]["faces"],
                               "side_b": ref_seg["supports"]["side_b"]["faces"]}
            reference = {
                "face": seed_face,
                "geometry_group_id": ref_geom["geometry_group_id"],
                "group_id": ref_seg["group_id"] if ref_seg else None,
                "type": ref_geom["type"],
                "dimensions": _group_dimensions(ref_geom, self.face_metrics),
                "supports": ref_support,
                "default_decision": ref_seg["default_decision"] if ref_seg else None,
                "default_reason": ref_seg["reason"] if ref_seg else None,
                "glue_status": ref_seg["glue_status"] if ref_seg else None,
            }
        else:
            reference = None
        out_groups = [s for s in all_segments if s["type"] in allowed]
        for segment in out_groups:
            segment["seed_match"] = ref_geom is not None
        summary_geom_count = len({s["geometry_group_id"] for s in out_groups})
        # Stable ordering by geometry group and first face.
        out_groups.sort(key=lambda g: (g["geometry_group_id"], g["group_id"]))
        selected_all = sorted({f for g in out_groups for f in g["selected_faces"]})
        candidate_all = sorted({f for g in out_groups for f in g["candidate_faces"]})
        pending_faces = sorted({f for g in out_groups if g["default_decision"] == "pending"
                                for f in g["candidate_faces"]})
        summary = {
            "geometry_band_count": len(self.geometry_groups),
            "group_count": len(out_groups),
            "geometry_group_count": summary_geom_count,
            "candidate_face_count": len(candidate_all),
            "selected_face_count": len(selected_all),
            "pending_face_count": len(pending_faces),
            "default_include_groups": sum(1 for g in out_groups if g["default_decision"] == "include"),
            "default_keep_groups": sum(1 for g in out_groups if g["default_decision"] == "keep"),
            "default_pending_groups": sum(1 for g in out_groups if g["default_decision"] == "pending"),
            "types": sorted(type_set),
            "include_glue": bool(include_glue),
            "elapsed_s": round(self.elapsed, 3),
        }
        return {
            "status": "preview",
            "mode": "seed" if seed_face is not None else "whole",
            "seed_face": seed_face,
            "options": {"include_glue": bool(include_glue), "types": sorted(type_set)},
            "reference": reference,
            "groups": out_groups,
            "summary": summary,
            "candidate_face_ids": candidate_all,
            "selected_face_ids": selected_all,
            "pending_face_ids": pending_faces,
        }

    def _segments_for_group(self, gg: dict, maps, fctx, include_glue: bool, manual: dict):
        m = self.m
        main = list(gg["faces"])
        decisions = {}
        for fid in main:
            decisions[fid] = _decide_face(self, gg, fid, maps, fctx, include_glue)
        # Split the continuous band where ownership changes (connected components
        # of faces sharing the same decision signature).
        unseen = set(main)
        components = []
        while unseen:
            root = min(unseen)
            unseen.remove(root)
            key = _decision_key(decisions[root])
            pending = deque([root])
            comp = [root]
            while pending:
                cur = pending.popleft()
                for nb in m.neighbors(cur):
                    if nb in unseen and _decision_key(decisions[nb]) == key:
                        unseen.remove(nb)
                        pending.append(nb)
                        comp.append(nb)
            components.append(sorted(comp))
        components.sort(key=min)
        # Connector faces get their own ownership decision from their labels and
        # borrowed support context. Only merge them into an adjacent main segment
        # with the same decision; otherwise keep them as a separate segment.
        comp_of_face = {f: i for i, c in enumerate(components) for f in c}
        comp_keys = [_decision_key(decisions[c[0]]) for c in components]
        assigned = [[] for _ in components]
        fallback_metrics: dict[int, dict] = {}
        metrics = self.face_metrics
        for cf in sorted(gg.get("connector_faces", ())):
            dec = _decide_face(self, gg, cf, maps, fctx, include_glue)
            decisions[cf] = dec
            best = {}
            for nb in m.neighbors(cf):
                if nb in comp_of_face:
                    weight = m.edge(cf, nb).length if (min(cf, nb), max(cf, nb)) in m.edges else 0.0
                    ci = comp_of_face[nb]
                    best[ci] = best.get(ci, 0.0) + weight
            target = max(best, key=lambda k: (best[k], -k)) if best else 0
            base_comp = components[target] if components else []
            base_metric = metrics.get(base_comp[0]) if base_comp else None
            fallback_metrics[cf] = base_metric
            if best and _decision_key(dec) == comp_keys[target]:
                assigned[target].append(cf)
            else:
                components.append([cf])
                comp_keys.append(_decision_key(dec))
                assigned.append([])
                comp_of_face[cf] = len(components) - 1
        segments = []
        main_count = len(main)  # connector-created components appended after main
        for i, comp in enumerate(components):
            seg = _make_segment(self, gg, comp, sorted(set(assigned[i])),
                                decisions, maps, fctx, manual, fallback_metrics)
            segments.append(seg)
        return segments


def _decision_key(dec):
    return dec["decision"], dec["reason_code"], dec["region"]


def _collect_maps(m: Model, labels, multi_labels, records):
    norm = defaultdict(set)
    for f, lab in (labels or {}).items():
        if lab:
            norm[int(f)].add(str(lab))
    for f, labs in (multi_labels or {}).items():
        if isinstance(labs, str):
            labs = [labs]
        for lab in labs or ():
            if lab:
                norm[int(f)].add(str(lab))
    assoc = defaultdict(list)
    recs = list(records.values()) if isinstance(records, dict) else list(records or [])
    for rec in recs:
        ft = rec.get("feature_type")
        if not ft or ft == "倒角":
            continue
        rid = rec.get("feature_id") or rec.get("record_id")
        faces = set()
        for key in ("paint_face_ids", "face_ids"):
            faces.update(int(x) for x in rec.get(key) or ())
        for f in faces:
            norm[f].add(ft)
            assoc[f].append({"feature_type": ft, "feature_id": rid})
    hole_wall, hole_support = set(), set()
    for op in m.hole_openings:
        hole_wall.update(op.wall_faces)
        hole_support.update(op.support_faces)
    hole_support.update(m.hole_support_faces)
    return norm, assoc, recs, hole_wall, hole_support


def _feature_context(records):
    ctx = {
        "insert_faces": set(),
        "insert_transitions": set(),
        "slide_chamfer": set(), "slide_body": set(), "slide_hole": set(),
        "tiger_root": set(), "tiger_top": set(), "tiger_wall": set(),
        "tiger_transitions": set(),
        "record_faces": defaultdict(set),
    }
    for rec in records:
        ft = rec.get("feature_type")
        attrs = rec.get("attributes") or {}
        if not isinstance(attrs, dict):
            attrs = {}
        faces = set()
        for key in ("paint_face_ids", "face_ids"):
            faces.update(int(x) for x in rec.get(key) or ())
        if not ft:
            continue
        ctx["record_faces"][ft].update(faces)
        if ft == "镶件位":
            ctx["insert_faces"].update(faces)
            ctx["insert_transitions"].update(
                int(x) for x in (attrs.get("chamfer_faces") or rec.get("chamfer_face_ids") or ()))
        elif ft == "行位槽":
            ch = {int(x) for x in (attrs.get("chamfer_faces") or rec.get("chamfer_face_ids") or ())}
            hole = {int(x) for x in (attrs.get("hole_chamfer_faces") or ())}
            body = {int(x) for x in (attrs.get("slide_body_faces") or ())}
            if not body:
                body = faces - ch
            ctx["slide_chamfer"].update(ch)
            ctx["slide_hole"].update(hole)
            ctx["slide_body"].update(body)
        elif ft == "虎口":
            ctx["tiger_transitions"].update(faces.intersection(attrs.get("chamfer_faces") or ()))
            ctx["tiger_root"].update(int(x) for x in (attrs.get("bottom_chamfer_faces") or ()))
            ctx["tiger_root"].update(int(x) for x in (attrs.get("bottom_fillet_faces") or ()))
            ctx["tiger_top"].update(int(x) for x in (attrs.get("top_faces") or ()))
            ctx["tiger_wall"].update(int(x) for x in (attrs.get("wall_faces") or ()))
    return ctx


def _decide_face(geom: ChamferGeometry, gg: dict, fid: int, maps, fctx, include_glue: bool):
    m = geom.m
    norm, assoc, recs, hole_wall, hole_support = maps
    metric = geom.face_metrics.get(fid)
    if metric is None:
        # Connector face: borrow the adjacent main face's support/metric context.
        adj = []
        for nb in m.neighbors(fid):
            if nb in geom.face_metrics and nb in gg["faces"]:
                edge = m.edge(fid, nb)
                adj.append((edge.length, nb))
        if not adj:
            adj = [(0.0, f) for f in gg["faces"] if f in geom.face_metrics]
        metric = geom.face_metrics[max(adj)[1]] if adj else next(
            (geom.face_metrics[f] for f in gg["faces"] if f in geom.face_metrics), None)
        if metric is None:
            return _dec("keep", "NOT_GEOMETRIC_CHAMFER", "未测得有效倒角截面，保留原工序", "未知",
                        "未知", [], [], [], [])
    sa = list(metric.get("support_a") or ())
    sb = list(metric.get("support_b") or ())

    def face_types(f):
        out = set(norm.get(f, ()))
        for a in assoc.get(f, ()):
            out.add(a["feature_type"])
        if f in fctx["insert_faces"]:
            out.add("镶件位")
        if f in fctx["slide_body"] or f in fctx["slide_chamfer"] or f in fctx["slide_hole"]:
            out.add("行位槽")
        if f in fctx["tiger_root"] or f in fctx["tiger_top"] or f in fctx["tiger_wall"]:
            out.add("虎口")
        return out

    own_t = face_types(fid)
    sa_t = set().union(*(face_types(f) for f in sa)) if sa else set()
    sb_t = set().union(*(face_types(f) for f in sb)) if sb else set()
    all_t = own_t | sa_t | sb_t
    assocs = []
    seen_assoc = set()
    for role, faces in (("candidate", [fid]), ("support_a", sa), ("support_b", sb)):
        for f in faces:
            for a in assoc.get(f, ()):
                key = (a["feature_type"], a.get("feature_id"))
                if key in seen_assoc:
                    continue
                seen_assoc.add(key)
                assocs.append({"feature_type": a["feature_type"],
                               "feature_id": a.get("feature_id"), "relation": role})
    if "胶位面" in all_t:
        glue = "明确胶位"
    elif all_t and (own_t or (sa_t and sb_t)):
        glue = "明确非胶位"
    else:
        glue = "未知"

    exposed = bool(metric.get("exposed"))
    convex = bool(metric.get("convex"))
    open_ratio = float(metric.get("open_ratio", 0.0))
    fit_quality = float(metric.get("fit_quality", 0.0))
    width_cv = float(metric.get("width_cv", 0.0))
    high_conf = (fit_quality >= geom.cp.get("decision_min_fit_quality", 0.6)
                 and width_cv <= geom.cp.get("decision_max_width_cv", 0.45))
    outer = bool(gg.get("outer") or metric.get("outer"))
    touches_hole = (fid in hole_wall or "孔" in all_t
                    or any(f in hole_wall for f in sa + sb))
    touches_runner = bool(all_t & {"流道", "水口"})
    own_parting = "分型面" in own_t
    sa_parting = "分型面" in sa_t
    sb_parting = "分型面" in sb_t
    active = {t for t in all_t if t != "倒角"}
    if active & {"胶位面"}:
        glue = "明确胶位"

    def ret(decision, code, reason, region):
        return _dec(decision, code, reason, region, glue, assocs, sa, sb, sorted(active))

    def inc(code, reason, region):
        if high_conf:
            return ret("include", code, reason, region)
        return ret("pending", "LOW_FIT_CONFIDENCE",
                   "截面拟合或沿棱尺寸一致性不足，待确认", region)

    def is_slide(f):
        return (f in fctx["slide_body"] or f in fctx["slide_chamfer"]
                or f in fctx["slide_hole"] or "行位槽" in face_types(f))

    # 1. Candidate's own confirmed functional ownership first.
    if own_parting:
        return ret("keep", "PARTING_INTERIOR",
                   "候选面已归入分型面，默认随分型面加工", "分型面")
    if touches_hole:
        return ret("keep", "HOLE_OPENING_SPECIAL",
                   "孔口过渡保留给孔/专项工序，不自动纳入独立倒角", "孔")
    if touches_runner:
        return ret("keep", "RUNNER_SPECIAL",
                   "流道/水口过渡保留专项功能，不自动纳入独立倒角", "流道")
    if glue == "明确胶位" and not include_glue:
        return ret("keep", "GLUE_EXCLUDED",
                   "已确认胶位的倒角默认排除（勾选包含胶位倒角后加入）", "胶位")

    if fid in fctx["tiger_root"]:
        return ret("keep", "TIGER_ROOT_TRANSITION", "虎口根部配合过渡保留在虎口", "虎口")
    if fid in fctx["tiger_transitions"] and not (exposed and convex):
        return ret("keep", "TIGER_BOUNDARY_UNCERTAIN", "未证实为外露凸棱，随虎口加工", "虎口")

    # 2. Parting boundary / interior rules.
    if sa_parting and sb_parting:
        if own_t and "分型面" not in own_t and exposed and high_conf:
            return inc("PARTING_BOUNDARY_EXPOSED",
                       "候选自身已属避空/其他功能区，交界外露锐边独立纳入", "分型面交界")
        if exposed and convex:
            return ret("pending", "PARTING_BOUNDARY_REVIEW",
                       "两侧支撑均为分型面但存在凸外露迹象，需确认是否属于独立倒角", "分型面")
        return ret("keep", "PARTING_INTERIOR",
                   "两侧支撑属于连续分型区域，随分型面加工", "分型面")
    if sa_parting or sb_parting:
        if exposed and high_conf:
            return inc("PARTING_BOUNDARY_EXPOSED",
                       "分型面与另一侧结构交界的外露锐边，保留原功能属性", "分型面交界")
        if exposed:
            return ret("pending", "PARTING_BOUNDARY_UNCERTAIN",
                       "仅一侧支撑为分型面，另一侧退让/外露证据不足，待确认", "分型面交界")
        return ret("pending", "PARTING_BOUNDARY_UNCERTAIN",
                   "分型面边界处外露程度证据不足，待确认", "分型面交界")

    # 3. Insert pocket internal fit transitions vs exposed outer mouth.
    def is_insert(f):
        return f in fctx["insert_faces"] or "镶件位" in norm.get(f, ()) or any(
            a["feature_type"] == "镶件位" for a in assoc.get(f, ()))

    own_insert = is_insert(fid) or "镶件位" in own_t
    ins_a = bool(sa) and all(is_insert(f) for f in sa)
    ins_b = bool(sb) and all(is_insert(f) for f in sb)
    insert_any = own_insert or ins_a or ins_b or any(is_insert(f) for f in sa + sb)
    if insert_any:
        if ins_a and ins_b:
            return ret("keep", "INSERT_INTERNAL",
                       "镶件位内部配合/定位/让位结构过渡，默认保留在镶件位", "镶件位")
        if exposed and convex:
            return inc("INSERT_OUTER_EXPOSED",
                       "镶件位外口或与外部交界的外露锐边，纳入倒角并保留特征关联", "镶件位")
        if exposed:
            return ret("pending", "INSERT_BOUNDARY_UNCERTAIN",
                       "镶件位外口交界过渡，两侧支撑或凸凹证据不足，待确认", "镶件位")
        return ret("pending", "INSERT_BOUNDARY_UNCERTAIN",
                   "镶件位交界处外露程度不足，待确认", "镶件位")

    # 4. Slide groove body/root vs exposed mouth/step edge.
    slide_sets = fctx["slide_chamfer"] | fctx["slide_body"] | fctx["slide_hole"]
    slide_assoc = bool(all_t & {"行位槽"}) or fid in slide_sets or any(f in slide_sets for f in sa + sb)
    if slide_assoc:
        if fid in fctx["slide_hole"]:
            return ret("keep", "SLIDE_HOLE_CHAMFER",
                       "行位槽底部孔口过渡保留专项功能，不自动纳入独立倒角", "行位槽")
        if fid in fctx["slide_body"] or ("行位槽" in own_t and fid not in fctx["slide_chamfer"]):
            return ret("keep", "SLIDE_BODY_OR_INTERNAL",
                       "行位槽主体/支撑壁/根部过渡，不自动拆入倒角", "行位槽")
        if fid in fctx["slide_chamfer"]:
            if exposed and convex:
                return inc("SLIDE_EXPOSED_CHAMFER",
                           "行位槽槽口/外露台阶的真实去锐边，保留与原特征关联", "行位槽")
            return ret("keep", "SLIDE_INTERNAL_TRANSITION",
                       "行位槽内部过渡，保留在行位槽", "行位槽")
        both_slide = bool(sa) and bool(sb) and all(
            is_slide(f) for f in sa) and all(is_slide(f) for f in sb)
        if both_slide:
            return ret("keep", "SLIDE_INTERNAL_TRANSITION",
                       "两侧均为行位槽主体，属于槽底/根部过渡", "行位槽")
        if exposed:
            return inc("SLIDE_EXPOSED_CHAMFER",
                       "行位槽槽口/外露台阶棱边去锐边，保留原特征关联", "行位槽")
        return ret("pending", "SLIDE_EDGE_UNCERTAIN",
                   "行位槽边界外露程度不足，待确认", "行位槽")

    # 5. Tiger mouth (top/outer vs bottom/root).
    tiger_sets = fctx["tiger_root"] | fctx["tiger_top"] | fctx["tiger_wall"]
    tiger_assoc = bool(all_t & {"虎口"}) or fid in tiger_sets or any(f in tiger_sets for f in sa + sb)
    if tiger_assoc:
        if fid in fctx["tiger_root"] or any(f in fctx["tiger_root"] for f in sa + sb):
            return ret("keep", "TIGER_ROOT_TRANSITION",
                       "虎口根部/底圆角过渡保留在虎口", "虎口")
        if "虎口" in own_t and fid not in fctx["tiger_transitions"]:
            return ret("keep", "TIGER_BODY",
                       "虎口台顶/侧壁主体，不自动拆入倒角", "虎口")
        if exposed and convex:
            return inc("TIGER_TOP_OUTER",
                       "虎口台顶/外缘真实去锐边，纳入倒角并保留虎口关联", "虎口")
        return ret("pending", "TIGER_BOUNDARY_UNCERTAIN",
                   "虎口边界过渡外露/凸凹证据不足，待确认", "虎口")

    # 6. Confirmed glue chamfer with explicit include-glue option.
    if glue == "明确胶位" and include_glue:
        return inc("GLUE_CHAMFER_INCLUDED",
                   "已确认胶位倒角（勾选包含胶位倒角），保留胶位属性与来源", "胶位")

    # 7. Clearance / other known functional faces.
    if "避空面" in all_t:
        if exposed and high_conf:
            return ret("include", "CLEARANCE_EXPOSED_EDGE",
                       "避空区域外露锐边去锐边，保留避空属性", "避空位")
        return ret("pending", "CLEARANCE_NOT_EXPOSED",
                   "避空区域过渡外露程度或截面置信不足，待确认", "避空位")
    if active:
        if exposed and high_conf:
            return ret("include", "EXPOSED_SHARP_EDGE",
                       "已标注功能面外露锐边去锐边，保留原功能属性", "已标注")
        return ret("pending", "NON_EXPOSED_REVIEW",
                   "已标注功能面边缘外露/凸凹证据不足，待确认", "已标注")

    # 8. No functional annotation: only outer/exposed geometry is high confidence.
    if outer and exposed and high_conf:
        return ret("include", "OUTER_EXPOSED_EDGE",
                   "模具外围/底边/外露大圆角真实去锐边", "外围")
    if exposed and convex and high_conf:
        return ret("pending", "UNKNOWN_REGION_REVIEW",
                   "无功能标注，区域不明且影响归层，待确认", "未知")
    if convex and not exposed:
        return ret("pending", "NOT_EXPOSED_REVIEW",
                   "内部过渡面外露证据不足，待确认", "未知")
    return ret("pending", "CONCAVE_TRANSITION_REVIEW",
               "内凹过渡可能属于槽底/根部等专项结构，待确认", "未知")


def _dec(decision, code, reason, region, glue, assocs, sa, sb, labels):
    return {
        "decision": decision, "reason_code": code, "reason": reason,
        "region": region, "glue_status": glue, "associations": assocs,
        "support_side_a": sa, "support_side_b": sb, "labels": labels,
    }


def _group_dimensions(gg: dict, metrics: dict):
    ms = [metrics[f] for f in gg["faces"] if f in metrics]
    if not ms:
        return {"width": None, "length": None, "angle_deg": None, "angles_deg": None,
                "radius": None, "residual": None, "setbacks": None}
    widths = [x["width"] for x in ms]
    lengths = [x["length"] for x in ms]
    angles = [_median([x["angles_deg"][i] for x in ms]) for i in (0, 1)]
    radii = [x["radius"] for x in ms if x.get("radius") is not None]
    return {
        "width": round(_median(widths), 3) if widths else None,
        "length": round(float(sum(lengths)), 3) if lengths else None,
        "angle_deg": round(float(np.mean(angles)), 3) if gg["type"] == SLANT else None,
        "angles_deg": [round(a, 3) for a in angles] if gg["type"] == SLANT else None,
        "radius": round(_median(radii), 3) if (gg["type"] == ROUND and radii) else None,
        "residual": round(_median([x["residual"] for x in ms], 0.0), 4),
        "setbacks": [round(_median([x["setbacks"][i] for x in ms], 0.0), 3) for i in (0, 1)],
    }


def _make_segment(geom: ChamferGeometry, gg: dict, comp: list[int], connectors: list[int],
                  decisions: dict, maps, fctx, manual: dict, fallback_metrics=None):
    metrics = geom.face_metrics
    fallback_metrics = fallback_metrics or {}
    # If a component somehow mixes reasons, report the strongest (include > pending > keep).
    decs = [decisions[f] for f in comp]
    order = {"include": 0, "pending": 1, "keep": 2}
    primary = sorted(decs, key=lambda d: order.get(d["decision"], 3))[0]
    decision = primary["decision"]
    reason_code = primary["reason_code"]
    reason = primary["reason"]
    region = primary["region"]
    glue = primary["glue_status"]
    mattrs = [metrics.get(f) or fallback_metrics.get(f) for f in comp]
    mattrs = [x for x in mattrs if x]
    dims = _group_dimensions(gg, metrics)
    # Segment-level dimensions computed from this component only.
    if mattrs:
        widths = [x["width"] for x in mattrs]
        lengths = [x["length"] for x in mattrs]
        angles = [_median([x["angles_deg"][i] for x in mattrs]) for i in (0, 1)]
        radii = [x["radius"] for x in mattrs if x.get("radius") is not None]
        dims = {
            "width": round(_median(widths), 3) if widths else None,
            "length": round(float(sum(lengths)), 3) if lengths else None,
            "angle_deg": round(float(np.mean(angles)), 3) if gg["type"] == SLANT else None,
            "angles_deg": [round(a, 3) for a in angles] if gg["type"] == SLANT else None,
            "radius": round(_median(radii), 3) if (gg["type"] == ROUND and radii) else None,
            "residual": round(_median([x["residual"] for x in mattrs], 0.0), 4),
            "setbacks": [round(_median([x["setbacks"][i] for x in mattrs], 0.0), 3) for i in (0, 1)],
        }
    support_a = sorted({f for x in mattrs for f in x["support_a"]})
    support_b = sorted({f for x in mattrs for f in x["support_b"]})
    support_a_labels = sorted({lab for f in support_a for lab in maps[0].get(f, ())})
    support_b_labels = sorted({lab for f in support_b for lab in maps[0].get(f, ())})
    assocs = []
    seen = set()
    for d in decs:
        for a in d["associations"]:
            key = (a["feature_type"], a.get("feature_id"), a.get("relation"))
            if key not in seen:
                seen.add(key)
                assocs.append(a)
    candidate = sorted(set(comp) | set(connectors))
    geom_id = gg["geometry_group_id"]
    group_id = f"CH-{min(comp):06d}"
    # Manual corrections survive option/label re-evaluation via face sets.
    selected_override = (manual.get("selected") or {}).get(group_id)
    added_map = manual.get("added") or {}
    removed = set(manual.get("removed") or ())
    added_here = {int(f) for f, gid in added_map.items()
                  if gid in (group_id, geom_id) or int(f) in candidate}
    if selected_override is True:
        selected = set(candidate) | added_here
    elif selected_override is False:
        selected = set(added_here)
    else:
        selected = (set(candidate) if decision == "include" else set()) | added_here
    removed_here = removed & (set(candidate) | added_here)
    selected -= removed_here
    final_decision = "include" if selected else decision
    full_candidate = set(candidate)
    manual_correction = {
        "selected_override": selected_override,
        "added_faces": sorted(f for f in added_here if f not in full_candidate or f in selected),
        "removed_faces": sorted(removed_here),
    }
    reasons = []
    for d in decs:
        if d["reason_code"] not in reasons:
            reasons.append(d["reason_code"])
    fit = {
        "sections": round(_median([x["fit_quality"] for x in mattrs], 0.0), 3),
        "residual": dims.get("residual"),
        "width_cv": round(max((x.get("width_cv", 0.0) for x in mattrs), default=0.0), 4),
        "exposed_ratio": round(_median([x.get("open_ratio", 0.0) for x in mattrs], 0.0), 3),
    }
    return {
        "group_id": group_id,
        "geometry_group_id": geom_id,
        "type": gg["type"],
        "main_face_ids": sorted(comp),
        "connector_face_ids": sorted(connectors),
        "candidate_faces": candidate,
        "faces": candidate,
        "dimensions": dims,
        "fit_quality": fit,
        "supports": {
            "side_a": {"faces": support_a, "labels": support_a_labels},
            "side_b": {"faces": support_b, "labels": support_b_labels},
        },
        "functional_associations": assocs,
        "region": region,
        "glue_status": glue,
        "default_decision": decision,
        "default_label": _decision_label(decision),
        "default_selected": decision == "include",
        "reason_code": reason_code,
        "reason": reason,
        "reasons": reasons,
        "selected": bool(selected),
        "selected_faces": sorted(selected),
        "manual_correction": manual_correction,
        "final_decision": final_decision,
        "final_label": _decision_label(final_decision),
        "written_layer": "倒角" if selected else None,
        "conflicts": [],
    }


def _decision_label(decision: str) -> str:
    return {"include": "独立倒角", "keep": "保留原工序", "pending": "待确认"}.get(decision, decision)


def feature_chamfer_split(model: Model, params: dict, labels, multi_labels, records,
                          rec: dict, geom: ChamferGeometry | None = None) -> dict:
    """Resolve which existing feature chamfer candidates are truly exposed
    independent chamfers versus transitions kept in the original feature."""
    ftype = rec.get("feature_type")
    if ftype not in ("行位槽", "镶件位", "虎口"):
        return {"chamfer": [], "keep": [], "reasons": {}}
    attrs = rec.get("attributes") or {}
    if not isinstance(attrs, dict):
        attrs = {}
    paint = set(int(x) for x in (rec.get("paint_face_ids") or rec.get("face_ids") or ()))
    candidates = set(int(x) for x in (attrs.get("chamfer_faces") or ()))
    candidates.update(int(x) for x in (rec.get("chamfer_face_ids") or ()))
    candidates &= paint
    if not candidates:
        return {"chamfer": [], "keep": [], "reasons": {}}
    if geom is None:
        geom = ChamferGeometry(model, params, only_faces=candidates)
    else:
        geom = geom.subset(candidates)
    maps = _collect_maps(geom.m, labels, multi_labels, records)
    fctx = _feature_context(maps[2])
    # Ensure the record being evaluated is visible even before it is inserted in records.
    if all(r.get("feature_id") != rec.get("feature_id") for r in maps[2]):
        maps = _collect_maps(geom.m, labels, multi_labels, list(maps[2]) + [rec])
        fctx = _feature_context(maps[2])
    group_of = {}
    for gg in geom.geometry_groups:
        for f in gg["faces"] + gg.get("connector_faces", ()):
            group_of.setdefault(f, gg)
    chamber, keep, reasons = [], [], {}
    connectors = []
    for fid in sorted(candidates):
        gg = group_of.get(fid)
        if gg is None or (fid not in geom.face_metrics
                          and fid not in gg.get("connector_faces", ())):
            keep.append(fid)
            reasons[str(fid)] = "NOT_GEOMETRIC_CHAMFER"
            continue
        dec = _decide_face(geom, gg, fid, maps, fctx, False)
        # Preserve the source feature label in the decision map: feature record
        # labels are already present, so internal transitions resolve to keep.
        if dec["decision"] == "include" and fid in geom.face_metrics:
            chamber.append(fid)
        elif (ftype == "虎口" and dec["decision"] == "include"
              and fid in attrs.get("transition_faces", ())):
            connectors.append((fid, gg))
        else:
            keep.append(fid)
            reasons[str(fid)] = dec["reason_code"]
    # 小端片自身没有完整截面，只能跟随本组直接共边、已确认的倒角，禁止链式带入。
    confirmed = set(chamber)
    for fid, gg in connectors:
        if confirmed.intersection(gg["faces"], model.neighbors(fid)):
            chamber.append(fid)
        else:
            keep.append(fid)
            reasons[str(fid)] = "NO_CONFIRMED_CHAMFER_SUPPORT"
    return {"chamfer": sorted(chamber), "keep": sorted(keep), "reasons": reasons}


def detect_chamfers(model: Model, params: dict, labels=None, multi_labels=None, records=None, *,
                    include_glue: bool = False, types=None, seed_face=None, manual=None) -> dict:
    geom = ChamferGeometry(model, params)
    return geom.build_result(labels, multi_labels, records, include_glue=include_glue,
                             types=types, seed_face=seed_face, manual=manual)
