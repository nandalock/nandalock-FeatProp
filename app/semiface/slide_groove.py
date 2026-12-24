"""行位槽几何：运动方向、导向截面、包络与截面一致性。

这里不使用固定的 X/Y/Z 面号或尺寸。所有数值来自参数表和当前模型：
优先用槽底和共边导向壁确定运动方向，成对反向的侧壁确定横向，水平导向面确定
槽底，沿运动方向迭代扩展出包络，再用截面包含关系核对滑块能否从槽口退出。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import log1p

import numpy as np

from .geometry import Model
from .patches import COPLANAR


# ------------------------------------------------------------------ 基础几何
def unit(v) -> np.ndarray:
    a = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(a))
    return a / n if n > 1e-12 else np.zeros_like(a)


def points_of(f) -> np.ndarray:
    pts = f.tris.reshape(-1, 3) if len(f.tris) else f.samples
    return np.asarray(pts, dtype=float)


def normal_of(f) -> np.ndarray:
    return unit(f.normal)


def _flat_support(f, normal, tolerance: float) -> bool:
    """搜索和手点共用平面度检查，兼容用样条表示的平面。"""
    if f.stype == "plane":
        return True
    if f.stype in ("cone", "cylinder", "sphere", "torus"):
        return False
    pts = points_of(f)
    if len(pts) < 3:
        return False
    offsets = pts @ normal
    if len(f.samples):
        offsets = np.concatenate((offsets, f.samples @ normal))
    return float(np.ptp(offsets)) <= tolerance


def _principal_axis(f) -> tuple[np.ndarray | None, float]:
    """面内最长方向与该方向的细长比（长/短）。"""
    pts = points_of(f)
    if len(pts) < 3:
        return None, 0.0
    x = pts - pts.mean(axis=0)
    vals, vecs = np.linalg.eigh(x.T @ x)
    order = np.argsort(vals)[::-1]
    n = normal_of(f)
    e = vecs[:, order[0]]
    e = e - float(e @ n) * n
    if float(np.linalg.norm(e)) < 1e-6:
        return None, 0.0
    e = unit(e)
    e2 = unit(np.cross(n, e))
    if float(np.linalg.norm(e2)) < 1e-6:
        return None, 0.0
    long_span = float(np.ptp(pts @ e))
    short_span = float(np.ptp(pts @ e2))
    ratio = long_span / short_span if short_span > 1e-9 else 1e9
    return e, ratio


def _area_cap(faces, params: dict | None = None) -> float:
    if not faces:
        return 1.0
    areas = sorted(float(f.area) for f in faces)
    median = areas[len(areas) // 2]
    factor = 8.0
    if params is not None:
        factor = float(params["features"]["行位槽"].get("area_cap_median_factor", 8.0))
    return max(1.0, factor * median)


# ------------------------------------------------------------------ 局部搜索
def _bbox_distance(point: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> float:
    delta = np.maximum(np.maximum(bmin - point, point - bmax), 0.0)
    return float(np.linalg.norm(delta))


def build_local_patch(m: Model, seed: int, params: dict, labels, hops: int, *,
                      find_anchor: bool = False) -> dict[int, int]:
    """返回面号 → 拓扑层数。只用于规则推断，不参与最终标注。

    建槽时用种子一圈面的包围盒对角线限制空间半径。反查槽底时小倒角的
    邻域可能远小于槽深，仅限制共边层数和面数，再从候选底面反向证明连通。
    """
    sp = params["features"]["行位槽"]
    max_area = float(sp.get("patch_max_face_area_ratio", 0.005)) * m.total_area
    max_faces = int(sp.get("patch_max_faces", 1200))
    from .features import hole_like

    seed_face = m.faces[seed]
    seed_c = np.asarray(seed_face.centroid, dtype=float)
    ring_pts = [points_of(seed_face)]
    for nb in m.neighbors(seed):
        face = m.faces[nb]
        if face.area > max_area or face.area < 1e-8 or face.outer_wall or nb in labels:
            continue
        if hole_like(m, face, params):
            continue
        ring_pts.append(points_of(face))
    ring = np.vstack(ring_pts)
    diag = float(np.linalg.norm(ring.max(axis=0) - ring.min(axis=0)))
    radius = max(float(sp.get("patch_radius_min", 20.0)),
                 float(sp.get("patch_radius_factor", 1.0)) * diag)
    dist = {seed: 0}
    queue = deque([seed])
    while queue and len(dist) < max_faces:
        f = queue.popleft()
        d = dist[f]
        if d >= hops:
            continue
        for nb in m.neighbors(f):
            if nb in dist or nb in labels:
                continue
            face = m.faces[nb]
            if face.outer_wall or face.area > max_area or face.area < 1e-8:
                continue
            if hole_like(m, face, params):
                continue
            if not find_anchor and _bbox_distance(seed_c, np.asarray(face.bbox_min, dtype=float),
                                                  np.asarray(face.bbox_max, dtype=float)) > radius:
                continue
            dist[nb] = d + 1
            queue.append(nb)
    return dist


# ------------------------------------------------------------------ 运动方向
def _candidate_axes(m: Model, patch: dict[int, int], params: dict) -> list[dict]:
    """候选轴：面法向、面内长轴、法向叉积。运动方向通常在端壁法向/长轴里。"""
    sp = params["features"]["行位槽"]
    faces = [m.faces[i] for i in patch]
    cap = _area_cap(faces, params)
    ac = sp.get("axis_candidate", {})
    out: list[dict] = []
    cos_tol = float(np.cos(np.radians(float(ac.get("cluster_deg", 5.0)))))

    def add(v, weight: float):
        v = unit(v)
        if float(np.linalg.norm(v)) < 0.5 or weight <= 1e-9:
            return
        for c in out:
            dot = float(v @ c["axis"])
            if abs(dot) >= cos_tol:
                if dot < 0:
                    v = -v
                c["weight"] += weight
                c["count"] += 1
                return
        out.append({"axis": v, "weight": float(weight), "count": 1})

    for fid, hop in patch.items():
        f = m.faces[fid]
        w = min(float(f.area), cap) * (1.0 if hop <= 1 else float(ac.get("hop_weight", 0.35)))
        add(normal_of(f), w)
        e, ratio = _principal_axis(f)
        if e is not None and ratio >= 1.30:
            add(e, w * min(ratio, 5.0))
    top = sorted(faces, key=lambda f: float(f.area), reverse=True)[: int(ac.get("cross_max_faces", 48))]
    for i in range(len(top)):
        for j in range(i + 1, len(top)):
            a, b = top[i], top[j]
            na, nb = normal_of(a), normal_of(b)
            dot = abs(float(na @ nb))
            if dot > 0.95:
                continue
            add(np.cross(na, nb), (float(a.area) * float(b.area)) ** 0.5 * (1.0 - dot))
    return sorted(out, key=lambda c: c["weight"], reverse=True)[:40]


def _boundary_info(m: Model, pts: np.ndarray, axis: np.ndarray) -> dict:
    proj = pts @ axis
    lo, hi = float(proj.min()), float(proj.max())
    # 轴有正负：包围盒在两个方向上的投影要先排序，不能假设 bbox_min 更小。
    b_lo, b_hi = sorted((float(np.asarray(m.bbox_min, dtype=float) @ axis),
                         float(np.asarray(m.bbox_max, dtype=float) @ axis)))
    m_lo, m_hi = lo - b_lo, b_hi - hi
    return {"lo": lo, "hi": hi, "margin_lo": m_lo, "margin_hi": m_hi,
            "margin": min(m_lo, m_hi)}


def _guide_normal(m: Model, patch: dict[int, int], A: np.ndarray,
                  params: dict) -> tuple[np.ndarray | None, int | None]:
    """槽底/台阶这类“非横向”大面积平面法向，用来把运动轴压回截面内。"""
    best = None
    for fid in patch:
        f = m.faces[fid]
        if f.area < float(params["features"]["行位槽"].get("wall_min_area", 2.0)):
            continue
        n = normal_of(f)
        if abs(float(n @ A)) > float(params["features"]["行位槽"].get("guide_normal_axis_tol", 0.50)):
            continue
        if best is None or float(f.area) > float(best[0].area):
            best = (f, fid)
    if best is None:
        return None, None
    return unit(best[0].normal), best[1]


def _pair_normal_axis(m: Model, pair: "WallPair") -> np.ndarray:
    """用成对侧壁的实际面法向求出无投影倾角的横向轴。"""
    vec = np.zeros(3)
    total = 0.0
    cap = _area_cap([m.faces[f] for f in pair.faces])
    for fid in pair.faces:
        n = normal_of(m.faces[fid])
        sign = 1.0 if float(n @ pair.axis) >= 0 else -1.0
        w = min(float(m.faces[fid].area), cap)
        vec += sign * w * n
        total += w
    axis = unit(vec)
    return axis if total > 0 and float(np.linalg.norm(axis)) > 0.5 else pair.axis


def refine_axes(m: Model, patch: dict[int, int], seed: int, D: np.ndarray,
                params: dict, pair: "WallPair | None" = None):
    """用槽底面法向把运动轴压到截面内，消除 B 样条圆角长轴带来的倾角。"""
    try:
        if pair is None:
            pair = infer_wall_pair(m, patch, seed, D, params)
    except ValueError:
        return unit(D), None, None, None, "unknown", None
    A0 = _pair_normal_axis(m, pair)
    B0 = _orient_b(np.cross(D, A0))
    B_est, normal_face, mode = None, None, "lateral"
    try:
        floors, _, _, mode0 = find_floor(m, patch, D, A0, B0, pair.faces, params)
    except ValueError:
        floors, mode0 = [], "lateral"
    if floors:
        vec = np.zeros(3)
        total = 0.0
        for fid in floors:
            f = m.faces[fid]
            vec += float(f.area) * normal_of(f)
            total += float(f.area)
        if total > 0 and float(np.linalg.norm(vec)) > 1e-6:
            B_est = unit(vec)
            normal_face = max(floors, key=lambda f: float(m.area_of(f)))
            mode = mode0
    if B_est is None:
        B_est, normal_face = _guide_normal(m, patch, A0, params)
    if B_est is None:
        return unit(D), A0, B0, pair, "lateral", None
    if abs(float(D @ B_est)) >= float(params["features"]["行位槽"].get("blind_axis_parallel_min", 0.80)):
        # 槽底法向与装拆方向平行：顶部开放的盲槽。
        B = _orient_b(np.cross(D, A0))
        return unit(D), A0, B, pair, "blind", normal_face
    # 运动方向同时垂直槽底法向和导向侧壁法向，直接叉积得到无倾角的轴。
    cross_d = unit(np.cross(A0, B_est))
    if float(np.linalg.norm(cross_d)) >= 0.5:
        if float(cross_d @ D) < 0:
            cross_d = -cross_d
        D = cross_d
    else:
        D = unit(D - float(D @ B_est) * B_est)
    B = _orient_b(B_est)
    A = unit(np.cross(B, D))
    if float(A @ A0) < 0:
        A = -A
    return D, A, B, pair, mode, normal_face


def _end_evidence(m: Model, patch: dict[int, int], axis: np.ndarray,
                  info: dict, params: dict, guide_n: np.ndarray | None = None) -> dict:
    """沿候选轴两端的横墙面积；槽底/台阶法向不算端壁。"""
    sp = params["features"]["行位槽"]
    span = max(info["hi"] - info["lo"], 1e-6)
    band = max(0.5, float(sp.get("end_band_span_ratio", 0.12)) * span)
    total = 0.0
    lo_area = hi_area = 0.0
    faces = []
    for fid in patch:
        f = m.faces[fid]
        if f.area < float(sp.get("wall_min_area", 2.0)):
            continue
        n = normal_of(f)
        if abs(float(n @ axis)) < float(sp.get("end_wall_nd", 0.85)):
            continue
        if guide_n is not None and abs(float(n @ guide_n)) >= float(sp.get("end_wall_nd", 0.85)):
            continue
        c = float(np.asarray(f.centroid, dtype=float) @ axis)
        total += float(f.area)
        if c <= info["lo"] + band:
            lo_area += float(f.area)
        elif c >= info["hi"] - band:
            hi_area += float(f.area)
        faces.append(fid)
    return {"faces": sorted(faces), "total_area": total,
            "lo_area": lo_area, "hi_area": hi_area, "band": band}


def infer_motion_axis(m: Model, patch: dict[int, int], seed: int,
                      params: dict, labels=None) -> tuple[np.ndarray, dict]:
    """选“朝模具外侧开口”的轴；槽宽可能大于运动长度，不能只看最长轴。"""
    sp = params["features"]["行位槽"]
    p2 = build_local_patch(m, seed, params, labels or {}, int(sp.get("axis_patch_hops", 2)))
    if len(p2) < 3:
        p2 = patch
    pts = np.vstack([points_of(m.faces[f]) for f in p2])
    bbox = np.asarray(m.bbox_max, dtype=float) - np.asarray(m.bbox_min, dtype=float)
    scale = max(5.0, float(sp.get("boundary_scale_model_ratio", 0.03)) *
                float(np.linalg.norm(bbox)))
    asc = sp.get("axis_scoring", {})
    items = []
    for cand in _candidate_axes(m, p2, params):
        axis = cand["axis"]
        pair = None
        pair_err = ""
        try:
            pair = infer_wall_pair(m, p2, seed, axis, params)
        except ValueError as exc:
            pair_err = str(exc)
        D_ref, A_ref, B_ref, pair_ref, mode_hint, guide_face = refine_axes(
            m, p2, seed, axis, params, pair)
        if pair_ref is not None:
            pair = pair_ref
        binfo = _boundary_info(m, pts, D_ref)
        guide_n = D_ref if mode_hint == "blind" else B_ref
        end = _end_evidence(m, p2, D_ref, binfo, params, guide_n)
        near_lo = binfo["margin_lo"] <= binfo["margin_hi"]
        near_area = end["lo_area"] if near_lo else end["hi_area"]
        far_area = end["hi_area"] if near_lo else end["lo_area"]
        pair_area = 0.0
        if pair is not None:
            pair_area = sum(float(m.faces[f].area) for f in pair.faces)
        open_near = near_area <= max(1.0, float(asc.get("open_near_pair_ratio", 0.12)) * pair_area)
        far_end = far_area > max(1.0, float(asc.get("far_end_pair_ratio", 0.12)) * pair_area)
        no_end = end["total_area"] <= max(1.0, float(asc.get("no_end_pair_ratio", 0.05)) * pair_area)
        ext = float(np.ptp(pts @ D_ref))
        # 两端都被非槽底法向的横墙夹住：该方向不是滑块运动方向。
        blocker_lo = blocker_hi = 0.0
        blocker_band = max(0.5, float(asc.get("blocker_band_extent_ratio", 0.15)) * ext)
        low_d = float((pts @ D_ref).min())
        high_d = float((pts @ D_ref).max())
        for fid in p2:
            f = m.faces[fid]
            if f.area < float(sp.get("wall_min_area", 2.0)):
                continue
            n = normal_of(f)
            if abs(float(n @ D_ref)) < float(sp.get("end_wall_nd", 0.85)):
                continue
            if guide_n is not None and abs(float(n @ guide_n)) >= float(sp.get("end_wall_nd", 0.85)):
                continue
            c = float(np.asarray(f.centroid, dtype=float) @ D_ref)
            if c <= low_d + blocker_band:
                blocker_lo += float(f.area)
            elif c >= high_d - blocker_band:
                blocker_hi += float(f.area)
        blocker_min = float(sp.get("blocker_min_area_ratio", 0.05)) * max(pair_area, 1.0)
        blocked_both = blocker_lo > blocker_min and blocker_hi > blocker_min
        boundary_score = (float(asc.get("boundary_weight", 35.0)) *
                          np.exp(-max(binfo["margin"], 0.0) / scale) *
                          (float(sp.get("boundary_through_scale", 0.5)) if no_end else 1.0))
        pair_bonus = (float(asc.get("pair_base", 15.0)) +
                      min(float(pair.score), float(asc.get("pair_score_cap", 10.0))) *
                      float(asc.get("pair_score_scale", 0.5))) if pair is not None else 0.0
        end_bonus = (float(asc.get("end_weight", 8.0)) *
                     min(1.0, end["total_area"] / max(pair_area, 1.0)))
        score = boundary_score + pair_bonus + end_bonus
        if open_near:
            score += float(asc.get("open_near_bonus", 10.0))
        if far_end:
            score += float(asc.get("far_end_bonus", 5.0))
        if blocked_both:
            score -= float(sp.get("blocked_axis_penalty", 30.0))
        item = {"axis": unit(D_ref), "axis_raw": unit(axis),
                "A": A_ref, "B": B_ref, "mode": mode_hint, "guide_face": guide_face,
                "score": float(score), "candidate": cand, "extent": ext,
                "blocked_both": blocked_both, "blocker_lo": blocker_lo,
                "blocker_hi": blocker_hi,
                "boundary": binfo, "end": end, "pair": pair,
                "pair_error": pair_err, "open_near": open_near,
                "far_end": far_end, "near_lo": near_lo}
        items.append(item)
    # 只要存在“侧向开口且成对侧壁”的候选，就优先侧向运动；顶部装拆方向只在
    # 侧向两端都被端壁封住时采用。
    lateral_open = any(it["mode"] != "blind" and it["open_near"] and
                       it["pair"] is not None and not it.get("blocked_both", False)
                       for it in items)
    if lateral_open:
        penalty = float(sp.get("blind_axis_penalty", 25.0))
        for it in items:
            if it["mode"] == "blind":
                it["score"] -= penalty
    max_ext = max((it["extent"] for it in items), default=0.0)
    if max_ext > 1e-9:
        weight = float(sp.get("axis_extent_weight", 12.0))
        for it in items:
            it["score"] += weight * it["extent"] / max_ext
    best = max(items, key=lambda x: x["score"]) if items else None
    if best is None or best["score"] <= 0:
        raise ValueError("无法从槽形推断运动方向")
    axis = best["axis"]
    # 朝向：优先朝最近的模具外边界；若端壁证据更支持另一侧，则反向。
    sign = -1.0 if best["near_lo"] else 1.0
    end_near = best["end"]["lo_area"] if best["near_lo"] else best["end"]["hi_area"]
    end_far = best["end"]["hi_area"] if best["near_lo"] else best["end"]["lo_area"]
    if (end_near > end_far * float(asc.get("end_near_ratio", 1.5)) and
            end_far <= max(1.0, float(asc.get("end_far_pair_ratio", 0.12)) *
                           best["end"]["total_area"])):
        sign = -sign
    D = unit(sign * axis)
    return D, {
        "axis": [round(float(x), 6) for x in D],
        "axis_raw": [round(float(x), 6) for x in best.get("axis_raw", axis)],
        "mode_hint": best.get("mode"),
        "guide_face": best.get("guide_face"),
        "score": round(best["score"], 3),
        "boundary_margin": round(best["boundary"]["margin"], 3),
        "boundary_margin_lo": round(best["boundary"]["margin_lo"], 3),
        "boundary_margin_hi": round(best["boundary"]["margin_hi"], 3),
        "pair_score": round(float(best["pair"].score), 3) if best["pair"] else None,
        "pair_error": best["pair_error"],
        "open_near": best["open_near"], "far_end": best["far_end"],
        "end_area_lo": round(best["end"]["lo_area"], 3),
        "end_area_hi": round(best["end"]["hi_area"], 3),
        "confidence": round(min(1.0, best["score"] /
                                float(asc.get("confidence_divisor", 80.0))), 4),
    }


# ------------------------------------------------------------------ 导向侧壁对
def _seed_wall_like(m: Model, seed: int, axis: np.ndarray, params: dict) -> bool:
    sp = params["features"]["行位槽"]
    f = m.faces[seed]
    if f.area < float(sp.get("wall_min_area", 2.0)):
        return False
    n = normal_of(f)
    if abs(float(n @ axis)) > float(sp.get("face_in_section_tol", 0.35)):
        return False
    # 槽底/台阶通常朝模具开模方向；侧壁法向水平分量更大。
    if abs(float(n[2])) > float(sp.get("seed_wall_pull_nz_max", 0.70)):
        return False
    e, ratio = _principal_axis(f)
    if e is None or ratio < float(sp.get("seed_wall_elongation_min", 1.30)):
        return False
    return abs(float(e @ axis)) >= float(sp.get("seed_wall_axis_min", 0.70))


@dataclass
class WallPair:
    axis: np.ndarray
    faces: list[int]
    clusters: list[dict]
    score: float
    evidence: dict = field(default_factory=dict)


def _split_components(m: Model, cluster: dict, index: int, dist: dict[int, int]) -> list[dict]:
    remaining = set(cluster["faces"])
    comps = []
    while remaining:
        start = min(remaining)
        remaining.remove(start)
        comp = [start]
        queue = [start]
        while queue:
            f = queue.pop()
            for nb in m.neighbors(f):
                if nb in remaining:
                    remaining.remove(nb)
                    comp.append(nb)
                    queue.append(nb)
        comps.append({
            "cluster": index, "axis": cluster["axis"], "faces": sorted(comp),
            "area": sum(float(m.faces[f].area) for f in comp),
            "hops": [dist.get(f, 999) for f in comp],
        })
    return comps


def infer_wall_pair(m: Model, dist: dict[int, int], seed: int, axis: np.ndarray,
                    params: dict) -> WallPair:
    sp = params["features"]["行位槽"]
    tol_deg = float(sp.get("normal_cluster_deg", 15.0))
    cos_tol = float(np.cos(np.radians(tol_deg)))
    in_tol = float(sp.get("face_in_section_tol", 0.35))
    clusters: list[dict] = []
    for fid, hop in dist.items():
        f = m.faces[fid]
        if f.area < float(sp.get("wall_min_area", 2.0)):
            continue
        n = normal_of(f)
        if abs(float(n @ axis)) > in_tol:
            continue
        proj = n - float(n @ axis) * axis
        if float(np.linalg.norm(proj)) < 0.30:
            continue
        u = unit(proj)
        for c in clusters:
            # 侧壁必须按“同向法向”聚类；+X 与 -X 要分开，才能组成一对。
            if float(u @ c["axis"]) >= cos_tol:
                c["faces"].append(fid)
                c["area"] += float(f.area)
                c["hops"].append(hop)
                break
        else:
            clusters.append({"axis": u, "faces": [fid], "area": float(f.area), "hops": [hop]})
    if len(clusters) < 2:
        raise ValueError("没有找到成对的导向侧壁法向")
    # 同一法向簇里，孔壁延伸面/小倒角面积远小于主侧壁，先按面积剔除。
    cluster_area_ratio = float(sp.get("pair_cluster_area_ratio", 0.50))
    for c in clusters:
        max_area = max((float(m.faces[f].area) for f in c["faces"]), default=0.0)
        c["faces"] = [f for f in c["faces"]
                      if float(m.faces[f].area) >= cluster_area_ratio * max_area]
        c["area"] = sum(float(m.faces[f].area) for f in c["faces"])
        c["hops"] = [dist.get(f, 999) for f in c["faces"]]
    clusters = [c for c in clusters if c["faces"]]
    if len(clusters) < 2:
        raise ValueError("没有找到成对的导向侧壁法向")
    # 同一法向的不同槽会连成一个大簇；先按拓扑连通拆开，避免把相邻槽的侧壁
    # 当成同一对，导致槽底/包络跑到另一个槽。
    comps: list[dict] = []
    for i, c in enumerate(clusters):
        comps.extend(_split_components(m, c, i, dist))
    ps = sp.get("pair_scoring", {})
    seed_wall = _seed_wall_like(m, seed, axis, params)
    seed_f = m.faces[seed]
    seed_n = normal_of(seed_f)
    seed_c = np.asarray(seed_f.centroid, dtype=float)
    seed_bbox = np.asarray(seed_f.bbox_max, dtype=float) - np.asarray(seed_f.bbox_min, dtype=float)
    near_scale = max(10.0, float(sp.get("pair_near_scale_ratio", 0.5)) *
                     float(np.linalg.norm(seed_bbox)))
    best = None
    max_hops = int(sp.get("pair_max_hops", 3))
    inside_ratio = float(sp.get("pair_inside_margin_ratio", 0.05))
    min_span = float(sp.get("pair_min_span_overlap", 0.20))
    for i in range(len(comps)):
        for j in range(i + 1, len(comps)):
            a, b = comps[i], comps[j]
            if a["cluster"] == b["cluster"]:
                continue
            dot_ab = float(a["axis"] @ b["axis"])
            if dot_ab > -cos_tol:          # 必须是反向的一对
                continue
            rep_a = max(a["faces"], key=lambda x: m.faces[x].area)
            rep_b = max(b["faces"], key=lambda x: m.faces[x].area)
            off_a = float(np.asarray(m.faces[rep_a].centroid, dtype=float) @ a["axis"])
            off_b = float(np.asarray(m.faces[rep_b].centroid, dtype=float) @ b["axis"])
            if dot_ab < 0:
                off_b = -off_b
            sep = abs(off_a - off_b)
            if sep < float(sp.get("pair_min_separation", 0.5)):
                continue
            lo, hi = sorted((off_a, off_b))
            margin = inside_ratio * sep
            seed_off = float(seed_c @ a["axis"])
            inside = lo + margin < seed_off < hi - margin
            membership = int(seed in a["faces"] or seed in b["faces"])
            hop_a = min(a["hops"])
            hop_b = min(b["hops"])
            bilateral = int(hop_a <= max_hops and hop_b <= max_hops)
            spans = []
            for c in (a, b):
                ds = []
                for fid in c["faces"]:
                    pts = points_of(m.faces[fid])
                    ds.append((float((pts @ axis).min()), float((pts @ axis).max())))
                spans.append((min(x[0] for x in ds), max(x[1] for x in ds)))
            overlap = min(spans[0][1], spans[1][1]) - max(spans[0][0], spans[1][0])
            base_span = min(spans[0][1] - spans[0][0], spans[1][1] - spans[1][0])
            span = overlap / base_span if base_span > 1e-9 else 0.0
            if span < min_span:
                continue
            da = min(float(np.linalg.norm(np.asarray(m.faces[f].centroid, dtype=float) - seed_c))
                     for f in a["faces"])
            db = min(float(np.linalg.norm(np.asarray(m.faces[f].centroid, dtype=float) - seed_c))
                     for f in b["faces"])
            near = float(np.exp(-(da + db) / near_scale))
            axis_parallel_seed = abs(float(seed_n @ a["axis"]))
            score = (float(ps.get("bilateral", 3.0)) * bilateral +
                     float(ps.get("inside", 2.0)) * inside +
                     float(ps.get("membership", 3.0)) * membership +
                     float(ps.get("span", 4.0)) * span +
                     float(ps.get("area_log", 0.5)) * log1p(a["area"] + b["area"]) +
                     float(ps.get("separation_log", 0.2)) * log1p(sep) +
                     float(ps.get("near", 6.0)) * near)
            if seed_wall:
                score += (float(ps.get("seed_wall_bonus", 4.0)) if membership
                          else -float(ps.get("seed_wall_penalty", 3.0)))
            else:
                score += (float(ps.get("seed_perp_bonus", 3.0))
                          if axis_parallel_seed < 0.80
                          else -float(ps.get("seed_parallel_penalty", 4.0)))
            item = {"score": score, "axis": unit(a["axis"]), "off_a": off_a, "off_b": off_b,
                    "sep": sep, "inside": inside, "bilateral": bilateral,
                    "membership": membership, "span": span, "near": near,
                    "hop_a": hop_a, "hop_b": hop_b,
                    "faces": sorted(set(a["faces"] + b["faces"])),
                    "seed_wall": seed_wall}
            if best is None or score > best["score"]:
                best = item
    if best is None:
        raise ValueError("没有找到满足运动方向且相对布置的导向侧壁")
    return WallPair(best["axis"], best["faces"], comps, best["score"], {
        "inside": best["inside"], "bilateral": best["bilateral"],
        "membership": best["membership"], "span": round(best["span"], 3),
        "separation": round(best["sep"], 3), "seed_wall": best["seed_wall"],
        "near": round(best["near"], 3),
    })


# ------------------------------------------------------------------ 槽底与包络
def _orient_b(B: np.ndarray) -> np.ndarray:
    B = unit(B)
    if abs(float(B[2])) >= 0.30:
        if float(B[2]) < 0:
            B = -B
    return B


def _horizontal(f, B: np.ndarray, tol: float) -> bool:
    return abs(float(normal_of(f) @ B)) >= tol


def _wall_like(f, D: np.ndarray, B: np.ndarray, params: dict) -> bool:
    sp = params["features"]["行位槽"]
    n = normal_of(f)
    if abs(float(n @ D)) > float(sp.get("wall_broad_d_tol", 0.80)):
        return False
    if abs(float(n @ B)) > float(sp.get("wall_n_b_max", 0.90)):
        return False
    return True


def _floor_centroid(f, B: np.ndarray) -> float:
    return float(np.asarray(f.centroid, dtype=float) @ B)


def find_floor(m: Model, faces, D: np.ndarray, A: np.ndarray, B: np.ndarray,
               pair_faces, params: dict):
    """返回 (槽底面, 槽底坐标, 横向范围, 模式)。

    lateral：槽底法向沿 B，运动方向沿 D，槽从侧面退出。
    blind：槽底法向沿 D，运动/装拆方向朝槽口（顶部开放的盲槽）。
    """
    sp = params["features"]["行位槽"]
    a_margin = float(sp.get("width_margin", 0.25))
    offs = []
    for fid in pair_faces:
        f = m.faces[fid]
        offs.append(float(np.asarray(f.centroid, dtype=float) @ A))
    if not offs:
        raise ValueError("没有导向侧壁，找不到行位槽槽底")
    a_lo, a_hi = min(offs) - a_margin, max(offs) + a_margin
    hor = float(sp.get("horizontal_n_tol", 0.90))
    lat_tol = float(sp.get("floor_lateral_tol", 0.50))
    # 槽底必须落在导向侧壁的高度/运动范围内；否则会误选模板底面或分型大面。
    wall_b = np.concatenate([points_of(m.faces[f]) @ B for f in pair_faces])
    wall_d = np.concatenate([points_of(m.faces[f]) @ D for f in pair_faces])
    b_lo, b_hi = float(wall_b.min()), float(wall_b.max())
    d_lo, d_hi = float(wall_d.min()), float(wall_d.max())
    below_min = float(sp.get("floor_below_min", 2.0))
    below_ratio = float(sp.get("floor_below_height_ratio", 1.5))
    b_tol = max(below_min, below_ratio * max(b_hi - b_lo, 0.0))
    d_tol = max(below_min, below_ratio * max(d_hi - d_lo, 0.0))
    lateral, blind = [], []
    for fid in faces:
        f = m.faces[fid]
        n = normal_of(f)
        if abs(float(n @ A)) > lat_tol:
            continue
        a = float(np.asarray(f.centroid, dtype=float) @ A)
        if not (a_lo - a_margin <= a <= a_hi + a_margin):
            continue
        b = float(np.asarray(f.centroid, dtype=float) @ B)
        d = float(np.asarray(f.centroid, dtype=float) @ D)
        if abs(float(n @ B)) >= hor and b_lo - b_tol <= b <= b_hi + b_tol:
            lateral.append(fid)
        elif abs(float(n @ D)) >= hor and d_lo - d_tol <= d <= d_hi + d_tol:
            blind.append(fid)
    groups = []
    max_lat = max((float(m.area_of(f)) for f in lateral), default=0.0)
    max_blind = max((float(m.area_of(f)) for f in blind), default=0.0)
    if max_lat > 0:
        groups.append(("lateral", max_lat, lateral))
    if max_blind > 0:
        groups.append(("blind", max_blind, blind))
    if not groups:
        raise ValueError("导向侧壁之间没有水平槽底")
    mode, max_area, candidates = max(groups, key=lambda x: x[1])
    min_area = float(sp.get("floor_min_area_ratio", 0.05)) * max_area
    candidates = [fid for fid in candidates if float(m.area_of(fid)) >= min_area]
    band = float(sp.get("floor_band", 0.5))
    if mode == "lateral":
        level = min(_floor_centroid(m.faces[fid], B) for fid in candidates)
        floor_ids = [fid for fid in candidates
                     if _floor_centroid(m.faces[fid], B) <= level + band]
    else:
        level = min(float(np.asarray(m.faces[fid].centroid, dtype=float) @ D)
                    for fid in candidates)
        floor_ids = [fid for fid in candidates
                     if float(np.asarray(m.faces[fid].centroid, dtype=float) @ D)
                     <= level + band]
    # 共面分割的槽底合并，但只保留仍落在导向壁横向范围内的水平面。
    out = set(floor_ids)
    for fid in list(floor_ids):
        try:
            out.update(m.shell_component(fid, COPLANAR))
        except Exception:
            pass
    def keep(fid):
        if fid not in m.faces:
            return False
        f = m.faces[fid]
        if abs(float(normal_of(f) @ A)) > lat_tol:
            return False
        a = float(np.asarray(f.centroid, dtype=float) @ A)
        return a_lo - a_margin <= a <= a_hi + a_margin
    out = {fid for fid in out if keep(fid)}
    return sorted(out), level, (a_lo, a_hi), mode


def _inside(centroid: np.ndarray, frame: "SlideFrame", margin: float = 0.0) -> bool:
    d = float(centroid @ frame.D)
    a = float(centroid @ frame.A)
    b = float(centroid @ frame.B)
    return (frame.d_min - frame.length_margin - margin <= d <= frame.d_max + frame.length_margin + margin and
            frame.a_min - frame.width_margin - margin <= a <= frame.a_max + frame.width_margin + margin and
            frame.b_floor - frame.hole_opening_depth - margin <= b <= frame.b_top + frame.top_margin + margin)


@dataclass
class SlideFrame:
    seed: int
    D: np.ndarray
    A: np.ndarray
    B: np.ndarray
    d_min: float
    d_max: float
    a_min: float
    a_max: float
    b_floor: float
    b_top: float
    floor_faces: list[int]
    wall_faces: list[int]
    end_wall_faces: list[int]
    axis_source: str
    axis_evidence: dict
    confidence: float
    width_margin: float
    length_margin: float
    top_margin: float
    hole_opening_depth: float
    guide_d_min: float | None = None
    mode: str = "lateral"
    flags: dict = field(default_factory=dict)

    @property
    def length(self) -> float:
        return max(0.0, self.d_max - self.d_min)

    @property
    def width(self) -> float:
        return max(0.0, self.a_max - self.a_min)

    @property
    def height(self) -> float:
        return max(0.0, self.b_top - self.b_floor)

    @property
    def depth(self) -> float:
        if self.mode == "blind":
            return max(0.0, self.d_max - self.d_min)
        return self.height

    def coords(self, f) -> tuple[float, float, float, float, float, float]:
        pts = points_of(f)
        ds, aa, bb = pts @ self.D, pts @ self.A, pts @ self.B
        return (float(ds.min()), float(ds.max()), float(aa.min()), float(aa.max()),
                float(bb.min()), float(bb.max()))

    def centroid(self, f) -> tuple[float, float, float]:
        c = np.asarray(f.centroid, dtype=float)
        return float(c @ self.D), float(c @ self.A), float(c @ self.B)


def frame_to_dict(frame: SlideFrame) -> dict:
    """Serializable geometry snapshot used by clearance linkage."""
    return {
        "seed": int(frame.seed),
        "D": [round(float(x), 6) for x in frame.D],
        "A": [round(float(x), 6) for x in frame.A],
        "B": [round(float(x), 6) for x in frame.B],
        "d_min": round(float(frame.d_min), 6),
        "d_max": round(float(frame.d_max), 6),
        "a_min": round(float(frame.a_min), 6),
        "a_max": round(float(frame.a_max), 6),
        "b_floor": round(float(frame.b_floor), 6),
        "b_top": round(float(frame.b_top), 6),
        "floor_faces": [int(x) for x in frame.floor_faces],
        "wall_faces": [int(x) for x in frame.wall_faces],
        "end_wall_faces": [int(x) for x in frame.end_wall_faces],
        "guide_d_min": None if frame.guide_d_min is None else round(float(frame.guide_d_min), 6),
        "mode": frame.mode,
        "axis_source": frame.axis_source,
        "confidence": round(float(frame.confidence), 4),
        "width_margin": round(float(frame.width_margin), 6),
        "length_margin": round(float(frame.length_margin), 6),
        "top_margin": round(float(frame.top_margin), 6),
        "hole_opening_depth": round(float(frame.hole_opening_depth), 6),
        "flags": {str(k): bool(v) for k, v in frame.flags.items()},
    }


def frame_from_dict(data: dict) -> SlideFrame:
    return SlideFrame(
        seed=int(data.get("seed", 0)),
        D=unit(data["D"]), A=unit(data["A"]), B=unit(data["B"]),
        d_min=float(data["d_min"]), d_max=float(data["d_max"]),
        a_min=float(data["a_min"]), a_max=float(data["a_max"]),
        b_floor=float(data["b_floor"]), b_top=float(data["b_top"]),
        floor_faces=list(data.get("floor_faces") or ()),
        wall_faces=list(data.get("wall_faces") or ()),
        end_wall_faces=list(data.get("end_wall_faces") or ()),
        axis_source=str(data.get("axis_source") or ""),
        axis_evidence={},
        confidence=float(data.get("confidence", 0.0)),
        width_margin=float(data.get("width_margin", 0.25)),
        length_margin=float(data.get("length_margin", 0.5)),
        top_margin=float(data.get("top_margin", 0.5)),
        hole_opening_depth=float(data.get("hole_opening_depth", 2.0)),
        guide_d_min=None if data.get("guide_d_min") is None else float(data["guide_d_min"]),
        mode=str(data.get("mode") or "lateral"),
        flags=dict(data.get("flags") or {}),
    )


def _extend_range(lo: float, hi: float, a: float, b: float) -> tuple[float, float]:
    return min(lo, a), max(hi, b)


def refine_envelope(m: Model, patch: dict[int, int], pair: WallPair, floor_faces,
                    b_floor: float, D: np.ndarray, A: np.ndarray, B: np.ndarray,
                    params: dict) -> dict:
    sp = params["features"]["行位槽"]
    width_margin = float(sp.get("width_margin", 0.25))
    length_margin = float(sp.get("length_margin", 0.50))
    top_margin = float(sp.get("top_margin", 0.50))
    hole_depth = float(sp.get("hole_opening_depth", 2.0))
    a_margin = width_margin
    # 初始横向包络：导向侧壁的代表面。
    a_vals = [float(np.asarray(m.faces[fid].centroid, dtype=float) @ A) for fid in pair.faces]
    a_lo, a_hi = min(a_vals) - a_margin, max(a_vals) + a_margin
    # 初始运动方向包络：槽底及其相邻侧壁/端壁。
    d_lo, d_hi = float("inf"), -float("inf")
    floor_set = set(floor_faces)
    for fid in floor_faces:
        pts = points_of(m.faces[fid])
        d_lo, d_hi = _extend_range(d_lo, d_hi, float((pts @ D).min()), float((pts @ D).max()))
    b_top = b_floor
    for fid in floor_faces:
        for nb in m.neighbors(fid):
            if nb not in patch or nb in floor_set:
                continue
            f = m.faces[nb]
            if f.area < float(sp.get("wall_min_area", 2.0)):
                continue
            n = normal_of(f)
            if (abs(float(n @ D)) <= float(sp.get("face_in_section_tol", 0.35)) and
                    abs(float(n @ B)) <= float(sp.get("wall_n_b_max", 0.90))):
                pts = points_of(f)
                d_lo, d_hi = _extend_range(d_lo, d_hi, float((pts @ D).min()), float((pts @ D).max()))
                b_top = max(b_top, float((pts @ B).max()))
            elif abs(float(n @ D)) >= 0.85 and abs(float(n @ B)) <= float(sp.get("vertical_n_tol", 0.30)):
                pts = points_of(f)
                d_lo, d_hi = _extend_range(d_lo, d_hi, float((pts @ D).min()), float((pts @ D).max()))
    if not np.isfinite(d_lo) or not np.isfinite(d_hi) or d_hi <= d_lo:
        raise ValueError("找不到行位槽的运动方向范围")
    wall_ratio = float(sp.get("wall_area_ratio", 0.20))
    min_wall_area = float(sp.get("wall_min_area", 2.0))
    broad_d_tol = float(sp.get("wall_broad_d_tol", 0.80))
    pure_d_tol = float(sp.get("face_in_section_tol", 0.35))
    strong_a = float(sp.get("wall_normal_axis_min", 0.80))
    # 初始横向包络不能只看最靠近槽底的一级侧壁：台阶上的第二级侧壁通常
    # 更宽。先在初始运动范围内收集导向面，再按面积排除槽口倒角/顶部过渡碎面。
    init_walls = []
    for fid in patch:
        f = m.faces[fid]
        if f.area < min_wall_area or not _wall_like(f, D, B, params):
            continue
        d = float(np.asarray(f.centroid, dtype=float) @ D)
        b = float(np.asarray(f.centroid, dtype=float) @ B)
        if not (d_lo - length_margin <= d <= d_hi + length_margin and
                b >= b_floor - hole_depth):
            continue
        init_walls.append(fid)
    if init_walls:
        max_init = max(float(m.faces[fid].area) for fid in init_walls)
        init_walls = [fid for fid in init_walls
                      if float(m.faces[fid].area) >= wall_ratio * max_init]
        for fid in init_walls:
            pts = points_of(m.faces[fid])
            a_lo, a_hi = _extend_range(a_lo, a_hi, float((pts @ A).min()),
                                       float((pts @ A).max()))
            b_top = max(b_top, float((pts @ B).max()))
    for _ in range(max(1, int(sp.get("envelope_iterations", 8)))):
        old = (a_lo, a_hi, d_lo, d_hi, b_top)
        # 只在当前包络内统计主流导向面，避免远处的其它槽/大面把包络拉大。
        in_box = []
        for fid in patch:
            f = m.faces[fid]
            if f.area < min_wall_area:
                continue
            d, a, b = (float(np.asarray(f.centroid, dtype=float) @ D),
                       float(np.asarray(f.centroid, dtype=float) @ A),
                       float(np.asarray(f.centroid, dtype=float) @ B))
            if not (a_lo - a_margin <= a <= a_hi + a_margin and
                    b_floor - hole_depth <= b <= b_top + top_margin and
                    d_lo - length_margin <= d <= d_hi + length_margin):
                continue
            if _wall_like(f, D, B, params):
                in_box.append(fid)
        max_wall = max((float(m.faces[fid].area) for fid in in_box), default=0.0)
        for fid in list(patch):
            f = m.faces[fid]
            if f.area < min_wall_area:
                continue
            d, a, b = (float(np.asarray(f.centroid, dtype=float) @ D),
                       float(np.asarray(f.centroid, dtype=float) @ A),
                       float(np.asarray(f.centroid, dtype=float) @ B))
            if not (a_lo - a_margin <= a <= a_hi + a_margin and
                    b_floor - hole_depth <= b <= b_top + top_margin and
                    d_lo - length_margin <= d <= d_hi + length_margin):
                continue
            n = normal_of(f)
            nd = abs(float(n @ D))
            nb = abs(float(n @ B))
            na = abs(float(n @ A))
            pts = points_of(f)
            if _horizontal(f, B, float(sp.get("horizontal_n_tol", 0.90))) and na <= 0.50:
                # 槽底/台阶/顶面：只让它沿运动方向扩展；顶面若在横向包络外已被上面过滤。
                d_lo, d_hi = _extend_range(d_lo, d_hi, float((pts @ D).min()),
                                           float((pts @ D).max()))
                continue
            if nd >= float(sp.get("end_wall_nd", 0.85)) and nb <= float(sp.get("vertical_n_tol", 0.30)):
                # 端壁只用于把内端纳入；中部的横墙留给 step() 做阻挡判断。
                gap = float(sp.get("end_wall_inner_gap", 10.0))
                if abs(d - d_lo) <= gap or abs(d - d_hi) <= gap:
                    d_lo, d_hi = _extend_range(d_lo, d_hi, float((pts @ D).min()),
                                               float((pts @ D).max()))
                continue
            if na >= strong_a and nb <= float(sp.get("wall_n_b_max", 0.90)):
                if max_wall > 0 and f.area < wall_ratio * max_wall:
                    continue
                a_lo, a_hi = _extend_range(a_lo, a_hi, float((pts @ A).min()),
                                           float((pts @ A).max()))
                b_top = max(b_top, float((pts @ B).max()))
                if nd <= pure_d_tol:
                    d_lo, d_hi = _extend_range(d_lo, d_hi, float((pts @ D).min()),
                                               float((pts @ D).max()))
                continue
            if na >= 0.25 and nb <= float(sp.get("wall_n_b_max", 0.90)) and nd <= broad_d_tol:
                if max_wall > 0 and f.area < wall_ratio * max_wall:
                    continue
                a_lo, a_hi = _extend_range(a_lo, a_hi, float((pts @ A).min()),
                                           float((pts @ A).max()))
                b_top = max(b_top, float((pts @ B).max()))
                if nd <= pure_d_tol:
                    d_lo, d_hi = _extend_range(d_lo, d_hi, float((pts @ D).min()),
                                               float((pts @ D).max()))
        if all(abs(x - y) < 1e-6 for x, y in zip(old, (a_lo, a_hi, d_lo, d_hi, b_top))):
            break
    if b_top <= b_floor:
        raise ValueError("行位槽导向面没有高度，无法确认槽形")
    wall_faces, end_walls = [], []
    for fid in patch:
        f = m.faces[fid]
        if f.area < min_wall_area:
            continue
        d, a, b = (float(np.asarray(f.centroid, dtype=float) @ D),
                   float(np.asarray(f.centroid, dtype=float) @ A),
                   float(np.asarray(f.centroid, dtype=float) @ B))
        if not (a_lo - a_margin <= a <= a_hi + a_margin and
                b_floor - hole_depth <= b <= b_top + top_margin and
                d_lo - length_margin <= d <= d_hi + length_margin):
            continue
        n = normal_of(f)
        if _wall_like(f, D, B, params):
            wall_faces.append(fid)
        if (abs(float(n @ D)) >= float(sp.get("end_wall_nd", 0.85)) and
                abs(float(n @ B)) <= float(sp.get("vertical_n_tol", 0.30))):
            end_walls.append(fid)
    wall_set = sorted(set(wall_faces))
    guide_d_min = None
    if wall_set:
        max_area = max(float(m.faces[fid].area) for fid in wall_set)
        main = [fid for fid in wall_set if float(m.faces[fid].area) >= wall_ratio * max_area]
        if main:
            guide_d_min = max(float((points_of(m.faces[fid]) @ D).min()) for fid in main)
    return {"a_min": a_lo + a_margin, "a_max": a_hi - a_margin,
            "d_min": d_lo, "d_max": d_hi, "b_top": b_top,
            "guide_d_min": guide_d_min,
            "wall_faces": wall_set, "end_wall_faces": sorted(set(end_walls))}


def _blind_wall_like(m: Model, f, D: np.ndarray, params: dict) -> bool:
    sp = params["features"]["行位槽"]
    n = normal_of(f)
    if abs(float(n @ D)) > float(sp.get("wall_broad_d_tol", 0.80)):
        return False
    return True


def refine_blind_envelope(m: Model, patch: dict[int, int], pair: "WallPair | None",
                          floors, floor_d: float, D: np.ndarray, A: np.ndarray,
                          B: np.ndarray, params: dict) -> dict:
    """顶部开放的盲槽：D 为装拆方向，A/B 为槽口平面内的两个方向。"""
    sp = params["features"]["行位槽"]
    min_area = float(sp.get("wall_min_area", 2.0))
    wall_ratio = float(sp.get("wall_area_ratio", 0.20))
    walls = []
    for fid in patch:
        f = m.faces[fid]
        if f.area < min_area or f.outer_wall:
            continue
        if not _blind_wall_like(m, f, D, params):
            continue
        walls.append(fid)
    if not walls:
        raise ValueError("盲槽没有找到导向壁")
    max_area = max(float(m.faces[fid].area) for fid in walls)
    walls = [fid for fid in walls if float(m.faces[fid].area) >= wall_ratio * max_area]
    pts = [points_of(m.faces[fid]) for fid in walls]
    for fid in floors:
        pts.append(points_of(m.faces[fid]))
    allp = np.vstack(pts)
    a_vals, b_vals, d_vals = allp @ A, allp @ B, allp @ D
    a_min, a_max = float(a_vals.min()), float(a_vals.max())
    b_min, b_max = float(b_vals.min()), float(b_vals.max())
    d_top = float(d_vals.max())
    if d_top <= floor_d + 1e-6:
        raise ValueError("盲槽导向壁没有高度，无法确认槽形")
    return {"a_min": a_min, "a_max": a_max, "b_min": b_min, "b_max": b_max,
            "d_top": d_top, "wall_faces": sorted(set(walls))}


# ------------------------------------------------------------------ 出口方向
def orient_exit(m: Model, seed: int, D: np.ndarray, A: np.ndarray, B: np.ndarray,
                env: dict, patch: dict[int, int], params: dict, *, direct_end=False):
    sp = params["features"]["行位槽"]
    d_lo, d_hi = env["d_min"], env["d_max"]
    mid = 0.5 * (d_lo + d_hi)
    width = max(env["a_max"] - env["a_min"], 1e-6)
    height = max(env["b_top"] - env.get("b_floor", env["b_top"]), 1e-6)
    nd_min = float(sp.get("end_wall_nd", 0.85))
    nb_max = float(sp.get("vertical_n_tol", 0.30))
    min_area = float(sp.get("wall_min_area", 2.0))
    inner, outer = [], []
    for fid in env.get("end_wall_faces", []):
        f = m.faces[fid]
        n = normal_of(f)
        if abs(float(n @ D)) < nd_min or abs(float(n @ B)) > nb_max:
            continue
        pts = points_of(f)
        a_span = float(np.ptp(pts @ A))
        b_span = float(np.ptp(pts @ B))
        d_c = float(np.asarray(f.centroid, dtype=float) @ D)
        item = {"face": fid, "d": d_c, "area": float(f.area),
                "a_span_ratio": a_span / width, "b_span_ratio": b_span / height}
        (inner if d_c < mid else outer).append(item)
    block_a = float(sp.get("block_span_ratio", 0.80))
    block_b = float(sp.get("block_height_ratio", 0.50))

    def full(items):
        return [x for x in items if x["a_span_ratio"] >= block_a and x["b_span_ratio"] >= block_b]

    inner_full, outer_full = full(inner), full(outer)
    source = "through_model_boundary"
    if inner_full and outer_full:
        raise ValueError("行位槽两端都有整截面端壁，没有可退出的槽口")
    if direct_end and not outer_full:
        # 共边内端壁已把 D 指向出口，外围的局部面不再改变正负号。
        sign = 1.0
        source = "inner_end_wall"
    elif inner_full or (inner and not outer):
        sign = 1.0
        source = "inner_end_wall"
    elif outer_full or (outer and not inner):
        sign = -1.0
        source = "outer_end_wall"
    elif inner and outer:
        # 两端都只有局部端壁：端壁面积大的一侧视为封闭端。
        sign = 1.0 if sum(x["area"] for x in inner) >= sum(x["area"] for x in outer) else -1.0
        source = "partial_end_wall"
    else:
        # 没有端壁时比较沿正负 D 到模型包围盒的距离，兼容负向轴。
        lo = np.asarray(m.bbox_min, dtype=float)
        hi = np.asarray(m.bbox_max, dtype=float)
        hi_dist = float(np.where(D >= 0, hi, lo) @ D) - d_hi
        lo_dist = d_lo - float(np.where(D >= 0, lo, hi) @ D)
        sign = 1.0 if hi_dist <= lo_dist else -1.0
        source = "through_model_boundary"
    if sign < 0:
        D = -D
        d_new_min, d_new_max = -d_hi, -d_lo
    else:
        d_new_min, d_new_max = d_lo, d_hi
    # 重新计算端壁在带符号运动坐标中的位置。
    ends = []
    for fid in env.get("end_wall_faces", []):
        f = m.faces[fid]
        d_c = float(np.asarray(f.centroid, dtype=float) @ D)
        pts = points_of(f)
        ends.append({"face": fid, "d": round(d_c, 3),
                     "a_span_ratio": round(float(np.ptp(pts @ A)) / width, 3),
                     "b_span_ratio": round(float(np.ptp(pts @ B)) / height, 3)})
    return D, {"d_min": d_new_min, "d_max": d_new_max, "axis_source": source,
               "end_walls": ends, "exit_sign": sign}


def _direct_floor_frame(m, seed, local, params):
    """仅用槽底及其共边直壁定轴。没有唯一可靠轴时交给邻域推断。"""
    sp = params["features"]["行位槽"]
    floor = m.faces[seed]
    B = _orient_b(normal_of(floor))
    pull = unit(params.get("pull_direction", [0, 0, 1]))
    if abs(float(B @ pull)) < sp["horizontal_n_tol"]:
        return None
    if not _flat_support(floor, B, sp["search_floor_flatness"]):
        return None
    level = _floor_centroid(floor, B)
    walls = {}
    for fid in m.neighbors(seed):
        if fid not in local:
            continue
        f = m.faces[fid]
        if f.area < sp["wall_min_area"] or abs(float(normal_of(f) @ B)) > sp["vertical_n_tol"]:
            continue
        # 两壁都从底面向上延伸，台阶上沿、孔壁和下沉的外壁不参与配对。
        heights = points_of(f) @ B - level
        if not len(heights):
            continue
        if heights.max() <= sp["floor_band"] and heights.min() < -sp["floor_band"]:
            # 有直壁向下连接更低一级，交给完整邻域区分台阶和槽底。
            return None
        if heights.min() >= -sp["floor_band"] and heights.max() > sp["floor_band"]:
            walls[fid] = 1
    if len(walls) < 2:
        return None
    candidates = {}
    axes = []
    cos_tol = float(np.cos(np.radians(sp["normal_cluster_deg"])))
    for fid in walls:
        axis = unit(np.cross(normal_of(m.faces[fid]), B))
        if any(abs(float(axis @ other)) >= cos_tol for other in axes):
            continue
        axes.append(axis)
        try:
            pair = infer_wall_pair(m, walls, seed, axis, params)
        except ValueError:
            continue
        if not pair.evidence["inside"]:
            continue
        D = unit(np.cross(_pair_normal_axis(m, pair), B))
        A = unit(np.cross(B, D))
        # 槽底应夹在两壁之间，防止把内部小凹口当成整个槽。
        offsets = [float(m.faces[i].centroid @ A) for i in pair.faces]
        a = points_of(floor) @ A
        if a.min() < min(offsets) - sp["width_margin"] or a.max() > max(offsets) + sp["width_margin"]:
            continue
        d = points_of(floor) @ D
        mid = (d.min() + d.max()) / 2
        ends = [i for i in walls if abs(float(normal_of(m.faces[i]) @ D)) >= sp["end_wall_nd"]]
        sides = {float(m.faces[i].centroid @ D) < mid for i in ends}
        if len(sides) > 1:
            continue
        if sides == {False}:
            D = -D
        evidence = {"source": "floor_neighbors", "axis": D.tolist(),
                    "guide_face": seed, "direct_ends": ends, "confidence": pair.evidence["span"]}
        floors = list(m.shell_component(seed, COPLANAR, allowed=lambda i: (
            i in local and abs(_floor_centroid(m.faces[i], B) - level) <= sp["floor_band"]
            and min(offsets) - sp["width_margin"] <= float(m.faces[i].centroid @ A)
            <= max(offsets) + sp["width_margin"])))
        candidates[tuple(pair.faces)] = D, A, B, pair, floors, level, "lateral", evidence
    return next(iter(candidates.values())) if len(candidates) == 1 else None


def _outside_opening(f, D, A, B, a_lo, a_hi, bottom, top, sp):
    """横跨槽口的外围面若没有三角形进入导向截面，不能算封口墙。"""
    if not len(f.tris) or abs(float(normal_of(f) @ D)) < sp["end_wall_nd"]:
        return False
    a = f.tris @ A
    if a.min() >= a_lo or a.max() <= a_hi:
        return False
    b = f.tris @ B
    if b.min() >= bottom - sp["floor_band"]:
        return False
    # 保守取每个三角形的投影范围，有可能挡住截面就保留给端壁检查。
    overlaps = ((a.max(axis=1) > a_lo) & (a.min(axis=1) < a_hi)
                & (b.max(axis=1) > bottom) & (b.min(axis=1) < top))
    return not np.any(overlaps)


# ------------------------------------------------------------------ 规则入口
def build_frame(m: Model, seed: int, params: dict, labels) -> SlideFrame:
    """先找槽底，仅非锚点种子需要换到槽底重算坐标系。"""
    sp = params["features"]["行位槽"]
    hops = int(sp.get("local_patch_hops", 4))
    patch = build_local_patch(m, seed, params, labels, hops)
    if len(patch) < 3:
        raise ValueError("种子面附近没有足够的行位槽结构")

    def solve(anchor, local):
        direct = _direct_floor_frame(m, anchor, local, params)
        if direct is not None:
            return direct
        direction, evidence = infer_motion_axis(m, local, anchor, params, labels)
        D, A, B, pair, _, _ = refine_axes(m, local, anchor, direction, params)
        if pair is None or A is None or B is None:
            raise ValueError("行位槽没有成对导向侧壁")
        floors, level, _, mode = find_floor(m, local, D, A, B, pair.faces, params)
        return D, A, B, pair, floors, level, mode, evidence

    D, A, B, pair, floors, level, mode_floor, axis_ev2 = solve(seed, patch)
    # 已点中槽底锚点时局部邻域完全相同，直接复用第一次的解。
    floor_seed = seed if axis_ev2.get("source") == "floor_neighbors" else max(
        floors, key=lambda f: (float(m.area_of(f)), -f))
    patch2 = patch
    if floor_seed != seed:
        patch2 = build_local_patch(m, floor_seed, params, labels, hops)
        D, A, B, pair, floors, level, mode_floor, axis_ev2 = solve(floor_seed, patch2)
    confidence = min(1.0, float(axis_ev2.get("confidence", 0.0)) * 0.5 +
                     float(pair.score) / 12.0 * 0.5)
    if mode_floor == "blind":
        env = refine_blind_envelope(m, patch2, pair, floors, level, D, A, B, params)
        plan_long = max(env["a_max"] - env["a_min"], env["b_max"] - env["b_min"])
        plan_short = min(env["a_max"] - env["a_min"], env["b_max"] - env["b_min"])
        aspect = plan_long / plan_short if plan_short > 1e-9 else 1e9
        if aspect < float(sp.get("blind_min_aspect", 2.5)):
            raise ValueError("槽口长宽比不足，像封闭坑位而不是行位槽")
        d_top = env["d_top"]
        if d_top < level:
            D = -D
            level, d_top = -level, -d_top
        frame = SlideFrame(
            seed=seed, D=unit(D), A=unit(A), B=unit(B),
            d_min=level, d_max=d_top, a_min=env["a_min"], a_max=env["a_max"],
            b_floor=env["b_min"], b_top=env["b_max"], floor_faces=floors,
            wall_faces=env["wall_faces"], end_wall_faces=env["wall_faces"],
            axis_source="open_top",
            axis_evidence={"axis": axis_ev2, "wall_pair": pair.evidence,
                           "blind": env},
            confidence=round(confidence, 4),
            width_margin=float(sp.get("width_margin", 0.25)),
            length_margin=float(sp.get("length_margin", 0.50)),
            top_margin=float(sp.get("top_margin", 0.50)),
            hole_opening_depth=float(sp.get("hole_opening_depth", 2.0)),
            guide_d_min=level, mode="blind",
            flags={"exit_blocked": False, "sliding_blocked": False,
                   "closed_top": False},
        )
        return frame
    b_floor = level
    if axis_ev2.get("source") == "floor_neighbors":
        offsets = [float(m.faces[i].centroid @ A) for i in pair.faces]
        top = min(float((points_of(m.faces[i]) @ B).max()) for i in pair.faces)
        rim = [i for i in patch2 if _outside_opening(
            m.faces[i], D, A, B, min(offsets), max(offsets), level, top, sp)]
        axis_ev2["outside_faces"] = rim
        if rim:
            patch2 = {i: hop for i, hop in patch2.items() if i not in rim}
    env = refine_envelope(m, patch2, pair, floors, b_floor, D, A, B, params)
    env["b_floor"] = b_floor
    D, exit_ev = orient_exit(m, floor_seed, D, A, B, env, patch2, params,
                             direct_end=bool(axis_ev2.get("direct_ends")))
    if exit_ev["exit_sign"] < 0 and env["wall_faces"]:
        largest = max(m.faces[i].area for i in env["wall_faces"])
        env["guide_d_min"] = max(float((points_of(m.faces[i]) @ D).min())
                                 for i in env["wall_faces"]
                                 if m.faces[i].area >= sp["wall_area_ratio"] * largest)
    # 重新计算 d 包络（符号翻转后）。
    d_min, d_max = exit_ev["d_min"], exit_ev["d_max"]
    axis_source = exit_ev["axis_source"]
    frame = SlideFrame(
        seed=seed, D=unit(D), A=unit(A), B=unit(B),
        d_min=d_min, d_max=d_max, a_min=env["a_min"], a_max=env["a_max"],
        b_floor=b_floor, b_top=env["b_top"], floor_faces=floors,
        wall_faces=env["wall_faces"], end_wall_faces=env["end_wall_faces"],
        axis_source=axis_source,
        axis_evidence={"axis": axis_ev2, "wall_pair": pair.evidence,
                       "exit": exit_ev},
        confidence=round(confidence, 4),
        width_margin=float(sp.get("width_margin", 0.25)),
        length_margin=float(sp.get("length_margin", 0.50)),
        top_margin=float(sp.get("top_margin", 0.50)),
        hole_opening_depth=float(sp.get("hole_opening_depth", 2.0)),
        guide_d_min=env.get("guide_d_min"),
        flags={"exit_blocked": False, "sliding_blocked": False},
    )
    return frame


def frame_centroid(m: Model, frame: SlideFrame, face_ids) -> np.ndarray:
    if not face_ids:
        return np.zeros(3)
    return np.mean([np.asarray(m.faces[f].centroid, dtype=float) for f in face_ids], axis=0)


def _narrow(m: Model, f, params: dict) -> bool:
    sp = params["features"]["行位槽"]
    longest = max((float(m.edge(f.id, n).length) for n in m.neighbors(f.id)), default=0.0)
    limit = float(sp.get("transition_width", 6.0))
    if f.fillet:
        return True
    return longest > 1e-9 and float(f.area) / longest <= limit


def _hole_opening(m: Model, f, frame: SlideFrame, params: dict) -> bool:
    sp = params["features"]["行位槽"]
    if f.stype != "cone" or f.axis_dir is None:
        return False
    guide_axis = frame.D if frame.mode == "blind" else frame.B
    if abs(float(unit(f.axis_dir) @ guide_axis)) < float(sp.get("hole_cone_axis_tol", 0.80)):
        return False
    d, a, b = frame.centroid(f)
    if not (frame.a_min - frame.width_margin <= a <= frame.a_max + frame.width_margin):
        return False
    depth = frame.hole_opening_depth
    if frame.mode == "blind":
        if not (frame.b_floor - frame.width_margin <= b <= frame.b_top + frame.width_margin):
            return False
        return frame.d_min - depth - 1e-6 <= d <= frame.d_min + depth + 1e-6
    return frame.b_floor - depth - 1e-6 <= b <= frame.b_floor + depth + 1e-6


def _has_guide_neighbor(m: Model, f, frame: SlideFrame, params: dict) -> bool:
    hor = float(params["features"]["行位槽"].get("horizontal_n_tol", 0.90))
    guide_axis = frame.D if frame.mode == "blind" else frame.B
    for nb in m.neighbors(f.id):
        g = m.faces[nb]
        if abs(float(normal_of(g) @ guide_axis)) < hor:
            continue
        d, a, b = frame.centroid(g)
        if (frame.d_min - frame.length_margin <= d <= frame.d_max + frame.length_margin and
                frame.a_min - frame.width_margin <= a <= frame.a_max + frame.width_margin and
                frame.b_floor - frame.hole_opening_depth <= b <= frame.b_top + frame.top_margin):
            return True
    return False


def step_allowed(m: Model, to: int, frame: SlideFrame, params: dict,
                 frm: int | None = None) -> tuple[str, str]:
    """返回 (in/reject, reason)。grow 只处理 in/pass/reject/stop。"""
    from .features import hole_like

    f = m.faces[to]
    if f.outer_wall or to in frame.axis_evidence.get("axis", {}).get("outside_faces", ()):
        return "reject", "OUTER"
    if hole_like(m, f, params) and not _hole_opening(m, f, frame, params):
        return "reject", "HOLE"
    d, a, b = frame.centroid(f)
    dm = frame.length_margin
    am = frame.width_margin
    bm = frame.top_margin
    if d < frame.d_min - dm or d > frame.d_max + dm:
        return "reject", "D_OUT"
    if a < frame.a_min - am or a > frame.a_max + am:
        return "reject", "A_OUT"
    if b < frame.b_floor - frame.hole_opening_depth - bm or b > frame.b_top + bm:
        return "reject", "B_OUT"
    n = normal_of(f)
    nd = abs(float(n @ frame.D))
    na = abs(float(n @ frame.A))
    nb = abs(float(n @ frame.B))
    hor = float(params["features"]["行位槽"].get("horizontal_n_tol", 0.90))
    ver = float(params["features"]["行位槽"].get("vertical_n_tol", 0.30))
    if frame.mode == "blind":
        if _hole_opening(m, f, frame, params):
            return "in", "HOLE_CHAMFER"
        if nd >= hor:
            if d >= frame.d_max - frame.top_margin:
                frame.flags["closed_top"] = True
                return "reject", "BLIND_CEILING"
            return "in", "BLIND_STEP"
        if d >= frame.d_max - frame.top_margin and nd > ver:
            return "reject", "TOP_RIM"
        if nd <= ver:
            return "in", "BLIND_WALL"
        if (_narrow(m, f, params) and nd <= float(
                params["features"]["行位槽"].get("transition_d_tol", 0.35)) and
                (_has_guide_neighbor(m, f, frame, params) or
                 (frm is not None and frm in m.faces and
                  abs(float(normal_of(m.faces[frm]) @ frame.D)) >= hor))):
            return "in", "BLIND_TRANSITION"
        if (max(na, nb) >= float(params["features"]["行位槽"].get(
                "slanted_wall_axis_min", 0.55)) and
                nd <= float(params["features"]["行位槽"].get("slanted_wall_nb_max", 0.90))):
            return "in", "BLIND_SLANTED_WALL"
        return "reject", "BLIND_TRANSITION_OUT"
    if nb >= hor:
        return "in", "SLIDE_STEP"
    if nb <= ver:
        if nd >= float(params["features"]["行位槽"].get("end_wall_nd", 0.85)):
            pts = points_of(f)
            a_span = float(np.ptp(pts @ frame.A)) / max(frame.width, 1e-6)
            b_span = float(np.ptp(pts @ frame.B)) / max(frame.height, 1e-6)
            block_a = float(params["features"]["行位槽"].get("block_span_ratio", 0.80))
            block_b = float(params["features"]["行位槽"].get("block_height_ratio", 0.50))
            if a_span >= block_a and b_span >= block_b:
                near_inner = abs(d - frame.d_min) <= float(
                    params["features"]["行位槽"].get("end_wall_inner_gap", 10.0))
                near_outer = abs(d - frame.d_max) <= frame.length_margin + 1e-6
                if near_outer:
                    frame.flags["exit_blocked"] = True
                    return "reject", "EXIT_BLOCKED"
                if not near_inner:
                    frame.flags["sliding_blocked"] = True
                    return "reject", "TRANSVERSE_BLOCK"
        return "in", "SLIDE_WALL"
    # 斜导向侧壁（燕尾槽/带拔模的导向面）：法向在截面内，但带有竖直分量。
    if (na >= float(params["features"]["行位槽"].get("slanted_wall_axis_min", 0.55)) and
            nd <= float(params["features"]["行位槽"].get("face_in_section_tol", 0.35)) and
            nb <= float(params["features"]["行位槽"].get("slanted_wall_nb_max", 0.90))):
        return "in", "SLIDE_SLANTED_WALL"
    if _hole_opening(m, f, frame, params):
        return "in", "HOLE_CHAMFER"
    if (nd <= float(params["features"]["行位槽"].get("transition_d_tol", 0.35)) and
            _narrow(m, f, params) and
            (_has_guide_neighbor(m, f, frame, params) or
             (frm is not None and frm in m.faces and
              abs(float(normal_of(m.faces[frm]) @ frame.B)) >=
              float(params["features"]["行位槽"].get("horizontal_n_tol", 0.90))))):
        return "in", "SLIDE_TRANSITION"
    return "reject", "TRANSITION_OUT"


def _slide_chamfer(m: Model, fid: int, params: dict) -> bool:
    """在已收面内分出带状倒角，不改变生长、截面测量或质量门。"""
    sp = params["features"]["行位槽"]
    f = m.faces[fid]
    if f.fillet or f.area <= 0 or not len(f.sample_normals):
        return False
    edges = sorted((m.edge(fid, nb) for nb in m.neighbors(fid)),
                   key=lambda e: e.length, reverse=True)
    if len(edges) < 2 or edges[0].length <= 0:
        return False
    if f.area / edges[0].length > params["slope"]["chamfer_max_width"]:
        return False
    if edges[1].length < sp.get("chamfer_edge_ratio", 0.5) * edges[0].length:
        return False
    # 翻面的 STEP 会把同一折角报告成补角。
    minimum = sp.get("chamfer_min_bend_deg", 10.0)
    for edge in edges[:2]:
        angle = min(edge.bend_deg, 180.0 - edge.bend_deg)
        if edge.etype == "tangent" or not minimum <= angle <= 90.0 - minimum:
            return False
    alignment = np.abs(f.sample_normals @ normal_of(f))
    return bool(np.all(alignment >= np.cos(np.radians(sp.get("chamfer_normal_deg", 8.0)))))


SLIDE_LINK_DEFAULTS = {
    "max_chamfer_width_ratio": 0.15,
    "round_max_chamfer_width_ratio": 0.18,
    "round_max_main_face_area_ratio": 0.12,
    "extension_length_ratio": 0.35,
    "extension_width_ratio": 0.08,
    "extension_depth_ratio": 0.08,
    "extension_length_width_factor": 6.0,
    "extension_cross_width_factor": 4.0,
    "horizontal_width_jump_ratio": 2.2,
    "max_main_face_area_ratio": 0.10,
    "max_face_span_ratio": 2.2,
    "horizontal_n_tol": 0.90,
    "horizontal_flat_n_tol": 0.70,
    "large_horizontal_length_ratio": 0.10,
    "large_horizontal_width_ratio": 0.10,
    "large_horizontal_width_factor": 4.0,
    "transition_scale_factor": 6.0,
    "transition_small_ratio": 0.15,
    "transition_narrow_width_factor": 1.5,
    "transition_narrow_ratio": 0.05,
    "transition_narrow_long_factor": 8.0,
    "transition_narrow_long_ratio": 0.20,
    "transition_edge_share_ratio": 0.20,
    "weak_corner_width_factor": 4.0,
    "weak_slide_area_width_factor": 2.5,
    "seed_width_min_ratio": 0.005,
    "seed_width_max_ratio": 0.10,
    "relaxed_min_support_edge_length": 0.05,
    "relaxed_max_width_length_ratio": 20.0,
    "relaxed_min_length": 0.05,
    "relaxed_min_section_ratio": 0.25,
    "relaxed_line_residual_abs": 0.5,
    "relaxed_line_residual_width_ratio": 0.35,
    "relaxed_round_residual_abs": 0.5,
    "relaxed_round_residual_radius_ratio": 0.35,
    "relaxed_max_setback_width_ratio": 20.0,
    "pending_min_fit_quality": 0.60,
}


def slide_link_config(params: dict) -> dict:
    cfg = dict(SLIDE_LINK_DEFAULTS)
    cfg.update((params.get("features", {}).get("避空面", {}).get("slide_linkage") or {}))
    return cfg


def chamfer_width_limit(metric: dict | None, min_scale: float, link: dict) -> float:
    """圆倒角允许比斜倒角稍宽，仍以槽体最小尺寸为基准。"""
    ratio = float(link["max_chamfer_width_ratio"])
    if metric and metric.get("type") == "圆倒角":
        ratio = max(ratio, float(link.get("round_max_chamfer_width_ratio", ratio)))
    return min_scale * ratio


def chamfer_area_limit(metric: dict | None, cross: float, link: dict) -> float:
    """圆倒角是曲面过渡，允许略高于普通单面面积上限。"""
    ratio = float(link["max_main_face_area_ratio"])
    if metric and metric.get("type") == "圆倒角":
        ratio = max(ratio, float(link.get("round_max_main_face_area_ratio", ratio)))
    return cross * ratio


def frame_scale(frame: SlideFrame) -> tuple[float, float, float]:
    """Return (min positive slot dimension, max dimension, cross-section area)."""
    dims = [float(x) for x in (frame.width, frame.length, frame.depth) if float(x) > 1e-6]
    if not dims:
        dims = [1.0]
    products = [a * b for a, b in ((frame.width, frame.length),
                                   (frame.width, frame.depth),
                                   (frame.length, frame.depth)) if a > 1e-6 and b > 1e-6]
    cross = min(products) if products else max(dims) ** 2
    return min(dims), max(dims), cross


def frame_spans(frame: SlideFrame, face) -> list[float]:
    pts = points_of(face)
    return [float(np.ptp(pts @ frame.D)), float(np.ptp(pts @ frame.A)),
            float(np.ptp(pts @ frame.B))]


def _relaxed_chamfer_cp(params: dict, link: dict) -> dict:
    from .chamfer import chamfer_config
    cp = chamfer_config(params)
    cp.update({
        "min_support_edge_length": float(link["relaxed_min_support_edge_length"]),
        "support_edge_ratio": 0.0,
        "max_width_length_ratio": float(link["relaxed_max_width_length_ratio"]),
        "min_length": float(link["relaxed_min_length"]),
        "min_section_ratio": float(link["relaxed_min_section_ratio"]),
        "min_boundary_bend_deg": 0.0,
        "line_residual_abs": float(link["relaxed_line_residual_abs"]),
        "line_residual_width_ratio": float(link["relaxed_line_residual_width_ratio"]),
        "round_residual_abs": float(link["relaxed_round_residual_abs"]),
        "round_residual_radius_ratio": float(link["relaxed_round_residual_radius_ratio"]),
        "max_setback_width_ratio": float(link["relaxed_max_setback_width_ratio"]),
    })
    return cp


def _chamfer_detail(category: str, reason: str, metric: dict | None = None) -> dict:
    out = {"category": category, "reason_code": reason}
    if metric:
        out.update({
            "type": metric.get("type"),
            "width": None if metric.get("width") is None else round(float(metric["width"]), 3),
            "length": None if metric.get("length") is None else round(float(metric["length"]), 3),
            "fit_quality": None if metric.get("fit_quality") is None else round(float(metric["fit_quality"]), 3),
            "width_cv": None if metric.get("width_cv") is None else round(float(metric["width_cv"]), 3),
            "angles_deg": ([round(float(x), 2) for x in metric["angles_deg"]]
                           if metric.get("angles_deg") else None),
            "radius": None if metric.get("radius") is None else round(float(metric["radius"]), 3),
            "convex": bool(metric.get("convex")) if metric.get("convex") is not None else None,
            "support_a": [int(x) for x in metric.get("support_a") or ()],
            "support_b": [int(x) for x in metric.get("support_b") or ()],
        })
    return out


def collect_boundary_chamfers(m: Model, frame: SlideFrame, faces, params: dict,
                              labels: dict | None = None) -> dict:
    """Re-evaluate chamfer candidates on every boundary neighbour of the slide."""
    from .chamfer import measure_chamfer_face
    link = slide_link_config(params)
    included = {int(f) for f in faces if int(f) in m.faces}
    floor = set(frame.floor_faces)
    min_scale, _, cross = frame_scale(frame)
    relaxed_cp = _relaxed_chamfer_cp(params, link)
    boundary = sorted({nb for f in included for nb in m.neighbors(f) if nb not in included})
    reliable, pending, details = set(), set(), {}
    for fid in boundary:
        face = m.faces[fid]
        if fid in floor:
            continue
        if face.outer_wall:
            continue
        if _hole_opening(m, face, frame, params):
            continue
        if labels and labels.get(fid) is not None:
            continue
        strict = measure_chamfer_face(m, params, fid, include_outer=False)
        if (strict and strict.get("width") is not None
                and float(strict["width"]) <= chamfer_width_limit(strict, min_scale, link)
                and face.area <= chamfer_area_limit(strict, cross, link)):
            reliable.add(fid)
            details[str(fid)] = _chamfer_detail("reliable", "STRICT_CHAMFER", strict)
            continue
        relaxed = measure_chamfer_face(m, params, fid, cp_override=relaxed_cp,
                                       include_outer=False)
        if (relaxed and relaxed.get("width") is not None
                and float(relaxed["width"]) <= chamfer_width_limit(relaxed, min_scale, link)
                and face.area <= chamfer_area_limit(relaxed, cross, link)
                and float(relaxed.get("fit_quality", 0.0)) >= float(link["pending_min_fit_quality"])):
            pending.add(fid)
            details[str(fid)] = _chamfer_detail("pending", "RELAXED_CHAMFER_REVIEW", relaxed)
            continue
        if _slide_chamfer(m, fid, params):
            pending.add(fid)
            details[str(fid)] = _chamfer_detail("pending", "LEGACY_BEVEL_REVIEW")
    return {"reliable": sorted(reliable), "pending": sorted(pending),
            "details": details, "boundary_faces": boundary}


# ------------------------------------------------------------------ 截面/滑动空间


def _slice_face(f, D: np.ndarray, t: float, A: np.ndarray, B: np.ndarray, *, segments=False):
    """面与 d=t 截面的交线端点。比较轮廓时按三角形保留线段配对。"""
    if not len(f.tris):
        if segments:
            return []
        pts = points_of(f)
        sel = pts[np.abs(pts @ D - t) <= 0.5]
        return [(float(p @ A), float(p @ B)) for p in sel]
    tris = f.tris
    dv = tris @ D - t
    # 只遍历跨过截面的三角形，保留恰好落在截面上的边和顶点。
    crosses = (dv.min(axis=1) <= 0) & (dv.max(axis=1) >= 0)
    tris, dv = tris[crosses], dv[crosses]
    out = []
    lines = []
    for tri, ds in zip(tris, dv):
        first = len(out)
        for i, j in ((0, 1), (1, 2), (2, 0)):
            a, b = float(ds[i]), float(ds[j])
            if a == 0.0 and b == 0.0:
                p = tri[i]
                out.append((float(p @ A), float(p @ B)))
                continue
            if (a <= 0.0 <= b) or (b <= 0.0 <= a):
                if abs(a - b) < 1e-12:
                    p = tri[i]
                else:
                    p = tri[i] + (a / (a - b)) * (tri[j] - tri[i])
                out.append((float(p @ A), float(p @ B)))
        if segments:
            # 截面正好穿过网格顶点时，同一端点可能重复出现。
            pair = list(dict.fromkeys(out[first:]))
            if len(pair) == 2:
                lines.append(pair)
    return lines if segments else out


def _swept_profile(f, frame, params):
    """识别因平均法向而落在普通壁面判据之间的轴向等截面曲面。"""
    sp = params["features"]["行位槽"]
    if f.stype == "plane" or f.fillet or not len(f.tris) or len(f.sample_normals) < 3:
        return False
    normals = f.sample_normals
    tol = np.sin(np.radians(sp.get("sweep_normal_tol_deg", 2.0)))
    if not np.all(np.abs(normals @ frame.D) <= tol):
        return False
    # 排除平直斜面和完整的轴向孔壁，后者不能沿全圆进入孔底。
    spread = np.cos(np.radians(sp.get("chamfer_normal_deg", 8.0)))
    if (np.all(np.abs(normals @ normal_of(f)) >= spread)
            or (f.wrap_deg or 0) >= 360.0 - params["geometry"]["shell_angle_tol_deg"]):
        return False
    lo, hi, a0, a1, b0, b1 = frame.coords(f)
    if (lo < frame.d_min - frame.length_margin or hi > frame.d_max + frame.length_margin
            or a0 < frame.a_min - frame.width_margin or a1 > frame.a_max + frame.width_margin
            or b0 < frame.b_floor - frame.top_margin or b1 > frame.b_top + frame.top_margin
            or hi - lo < frame.length * sp.get("sweep_min_length_ratio", 0.25)):
        return False

    from shapely.geometry import MultiLineString
    count = max(3, int(sp.get("profile_stations", 5)))
    required = max(3, int(np.ceil(count * sp.get("sweep_stable_ratio", 0.60))))
    deviation = max(frame.width_margin, 2 * params["geometry"]["mesh_deflection"])
    run = []
    for d in np.linspace(lo, hi, count + 2)[1:-1]:
        segments = _slice_face(f, frame.D, d, frame.A, frame.B, segments=True)
        if not segments:
            run.clear()
            continue
        # 两片三角形可能沿相反方向计算同一交点。对齐浮点舍入后再判断闭环。
        profile = MultiLineString(np.round(segments, decimals=9).tolist())
        if profile.length <= deviation or profile.boundary.is_empty:
            run.clear()
            continue
        # 只允许首尾被裁剪。窗口内所有截面两两比较，避免渐变截面累积漂移。
        for i in range(len(run) - 1, -1, -1):
            if profile.hausdorff_distance(run[i]) > deviation:
                del run[:i + 1]
                break
        run.append(profile)
        if len(run) >= required:
            return True
    return False


def _closed_contact(m, frm, to):
    """共享边必须闭合，兼容一条整圆边或拆成多段的圆环。"""
    ids = m.edge(frm, to).edge_ids
    if not ids:
        return False
    degree = {}
    for eid in ids:
        edge = m.topology_edges[eid]
        if edge.closed:
            continue
        if len(edge.vertex_ids) != 2:
            return False
        for vertex in edge.vertex_ids:
            degree[vertex] = degree.get(vertex, 0) + 1
    return all(n == 2 for n in degree.values())


def _collect_sweep_caps(m, sweep, frame, params, labels, decisions, core, bridges):
    """沿曲面端部闭环补齐共面端盖。只允许沿已核实的边往返。"""
    lo, hi, a0, a1, b0, b1 = frame.coords(m.faces[sweep])
    flat = params["features"]["行位槽"].get("search_floor_flatness", 0.01)
    todo = deque([(sweep, None)])
    while todo:
        frm, end = todo.popleft()
        for fid in m.neighbors(frm):
            if fid in labels or fid in core or not _closed_contact(m, frm, fid):
                continue
            f = m.faces[fid]
            if step_allowed(m, fid, frame, params, frm) != ("in", "SLIDE_WALL"):
                continue
            d0, d1, u0, u1, v0, v1 = frame.coords(f)
            plane = min((lo, hi), key=lambda t: abs(t - d0)) if end is None else end
            if (max(abs(d0 - plane), abs(d1 - plane)) > flat
                    or u0 < a0 - frame.width_margin or u1 > a1 + frame.width_margin
                    or v0 < b0 - frame.top_margin or v1 > b1 + frame.top_margin):
                continue
            decisions[fid] = ("in", "SLIDE_SWEEP_CAP")
            core.add(fid)
            bridges[fid] = (frm,)
            if frm != sweep:
                bridges[frm] += (fid,)
            todo.append((fid, plane))


def _profile_drift(f, wall, frame, stations):
    """同一 D 位置比较横向投影，返回各截面间隙。高度不同，不能据此单独判退。"""
    lo, hi = frame.coords(f)[:2]
    start, end = frame.coords(wall)[:2]
    lo, hi = max(lo, start, frame.d_min), min(hi, end, frame.d_max)
    if hi - lo <= frame.length_margin:
        return []
    gaps = []
    for d in np.linspace(lo, hi, stations + 2)[1:-1]:
        a = _slice_face(f, frame.D, d, frame.A, frame.B)
        b = _slice_face(wall, frame.D, d, frame.A, frame.B)
        if not a or not b:
            continue
        left, right = [pt[0] for pt in a], [pt[0] for pt in b]
        gaps.append(max(0.0, min(left) - max(right), min(right) - max(left)))
    return gaps


def _bridge_edges(m, fid, frame, params):
    """倒角只能经两条支撑长边连接水平面和壁面，不能沿短边走到旁支。"""
    sp = params["features"]["行位槽"]
    sides = sorted(m.neighbors(fid), key=lambda n: -m.edge(fid, n).length)[:2]
    if len(sides) != 2:
        return ()
    normals = [abs(float(normal_of(m.faces[i]) @ frame.B)) for i in sides]
    if min(normals) <= sp["vertical_n_tol"] and max(normals) >= sp["horizontal_n_tol"]:
        return tuple(sides)
    return ()


def plan_lateral_growth(m, frame, labels, params):
    """先从槽底构建主体，再冻结主体复核薄壁，最后只附加直接相连的过渡面。"""
    sp = params["features"]["行位槽"]
    anchor = max(frame.floor_faces, key=lambda i: (float(m.area_of(i)), -i))
    if anchor in labels:
        raise ValueError("行位槽底面已被标注")
    core = {anchor}
    queue = deque([anchor])
    decisions = {anchor: ("in", "SLIDE_STEP")}
    pending, bridges, kinds = {}, {}, {}
    sweep_checks = {}
    diagnostics = {}

    def kind(fid):
        if fid not in kinds:
            face = m.faces[fid]
            if fid in frame.floor_faces:
                kinds[fid] = "body"
            elif _hole_opening(m, face, frame, params):
                kinds[fid] = "opening"
            elif _slide_chamfer(m, fid, params):
                kinds[fid] = "chamfer"
            elif _narrow(m, face, params):
                kinds[fid] = "narrow"
            else:
                kinds[fid] = "body"
        return kinds[fid]

    while queue:
        frm = queue.popleft()
        for fid in bridges.get(frm, m.neighbors(frm)):
            if fid in labels or fid in core:
                continue
            mode, reason = step_allowed(m, fid, frame, params, frm)
            if reason == "TRANSITION_OUT" and frm not in bridges:
                if fid not in sweep_checks:
                    sweep_checks[fid] = _swept_profile(m.faces[fid], frame, params)
                if sweep_checks[fid]:
                    mode, reason = "in", "SLIDE_SWEPT_PROFILE"
            if mode != "in":
                if fid not in pending:
                    decisions[fid] = (mode, reason)
                continue
            f = m.faces[fid]
            role = "body" if reason == "SLIDE_SWEPT_PROFILE" else kind(fid)
            if role == "chamfer":
                sides = _bridge_edges(m, fid, frame, params)
                if frm not in sides:
                    pending[fid] = role
                    continue
                # 从一条支撑长边进，只检查另一条。另一侧仍要通过完整槽内判定。
                bridges[fid] = sides
                reason = "SLIDE_CHAMFER_BRIDGE"
            elif role == "opening":
                pending[fid] = role
                continue
            elif role == "narrow" and reason != "SLIDE_STEP":
                # 可靠的台阶接触和相切圆角可以连通主体。只有短边接触的直壁先等待。
                edge = m.edge(frm, fid)
                supported = (abs(float(normal_of(m.faces[frm]) @ frame.B)) >= sp["horizontal_n_tol"]
                             or edge.etype == "tangent" or frm in bridges)
                if not supported or frame.coords(f)[0] < frame.d_min - frame.length_margin:
                    pending[fid] = role
                    continue
            pending.pop(fid, None)
            decisions[fid] = ("in", reason)
            core.add(fid)
            queue.append(fid)

    # 复核期间不再扩大主体。未确认的邻面不能互相提供支持。
    body = core.difference(bridges)
    for fid, role in pending.items():
        contacts = sorted(body.intersection(m.neighbors(fid)))
        if not contacts:
            decisions[fid] = ("reject", "SLIDE_NO_SUPPORT")
            continue
        if role in ("chamfer", "opening"):
            decisions[fid] = ("in", "HOLE_CHAMFER" if role == "opening" else "SLIDE_CHAMFER")
            continue
        f = m.faces[fid]
        low = frame.coords(f)[0]
        overrun = max(0.0, frame.d_min - low)
        supported = any(abs(float(normal_of(m.faces[i]) @ frame.B)) >= sp["horizontal_n_tol"]
                        for i in contacts)
        if not supported and len(contacts) == 1:
            longest = max(m.edge(fid, i).length for i in m.neighbors(fid))
            width = f.area / max(longest, 1e-9)
            tol = max(frame.width_margin, width * sp.get("profile_drift_ratio", 1.0))
            stations = max(3, int(sp.get("profile_stations", 5)))
            gaps = _profile_drift(f, m.faces[contacts[0]], frame, stations)
            drift = len(gaps) >= 3 and float(np.median(gaps)) > tol and max(gaps) - min(gaps) > tol
            if overrun > frame.length_margin or drift:
                reason = "SLIDE_PROFILE_OUT" if drift else "SLIDE_INNER_OVERRUN"
                decisions[fid] = ("reject", reason)
                diagnostics[fid] = {"support": contacts, "reason": reason,
                                    "inner_overrun": round(overrun, 3),
                                    "profile_gaps": [round(v, 3) for v in gaps],
                                    "tolerance": round(tol, 3)}
                continue
        decisions[fid] = ("in", "SLIDE_ATTACHED_WALL")
    for fid, matched in sweep_checks.items():
        if matched and fid in core:
            _collect_sweep_caps(m, fid, frame, params, labels, decisions, core, bridges)
    return decisions, core, bridges, diagnostics


def slide_context(m, seed, params, labels):
    """点击侧壁或过渡面时先回找可达的槽底，防止斜面主轴带偏整个槽。"""
    sp = params["features"]["行位槽"]
    pull = unit(params.get("pull_direction", [0, 0, 1]))
    checked = set()
    outside = set()

    def context_for(frame):
        ctx = {"seed": seed, "slide_frame": frame}
        if frame.mode == "lateral":
            plan, core, bridges, rejected = plan_lateral_growth(m, frame, labels, params)
            if seed in rejected:
                outside.add(seed)
            if plan.get(seed, ("reject",))[0] != "in":
                return None
            ctx.update(slide_plan=plan, slide_core=core, slide_bridges=bridges,
                       profile_rejections=rejected)
        return ctx

    # 先看点击面本身。自动搜索以槽底起步，通常无须搜索其他锚点。
    def candidates():
        yield seed
        hops = int(sp.get("local_patch_hops", 4)) + int(sp.get("axis_patch_hops", 2))
        patch = build_local_patch(m, seed, params, labels, hops, find_anchor=True)
        yield from sorted((i for i in patch if i != seed),
                          key=lambda i: (patch[i], -m.faces[i].area, i))

    for fid in candidates():
        f = m.faces[fid]
        if fid in labels or abs(float(normal_of(f) @ pull)) < sp["horizontal_n_tol"]:
            continue
        if _direct_floor_frame(m, fid, build_local_patch(m, fid, params, labels, 1), params) is None:
            continue
        checked.add(fid)
        try:
            frame = build_frame(m, fid, params, labels)
        except ValueError:
            if fid == seed:
                raise
            continue
        ctx = context_for(frame)
        if ctx is not None:
            return ctx
    if seed in outside:
        raise ValueError("所选窄面偏离行位槽轮廓或越过内端，请点槽底或导向壁")
    # 无共边直壁对的槽（圆角隔开、盲槽等）仍由原来的多方向推断处理。
    frame = build_frame(m, seed, params, labels)
    if not checked.intersection(frame.floor_faces):
        ctx = context_for(frame)
        if ctx is not None:
            return ctx
    raise ValueError("所选面未接入行位槽主体，请点槽底或导向壁")


def _cv(vals) -> float:
    if len(vals) < 2:
        return 0.0
    mu = float(np.mean(vals))
    return float(np.std(vals) / mu) if abs(mu) > 1e-9 else 1.0


def analyze_slide(m: Model, result, faces, params: dict) -> dict:
    ctx = result.ctx or {}
    frame: SlideFrame | None = ctx.get("slide_frame")
    if frame is None or not faces:
        return {"suggested_type": "行位槽"}
    sp = params["features"]["行位槽"]
    blind = frame.mode == "blind"
    face_list = [f for f in faces if f in m.faces]
    hor = float(sp.get("horizontal_n_tol", 0.90))
    guide_axis = frame.D if blind else frame.B
    horizontal = [f for f in face_list
                  if abs(float(normal_of(m.faces[f]) @ guide_axis)) >= hor]
    hole_chamfers = {f for f in face_list if _hole_opening(m, m.faces[f], frame, params)}
    steps = []
    for f in horizontal:
        d, a, b = frame.centroid(m.faces[f])
        level = (d - frame.d_min) if blind else (b - frame.b_floor)
        if level > float(sp.get("floor_band", 0.5)) + 1e-6:
            if not any(abs(level - x) <= float(sp.get("step_level_tol", 0.5)) for x in steps):
                steps.append(level)
    steps.sort()
    # 封闭顶板：槽顶有水平面覆盖。顶部开放的槽不要求高度沿程一致。
    closed_top = False
    for f in horizontal:
        face = m.faces[f]
        d, a, b = frame.centroid(face)
        top_coord = (d >= frame.d_max - frame.top_margin) if blind else \
            (b >= frame.b_top - frame.top_margin)
        if (top_coord and
                frame.a_min - frame.width_margin <= a <= frame.a_max + frame.width_margin and
                frame.b_floor - frame.width_margin <= b <= frame.b_top + frame.width_margin and
                frame.d_min - frame.length_margin <= d <= frame.d_max + frame.length_margin and
                face.area >= float(sp.get("closed_top_area_ratio", 0.05)) *
                max(frame.width * frame.length, 1.0)):
            closed_top = True
    if blind:
        closed_top = closed_top or bool(frame.flags.get("closed_top", False))

    stations = int(sp.get("section_station_count", 9))
    band = max(0.3, frame.length * float(sp.get("section_band_ratio", 0.02)))
    start_d = frame.d_min
    if frame.mode == "lateral" and frame.guide_d_min is not None:
        start_d = max(start_d, frame.guide_d_min - min(band, frame.length * 0.05))
    end_d = frame.d_max
    if end_d - start_d <= 2 * band:
        start_d = frame.d_min
    span = max(end_d - start_d, 1e-6)
    station_data = []
    for i in range(stations):
        t = start_d + (i + 0.5) * span / stations
        ab = []
        for fid in face_list:
            if fid in hole_chamfers:
                continue
            ab.extend(_slice_face(m.faces[fid], frame.D, t, frame.A, frame.B))
        if len(ab) < 3:
            continue
        q = np.asarray(ab, dtype=float)
        aa, bb = q[:, 0], q[:, 1]
        a_span, b_span = float(np.ptp(aa)), float(np.ptp(bb))
        tol_a = max(0.5, 0.05 * max(a_span, 1e-6))
        a_side = bool(np.any(aa <= aa.min() + tol_a) and np.any(aa >= aa.max() - tol_a))
        if blind:
            width, height = min(a_span, b_span), max(a_span, b_span)
            tol_b = max(0.5, 0.05 * max(b_span, 1e-6))
            b_side = bool(np.any(bb <= bb.min() + tol_b) and np.any(bb >= bb.max() - tol_b))
            wall_side = a_side and b_side
            floor = 0.0
        else:
            width, height = a_span, b_span
            wall_side = a_side
            floor = float(bb.min())
        station_data.append({"d": float(t), "width": width, "height": height,
                             "floor": floor, "wall_sides": wall_side, "ab": q})
    width_values = [s["width"] for s in station_data]
    height_values = [s["height"] for s in station_data]
    floor_values = [s["floor"] for s in station_data]
    wall_ratio = (sum(1 for s in station_data if s["wall_sides"]) / len(station_data)
                  if station_data else 0.0)
    width_cv, height_cv = _cv(width_values), _cv(height_values)
    floor_span = float(np.ptp(floor_values)) if floor_values else 0.0
    consistent = None
    if len(station_data) >= 3:
        if blind:
            consistent = (width_cv <= float(sp.get("section_width_cv_max", 0.20)) and
                          height_cv <= float(sp.get("section_height_cv_max", 0.20)) and
                          wall_ratio >= float(sp.get("section_wall_side_ratio", 0.80)) and
                          not closed_top)
        else:
            consistent = (width_cv <= float(sp.get("section_width_cv_max", 0.20)) and
                          wall_ratio >= float(sp.get("section_wall_side_ratio", 0.80)) and
                          floor_span <= float(sp.get("section_floor_tol", 1.0)) and
                          (not closed_top or
                           height_cv <= float(sp.get("section_height_cv_max", 0.20))))

    sliding_ok = (not frame.flags.get("exit_blocked", False) and
                  not frame.flags.get("sliding_blocked", False) and
                  not (blind and closed_top))
    violations = []
    exit_band = max(band, frame.length * float(sp.get("section_exit_band_ratio", 0.15)))
    t_exit = end_d - min(0.5 * exit_band, 0.15 * span)
    exit_ab = []
    for fid in face_list:
        if fid in hole_chamfers:
            continue
        exit_ab.extend(_slice_face(m.faces[fid], frame.D, t_exit, frame.A, frame.B))
    if len(exit_ab) < 4 and station_data:
        exit_ab = station_data[-1]["ab"].tolist()
    if sliding_ok and len(exit_ab) >= 4 and len(station_data) >= 2:
        from shapely.geometry import MultiPoint, Point
        hull = MultiPoint(np.asarray(exit_ab, dtype=float)).convex_hull
        hull = hull.buffer(float(sp.get("sliding_tolerance", 0.5)))
        contain_ratio = float(sp.get("sliding_contain_ratio", 0.99))
        for s in station_data:
            if s["d"] >= t_exit - 0.5 * band:
                continue
            q = s["ab"]
            inside = np.array([hull.contains(Point(float(x), float(y))) for x, y in q])
            ratio = float(inside.mean()) if len(inside) else 1.0
            if ratio < contain_ratio:
                violations.append({"d": round(s["d"], 3), "contain_ratio": round(ratio, 3)})
        sliding_ok = not violations

    included = set(face_list)
    plan = ctx.get("slide_plan", {})
    profiles = {i for i in included if plan.get(i) == ("in", "SLIDE_SWEPT_PROFILE")}
    caps = {i for i in included if plan.get(i) == ("in", "SLIDE_SWEEP_CAP")}
    chamfers = hole_chamfers | {fid for fid in included if fid not in frame.floor_faces
                                and _slide_chamfer(m, fid, params)}
    inside_reliable = chamfers - hole_chamfers
    cache_key = tuple(sorted(included))
    cached = ctx.get("_boundary_chamfer_cache")
    if not cached or cached.get("key") != cache_key:
        cached = {"key": cache_key,
                  "result": collect_boundary_chamfers(m, frame, included, params)}
        ctx["_boundary_chamfer_cache"] = cached
    boundary = cached["result"]
    boundary_reliable = set(boundary["reliable"]) - hole_chamfers
    reliable = sorted(inside_reliable | boundary_reliable)
    pending = sorted(set(boundary["pending"]) - set(reliable) - hole_chamfers)
    candidate_details = dict(boundary["details"])
    for fid in sorted(inside_reliable):
        candidate_details.setdefault(str(fid), _chamfer_detail(
            "reliable", "SLIDE_INCLUDED_CHAMFER"))
    guide_walls = [f for f in frame.wall_faces if f in included]
    floor_ids = [f for f in frame.floor_faces if f in included]
    end_ids = [f for f in frame.end_wall_faces if f in included]
    length_value = (float(np.mean(height_values)) if blind and height_values
                    else frame.length)
    return {
        "suggested_type": "行位槽",
        "mode": frame.mode,
        "motion_direction": [round(float(x), 4) for x in frame.D],
        "normal_direction": [round(float(x), 4) for x in frame.B],
        "width_direction": [round(float(x), 4) for x in frame.A],
        "axis_source": frame.axis_source,
        "axis_confidence": frame.confidence,
        "length": round(length_value, 3),
        "width": round(float(np.mean(width_values)) if width_values else frame.width, 3),
        "depth": round(frame.depth, 3),
        "height": round(frame.depth, 3),
        "step_count": len(steps),
        "step_heights": [round(float(x), 3) for x in steps],
        "floor_faces": floor_ids,
        "slide_body_faces": sorted(included - chamfers),
        "chamfer_faces": sorted(chamfers),
        "hole_chamfer_faces": sorted(hole_chamfers),
        "reliable_chamfer_faces": reliable,
        "pending_chamfer_faces": pending,
        "chamfer_candidate_details": candidate_details,
        "slide_frame": frame_to_dict(frame),
        "profile_rejections": ctx.get("profile_rejections", {}),
        "swept_profile_faces": sorted(profiles),
        "sweep_end_faces": sorted(caps),
        "guide_wall_faces": guide_walls,
        "end_wall_faces": end_ids,
        "wall_count": len(guide_walls),
        "top_open": not closed_top,
        "section_station_count": len(station_data),
        "section_width_cv": round(width_cv, 4),
        "section_height_cv": round(height_cv, 4),
        "section_wall_side_ratio": round(wall_ratio, 3),
        "section_floor_span": round(floor_span, 3),
        "section_consistent": consistent,
        "sliding_space_ok": bool(sliding_ok),
        "sliding_violations": violations[:8],
        "exit_blocked": bool(frame.flags.get("exit_blocked", False) or
                             (blind and closed_top)),
        "transverse_blocked": bool(frame.flags.get("sliding_blocked", False)),
        "section_data": [{"d": round(s["d"], 3), "width": round(s["width"], 3),
                          "height": round(s["height"], 3)} for s in station_data],
        "z_range": [round(min(m.faces[f].zmin for f in face_list) if face_list else 0.0, 3),
                    round(max(m.faces[f].zmax for f in face_list) if face_list else 0.0, 3)],
    }
