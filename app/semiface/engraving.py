"""平底凹字。先验证完整笔画，再在同一承载面内按间距组字。"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math

import numpy as np

from .patches import _basis, _points


@dataclass
class Stroke:
    floor: set[int]
    walls: set[int]
    depth: float
    low: np.ndarray
    high: np.ndarray
    size: float
    complex_outline: bool


def _orientation(m, start, signs):
    """每个连通壳独立判断法向。只在刻字模块修正反向 STEP，不改原模型。"""
    if start in signs:
        return signs[start]
    queue = [start]
    seen = {start}
    for i in queue:
        for n in m.neighbors(i):
            if n not in seen:
                seen.add(n)
                queue.append(n)
    faces = [m.faces[i] for i in queue]
    low = np.min([f.bbox_min for f in faces], axis=0)
    high = np.max([f.bbox_max for f in faces], axis=0)
    # 位于包围盒极值的平面，其外法向应指向盒外。按面积投票。
    votes = 0.
    for f in faces:
        if f.stype != "plane":
            continue
        k = int(np.argmax(abs(f.normal)))
        if abs(f.normal[k]) < 1 - 1e-6:
            continue
        if abs(f.centroid[k] - high[k]) < 1e-5:
            votes += f.area * f.normal[k]
        if abs(f.centroid[k] - low[k]) < 1e-5:
            votes -= f.area * f.normal[k]
    if abs(votes) < 1e-6:
        # 倾斜实体可能没有轴对齐外壁，用定向网格的有符号体积。
        center = (low + high) / 2
        for f in faces:
            a, b, c = (f.tris - center).transpose(1, 0, 2)
            votes += np.einsum("ij,ij->", a, np.cross(b, c))
    sign = -1 if votes < 0 else 1
    signs.update(dict.fromkeys(seen, sign))
    return sign


def _planes(m, cos_tol, tol):
    """共边共面的碎片视作一个平面。保留原始面号用于回选。"""
    flat = {i for i, f in m.faces.items() if f.stype == "plane" or
            (f.stype == "bspline" and np.all(f.sample_normals @ f.normal >= cos_tol)
             and np.ptp(_points(f) @ f.normal) <= tol)}
    root, patches = {}, {}
    for i in sorted(flat):
        if i in root:
            continue
        f = m.faces[i]
        root[i] = i
        patch = patches[i] = [i]
        for j in patch:
            for n in m.neighbors(j):
                if n in root or n not in flat:
                    continue
                other = m.faces[n]
                if (other.normal @ f.normal >= cos_tol
                        and np.max(abs((_points(other) - f.centroid) @ f.normal)) <= tol):
                    root[n] = i
                    patch.append(n)
    return root, patches


def _stroke(m, floor, area, root, patches, signs, cfg, cos_tol, sin_tol):
    """逐边验证字底、侧壁、字口。内圈允许止于与承载面等高的小岛。"""
    f = m.faces[min(floor)]
    lo, hi = cfg["depth_range"]
    tol = cfg["plane_tol"]
    boundary = [(i, n) for i in floor for n in m.neighbors(i) if n not in floor]
    perimeter = sum(m.edge(i, n).length for i, n in boundary)
    if not perimeter or 4 * math.pi * area > cfg["compactness_max"] * perimeter**2:
        return
    if any(abs(m.edge(i, n).bend_deg - 90) > cfg["normal_tol_deg"] for i, n in boundary):
        return
    sign = _orientation(m, f.id, signs)
    outward = f.normal * sign
    walls, rims = set(), set()
    queue = [n for _, n in boundary]
    # 不能只检查底边的一圈邻居，沿深度拆开的侧壁也需要追到字口。
    for j in queue:
        if j in walls:
            continue
        wall = m.faces[j]
        if np.any(abs(wall.sample_normals @ outward) > sin_tol):
            return
        heights = (_points(wall) - f.centroid) @ outward
        if heights.min() < -tol or heights.max() > hi + tol:
            return
        walls.add(j)
        for n in m.neighbors(j):
            if n in floor or n in walls:
                continue
            if n in root and m.faces[n].normal @ f.normal >= cos_tol:
                rims.add(root[n])
            else:
                queue.append(n)
    if not rims or any(len(m.topology_edges[e].faces) != 2
                       for i in floor | walls for e in m.face_boundary_edges.get(i, ())):
        return
    host = max(rims, key=lambda r: sum(m.faces[k].area for k in patches[r]))
    base = m.faces[host]
    # 用局部字底向承载平面的投影，避免大型承载面的远端质心放大角度误差。
    depth = float((base.centroid - f.centroid) @ base.normal) * sign
    if not lo - 1e-6 <= depth <= hi + 1e-6:
        return
    if any(abs((m.faces[r].centroid - base.centroid) @ base.normal) > tol for r in rims):
        return
    points = np.concatenate([_points(m.faces[i]) for i in floor])
    if np.max(abs((base.centroid - points) @ base.normal * sign - depth)) > tol:
        return
    xy = (points - base.centroid) @ _basis(base.normal)
    low, high = xy.min(0), xy.max(0)
    size = float(max(high - low))
    if size > cfg["face_max_dim"] + 1e-6:
        return
    # 直线短横可跟随正文，但一排矩形槽不能独立证明是字。
    outline = {root.get(n, n) for _, n in boundary}
    complex_outline = (len(outline) > 4 or len(rims) > 1) and not all(
        m.faces[n].stype == "cylinder" for n in outline)
    return host, Stroke(floor, walls, depth, low, high, size, complex_outline)


def _inline(a, b, cfg):
    """两个已有方向的短组之间可留较宽的字距，例如等号与数值之间。"""
    if min(len(a), len(b)) < 2:
        return False
    depths = [s.depth for s in a + b]
    if max(depths) - min(depths) > cfg["depth_tol"]:
        return False

    def bounds(group):
        return np.min([s.low for s in group], axis=0), np.max([s.high for s in group], axis=0)

    al, ah = bounds(a)
    bl, bh = bounds(b)
    overlap = np.minimum(ah, bh) - np.maximum(al, bl)
    axis = int(np.argmin(overlap))
    cross = 1 - axis
    if (ah - al)[axis] <= (ah - al)[cross] or (bh - bl)[axis] <= (bh - bl)[cross]:
        return False
    height = min((ah - al)[cross], (bh - bl)[cross])
    return (overlap[cross] >= height * cfg["line_overlap"]
            and -overlap[axis] <= min(cfg["merge_gap"], height))


def _groups(strokes, cfg):
    # 逐对比较原笔画，不用不断变大的组包围盒跨越空白区域。
    used = set()
    runs = []
    for i, first in enumerate(strokes):
        if i in used:
            continue
        used.add(i)
        group = [first]
        dmin = dmax = first.depth
        for a in group:
            for j, b in enumerate(strokes):
                if j in used:
                    continue
                low, high = min(dmin, b.depth), max(dmax, b.depth)
                if high - low > cfg["depth_tol"]:
                    continue
                gap = np.maximum(0, np.maximum(a.low - b.high, b.low - a.high))
                limit = min(cfg["merge_gap"], cfg["gap_size_ratio"] * max(a.size, b.size))
                if np.linalg.norm(gap) <= limit + 1e-6:
                    used.add(j)
                    group.append(b)
                    dmin, dmax = low, high
        runs.append(group)
    while runs:
        group = runs.pop()
        while True:
            idx = next((i for i, other in enumerate(runs) if _inline(group, other, cfg)), None)
            if idx is None:
                break
            group.extend(runs.pop(idx))
        if any(s.complex_outline for s in group):
            yield group


def text_clusters(m, params, *, floor_depths=None):
    cfg = params["features"]["刻字"]
    angle = math.radians(cfg["normal_tol_deg"])
    cos_tol, sin_tol = math.cos(angle), math.sin(angle)
    root, patches = _planes(m, cos_tol, cfg["plane_tol"])
    by_host = defaultdict(list)
    signs = {}
    for patch in patches.values():
        area = sum(m.faces[i].area for i in patch)
        if not 0 < area <= cfg["face_max_area"]:
            continue
        result = _stroke(m, set(patch), area, root, patches, signs, cfg, cos_tol, sin_tol)
        if result:
            host, stroke = result
            by_host[host].append(stroke)
    groups = []
    for strokes in by_host.values():
        for group in _groups(strokes, cfg):
            ids = set()
            for s in group:
                ids.update(s.floor, s.walls)
                if floor_depths is not None:
                    floor_depths.update(dict.fromkeys(s.floor, s.depth))
            groups.append(sorted(ids))
    return sorted(groups)
