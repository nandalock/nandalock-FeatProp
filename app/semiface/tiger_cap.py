"""虎口台面组合和受台面边界约束的定位壁。只使用拓扑与几何。"""
from __future__ import annotations

import math
import numpy as np


def connected_seeds(model, picked):
    """仅在用户选区内按共边取连通分量，不通过未选面搭桥。"""
    left = set(picked)
    invalid = left.difference(model.faces)
    if invalid:
        raise ValueError(f"面号不存在：{sorted(invalid)}")
    groups = []
    for first in dict.fromkeys(picked):
        if first not in left:
            continue
        left.remove(first)
        group = [first]
        for fid in group:
            for other in model.neighbors(fid):
                if other in left:
                    left.remove(other)
                    group.append(other)
        groups.append(group)
    return groups


def cap_member(face, hp):
    return (not face.outer_wall and not face.fillet and
            (face.slope_class == "平坦面" or
             abs(face.nz) >= math.cos(math.radians(hp["cap_max_angle"]))))


def complete_cap(m, picked, hp, blocked):
    """人工选中的台面允许有折角；自动补全限于同向、缓变的相邻台面。"""
    result = list(dict.fromkeys(picked))
    used = set(result)
    for i in result:
        if i in blocked or m.faces[i].outer_wall:
            raise ValueError(f"虎口台面 {i} 已标注或位于外壁")
    for i in result:
        for n in m.neighbors(i):
            if n in used or n in blocked or not cap_member(m.faces[n], hp):
                continue
            if m.edge(i, n).bend_deg > hp["cap_join_angle"]:
                continue
            if m.faces[i].nz * m.faces[n].nz <= 0:
                continue
            result.append(n)
            used.add(n)
    return result


def wall_plan(rule, m, tops, blocked):
    """从台面外围直接找壁，或跨一张有两侧支撑的过渡。不得继续沿根部串入别的特征。"""
    hp = rule.P
    lo = np.min([m.faces[i].bbox_min for i in tops], axis=0)
    hi = np.max([m.faces[i].bbox_max for i in tops], axis=0)
    width = min((hi - lo)[:2])
    span = hp["cap_bridge_width_ratio"] * width
    tol = rule.params["geometry"]["shell_distance_tol"]
    paths = []
    for top in sorted(tops):
        for n in m.neighbors(top):
            if n in tops or n in blocked or m.faces[n].outer_wall:
                continue
            first = m.edge(top, n)
            if rule.wall_ok(m.faces[n]):
                paths.append((top, None, n, True))
                continue
            strip = m.faces[n]
            if strip.slope_class == "平坦面" or cap_member(strip, hp):
                continue
            for wall in m.neighbors(n):
                if wall in tops or wall in blocked or not rule.wall_ok(m.faces[wall]):
                    continue
                second = m.edge(n, wall)
                if strip.area > max(first.length, second.length) * span:
                    continue
                smooth = first.etype == second.etype == "tangent"
                if smooth or first.etype == second.etype:
                    paths.append((top, n, wall, smooth))

    supports = []
    for top, via, wall, smooth in paths:
        f = m.faces[wall]
        if f.outer_wall or wall in m.hole_support_faces:
            continue
        # 对比定位壁上口与下口的局部高度。沿长斜面，不能拿全局最高点约束低端。
        edge = m.edge(via if via is not None else top, wall)
        points = [pt for k in edge.edge_ids if k in m.topology_edges
                  for pt in m.topology_edges[k].endpoints]
        z = [pt[2] for pt in points] or [m.faces[top].centroid[2]]
        down, up = min(z) - f.zmin, f.zmax - max(z)
        if max(down, up) < max(tol, hp["cap_min_wall_drop"] * width):
            continue
        if via is not None and not smooth and edge.length < m.faces[via].area / max(span, tol):
            continue
        supports.append((wall, via, smooth, up > down, edge.length))

    # 圆角带两侧都相切的证据强于外沿锐边倒角。优先采用连续定位壁。
    strong = [r for r in supports if r[2]]
    if len({r[0] for r in strong}) >= 3:
        supports = strong
    female = sum(length if upwards else -length for _, _, _, upwards, length in supports) > 0
    walls, bridges = set(), set()
    for wall, via, _, upwards, _ in supports:
        if upwards == female:
            walls.add(wall)
            if via is not None:
                bridges.add(via)
    return female, walls, bridges
