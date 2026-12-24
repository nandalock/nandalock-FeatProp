"""在已确认流道的每一侧独立复核分型、安装、导向和退让证据。"""
from __future__ import annotations

import numpy as np

from .clearance import _drop, _edge_normal
from .geometry import _unit
from .insert_pocket import SeatSearch, describe
from .runner_groove import _cut_points


def _fold(edge):
    return min(edge.bend_deg, 180. - edge.bend_deg)


def _mechanical(index, banks, cfg):
    """局部试建安装轮廓。只保护确实落在底面、台阶或安装壁上的面，不外推给邻面。"""
    m, f = index.m, index.f
    labels = {**dict.fromkeys(index.glue, "胶位面"), **index.labels}
    search = SeatSearch(m, index.params, labels)
    local = set(banks)
    frontier = set(banks)
    for _ in range(cfg["seat_hops"]):
        frontier = {j for i in frontier for j in m.neighbors(i)
                    if j in index.allowed and j not in local}
        local.update(frontier)
    evidence = {}
    for floor in sorted(local):
        if not (search.flat(floor) and search.p["min_seed_area"] <= f[floor].area
                <= m.total_area * search.p["max_floor_area_ratio"]):
            continue
        try:
            rising, _ = search.links(floor)
            if not rising or (floor not in banks and banks.isdisjoint(rising)
                              and not any(not banks.isdisjoint(v) for v in rising.values())):
                continue
            ctx = search.build(floor)
            if banks.isdisjoint(ctx["insert_plan"]):
                continue
            attrs = describe(m, ctx, ctx["insert_plan"], index.params)
        except ValueError:
            continue
        # 复用安装壁支撑、胶圈槽、固定孔和行位滑动截面判据。单个孔和单张陡壁均不成立。
        supported = attrs["seat_supported"]
        mounting = bool(attrs["mounting_supported"] or attrs["seal_count"])
        seat = attrs["insert_score"] if supported else 0
        if not mounting:
            # 有围壁但缺少安装证据时只参与竞争，不能单靠外形强制截断。
            seat = min(seat, search.p["auto_score"] - search.p["review_margin"])
        slide = attrs["slide_score"] if attrs["slide_conflict"] else 0
        if not (seat or slide):
            continue
        members = set(attrs["floor_faces"] + attrs["wall_faces"] + attrs["step_faces"])
        for i in members & local:
            row = evidence.setdefault(i, {"seat": 0, "slide": 0, "floors": [],
                                          "seal_count": 0, "fixing_count": 0})
            row["seat"] = max(row["seat"], seat)
            row["slide"] = max(row["slide"], slide)
            row["seal_count"] = max(row["seal_count"], attrs["seal_count"])
            row["fixing_count"] = max(row["fixing_count"], attrs["floor_fixing_count"])
            row["floors"].append(floor)
    return evidence


def _sections(index, land, runner, cfg):
    """沿单侧槽唇的切向取横截面。内侧须下沉，外侧须有可延伸的接触带。"""
    m, f, p = index.m, index.f, index.p
    edge = m.edge(land, runner)
    if _fold(edge) < p["channel_lip_bend_deg"]:
        return 0, 0, 0., 0.
    tol = p["offset_tol"]
    hits = samples = 0
    continuous = span = 0.
    stations = sorted(set(cfg["stations"]))
    for eid in edge.edge_ids:
        segment = m.topology_edges[eid]
        ends = np.asarray(segment.endpoints)
        if len(ends) != 2 or np.linalg.norm(ends[1] - ends[0]) <= tol:
            continue
        tangent = _unit(ends[1] - ends[0])
        passed = set()
        for t in stations:
            origin = ends[0] + t * (ends[1] - ends[0])
            station = float(origin @ tangent)
            inside = _cut_points(f[runner].tris, tangent, station)
            outside = _cut_points(f[land].tris, tangent, station)
            if len(inside) < 2 or len(outside) < 2:
                continue
            # 弯曲共边的弦不一定落在网格上，沿截面找最近的真实交点。
            lip = inside[np.linalg.norm(inside - origin, axis=1).argmin()]
            near = np.linalg.norm(outside - lip, axis=1)
            if near.min() > max(tol, index.params["geometry"]["mesh_deflection"]):
                continue
            up = _edge_normal(f[land], lip[None, :])
            if up @ index.pull < 0:
                up = -up
            side = _unit(np.cross(tangent, up))
            samples += 1
            z = (inside - lip) @ up
            depth = -float(z.min())
            if depth <= tol:
                continue
            # 用离槽口最近的外侧截线判方向，避免跨过槽底借用另一侧平台。
            offsets = (outside - lip) @ side
            valid = np.flatnonzero(np.abs(offsets) > tol)
            if not len(valid):
                continue
            sign = np.sign(offsets[valid[near[valid].argmin()]])
            # 竖直槽壁在本片上可能只有高度变化，没有横向位移。
            if (inside[z.argmin()] - lip) @ side * sign > tol:
                continue
            band = offsets * sign >= cfg["reach_ratio"] * depth
            if np.any(band):
                k = np.argmin(np.where(band, near, np.inf))
                if abs((outside[k] - lip) @ up) <= cfg["flatness_ratio"] * depth:
                    hits += 1
                    passed.add(t)
        # 只统计同一条共边上连续通过的区间。缺截面或中间失败时不跨过去。
        for a, b in zip(stations, stations[1:]):
            length = (b - a) * segment.length
            span += length
            if a in passed and b in passed:
                continuous += length
    return hits, samples, continuous, span


def _tangent_support(index, lands, banks, barriers, cfg):
    """试探同侧相切延伸，后续支撑受入口长度约束，试探面不写入结果。"""
    m = index.m
    limit = np.cos(np.radians(cfg["tangent_max_turn_deg"]))
    seams, adjacent = {}, set()
    for root in sorted(lands):
        if root in barriers:
            continue
        normal = index.f[root].normal
        frontier = {root}
        seen = {root}
        for hop in range(cfg["tangent_hops"]):
            following = set()
            for i in frontier:
                for j in m.neighbors(i):
                    if (j in seen or j in barriers or j in index.slide_chamfer
                            or (j in banks and j not in lands)):
                        continue
                    known = index.labels.get(j) == "分型面"
                    if not known and j not in index.smooth[i]:
                        continue
                    edge = m.edge(i, j)
                    if (_fold(edge) > index.p["smooth_deg"] or edge.length <= index.p["offset_tol"]
                            or abs(normal @ index.f[j].normal) < limit):
                        continue
                    # 每条相切边只记一次。从不同起点到达时取最近一圈。
                    key = (min(i, j), max(i, j))
                    if key not in seams or hop < seams[key][0]:
                        seams[key] = (hop, edge.length)
                    adjacent.add(j)
                    if not known and j not in lands:
                        following.add(j)
            seen.update(following)
            frontier = following
            if not frontier:
                break
    total = 0.
    cap = float("inf")
    for hop in range(cfg["tangent_hops"]):
        cap = min(cap, sum(length for level, length in seams.values() if level == hop))
        total += cap
    return total, sorted(adjacent)


def _steps(index, members, runners, cfg):
    """分别记录平台位于短立壁的上沿还是下沿，方向按局部开模侧统一。"""
    m, f = index.m, index.f
    c = index.params["features"]["避空面"]
    lo, hi = c["offset_range"] or (index.p["offset_tol"], index.scale * c["max_step_ratio"])
    above, below = set(), set()
    for i in members:
        for wall in m.neighbors(i):
            if wall in members or wall in runners or wall in index.glue or f[wall].outer_wall:
                continue
            if index.labels.get(wall) not in (None, "避空面"):
                continue
            first = m.edge(i, wall)
            if _fold(first) < c["parting_band"]["min_wall_angle_deg"]:
                continue
            if f[wall].area > hi * first.length / cfg["min_step_overlap"]:
                continue
            up = f[i].normal * np.sign(f[i].normal @ index.pull)
            if up @ index.pull < index.p["profile_base_nz"]:
                continue
            axis = _unit(np.cross(up, np.eye(3)[np.argmin(abs(up))]))
            frame = np.column_stack((axis, np.cross(up, axis), up))
            for other in m.neighbors(wall):
                if other in members or other in runners or other in index.glue or f[other].outer_wall:
                    continue
                if index.labels.get(other) not in (None, "分型面", "避空面"):
                    continue
                far = m.edge(wall, other)
                if (_fold(far) < c["parting_band"]["min_wall_angle_deg"]
                        or min(first.length, far.length) < cfg["min_step_overlap"] * max(first.length, far.length)
                        or abs(f[other].normal @ up) < index.p["step_parallel_cos"]):
                    continue
                for low, high, target in ((other, i, above), (i, other, below)):
                    drop = _drop(m, low, wall, high, index.p["offset_tol"], frame=frame)
                    if drop is not None and lo <= drop <= hi:
                        target.add(wall)
                        break
    return sorted(above), sorted(below)


def review_banks(index):
    """返回按分型面组索引的评分，以及扩散时需保护的机械结构和退让面。"""
    m, p = index.m, index.p
    cfg = p["runner_side"]
    runners = {i for i, name in index.labels.items() if name == "流道" and i in index.f}
    banks = {j for i in runners for j in m.neighbors(i) if j in index.allowed}
    if not banks:
        return {}, {}
    mechanical = _mechanical(index, banks, cfg)
    barriers = {}
    for i, evidence in mechanical.items():
        if max(evidence["seat"], evidence["slide"]) >= index.params["features"]["镶件位"]["auto_score"]:
            barriers[i] = evidence
    # 评分期间冻结机械边界，避免先评分的平台影响另一侧的几何试探。
    protected = set(barriers)
    reviews = {}
    for idx in sorted({index.patch[i] for i in banks if i in index.patch}):
        group = set(index.groups[idx])
        lands = group & banks
        row = index.rows[idx]
        hits = samples = 0
        run = span = 0.
        for i in sorted(lands):
            for j in m.neighbors(i):
                if j in runners:
                    votes, total, length, sampled = _sections(index, i, j, cfg)
                    hits += votes
                    samples += total
                    run += length
                    span += sampled
        above, below = _steps(index, group, runners, cfg)
        # 本量表不读取胶位接触、胶位包围或普通分型种子的参考相似度。
        ratio = hits / samples if samples else 0.
        profile = 0.
        if samples and hits >= cfg["min_sections"] and ratio >= cfg["section_ratio"]:
            base = cfg["profile_base_ratio"]
            progress = 1. if ratio == 1. else (ratio - cfg["section_ratio"]) / (1. - cfg["section_ratio"])
            profile = base + (1. - base) * progress
        tangent, neighbors = _tangent_support(index, lands, banks, protected, cfg)
        local_span = np.sqrt(sum(index.area[i] for i in lands))
        run_ratio = run / span if span else 0.
        factors = {
            "profile": profile,
            "continuation": min(1., run_ratio / cfg["full_run_ratio"]),
            "tangent": min(1., tangent / (local_span * cfg["tangent_span_ratio"])),
            "setback": float(bool(above)),
            "broad": min(1., row["width"] / (index.scale * p["channel_min_width_ratio"])),
        }
        points = {name: round(float(value * cfg["weights"][name]), 2)
                  for name, value in factors.items()}
        score = round(min(100., sum(points.values())), 2)
        competition = [mechanical[i] for i in group if i in mechanical]
        rivals = {key: max((item[key] for item in competition), default=0)
                  for key in ("seat", "slide")}
        rivals["clearance"] = cfg["clearance_score"] if below and not above else 0
        rival = max(rivals.values())
        # 相对竞争：只要分型面证据严格高于镶件位、行位槽、避空面等竞争解释就纳入。
        winner = score > rival
        conflict = rival > 0 and not winner
        reviews[idx] = dict(
            side_faces=sorted(lands), sections=samples, valid_sections=hits,
            signals={k: v > 0 for k, v in points.items()}, points=points,
            section_ratio=round(ratio, 4), continuous_ratio=round(run_ratio, 4),
            tangent_faces=neighbors, tangent_span=round(tangent, 3),
            lower_steps=above, upper_steps=below, parting=score, **rivals,
            floors=sorted({a for item in competition for a in item["floors"]}),
            supported=bool(winner),
        )
        if winner:
            for i in group:
                barriers.pop(i, None)
        elif rivals["clearance"]:
            for i in group:
                barriers.setdefault(i, {"clearance": rivals["clearance"], "upper_steps": below})
        if conflict:
            for i in group.intersection(mechanical):
                barriers.setdefault(i, mechanical[i])
    return reviews, barriers
