"""镶件位的底面、壁根和外部边界。与安装证据合成一张扩散计划。"""
from __future__ import annotations

from statistics import median

import numpy as np

from .insert_frame import inclined_axis
from .insert_pocket import SeatSearch, describe
from .insert_support import seat_width
from .insert_through import through_plans
from .slide_groove import _slide_chamfer


def _components(graph, starts, blocked):
    seen = set(blocked)
    for start in starts:
        if start in seen:
            continue
        pending = [start]
        seen.add(start)
        for face in pending:
            for other in graph[face]:
                if other not in seen:
                    pending.append(other)
                    seen.add(other)
        yield start, set(pending)


def _roots(search, graph, floor):
    """取底面经向上过渡到达的实际壁根。允许非平行壁和多片曲壁。"""
    faces = search.f
    bottom = faces[floor]
    low = bottom.zmin - search.tol
    rise = search.params["geometry"]["mesh_deflection"]
    strips = {i for i in graph[floor] if faces[i].zmin >= low
              and faces[i].zmax > bottom.zmax + rise}
    roots = {j for i in strips for j in graph[i]
             if faces[j].zmin >= low and faces[j].zmax > faces[i].zmax + search.band
             and search.wall(j, extended=True)}
    support = search.p["side_support"]
    if len(roots) < support["min_effective_walls"]:
        return set()
    directions = np.array([faces[i].normal[:2] for i in sorted(roots)])
    lengths = np.linalg.norm(directions, axis=1)
    if np.any(lengths == 0):
        return set()
    dispersion = 1 - np.linalg.norm((directions / lengths[:, None]).mean(axis=0))
    if dispersion < support["min_direction_dispersion"]:
        return set()
    height = median(faces[i].zmax - bottom.zmin for i in strips)
    if seat_width(faces, [floor], search.tol) < height * search.p["boundary"]["min_width_rise_ratio"]:
        return set()
    return roots


def _outside_branches(graph, group, anchors, barriers):
    """仅剪去单点连接、没有底或壁根且通往外部过渡区的分支。"""
    boundary = {i for i in group if graph[i] & barriers}
    if not boundary:
        return set()
    local = {i: graph[i] & group for i in group}
    removed = set()
    for joint, neighbors in local.items():
        if len(neighbors) < 2:
            continue
        for _, branch in _components(local, neighbors, {joint}):
            if branch.isdisjoint(anchors) and branch & boundary:
                removed.update(branch)
    return removed


def _regions(m, params, labels):
    # 已确认镶件位可提供底面和壁根，最终仅输出差集。其他特征和贯穿座禁止穿越。
    blocked = {i: kind for i, kind in labels.items() if kind != "镶件位"}
    blocked.update({i: "贯穿挂台" for ctx in through_plans(m, params) for i in ctx["insert_plan"]})
    blocked.update({i: "外壁" for i, face in m.faces.items() if face.outer_wall})
    search = SeatSearch(m, params, blocked)
    p = search.p
    graph = {i: {j for j in m.neighbors(i) if j not in blocked and m.edge(i, j).etype == "tangent"}
             for i in m.faces if i not in blocked}
    pool = {i for i in graph if search.flat(i) and
            p["min_seed_area"] <= m.faces[i].area <= m.total_area * p["max_floor_area_ratio"]}
    roots, rejected = {}, []
    for i in sorted(pool):
        walls = _roots(search, graph, i)
        if not walls:
            continue
        try:
            ctx = search.build(i)
        except ValueError:
            # 缺少部分围壁、缺固定证据或超出原底面投影时仍提供几何复核。
            pass
        else:
            attrs = describe(m, ctx, ctx["insert_plan"], params)
            if attrs["pusher_conflict"] or attrs["slide_conflict"]:
                rejected.append(dict(seed_face=i, message="存在推块或行位槽竞争证据"))
                continue
        roots[i] = walls

    seeds = set(roots)
    walls = {i for i in graph if search.wall(i)}
    barriers = set()
    other_floors = pool - seeds
    for _, region in _components(graph, graph, walls):
        if region & other_floors:
            barriers.update(region)
    order = sorted(seeds, key=lambda i: (m.faces[i].zmin, -m.faces[i].area, i))
    groups = []
    for start, region in _components(graph, order, barriers):
        if len(region) > p["max_faces"]:
            rejected.append(dict(seed_face=start, message=f"相切区域过大（{len(region)} 面），请核查分型边界"))
            continue
        floors = seeds & region
        base = set().union(*(roots[i] for i in floors)) & region
        if not base:
            rejected.append(dict(seed_face=start, message="外部边界隔断全部支撑壁"))
            continue
        trimmed = _outside_branches(graph, region, floors | base, barriers)
        keep = region - trimmed - labels.keys()
        if not keep:
            continue
        warning = ("壁根较少，重点核对虎口与普通槽"
                   if len(base) <= p["min_wall_directions"] else "")
        # 混合斜底与平底须经同一过渡连接，沿各自安装轴核对共用壁，不能只凭相切合并。
        supports = set(floors)
        for floor in sorted(floors):
            for via in graph[floor] & region:
                if via in trimmed or not search.is_strip(via):
                    continue
                for j in (graph[via] & keep) - supports:
                    if inclined_axis(m.faces[j], params) is None:
                        continue
                    common = search.links(floor)[0].keys() & search.for_seed(j).links(j)[0].keys()
                    if len(common & (region - trimmed)) >= p["levels"]["min_shared_walls"]:
                        supports.add(j)
        if start not in keep:
            start = min((supports & keep) or (base & keep) or keep)
        groups.append(dict(start_seed=start, seed_faces=sorted(supports), faces=sorted(keep),
                           review_reason=warning,
                           root_faces=sorted(base), trimmed_faces=sorted(trimmed),
                           confirmed_faces=sorted((region - trimmed) & labels.keys())))
    for i in sorted(seeds & barriers):
        rejected.append(dict(seed_face=i, message="与其他平底共用过渡区，需人工确定边界"))
    return groups, rejected


class InsertPlanner:
    """仅在一次找种或扩散中共用。先确定主底面，同座任一起点使用相同的轮廓。"""

    def __init__(self, m, params, labels):
        self.search = SeatSearch(m, params, labels)
        self.regions, self.errors = _regions(m, params, labels)
        self.index = {}
        self.plans = {}
        for group in self.regions:
            # 只认支撑面和已核实壁根，不能从任意相切的修边或孔口起步。
            for i in [group["start_seed"], *group["seed_faces"], *group["root_faces"]]:
                if i in group["faces"]:
                    self.index[i] = group

    def plan(self, seed):
        group = self.index.get(seed)
        if not group:
            return None
        key = group["start_seed"]
        if key not in self.plans:
            self.plans[key] = self._combine(group)
        ctx = self.plans[key]
        return ctx if ctx and seed in ctx["insert_plan"] else None

    def _combine(self, group):
        s = self.search
        m, params = s.m, s.params
        region = set(group["faces"])
        floors = set(group["seed_faces"]) & region
        roots = set(group["root_faces"]) & region
        evidence = []
        for i in sorted(floors):
            try:
                ctx = s.for_seed(i).build(i)
            except ValueError:
                continue
            attrs = describe(m, ctx, ctx["insert_plan"], params)
            if attrs["slide_conflict"] or attrs["pusher_conflict"]:
                return None
            # 含胶圈或开放安装座的轮廓可能跨越多片不相切的面，保留专用规则。
            if attrs["seal_count"] or attrs["open_directions"] and attrs["mounting_supported"]:
                return None
            if attrs["mounting_supported"] and not set(ctx["insert_plan"]) <= region:
                return None
            evidence.append((attrs, ctx))
        # 独立固定结构不能仅凭相切拼成一座。
        if sum(a["mounting_supported"] for a, _ in evidence) > 1:
            return None
        base = None
        if evidence:
            _, base = max(evidence, key=lambda pair: (
                pair[0]["confidence"] == "high", pair[0]["mounting_supported"],
                pair[0]["insert_score"], len(pair[1]["insert_plan"])))
        if base and region == set(base["insert_plan"]):
            return base
        if base:
            protected = set(base["fixing"]) | set(base["exits"])
            protected.update(i for members in base["fixing_groups"].values() for i in members)
            if protected & region:
                return None
        plan, chamfers = {}, []
        for i in sorted(region):
            if i in floors:
                plan[i] = "INSERT_FLOOR"
            elif base and i in base["insert_plan"]:
                plan[i] = base["insert_plan"][i]
            elif i in roots or s.wall(i, extended=True):
                plan[i] = "INSERT_WALL"
            else:
                plan[i] = "INSERT_TRANSITION"
            if plan[i] == "INSERT_TRANSITION" and _slide_chamfer(m, i, params):
                chamfers.append(i)
        return dict(insert_plan=plan, floor=base["floor"] if base else group["start_seed"],
                    fixing=base["fixing"] if base else {}, chamfers=chamfers,
                    boundary=group, installation=base, blocked=frozenset(s.labels))


def plan_starts(m, seed, ctx):
    """已确认的同座面可能把待选区域隔成多片。仅在该组剩余子图内各取一起点。"""
    if not ctx.get("boundary", {}).get("confirmed_faces"):
        return [seed]
    plan = ctx["insert_plan"]
    graph = {i: set(m.neighbors(i)) & plan.keys() for i in plan}
    return [i for i, _ in _components(graph, [seed, *plan], set())]


def combined_attributes(m, ctx, faces, params):
    """安装证据仅在原有轮廓内重测，额外相切面不产生固定孔、加分或自动资格。"""
    keep = set(faces)
    group, base = ctx["boundary"], ctx["installation"]
    original = keep & base["insert_plan"].keys() if base else set()
    if base and base["floor"] in original:
        attrs = describe(m, base, original, params)
    else:
        attrs = dict(confidence="review", seat_type="安装证据不足", seat_supported=False,
                     mounting_supported=False, step_faces=[], fixing_faces=[], insert_score=0,
                     candidate_role="待复核", suggested_type="镶件位", is_pit=False)
    floors = sorted(i for i in keep if ctx["insert_plan"].get(i) == "INSERT_FLOOR")
    walls = sorted(i for i in keep if ctx["insert_plan"].get(i) == "INSERT_WALL")
    chamfers = sorted(keep.intersection(ctx["chamfers"]))
    attrs.update(boundary_checked=True, reference_floors=group["seed_faces"],
                 confirmed_faces=group["confirmed_faces"], trimmed_faces=group["trimmed_faces"],
                 review_reason=group["review_reason"], floor_faces=floors,
                 wall_faces=walls, wall_count=len(walls), chamfer_faces=chamfers,
                 insert_body_faces=sorted(keep - set(chamfers)), boundary_added=sorted(keep - original))
    return attrs
