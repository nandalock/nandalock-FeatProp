"""有底镶件位。用支撑面和共用侧壁确定各层轮廓，随后冻结边界。"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import math

import numpy as np
import shapely

from .slide_groove import _slide_chamfer, points_of, unit
from .insert_frame import inclination, inclined_axis, local_model
from .insert_support import (exterior_edges, wall_metrics, side_fixings, floor_openings,
                             slide_competition, similarity, seat_width)


class SeatSearch:
    """一次搜索内共用底面邻接结果，不缓存会话标注或 OCC 对象。"""

    def __init__(self, m, params, labels, *, frame=None):
        self.frame = frame
        self.world = m
        self.m = local_model(m, *frame, params) if frame else m
        self.params, self.labels = params, labels
        self.f = self.m.faces
        self.p = params["features"]["镶件位"]
        self.tol = params["geometry"]["shell_distance_tol"]
        self.band = self.p["bridge_width"]
        self.sine = math.sin(math.radians(self.p["wall_draft_deg"]))
        self.contacts = {}
        self.fixings = {}
        self.fixing_groups = {}
        self.mouths = defaultdict(list)
        self.openings = None

    def indexed_openings(self):
        if self.openings is None:
            self.openings = defaultdict(list)
            for op in getattr(self.m, "hole_openings", ()):
                for i in op.support_faces:
                    self.openings[i].append(op)
        return self.openings

    def for_seed(self, i, reference=None):
        """只有用户指定的斜底及其同类搜索才进入局部坐标。"""
        if self.flat(i):
            return self
        axis = inclined_axis(self.f[i], self.params, reference)
        if axis is None:
            raise ValueError("请点水平或倾斜的平面安装底面")
        local = SeatSearch(self.m, self.params, self.labels, frame=(i, axis))
        local.openings = self.indexed_openings()
        return local

    def flat(self, i):
        f = self.f[i]
        return (f.slope_class == "平坦面" and not f.outer_wall
                and f.zmax - f.zmin <= self.tol)

    def wall(self, i):
        f = self.f[i]
        return (i not in self.labels and not f.outer_wall and abs(f.nz) <= self.sine
                and f.zmax - f.zmin > self.tol)

    def fixing(self, floor):
        """封口圆片需有完整内环。孔壁从孔口向底面以下延伸，不沿孔扩散。"""
        if floor in self.fixings:
            return self.fixings[floor]
        base = self.f[floor]
        holes = {}
        for n in self.m.neighbors(floor):
            if self.labels.get(n) not in (None, "孔"):
                continue
            f = self.f[n]
            e = self.m.edge(floor, n)
            if self.flat(n) and abs(f.zmin - base.zmin) <= self.tol:
                if (len(self.m.neighbors(n)) != 1 or not len(f.tris)
                        or f.area > base.area * self.p["max_fixing_area_ratio"]):
                    continue
                # 共边可能只缝合了部分圆弧，用圆片自身完整投影测周长。
                disk = shapely.union_all(shapely.polygons(f.tris[:, :, :2]))
                diameter = math.sqrt(4 * f.area / math.pi)
                if (disk.length > self.tol and disk.geom_type == "Polygon"
                        and 4 * math.pi * disk.area / disk.length**2 >= self.p["min_roundness"]
                        and np.allclose(np.ptp(points_of(f)[:, :2], axis=0), diameter,
                                        rtol=1-self.p["min_roundness"], atol=self.tol)):
                    holes[n] = round(diameter, 3)
            elif (f.stype == "cylinder" and f.radius and f.axis_dir is not None
                  and abs(float(f.axis_dir[2])) >= self.params["geometry"]["up_facing_nz"]
                  and f.zmax <= base.zmax + self.tol and f.zmin < base.zmin - self.tol
                  and math.pi * f.radius**2 <= base.area * self.p["max_fixing_area_ratio"]
                  and e.length >= 2 * math.pi * f.radius * self.p["min_roundness"]):
                holes[n] = round(2 * f.radius, 3)
        openings = self.indexed_openings().get(floor, ())
        if openings:
            for op in floor_openings(self.m, floor, openings, self.labels, self.params):
                # 短圆柱下接另一张带内孔的环形支撑面时，外圈可能是安装台阶。
                # 保留安装证据，但不要把台阶壁作为独立孔写层。
                if (op.anchor is not None and len(op.faces) > 1
                        and base.zmin - min(self.f[i].zmin for i in op.faces) <= self.band):
                    lower = {n for i in op.faces for n in self.m.neighbors(i)} - set(op.faces) - {floor}
                    if len(lower) == 1:
                        seat = next(iter(lower))
                        if self.flat(seat) and any(h.support_faces == {seat} and
                                h.wall_faces.isdisjoint(op.faces) for h in self.indexed_openings().get(seat, ())):
                            op = replace(op, kind="step", anchor=None)
                if op.anchor is None:
                    self.mouths[floor].append(op)
                else:
                    self.fixing_groups[op.anchor] = list(op.faces)
                    holes.update(dict.fromkeys(op.faces, op.diameter))
        self.fixings[floor] = holes
        return holes

    def has_fixing(self, floor):
        return bool(self.fixing(floor) or self.mouths.get(floor))

    def links(self, floor):
        """按开口方向的高度变化区分向上围壁和通往下层的立壁。"""
        if floor in self.contacts:
            return self.contacts[floor]
        z = self.f[floor].zmin
        rising, lower = defaultdict(set), defaultdict(set)
        blocked = set(self.fixing(floor))
        blocked.update(i for op in self.mouths.get(floor, ()) for i in op.faces)
        for n in self.m.neighbors(floor):
            if n in self.labels or n in blocked or self.f[n].outer_wall:
                continue
            via = self.f[n]
            if self.wall(n):
                targets = [n]
            elif (not self.flat(n) and via.zmax - via.zmin <= self.band
                  and self.is_strip(n)):
                targets = self.m.neighbors(n)
            else:
                continue
            for i in targets:
                if not self.wall(i):
                    continue
                w = self.f[i]
                if (w.zmax > z + self.params["geometry"]["mesh_deflection"] and w.zmin < z + self.band + self.tol
                        and (n == i or via.zmax > z + self.tol)):
                    group = rising
                elif w.zmin < z - self.tol and w.zmax > z - self.band - self.tol:
                    group = lower
                else:
                    continue
                group[i].add(n)
        self.contacts[floor] = rising, lower
        return rising, lower

    def is_strip(self, i):
        longest = max((self.m.edge(i, n).length for n in self.m.neighbors(i)), default=0)
        return self.f[i].area <= self.band * max(longest, self.tol)

    def supports(self, seed):
        """只有跨层共用的侧壁或立壁，才能把高处平台认作同一安装座。"""
        base = self.f[seed]
        floors = {seed}
        queue = [seed]
        for a in queue:
            rising, _ = self.links(a)
            near = set(rising) | {a}
            for _ in range(2):
                near |= {n for w in near for n in self.m.neighbors(w)
                         if n not in self.labels and not self.f[n].outer_wall
                         and (self.flat(n) or self.is_strip(n))}
            for n in sorted(near - floors):
                if not self.flat(n) or n in self.fixing(a):
                    continue
                f = self.f[n]
                if f.zmin < self.f[a].zmin - self.tol:
                    continue
                if f.area > min(base.area * self.p["max_step_ratio"],
                                self.m.total_area * self.p["max_floor_area_ratio"]):
                    continue
                if abs(f.zmin - self.f[a].zmin) <= self.tol:
                    if n not in self.m.neighbors(a) or a in self.fixing(n):
                        continue
                else:
                    up, down = self.links(n)
                    common = rising.keys() & up.keys()
                    if not up or not (common or rising.keys() & down.keys()):
                        continue
                    # 台阶应当贴近原支撑轮廓，不能沿一张共用大壁跳到远处。
                    gap = np.maximum(f.bbox_min[:2] - self.f[a].bbox_max[:2],
                                     self.f[a].bbox_min[:2] - f.bbox_max[:2])
                    if max(gap) > 2 * self.band or self.has_fixing(n):
                        continue
                floors.add(n)
                queue.append(n)
                if len(floors) > self.p["max_faces"]:
                    raise ValueError("候选支撑面过多，请检查安装边界")
        return floors

    def build(self, seed):
        if seed not in self.f or seed in self.labels or not self.flat(seed):
            raise ValueError("请点镶件位未标注的平坦安装底面")
        f = self.f[seed]
        if f.area > self.m.total_area * self.p["max_floor_area_ratio"]:
            raise ValueError("底面面积过大，可能是分型面")
        floors = self.supports(seed)
        holes = {i: d for a in floors for i, d in self.fixing(a).items()}
        floors.difference_update(holes)
        mouths = [(a, op) for a in sorted(floors) for op in self.mouths.get(a, ())]
        blocked = set(holes) | {i for _, op in mouths for i in op.faces}
        if seed not in floors or not self.links(seed)[0]:
            raise ValueError("未找到与底面相连的安装侧壁")
        plan = {i: "INSERT_FLOOR" if self.f[i].zmin <= f.zmin + self.tol
                else "INSERT_STEP" for i in floors}
        # 在每级底面以上取该层及以下的支撑投影。斜壁可随高度外放，
        # 不能因候选壁很高就扩大整个搜索范围。
        levels = sorted({round(self.f[i].zmin, 6) for i in floors})
        profiles = []
        for z in levels:
            strips = [shapely.polygons(self.f[i].tris[:, :, :2]) for i in floors
                      if self.f[i].zmin <= z + self.tol and len(self.f[i].tris)]
            if not strips:
                raise ValueError("安装底面缺少三角网格")
            geom = shapely.union_all(np.concatenate(strips)).buffer(self.band)
            profiles.append((z, geom))
        base_faces = {i for i in floors if plan[i] == "INSERT_FLOOR"}
        width = seat_width(self.f, base_faces, self.tol)
        # 外框仍以模具实际边界为准，局部旋转后的包围盒不能证明外侧开口。
        exits = exterior_edges(self.world, base_faces, blocked, width, self.params)
        walls = set()
        tan = math.tan(math.radians(self.p["wall_draft_deg"]))

        def inside(i, contact=None):
            pts = points_of(self.f[i])
            if not len(pts):
                return False
            if self.f[i].zmin < f.zmin - self.tol:
                # 外沿修边可能切过底面。仅放行接到开口、且有足够底部接触的主壁。
                cfg = self.p["open_seat"]
                slack = width * cfg["wall_end_ratio"]
                if (not contact or not exits or not set(self.m.neighbors(i)).intersection(exits)
                        or f.zmin - self.f[i].zmin > slack
                        or max(self.m.edge(i, j).length for j in contact) < width * cfg["min_wall_span"]
                        or np.max(shapely.distance(profiles[0][1], shapely.points(pts[:, :2]))) > slack):
                    return False
                pts = pts[pts[:, 2] >= f.zmin - self.tol]
                if not len(pts):
                    return False
            for k, (z, poly) in enumerate(profiles):
                # 底部圆角会横跨台阶高度，允许在过渡宽度内使用上层轮廓。
                mask = pts[:, 2] >= z - self.band
                if k + 1 < len(profiles):
                    mask &= pts[:, 2] < profiles[k+1][0] - self.band
                if not np.any(mask):
                    continue
                section = pts[mask]
                drift = np.maximum(section[:, 2] - z, 0) * tan
                if np.any(shapely.distance(poly, shapely.points(section[:, :2])) > drift + self.tol):
                    return False
            return True

        for a in sorted(floors):
            rising, lower = self.links(a)
            for i, via in rising.items():
                contact = {a if n == i else n for n in via}
                if i not in blocked and i not in exits and inside(i, contact):
                    walls.add(i)
                    for n in via - {i}:
                        if inside(n):
                            plan[n] = "INSERT_TRANSITION"
            for i, via in lower.items():
                if i in walls or any(i in self.links(b)[0] for b in floors):
                    for n in via - {i}:
                        if inside(n):
                            plan[n] = "INSERT_TRANSITION"
        # 轮廓已由底面和台阶固定。侧壁分片只沿相切边续接，不受底部过渡高度限制。
        max_local_nz = math.sin(math.radians(self.p["wall_continuation_max_deg"]))
        queue = list(walls)
        for i in queue:
            for n in self.m.neighbors(i):
                if n in walls or n in blocked or n in exits or not self.wall(n):
                    continue
                if self.m.edge(i, n).etype != "tangent":
                    continue
                # 圆角转向顶面时，平均法向仍可能像立壁。高处接片须检查局部法向，
                # 翻向顶部的面只可在两壁之间收尾，不能继续带动扩散。
                face = self.f[n]
                if (min(abs(face.zmin - z) for z in levels) > self.band
                        and np.max(np.abs(face.sample_normals[:, 2])) > max_local_nz):
                    continue
                if inside(n):
                    queue.append(n)
                    walls.add(n)
                    if len(walls) > self.p["max_faces"]:
                        raise ValueError("安装区域过大，请核查外部边界")
        plan.update(dict.fromkeys(walls, "INSERT_WALL"))
        # 冻结主体后只收支撑面交界的小过渡，禁止从它们继续找邻槽。
        near = {n for i in plan for n in self.m.neighbors(i)} - plan.keys()
        core = set(plan)
        wall_blends = set()
        for n in sorted(near):
            if n in self.labels or n in blocked or n in exits or self.flat(n) or self.f[n].outer_wall:
                continue
            a = self.f[n]
            # 弯曲接片的整体法向可能偏斜。须有局部接近立壁，且同时相切两张已确认侧壁。
            # 只补面，不作为搜索入口，避免沿圆角翻到顶面。
            if (len(a.sample_normals) and np.any(np.abs(a.sample_normals[:, 2]) <= self.sine)
                    and sum(j in walls and self.m.edge(n, j).etype == "tangent"
                            for j in self.m.neighbors(n)) >= 2 and inside(n)):
                wall_blends.add(n)
                continue
            if (a.zmax - a.zmin <= self.band and (self.is_strip(n) or
                    all(self.m.edge(n, j).etype == "tangent" for j in self.m.neighbors(n)))
                    and min(abs(a.zmin-z) for z in levels) <= self.band and inside(n)
                    and (len(set(self.m.neighbors(n)) & core) >= 2
                         or len(self.m.neighbors(n)) == 1)):
                plan[n] = "INSERT_TRANSITION"
        # 角部有时被 STEP 裁为仅存一条邻边的弯曲端片，只允许补一跳。
        for i in set(plan) - core:
            for n in self.m.neighbors(i):
                a = self.f[n]
                if (n not in plan and n not in self.labels and n not in exits and len(self.m.neighbors(n)) == 1
                        and not a.outer_wall and a.stype != "plane" and not self.flat(n)
                        and a.zmax - a.zmin <= self.band and self.is_strip(n) and inside(n)):
                    plan[n] = "INSERT_TRANSITION"
        plan.update(dict.fromkeys(wall_blends, "INSERT_TRANSITION"))
        if len(plan) > self.p["max_faces"]:
            raise ValueError("安装区域过大，请核查外部边界")
        for i in blocked:
            plan.pop(i, None)
        connected = {seed}
        queue = [seed]
        for i in queue:
            for n in self.m.neighbors(i):
                if n in plan and n not in connected:
                    connected.add(n)
                    queue.append(n)
        plan = {i: role for i, role in plan.items() if i in connected}
        walls &= connected
        if not walls:
            raise ValueError("安装侧壁超出底面轮廓")
        side = side_fixings(self.m, walls, self.indexed_openings(), self.labels, self.params)
        return {"insert_plan": plan, "floor": seed, "fixing": {**holes, **side},
                "opening_evidence": mouths,
                "insert_frame": self.frame,
                "fixing_groups": {k: v for k, v in self.fixing_groups.items() if k in holes},
                "side_fixing": side, "exits": exits, "floor_width": width,
                "blocked": frozenset(self.labels),
                "chamfers": sorted(i for i in plan if plan[i] == "INSERT_TRANSITION"
                                   and _slide_chamfer(self.m, i, self.params))}


def describe(m, ctx, faces, params):
    """重新按当前选面计量，避免手工移除的墙和底面继续贡献证据。"""
    frame = ctx.get("insert_frame")
    if frame:
        m = local_model(m, *frame, params)
    p = params["features"]["镶件位"]
    plan, keep = ctx["insert_plan"], set(faces)

    def role(kind):
        return sorted(i for i in keep if plan.get(i) == kind)

    floors = role("INSERT_FLOOR")
    steps = role("INSERT_STEP")
    walls = role("INSERT_WALL")
    chamfers = sorted(keep.intersection(ctx["chamfers"]))
    groups = ctx.get("fixing_groups", {})
    members = {i for group in groups.values() for i in group}
    holes = sorted(i for i in ctx["fixing"] if i not in ctx["side_fixing"]
                   and (i not in members or i in groups)
                   and keep.isdisjoint(groups.get(i, [i]))
                   and any(n in floors + steps for n in m.neighbors(i)))
    seed = m.faces[ctx["floor"]]
    z = seed.zmin
    mouths = [(a, op) for a, op in ctx.get("opening_evidence", ())
              if a in floors + steps and keep.isdisjoint(op.faces)]
    members.update(i for _, op in mouths for i in op.faces)
    inner_edges = {k for _, op in mouths for k in op.free_edges}
    bottom_count = len(holes) + len(mouths)
    borders = [(a, n) for a in floors for n in m.neighbors(a)
               if n not in floors and n not in holes and n not in members]
    perimeter = sum(m.edge(a, n).length for a, n in borders)
    supported = sum(m.edge(a, n).length for a, n in borders if n in keep)
    coverage = supported / perimeter if perimeter else 0.
    # 按相对底面的位置统一侧壁方向，消除翻面的影响。只有对向的
    # 两张主壁都向开口外倾，且在同一高度带重叠，才计作虎口斜壁。
    dirs = []
    hp = params["features"]["虎口"]
    threshold = math.cos(math.radians(p["min_wall_separation_deg"]))
    opposed = taper = rim = False
    for i in sorted(walls, key=lambda i: (-m.faces[i].area, i)):
        f = m.faces[i]
        v = unit(f.normal)
        if np.dot(v[:2], f.centroid[:2] - seed.centroid[:2]) < 0:
            v = -v
        axis = unit(v[:2])
        if any(axis @ d > threshold for d, _, _ in dirs):
            continue
        angle = math.degrees(math.asin(float(np.clip(-v[2], -1, 1))))
        drafted = (hp["lock_draft_min"] <= angle <= hp["lock_draft_max"]
                   and (not len(f.sample_normals) or np.all(np.abs(f.sample_normals @ v)
                        >= math.cos(math.radians(params["geometry"]["tangent_tol_deg"])))))
        for other, tilted, w in dirs:
            if axis @ other < -threshold and min(w.zmax, f.zmax) > max(w.zmin, f.zmin):
                opposed = True
                taper |= bool(tilted and drafted)
        dirs.append((axis, drafted, f))
        rim |= any(n not in keep and m.faces[n].slope_class == "平坦面"
                   and m.faces[n].area >= seed.area and m.faces[n].zmin > z
                   for n in m.neighbors(i))
    ring = any((m.faces[i].wrap_deg or 0) >= params["features"]["孔"]["min_group_wrap_deg"]
               for i in walls)
    enclosed = ring or len(dirs) >= p["min_wall_directions"]
    outer = any(m.faces[n].outer_wall for i in walls + floors for n in m.neighbors(i))
    evidence = dict(support=enclosed, opposed=opposed or ring, fixing=bool(bottom_count),
                    steps=bool(steps), repeated_fixing=bottom_count > 1)
    tiger = dict(opposed=opposed, taper=taper, rim=rim, outer=outer)
    score = sum(p["weights"][k] for k, flag in evidence.items() if flag)
    rival = sum(p["tiger_weights"][k] for k, flag in tiger.items() if flag)
    width = ctx["floor_width"]
    cfg = p["open_seat"]
    bottom = holes
    side = sorted(i for i in ctx["side_fixing"] if i not in keep
                  and any(n in walls for n in m.neighbors(i)))
    holes = bottom + side
    exits = {n: ctx["exits"][n] for a, n in borders if n in ctx["exits"]}
    directions = sorted(set(exits.values()))
    # 自由边仍占分母，绝不把 STEP 裂缝当成可补齐的开口。
    bare = sum(m.topology_edges[k].length for a in floors
               for k in m.face_boundary_edges.get(a, ())
               if k not in inner_edges and len(m.topology_edges[k].faces) == 1)
    open_length = sum(m.edge(a, n).length for a, n in borders if n in exits and n not in keep)
    effective = ((supported + open_length) / (perimeter + bare)
                 if exits and perimeter + bare else coverage)
    main = wall_metrics(m, walls, seed, width, params)
    heights = {str(i): round(h, 3) for _, i, h, _ in main}
    depth_ratio = min((h for _, _, h, _ in main), default=0.) / width
    height_balance = min(heights.values()) / max(heights.values()) if heights and max(heights.values()) else 0.
    seat_type = "封闭式"
    slide_score, slide_evidence = 0, {}
    valid = enclosed and coverage >= p["min_boundary_coverage"]
    if directions:
        cos = math.cos(math.radians(cfg["normal_tolerance"]))
        corner = len(directions) == 2 and directions[0][0] != directions[1][0]
        seat_type = "转角开放式" if corner else "单侧开放式" if len(directions) == 1 else "开口待复核"
        # 每个开口的对面须有独立安装壁。圆弧只连接两壁，不能凑足方向数。
        backed = all(any(-sign * d[axis] >= cos for d, *_ in main)
                     for axis, sign in directions)
        if len(directions) == 1:
            slide_score, slide_evidence = slide_competition(m, ctx, main, directions[0], params)
        supported_shape = backed and (corner or (len(directions) == 1 and
                                                  slide_evidence.get("guide_pair", False)))
        valid = bool(supported_shape and effective >= p["min_boundary_coverage"])
        vertical = bool(main and all(nz <= math.sin(math.radians(cfg["normal_tolerance"]))
                                     for _, _, _, nz in main))
        evidence = dict(support=supported_shape, fixing=bool(bottom_count), side_fixing=bool(side),
                        height=min(1., depth_ratio / cfg["full_depth_ratio"]) * height_balance,
                        vertical=vertical, steps=bool(steps), boundary=effective)
        weights = cfg["corner_weights" if corner else "side_weights"]
        score = round(sum(weights[k] * float(v) for k, v in evidence.items()), 1)
        # 开口和高度只能佐证，不能独自把退让台或运动槽判成安装空间。
        mounting = bool(bottom_count or (side and steps))
    else:
        mounting = bool(bottom_count)
    # 受裁口影响，滑动检查可能单独失败。导向壁、连续截面和导向台阶同时成立时仍需复核。
    slide_conflict = bool(slide_evidence.get("section") and
                          (slide_evidence.get("sliding") or slide_evidence.get("guide_step")))
    auto = bool(floors and valid and mounting and not slide_conflict and score >= p["auto_score"]
                and score - max(rival, slide_score) > p["review_margin"])
    return dict(floor_faces=floors, wall_faces=walls, wall_count=len(walls),
                installation_axis=list(frame[1]) if frame else [0., 0., 1.],
                inclination_deg=round(inclination(frame[1]), 3) if frame else 0.,
                fixing_groups={str(i): groups[i] for i in bottom if i in groups},
                floor_fixing_count=bottom_count,
                opening_evidence=[dict(floor=a, diameter=op.diameter, rim_faces=list(op.faces),
                                       kind=op.kind) for a, op in mouths],
                seat_type=seat_type, seat_supported=valid, exit_faces=sorted(exits),
                open_directions=directions, effective_coverage=round(effective, 4),
                floor_aspect=round(sum(m.faces[i].area for i in floors) / width**2, 3),
                depth_ratio=round(depth_ratio, 4), height_balance=round(height_balance, 4),
                main_wall_count=len(main), wall_heights=heights,
                floor_fixing_faces=bottom, side_fixing_faces=side,
                slide_score=slide_score, slide_evidence=slide_evidence, slide_conflict=slide_conflict,
                wall_direction_count=len(dirs), closed_wall=ring,
                min_wall_directions=p["min_wall_directions"], step_faces=steps,
                step_heights=sorted({round(m.faces[i].zmin-z, 3) for i in steps}),
                depth=round(max((m.faces[i].zmax-z for i in keep), default=0.), 3),
                chamfer_faces=chamfers, insert_body_faces=sorted(keep-set(chamfers)),
                fixing_faces=holes, fixing_diameters=[ctx["fixing"][i] for i in holes],
                boundary_coverage=round(coverage, 4), insert_score=score, tiger_score=rival,
                insert_evidence=evidence, tiger_evidence=tiger,
                confidence="high" if auto else "review", suggested_type="镶件位",
                all_walls_vertical=bool(walls) and all(float(np.mean(m.faces[i].slope_alpha))
                    <= params["features"]["坑位"]["vertical_wall_tol_deg"] for i in walls),
                is_pit=False)


def find_insert_seeds(m, seed, params, labels=None):
    search = SeatSearch(m, params, labels or {})
    if seed is not None and (seed not in m.faces or seed in search.labels):
        raise ValueError("请点镶件位未标注的安装底面")
    first = search.for_seed(seed) if seed is not None else search
    tilt = inclination(first.frame[1]) if first.frame else None
    high, pending = [], []
    claimed = set()
    # 先查有安装标记的底面。同一台阶座只保留一个起点。
    pool = [i for i, f in m.faces.items() if i != seed and i not in search.labels
            and search.p["min_seed_area"] <= f.area <= m.total_area * search.p["max_floor_area_ratio"]
            and search.flat(i) == (tilt is None)]
    if tilt is None:
        pool.sort(key=lambda i: (not search.has_fixing(i), m.faces[i].zmin, -m.faces[i].area, i))
    else:
        pool.sort(key=lambda i: (i not in search.indexed_openings(), -m.faces[i].area, i))
    reference = None
    for i in ([seed] if seed is not None else []) + pool:
        if i in claimed:
            continue
        try:
            current = first if i == seed else search.for_seed(i, tilt)
            if i != seed and not current.links(i)[0]:
                continue
            ctx = current.build(i)
        except ValueError:
            if i == seed:
                raise
            continue
        plan = ctx["insert_plan"]
        attrs = describe(m, ctx, plan, params)
        item = dict(face=i, score=attrs["insert_score"], feature=attrs)
        if i == seed:
            reference = item
        elif attrs["seat_supported"]:
            if reference is not None:
                item["similarity"] = similarity(reference["feature"], attrs)
            if (attrs["confidence"] != "high" or
                    item.get("similarity", 1.) < search.p["open_seat"]["min_similarity"]):
                pending.append(item)
                continue
            high.append(item)
        else:
            continue
        claimed.update(plan)
    high.sort(key=lambda x: (-x.get("similarity", 0.), -x["score"], x["face"]))
    if reference is None:
        if not high:
            raise ValueError("没有高置信镶件位，请手动点选安装底面")
        reference = high.pop(0)
    pending = [x for x in pending if x["face"] not in claimed]
    return dict(reference=reference, candidates=high, pending=pending,
                counts={"candidates": len(high), "review": len(pending)})


def competes_with_tiger(m, i, params, labels):
    """带底孔且安装证据充分时降低虎口自动优先级，保留人工选择。"""
    search = SeatSearch(m, params, labels)
    if not search.flat(i) or not search.has_fixing(i):
        return False
    try:
        ctx = search.build(i)
    except ValueError:
        return False
    attrs = describe(m, ctx, ctx["insert_plan"], params)
    return attrs["confidence"] == "high"
