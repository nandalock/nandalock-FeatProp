"""有底与贯穿式镶件位。先验证安装轮廓，随后冻结扩散边界。"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import math

import numpy as np
import shapely

from .slide_groove import _slide_chamfer, points_of, unit
from .insert_frame import inclination, inclined_axis, local_model
from .insert_retention import retention, seal_grooves
from .insert_through import available, describe_through, through_plans
from .insert_support import (exterior_edges, wall_metrics, wall_support, insertability,
                             side_fixings, floor_openings, slide_competition, similarity,
                             seat_width)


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
        self.seals = {}
        self.outlets = defaultdict(list)
        self.openings = None

    def indexed_openings(self):
        if self.openings is None:
            self.openings = defaultdict(list)
            for op in getattr(self.m, "hole_openings", ()):
                for i in op.support_faces:
                    self.openings[i].append(op)
                for i in op.wall_faces:
                    self.outlets[i].append(op)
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
        local.outlets = self.outlets
        return local

    def flat(self, i):
        f = self.f[i]
        return (f.slope_class == "平坦面" and not f.outer_wall
                and f.zmax - f.zmin <= self.tol)

    def wall(self, i, *, extended=False):
        f = self.f[i]
        if i in self.labels or f.outer_wall or f.zmax - f.zmin <= self.tol:
            return False
        if abs(f.nz) <= self.sine:
            return True
        # 只有从本级支撑或相切壁出发才允许更陡的拔模变化。短斜边仍按修边处理。
        limit = math.sin(math.radians(self.p["wall_continuation_max_deg"]))
        return bool(extended and f.zmax - f.zmin > self.band and len(f.sample_normals)
                    and np.max(np.abs(f.sample_normals[:, 2])) <= limit)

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
        self.seals[floor] = list(seal_grooves(self.m, floor, openings, self.params))
        excluded = {i for groove in self.seals[floor] for i in groove["faces"]}
        for i in excluded:
            holes.pop(i, None)
        if openings:
            for op in floor_openings(self.m, floor, openings, self.labels, self.params):
                if not excluded.isdisjoint(op.faces):
                    continue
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
        return bool(self.fixing(floor) or self.mouths.get(floor) or self.seals.get(floor))

    def links(self, floor):
        """按开口方向的高度变化区分向上围壁和通往下层的立壁。"""
        if floor in self.contacts:
            return self.contacts[floor]
        z = self.f[floor].zmin
        rising, lower = defaultdict(set), defaultdict(set)
        blocked = set(self.fixing(floor))
        blocked.update(i for groove in self.seals[floor] for i in groove["faces"])
        blocked.update(i for op in self.mouths.get(floor, ()) for i in op.faces)
        for n in self.m.neighbors(floor):
            if n in self.labels or n in blocked or self.f[n].outer_wall:
                continue
            via = self.f[n]
            if self.wall(n, extended=True):
                targets = [n]
            elif (not self.flat(n) and via.zmax - via.zmin <= self.band
                  and self.is_strip(n)):
                targets = self.m.neighbors(n)
            else:
                continue
            for i in targets:
                if i in blocked or not self.wall(i, extended=True):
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

    def _shared_base(self, a, b, rising, up):
        """共面的碎底可以被孔或裁剪分开。必须能沿共同的壁根回到另一片底面。"""
        if b in self.m.neighbors(a):
            return a not in self.fixing(b)
        shared = rising.keys() & up.keys()
        for wall in shared:
            for via in (rising[wall] & up[wall]) - {wall}:
                if all(self.m.edge(via, i).etype == "tangent" for i in (a, b, wall)):
                    return True
        # 同一张大外壁可能跨多个座。仅共壁时要求两侧都有连续的安装支撑。
        if len(shared) < self.p["levels"]["min_shared_walls"]:
            return False
        return all(self.f[i].zmin >= self.f[a].zmin - self.tol for i in shared)

    def _step_support(self, floor, rising, up, down):
        """判别有独立壁根的上层平台，以及镶在几面共壁之间的小台肩。"""
        cfg = self.p["levels"]
        z = self.f[floor].zmin
        adjacent = set(self.m.neighbors(floor))
        joined = rising.keys() & (up.keys() | down.keys())
        if not joined or not up:
            return False
        if (adjacent and adjacent <= joined and len(joined) >= cfg["min_shared_walls"]
                and not self.has_fixing(floor)):
            return True
        # 台肩可在原安装壁之间折回。须同时有共用上升壁、相切壁根及回到下层的过渡。
        shared = rising.keys() & up.keys()
        if (len(shared) >= cfg["min_shared_walls"] and not self.has_fixing(floor)
                and any(self.m.edge(floor, v).etype == self.m.edge(v, w).etype == "tangent"
                        for w in shared for v in up[w] - {w})
                and any(down[w] - {w} for w in rising.keys() & down.keys())):
            return True
        if not len(self.f[floor].tris):
            return False
        width = seat_width(self.f, {floor}, self.tol)
        min_height = width * self.p["side_support"]["min_height_ratio"]
        roots, contacts = set(), set()
        for wall, vias in up.items():
            f = self.f[wall]
            if f.zmax - max(z, f.zmin) < min_height:
                continue
            for via in vias:
                if via != wall and (self.m.edge(floor, via).etype != "tangent"
                                    or self.m.edge(via, wall).etype != "tangent"):
                    continue
                contacts.add(via)
                if f.zmin >= z - self.tol and wall not in joined:
                    roots.add(wall)
        # 外缘分型平台常只贴着已有壁的顶部，另一侧接避空带，没有新的起立壁。
        if len(roots) < cfg["min_rising_walls"]:
            return False
        perimeter = sum(self.m.edge(floor, n).length for n in adjacent)
        contact = sum(self.m.edge(floor, n).length for n in contacts)
        return contact >= cfg["min_return_ratio"] * max(perimeter, self.tol)

    def supports(self, seed):
        """逐级从已验证的底面和壁根搜索，不以首级底面的邻域截断更高的台阶。"""
        floors = {seed}
        queue = [seed]
        for a in queue:
            rising, _ = self.links(a)
            if not rising or not len(self.f[a].tris):
                continue
            base = self.f[a]
            near = set(self.m.neighbors(a))
            for wall in rising:
                for n in self.m.neighbors(wall):
                    if self.flat(n):
                        near.add(n)
                    elif (n not in self.labels and not self.f[n].outer_wall and self.is_strip(n)
                          and self.f[n].zmax - self.f[n].zmin <= self.band):
                        near.update(self.m.neighbors(n))
            reach = max(2 * self.band, self.p["levels"]["max_step_gap_ratio"]
                        * seat_width(self.f, {a}, self.tol))
            for n in sorted(near - floors):
                if n in self.labels or not self.flat(n) or n in self.fixing(a):
                    continue
                f = self.f[n]
                if f.zmin < base.zmin - self.tol or not len(f.tris):
                    continue
                if f.area > min(max(base.area, self.f[seed].area) * self.p["max_step_ratio"],
                                self.m.total_area * self.p["max_floor_area_ratio"]):
                    continue
                gap = np.maximum(f.bbox_min[:2] - base.bbox_max[:2], base.bbox_min[:2] - f.bbox_max[:2])
                if max(gap) > reach:
                    continue
                up, down = self.links(n)
                if abs(f.zmin - base.zmin) <= self.tol:
                    if not self._shared_base(a, n, rising, up):
                        continue
                elif not self._step_support(n, rising, up, down):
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
        seals = [groove for a in sorted(floors) for groove in self.seals[a]]
        seal_faces = {i for groove in seals for i in groove["faces"]}
        seal_lands = {i for groove in seals for i in groove["land_faces"]}
        # 先冻结安装轮廓。胶圈和孔口平台不提供扩散支撑，也不能把中心孔带进来。
        hole_rims = {n for i in seal_lands for n in self.m.neighbors(i)} - seal_faces - seal_lands
        blocked = (set(holes) | {i for _, op in mouths for i in op.faces}
                   | seal_faces | seal_lands | hole_rims)
        if seed not in floors or not self.links(seed)[0]:
            raise ValueError("未找到与底面相连的安装侧壁")
        plan = {i: "INSERT_FLOOR" if self.f[i].zmin <= f.zmin + self.tol
                else "INSERT_STEP" for i in floors}
        # 每级独立保留投影及起算高度。跨层壁可以由不同支撑面分段承托。
        levels = sorted({round(self.f[i].zmin, 6) for i in floors})
        profiles = []
        for z in levels:
            strips = [shapely.polygons(self.f[i].tris[:, :, :2]) for i in floors
                      if abs(self.f[i].zmin - z) <= self.tol and len(self.f[i].tris)]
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

        def covered(points, slope):
            accepted = np.zeros(len(points), dtype=bool)
            for z, poly in profiles:
                mask = ~accepted & (points[:, 2] >= z - self.band)
                if not np.any(mask):
                    continue
                section = points[mask]
                drift = np.maximum(section[:, 2] - z, 0) * slope
                accepted[mask] = shapely.distance(poly, shapely.points(section[:, :2])) <= drift + self.tol
            return accepted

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
            face = self.f[i]
            slope = tan
            if abs(face.nz) > self.sine and self.wall(i, extended=True):
                # 斜壁只按实测坡度外放，不放宽所有邻面的容差。
                slope = math.tan(math.asin(min(1., abs(face.nz))))
            if np.all(covered(pts, slope)):
                return True
            # 长壁上端或一端常超出底面。必须有长壁根与安装座直接相接，
            # 且大部分实际表面积在本座轮廓内，不能从普通相切链借到该豁免。
            if (not contact or not len(face.tris) or face.zmin < f.zmin - self.tol
                    or not self.wall(i, extended=True)):
                return False
            cfg = self.p["levels"]
            span = float(np.linalg.norm(np.ptp(pts[:, :2], axis=0)))
            length = sum(self.m.edge(i, j).length for j in contact)
            if length < max(span, self.tol) * cfg["min_root_span"]:
                return False
            a, b, c = face.tris.transpose(1, 0, 2)
            area = np.linalg.norm(np.cross(b-a, c-a), axis=1)
            total = float(area.sum())
            inside_area = area[covered((a+b+c) / 3, slope)].sum()
            return total > 0 and inside_area >= total * cfg["min_wall_overlap"]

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
                        if (self.m.edge(a, n).etype == "tangent"
                                and self.m.edge(n, i).etype == "tangent" and inside(n)):
                            plan[n] = "INSERT_TRANSITION"
        # 轮廓已由底面和台阶固定。侧壁分片只沿相切边续接，不受底部过渡高度限制。
        max_local_nz = math.sin(math.radians(self.p["wall_continuation_max_deg"]))
        queue = list(walls)
        for i in queue:
            for n in self.m.neighbors(i):
                if n in walls or n in blocked or n in exits or not self.wall(n, extended=True):
                    continue
                if self.m.edge(i, n).etype != "tangent":
                    continue
                # 圆角转向顶面时，平均法向仍可能像立壁。高处接片须检查局部法向，
                # 翻向顶部的面只可在两壁之间收尾，不能继续带动扩散。
                face = self.f[n]
                if (min(abs(face.zmin - z) for z in levels) > self.band
                        and (not len(face.sample_normals)
                             or np.max(np.abs(face.sample_normals[:, 2])) > max_local_nz)):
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
            # 外侧修边不能因碰到两张主体面被补回。台阶内侧的斜接片须回到已收下层壁。
            below = {j for j in self.m.neighbors(n) if j in floors
                     and a.zmax <= self.f[j].zmin + self.tol and self.m.edge(n, j).etype != "tangent"}
            if below and not any(plan[j] == "INSERT_STEP" and
                                 any(w in walls and n in via for w, via in self.links(j)[1].items())
                                 for j in below):
                continue
            # 外槽可与两片安装壁相交。若只以非相切边碰壁、相切延伸均在轮廓外，
            # 又未接到底面或台阶，不能仅凭接触数当成座内过渡。
            contacts = set(self.m.neighbors(n)) & core
            tangent = {j for j in self.m.neighbors(n) if self.m.edge(n, j).etype == "tangent"}
            if contacts and contacts <= walls and tangent and tangent.isdisjoint(core):
                continue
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
                    and (len(contacts) >= 2
                         or len(self.m.neighbors(n)) == 1)):
                plan[n] = "INSERT_TRANSITION"
        # 角部有时被 STEP 裁为端片。只补与新接片相邻且所有邻面均已在座内的面。
        joined = set(plan)
        for i in joined - core:
            for n in self.m.neighbors(i):
                a = self.f[n]
                if (n not in plan and n not in self.labels and n not in exits and n not in blocked
                        and set(self.m.neighbors(n)) <= joined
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
        # 只从已收支撑面进入各自的密封槽。允许经过分片槽壁到达平台，不穿越已有标注。
        seal_owner = {}
        for index, groove in enumerate(seals):
            floor = groove["floor"]
            if floor not in connected:
                continue
            members = set(groove["faces"]) | set(groove["land_faces"])
            pending = [floor]
            for i in pending:
                for n in self.m.neighbors(i):
                    if n not in members or n in plan or n in self.labels:
                        continue
                    plan[n] = "INSERT_SEAL_LAND" if n in seal_lands else "INSERT_SEAL_GROOVE"
                    seal_owner[n] = index
                    pending.append(n)
        if len(plan) > self.p["max_faces"]:
            raise ValueError("含胶圈槽的安装区域过大，请核查外部边界")
        return {"insert_plan": plan, "floor": seed, "fixing": {**holes, **side},
                "opening_evidence": mouths,
                "seal_grooves": seals, "seal_faces": seal_faces, "seal_owner": seal_owner,
                "outlets": {i: self.outlets[i] for i in holes if i in self.outlets},
                "insert_frame": self.frame,
                "fixing_groups": {k: v for k, v in self.fixing_groups.items() if k in holes},
                "side_fixing": side, "exits": exits, "floor_width": width,
                "blocked": frozenset(self.labels),
                "chamfers": sorted(i for i in plan if plan[i] == "INSERT_TRANSITION"
                                   and _slide_chamfer(self.m, i, self.params))}


def describe(m, ctx, faces, params):
    """重新按当前选面计量，避免手工移除的墙和底面继续贡献证据。"""
    if "through" in ctx:
        return describe_through(m, ctx, faces, params)
    if "boundary" in ctx:
        from .insert_geometry import combined_attributes
        return combined_attributes(m, ctx, faces, params)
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
    # 密封证据按支撑面计一次，实际选入的槽面、平台按当前选面分别统计。
    seals = [s for s in ctx.get("seal_grooves", ()) if s["floor"] in floors + steps]
    members.update(ctx.get("seal_faces", ()))
    inner_edges = {k for _, op in mouths for k in op.free_edges}
    bottom_count = len(holes) + len(mouths)
    borders = [(a, n) for a in floors for n in m.neighbors(a)
               if n not in floors and n not in holes and n not in members]
    perimeter = sum(m.edge(a, n).length for a, n in borders)
    supported = sum(m.edge(a, n).length for a, n in borders if n in keep)
    # 拓扑上共边、但邻接表中缺少连接的面可能是被裁掉的边界关系；
    # 它既不是已验证开口也不是支撑，仍计入边界分母，避免覆盖率虚高。
    disconnected = 0.0
    for a in floors:
        for k in m.face_boundary_edges.get(a, ()):
            if k in inner_edges:
                continue
            te = m.topology_edges.get(k)
            if te is None or len(te.faces) != 2:
                continue
            other = te.faces[0] if te.faces[1] == a else te.faces[1]
            if other in floors or other in holes or other in members:
                continue
            if other not in m.neighbors(a):
                disconnected += float(te.length)
    coverage = supported / (perimeter + disconnected) if (perimeter + disconnected) else 0.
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
    tiger = dict(opposed=opposed, taper=taper, rim=rim, outer=outer)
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
    denominator = perimeter + bare + disconnected
    effective = ((supported + open_length) / denominator
                 if exits and denominator else coverage)
    main = wall_metrics(m, walls, seed, width, params)
    support_metrics = wall_support(m, walls, ctx["floor"], width, params)
    insertion = insertability(m, walls, ctx["floor"], width, params)
    support_cfg = p["side_support"]
    support_ok = bool(
        (ring or support_metrics["wall_count"] >= support_cfg["min_effective_walls"])
        and (ring or support_metrics["direction_dispersion"] >= support_cfg["min_direction_dispersion"])
        and (ring or support_metrics["height_ratio"] >= support_cfg["min_height_ratio"]))
    signals = retention(m, ctx, params, floors, main, bottom, mouths, seals,
                        enclosed or bool(directions and main), opposed or ring)
    fixing = signals["mounting_hole"]
    repeated = signals["repeated_fixing"]
    vertical = signals["vertical_support"] or (ring and all(
        len(m.faces[i].sample_normals) and np.max(np.abs(m.faces[i].sample_normals[:, 2]))
        <= math.sin(math.radians(p["retention"]["vertical_tol_deg"])) for i in walls))
    heights = {str(i): round(h, 3) for _, i, h, _ in main}
    depth_ratio = min((h for _, _, h, _ in main), default=0.) / width
    height_balance = min(heights.values()) / max(heights.values()) if heights and max(heights.values()) else 0.
    seat_type = "封闭式"
    slide_score, slide_evidence = 0, {}
    if directions:
        corner = len(directions) == 2 and directions[0][0] != directions[1][0]
        seat_type = "转角开放式" if corner else "单侧开放式" if len(directions) == 1 else "开口待复核"
        if len(directions) == 1:
            # 相向导壁、稳定截面和连续滑动空间仍用于行位槽竞争评分；
            # 它们不再作为镶件位有效性的硬条件。
            slide_score, slide_evidence = slide_competition(m, ctx, main, directions[0], params)
        valid = bool(support_ok and effective >= p["min_boundary_coverage"])
        evidence = dict(support=support_ok, fixing=fixing, side_fixing=bool(side),
                        repeated_fixing=repeated,
                        height=min(1., depth_ratio / cfg["full_depth_ratio"]) * height_balance,
                        vertical=vertical, steps=bool(steps), boundary=effective,
                        insertion=insertion["score"])
        weights = cfg["corner_weights" if corner else "side_weights"]
        # 开口和高度只能佐证，不能独自把退让台或运动槽判成安装空间。
        mounting = bool(fixing or seals or steps or side)
    else:
        valid = bool(support_ok and enclosed and coverage >= p["min_boundary_coverage"])
        evidence = dict(support=support_ok, opposed=opposed or ring, fixing=fixing,
                        steps=bool(steps), repeated_fixing=repeated, vertical=vertical,
                        insertion=insertion["score"])
        weights = p["weights"]
        mounting = bool(fixing or seals or steps or side)
    bonus = p["retention"]["seal_bonus"] if seals else 0
    score = round(min(100., sum(weights[k] * float(v) for k, v in evidence.items()) + bonus), 1)
    evidence["seal"] = bool(seals)
    pusher = signals["pusher_score"]
    pusher_conflict = bool(signals["pusher_evidence"]["center_through"]
                           and score - pusher < p["review_margin"])
    # 受裁口影响，滑动检查可能单独失败。导向壁、连续截面和导向台阶同时成立时仍需复核。
    slide_conflict = bool(slide_evidence.get("section") and
                          (slide_evidence.get("sliding") or slide_evidence.get("guide_step")))
    auto = bool(floors and valid and mounting and not slide_conflict and score >= p["auto_score"]
                and score - max(rival, slide_score, pusher) >= p["review_margin"])
    return dict(floor_faces=floors, wall_faces=walls, wall_count=len(walls),
                mounting_supported=mounting,
                mounting_diameters=sorted([ctx["fixing"][i] for i in bottom]
                                          + [op.diameter for _, op in mouths if op.kind != "step"]),
                **signals, pusher_conflict=pusher_conflict, seal_bonus=bonus,
                seal_faces=role("INSERT_SEAL_GROOVE"), seal_land_faces=role("INSERT_SEAL_LAND"),
                candidate_role=("疑似推块" if pusher_conflict and pusher > score
                                else "固定与顶出待复核" if pusher_conflict
                                else "固定镶件" if auto else "待复核"),
                installation_axis=list(frame[1]) if frame else [0., 0., 1.],
                insertion_axis=list(frame[1]) if frame else [0., 0., 1.],
                insertion_feasible=insertion["feasible"],
                insertion_score=insertion["score"],
                insertion_containment=insertion["containment"],
                insertion_measured_walls=insertion["measured_walls"],
                insertion_undercut_faces=insertion["undercut_faces"],
                insertion_expansion_faces=insertion["expansion_faces"],
                insertion_inward_ratio=insertion["inward_ratio"],
                insertion_outward_ratio=insertion["outward_ratio"],
                insertion_sections=insertion["sections"],
                insertion_special=None,
                support_wall_count=support_metrics["wall_count"],
                support_direction_dispersion=support_metrics["direction_dispersion"],
                support_height_ratio=support_metrics["height_ratio"],
                inclination_deg=round(inclination(frame[1]), 3) if frame else 0.,
                fixing_groups={str(i): groups[i] for i in bottom if i in groups},
                floor_fixing_count=bottom_count,
                opening_evidence=[dict(floor=a, diameter=op.diameter, rim_faces=list(op.faces),
                                       kind=op.kind) for a, op in mouths],
                seat_type=seat_type, seat_supported=valid, exit_faces=sorted(exits),
                open_directions=directions, effective_coverage=round(effective, 4),
                floor_width=round(width, 4),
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


def apply_insert_reference(ref, attrs, params):
    """手选底面可以佐证同类安装位。只补结构分，不替代安装、围壁或运动检查。"""
    p = params["features"]["镶件位"]
    cfg = p["retention"]
    if (not ref or ref.get("through_seat") or attrs.get("through_seat")
            or "insert_evidence" not in ref or "insert_evidence" not in attrs):
        return
    match = similarity(ref, attrs, cfg)
    attrs["reference_similarity"] = match
    if (attrs.get("reference_bonus") or attrs["confidence"] == "high"
            or match < cfg["reference_min_similarity"] or ref["seat_type"] != attrs["seat_type"]):
        return
    for item in (ref, attrs):
        if (not item["seat_supported"] or not item["mounting_supported"]
                or item["slide_conflict"] or item["pusher_conflict"]
                or item["pusher_evidence"]["center_through"]
                or item["insert_score"] <= max(item["tiger_score"], item["slide_score"], item["pusher_score"])):
            return
    if (ref["main_wall_count"] != attrs["main_wall_count"]
            or ref["seal_count"] != attrs["seal_count"]
            or ref["pusher_evidence"]["draft"] != attrs["pusher_evidence"]["draft"]
            or ref["vertical_support"] != attrs["vertical_support"]):
        return
    source, target = ref["mounting_diameters"], attrs["mounting_diameters"]
    if (not source or len(source) != len(target)
            or any(min(a, b) < cfg["reference_diameter_ratio"] * max(a, b)
                   for a, b in zip(source, target))):
        return
    score = attrs["insert_score"]
    boosted = min(100., score + cfg["reference_bonus"])
    rival = max(attrs["tiger_score"], attrs["slide_score"], attrs["pusher_score"])
    attrs.update(base_insert_score=score, reference_bonus=boosted-score, insert_score=boosted)
    if boosted >= p["auto_score"] and boosted - rival >= p["review_margin"]:
        attrs.update(confidence="high", candidate_role="手选同类镶件")


def _rank_seeds(m, seed, params, labels):
    search = SeatSearch(m, params, labels or {})
    if seed is not None and (seed not in m.faces or seed in search.labels):
        raise ValueError("请点未标注的安装底面、挂台台肩或贯穿安装位侧壁")
    through = through_plans(m, params)
    occupied = {i for ctx in through for i in ctx["insert_plan"]}
    if seed in occupied and not any(seed in ctx["insert_plan"] and available(ctx, search.labels)
                                   for ctx in through):
        raise ValueError("该贯穿安装位包含已标注的面，请先复核归属")
    first = search.for_seed(seed) if seed is not None and seed not in occupied else search
    tilt = inclination(first.frame[1]) if first.frame else None
    high, pending = [], []
    claimed = set()
    # 先查有安装标记的底面。同一台阶座只保留一个起点。
    pool = [i for i, f in m.faces.items() if i != seed and i not in search.labels and i not in occupied
            and search.p["min_seed_area"] <= f.area <= m.total_area * search.p["max_floor_area_ratio"]
            and search.flat(i) == (tilt is None)]
    if tilt is None:
        pool.sort(key=lambda i: (not search.has_fixing(i), m.faces[i].zmin, -m.faces[i].area, i))
    else:
        pool.sort(key=lambda i: (i not in search.indexed_openings(), -m.faces[i].area, i))
    reference = None
    # 贯穿挂台作参考时仍保留独立的有底安装位。相似度只用于手选加分。
    for i in ([seed] if seed is not None and seed not in occupied else []) + pool:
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
        if not occupied.isdisjoint(plan):
            if i == seed:
                raise ValueError("安装轮廓与贯穿挂台重叠，请点选台肩或主体侧壁")
            continue
        attrs = describe(m, ctx, plan, params)
        item = dict(face=i, score=attrs["insert_score"], feature=attrs)
        if i == seed:
            reference = item
        elif attrs["seat_supported"]:
            if reference is not None:
                apply_insert_reference(reference["feature"], attrs, params)
                item["similarity"] = attrs["reference_similarity"]
                item["score"] = attrs["insert_score"]
            if attrs["confidence"] != "high":
                pending.append(item)
                continue
            high.append(item)
        elif attrs["seal_count"] and attrs["open_directions"] and attrs["main_wall_count"]:
            # 异形开口可带静密封，但未证明安装支撑时只能提示，不占用其他种子的面。
            item["review_reason"] = "有端面胶圈槽，开口方向的支撑或围壁覆盖不足，请单独复核"
            pending.append(item)
            continue
        else:
            continue
        claimed.update(plan)
    if tilt is None:
        for raw in sorted(through, key=lambda c: seed not in c["insert_plan"]):
            ctx = available(raw, search.labels)
            if ctx is None or not claimed.isdisjoint(ctx["insert_plan"]):
                continue
            manual = seed in ctx["insert_plan"]
            attrs = describe_through(m, ctx, ctx["insert_plan"], params)
            item = dict(face=seed if manual else ctx["through"]["seed"],
                        score=attrs["insert_score"], feature=attrs)
            if manual:
                reference = item
            elif attrs["confidence"] == "high" or attrs["insert_score"] >= search.p["through_seat"]["review_score"]:
                if reference and reference["feature"].get("through_seat"):
                    item["similarity"] = similarity(reference["feature"], attrs)
                if attrs["confidence"] == "high":
                    high.append(item)
                else:
                    pending.append(item)
            claimed.update(ctx["insert_plan"])
    high.sort(key=lambda x: (-x["score"], x["face"]))
    pending = [x for x in pending if x["feature"].get("through_seat") or x["face"] not in claimed]
    return reference, high, pending


def find_insert_seeds(m, seed, params, labels=None):
    """安装评分决定默认勾选，壁根与过渡边界决定同一组的实际选面。"""
    from .insert_geometry import InsertPlanner
    labels = labels or {}
    if seed is not None and (seed not in m.faces or seed in labels):
        raise ValueError("请点未标注的安装底面、挂台台肩或通镶侧壁")
    planner = InsertPlanner(m, params, labels)
    chosen = planner.plan(seed) if seed is not None else None
    # 几何支撑有效但原底面建座失败时，仍保留手选组和独立高置信组。
    ref_seed = chosen["floor"] if chosen else seed
    if chosen and "boundary" in chosen and not chosen["installation"]:
        ref_seed = None
    reference, high, pending = _rank_seeds(m, ref_seed, params, labels)
    if chosen:
        attrs = describe(m, chosen, chosen["insert_plan"], params)
        reference = dict(face=seed, feature=attrs, score=attrs["insert_score"])

    # 斜底仍按倾角查同类。全模列表同时保留水平底和贯穿挂台的独立证据。
    independent = []
    if ref_seed is not None and reference and reference["feature"].get("inclination_deg"):
        _, independent, horizontal = _rank_seeds(m, None, params, labels)
        pending.extend(horizontal)
    groups, reviews, taken = [], [], set()
    by_face = {v["face"]: v for v in pending}
    search = planner.search

    def offer(i, source, item=None):
        if i in taken or i in labels:
            return False
        ctx = planner.plan(i)
        if ctx is None:
            if item and item["feature"].get("through_seat"):
                raw = next(t for t in through_plans(m, params) if i in t["insert_plan"])
                ctx = available(raw, labels)
            else:
                try:
                    ctx = search.for_seed(i).build(i)
                except ValueError:
                    return False
        if not ctx or not taken.isdisjoint(ctx["insert_plan"]):
            return False
        plan = ctx["insert_plan"]
        attrs = describe(m, ctx, plan, params)
        if source == "high" and reference and seed is not None:
            apply_insert_reference(reference["feature"], attrs, params)
        if source == "high" and attrs["confidence"] != "high":
            source = "review"
        support = attrs.get("reference_floors") or attrs.get("floor_faces") or [i]
        reason = attrs.get("review_reason") or (item or {}).get("review_reason", "")
        if source == "review" and not reason and i in planner.index:
            reason = planner.index[i]["review_reason"]
        if source == "review" and not reason:
            reason = "请复核固定条件和分型、虎口边界"
        groups.append(dict(start_seed=i, seed_faces=support, faces=sorted(plan),
                           source=source, checked=source != "review", review_reason=reason,
                           score=attrs.get("insert_score"), seat_type=attrs.get("seat_type"),
                           confirmed_faces=attrs.get("confirmed_faces", [])))
        taken.update(plan)
        if item is not None:
            item.update(feature=attrs, score=attrs["insert_score"])
        if source == "review":
            reviews.append(dict(face=i, feature=attrs, score=attrs["insert_score"], review_reason=reason))
        return source != "review"

    if reference:
        offer(seed, "manual", reference)
    high = [item for item in high if offer(item["face"], "high", item)]
    for item in independent:
        offer(item["face"], "high", item)
    for item in pending:
        attrs = item["feature"]
        if attrs.get("through_seat") or attrs.get("seal_count"):
            offer(item["face"], "review", item)
    for group in planner.regions:
        i = group["start_seed"]
        if planner.plan(i):
            offer(i, "review", by_face.get(i))
    # 有手选参考时，旧接口 candidates 表示同类起点。全模 groups 仍保留其他独立高置信座。
    if seed is not None and reference:
        high = [item for item in high if item["feature"]["seat_type"] == reference["feature"]["seat_type"]]
    if reference is None and high:
        reference = high.pop(0)
    if not groups:
        raise ValueError("没有高置信镶件位或可复核的安装区域，请手动点选安装面")
    return dict(reference=reference, candidates=high, pending=reviews, groups=groups,
                faces=sorted(taken), group_count=len(groups), errors=planner.errors,
                counts={"candidates": len(high), "review": len(reviews),
                        "checked": len(groups) - len(reviews)})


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
