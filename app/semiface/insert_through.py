"""从模仁背面内环验证带直角挂台的贯穿安装位。"""
from collections import deque
import math

import numpy as np
import shapely

from .insert_frame import local_model
from .slide_groove import _slide_chamfer, points_of, unit


def _slice(faces, ids, z, tol):
    """沿安装轴截取网格。只接受一个闭合轮廓，不用凸包跨过开口。"""
    segments = []
    walls = set()
    for i in ids:
        tri = faces[i].tris
        if not len(tri):
            continue
        above = tri[:, :, 2] > z
        rows, cols = np.nonzero(above != np.roll(above, -1, axis=1))
        if not len(rows):
            continue
        a, b = tri[rows, cols], tri[rows, (cols + 1) % 3]
        t = (z - a[:, 2]) / (b[:, 2] - a[:, 2])
        xy = a[:, :2] + t[:, None] * (b - a)[:, :2]
        segments.append(xy.reshape(-1, 2, 2))
        walls.add(i)
    if not segments:
        return None
    lines = shapely.linestrings(np.concatenate(segments))
    merged = shapely.union_all(lines, grid_size=tol)
    rings = shapely.get_parts(shapely.polygonize(shapely.get_parts(merged)))
    if len(rings) != 1 or len(rings[0].interiors) or rings[0].area <= tol**2:
        return None
    return rings[0], walls


def _clear_fraction(faces, profile, z, tol):
    """投影正面一侧的实体表面，识别盲底、孔底小通孔和中途阻挡。"""
    x0, y0, x1, y1 = profile.bounds
    blocked = []
    for f in faces:
        if not len(f.tris):
            continue
        tris = f.tris
        hit = ((tris[:, :, 2].max(axis=1) > z + tol)
               & (tris[:, :, 0].max(axis=1) >= x0) & (tris[:, :, 0].min(axis=1) <= x1)
               & (tris[:, :, 1].max(axis=1) >= y0) & (tris[:, :, 1].min(axis=1) <= y1))
        if hit.any():
            polygons = shapely.polygons(tris[hit, :, :2])
            blocked.extend(polygons[shapely.area(polygons) > 0])
    if not blocked:
        return 1.
    cover = shapely.union_all(blocked, grid_size=tol)
    return max(0., 1. - profile.intersection(cover).area / profile.area)


def _reachable(m, start, allowed):
    queue = deque([start])
    visited = {start}
    while queue:
        for n in m.neighbors(queue.popleft()):
            if n in allowed and n not in visited:
                visited.add(n)
                queue.append(n)
    return visited


class ThroughSearch:
    def __init__(self, model, params):
        self.axis = unit(params["pull_direction"])
        self.m = model
        if not np.array_equal(self.axis, [0., 0., 1.]):
            self.m = local_model(model, next(iter(model.faces)), self.axis, params)
        self.f = self.m.faces
        self.params = params
        self.p = params["features"]["镶件位"]
        self.cfg = self.p["through_seat"]
        self.tol = params["geometry"]["shell_distance_tol"]
        self.wall_sine = math.sin(math.radians(self.p["wall_draft_deg"]))
        self.ids = list(self.f)
        self.low = np.asarray([self.f[i].bbox_min for i in self.ids])
        self.high = np.asarray([self.f[i].bbox_max for i in self.ids])
        self.back = float(self.low[:, 2].min())
        self.height = float(self.high[:, 2].max()) - self.back

    def _wall(self, i):
        f = self.f[i]
        return (f.zmax - f.zmin > self.tol and len(f.sample_normals) > 0
                and np.max(np.abs(f.sample_normals[:, 2])) <= self.wall_sine)

    def _region(self, opening, z):
        # 从背面内环出发，限制在该入口沿安装轴投影的范围内。
        roots = opening.wall_faces
        rim = []
        for i in roots:
            pts = points_of(self.f[i])
            if len(pts):
                rim.extend(pts[pts[:, 2] <= z + self.tol, :2])
        if not rim:
            return set()
        lo = np.min(rim, axis=0) - self.tol
        hi = np.max(rim, axis=0) + self.tol
        queue = deque(sorted(roots))
        seen = set(opening.support_faces)
        region = set()
        while queue:
            i = queue.popleft()
            if i in seen:
                continue
            seen.add(i)
            f = self.f[i]
            if (f.outer_wall or not len(f.tris) or f.zmax <= z + self.tol
                    or np.any(f.bbox_min[:2] < lo) or np.any(f.bbox_max[:2] > hi)):
                continue
            if not self._wall(i) and f.zmax - f.zmin > self.p["bridge_width"]:
                continue
            region.add(i)
            if len(region) > self.p["max_faces"]:
                return set()
            queue.extend(self.m.neighbors(i))
        return region if roots <= region else set()

    def _at_level(self, opening, region, ledges, z, back):
        walls = {i for i in region if self._wall(i)}
        lower = [self.f[i] for i in walls if self.f[i].zmin < z - self.tol]
        upper = [self.f[i] for i in walls if self.f[i].zmax > z + self.tol]
        if not lower or not upper:
            return
        # 取台肩上下两个直壁带内的截面，避开入口倒角和肩部小圆角。
        lo = max(min(f.zmax, z) for f in lower)
        hi = min(max(f.zmin, z) for f in upper)
        z0 = (max(f.zmin for f in lower if f.zmax >= lo - self.tol) + lo) / 2
        z1 = (hi + min(f.zmax for f in upper if f.zmin <= hi + self.tol)) / 2
        wide = _slice(self.f, region, z0, self.tol)
        narrow = _slice(self.f, region, z1, self.tol)
        if not wide or not narrow:
            return
        outer, rear_ids = wide
        inner, body_ids = narrow
        if not (rear_ids & walls and body_ids & walls):
            return
        eps = self.tol + self.params["geometry"]["mesh_deflection"]
        if not outer.buffer(eps).covers(inner):
            return
        shoulder = shapely.union_all(np.concatenate([
            shapely.polygons(self.f[i].tris[:, :, :2]) for i in ledges]), grid_size=self.tol)
        difference = outer.difference(inner)
        if (outer.area - inner.area < inner.area * self.cfg["min_expansion"]
                or shoulder.area <= self.tol**2):
            return
        contact = shoulder.intersection(difference).area / max(shoulder.area, difference.area)
        if contact < self.cfg["min_contact"]:
            return
        # 直通的配合壁可能同时跨过两个截面，单边挂台必须保留这类壁。
        rect = shapely.minimum_rotated_rectangle(inner)
        lengths = np.linalg.norm(np.diff(rect.exterior.coords, axis=0), axis=1)
        width, length = float(min(lengths)), float(max(lengths))
        if width <= self.tol:
            return
        allowed = set(ledges)
        for i in region - ledges:
            f = self.f[i]
            if f.zmax - f.zmin <= self.tol:
                continue
            if i not in rear_ids and i not in body_ids:
                # 不沿相交孔壁、旁支或外部平台扩展。
                boundary = inner.boundary if f.zmin > z else outer.boundary
                band = eps if i in walls else self.p["bridge_width"]
                if not boundary.buffer(band).covers(shapely.multipoints(points_of(f)[:, :2])):
                    continue
            allowed.add(i)
        seed = min(ledges, key=lambda i: (-self.f[i].area, i))
        keep = _reachable(self.m, seed, allowed)
        if not (ledges | opening.wall_faces | rear_ids | body_ids) <= keep:
            return
        depth = max(self.f[i].zmax for i in keep & walls) - z
        if depth <= self.tol or not any(
                self.f[i].zmax > z1 and any(n not in keep for n in self.m.neighbors(i))
                for i in keep):
            return
        x0, y0, x1, y1 = inner.bounds
        above = ((self.high[:, 2] > z1 + self.tol)
                 & (self.high[:, 0] >= x0) & (self.low[:, 0] <= x1)
                 & (self.high[:, 1] >= y0) & (self.low[:, 1] <= y1))
        clear = _clear_fraction((self.f[self.ids[k]] for k in np.flatnonzero(above)),
                                inner, z1, self.tol)
        if clear < self.cfg["min_clear"]:
            return
        plan = {}
        for i in keep:
            if i in ledges:
                plan[i] = "INSERT_SHOULDER"
            elif i in walls:
                plan[i] = "INSERT_REAR_WALL" if self.f[i].zmax <= z + self.tol else "INSERT_WALL"
            else:
                plan[i] = "INSERT_TRANSITION"
        # 圆形台阶通孔与沉头孔可能完全同形，不自动判定安装用途。
        circular = 4 * math.pi * inner.area / inner.length**2 >= self.p["min_roundness"]
        return dict(insert_plan=plan, fixing={}, chamfers=sorted(
            i for i in keep if plan[i] == "INSERT_TRANSITION"
            and _slide_chamfer(self.m, i, self.params)),
            through=dict(seed=seed, rear_ids=sorted(rear_ids), body_ids=sorted(body_ids),
                         ledges=sorted(ledges), width=width, length=length, depth=depth,
                         rear_depth=z-back, contact=contact, clear=clear, circular=circular,
                         installation_axis=self.axis.tolist()))

    def scan(self):
        for op in self.m.hole_openings:
            if not op.wall_faces or not op.support_faces:
                continue
            supports = [self.f[i] for i in op.support_faces]
            z = min(f.zmin for f in supports)
            if (z > self.back + self.height * self.cfg["rear_band"] + self.tol
                    or max(f.zmax for f in supports) > z + self.tol):
                continue
            region = self._region(op, z)
            flats = {i for i in region if self.f[i].zmax - self.f[i].zmin <= self.tol}
            while flats:
                level = self.f[min(flats)].zmin
                ledges = {i for i in flats if abs(self.f[i].zmin - level) <= self.tol}
                flats -= ledges
                try:
                    ctx = self._at_level(op, region, ledges, level, z)
                except shapely.errors.GEOSException:
                    continue
                if ctx:
                    yield ctx
                    break


def through_plans(m, params):
    """缓存纯几何结果。每次预览单独检查最新标注，不缓存会话。"""
    if not getattr(m, "hole_openings", ()) or not m.faces:
        return ()
    key = repr((params["params_version"], params["pull_direction"], params["geometry"],
                params["features"]["镶件位"], params["slope"]["chamfer_max_width"]))
    cached = getattr(m, "_through_seats", None)
    if cached is None or cached[0] != key:
        cached = (key, tuple(ThroughSearch(m, params).scan()))
        m._through_seats = cached
    return cached[1]


def available(ctx, labels):
    if not labels.keys().isdisjoint(ctx["insert_plan"]):
        return None
    return {**ctx, "glue": frozenset(i for i, name in labels.items() if name in ("胶位面", "胶位"))}


def describe_through(m, ctx, faces, params):
    p = params["features"]["镶件位"]["through_seat"]
    t, plan = ctx["through"], ctx["insert_plan"]
    keep = set(faces).intersection(plan)
    shoulders = sorted(keep.intersection(t["ledges"]))
    walls = sorted(i for i in keep if plan[i] in ("INSERT_WALL", "INSERT_REAR_WALL"))
    chamfers = sorted(keep.intersection(ctx["chamfers"]))
    front = sorted(keep.intersection(t["body_ids"]))
    rear = sorted(keep.intersection(t["rear_ids"]))
    connected = _reachable(m, shoulders[0], keep) if shoulders else set()
    valid = bool(shoulders and set(t["rear_ids"] + t["body_ids"]) <= connected
                 and connected == keep and len(shoulders) == len(t["ledges"]))
    glue = any(n in ctx["glue"] for i in keep for n in m.neighbors(i))
    slender = t["width"] / t["length"] < p["min_width_ratio"]
    deep = t["depth"] / t["width"] >= p["min_body_depth"]
    evidence = dict(through=valid, shoulder=bool(shoulders), expansion=valid,
                    walls=bool(valid and deep), glue=glue,
                    fit=round(t["contact"], 4) if valid else 0., width=not slender)
    score = round(sum(p["weights"][k] * value for k, value in evidence.items()), 2)
    auto = valid and deep and not t["circular"] and not slender and score >= p["auto_score"]
    return dict(through_seat=True, seat_type="贯穿挂台", seat_supported=valid,
                shoulder_faces=shoulders, rear_wall_faces=rear, body_section_faces=front,
                installation_axis=t["installation_axis"], circular_bore=t["circular"],
                shoulder_coverage=round(t["contact"], 4), clear_fraction=round(t["clear"], 4),
                body_width=round(t["width"], 3), rear_depth=round(t["rear_depth"], 3),
                depth=round(t["depth"], 3), depth_ratio=t["depth"] / t["width"],
                floor_aspect=t["length"] / t["width"], main_wall_count=len(front),
                floor_faces=[], step_faces=shoulders, wall_faces=walls, wall_count=len(walls),
                fixing_faces=[], fixing_diameters=[], floor_fixing_faces=[], side_fixing_faces=[],
                chamfer_faces=chamfers, insert_body_faces=sorted(keep - set(chamfers)),
                confidence="high" if auto else "review", suggested_type="镶件位",
                insert_score=score, insert_evidence=evidence, is_pit=False,
                insertion_axis=t["installation_axis"], insertion_feasible=True,
                insertion_score=1.0, insertion_containment=1.0,
                insertion_measured_walls=len(body_ids) + len(rear_ids),
                insertion_undercut_faces=[], insertion_expansion_faces=[],
                insertion_inward_ratio=0.0, insertion_outward_ratio=0.0,
                insertion_sections=[], insertion_special="贯穿挂台",
                support_wall_count=len(walls),
                support_direction_dispersion=1.0, support_height_ratio=round(
                    t["depth"] / max(t["width"], 1e-9), 4))
