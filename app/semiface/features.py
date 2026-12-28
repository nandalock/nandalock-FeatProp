"""各特征规则包：种子归一化 + 单步动作（吸收 / 穿越 / 拒绝 / 停止）。

每个规则对邻接面返回 ``(mode, reason)``：

- ``in``：计入特征；
- ``pass``：穿越但不计入；
- ``reject``：不纳入、不继续；
- ``stop``：不纳入、不继续，轨迹记为停止。

扩散按规则返回的动作继续。局部几何评分仅用于对应规则，不累计路径代价。
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
from OCP.TopAbs import TopAbs_REVERSED

from .geometry import Model
from .tiger_cap import complete_cap, cap_member, wall_plan
from .engraving import text_clusters
from .grow import grow
from .patches import CONTINUOUS, COPLANAR, WALL_RING
from .runner_groove import (RoundFlow, grow_low_runner_faces, low_runner_limits, lower_runner_seeds,
                            recover_groove, runner_attachments, seed_section)
from .runner_terminal import detect_runner_terminals
from .slide_groove import slide_context, step_allowed

POCKET_TYPES = ("坑位", "镶件位")
SLIDE_TYPE = "行位槽"

# 兼容层保留平面和曲面排气口，避空联动单独使用排气口。孔作为辅助特征。
SLOPE_LAYERS = ("平坦面", "浅滩面", "陡峭面", "垂直面", "倒角")
FEATURE_TYPES = ("孔", "刻字", "坑位", "行位槽", "镶件位", "虎口", "流道", "水口",
                 "胶位面", "碰穿面", "枕位面", "排气口", "平面排气口", "曲面排气口", "避空面", "配合位", "分型面")
LAYER_NAMES = SLOPE_LAYERS + tuple(x for x in FEATURE_TYPES if x != "孔")
ANNOTATION_ORDER = ("孔", "刻字", "坑位", "行位槽", "镶件位", "虎口", "流道", "胶位面",
                    "水口", "碰穿面", "枕位面", "排气口", "平面排气口", "曲面排气口", "避空面", "配合位", "分型面")


# ------------------------------------------------------------------ 公共判据
def up(f, params) -> bool:
    return f.nz >= params["geometry"]["up_facing_nz"]


def wall_angle_to_horizontal(f) -> float:
    return 90.0 - float(np.mean(f.slope_alpha))


def geometric_normal(m: Model, f) -> np.ndarray:
    """Normal independent of STEP TopoDS face orientation (matches PowerMill view)."""
    normal = np.asarray(f.normal, dtype=float)
    topo = m.topo_faces.get(f.id)
    try:
        if topo is not None and int(topo.Orientation()) == int(TopAbs_REVERSED):
            normal = -normal
    except Exception:
        pass
    return normal


def group_wrap(m: Model, f) -> float:
    if f.stype == "cylinder":
        return max([f.wrap_deg or 0.0] + [s.section_wrap_deg or 0.0 for s in m.shells_for(f.id, CONTINUOUS)])
    if f.stype == "cone":
        group = m.coaxial.get(f.id)
        return max((group_wrap(m, m.faces[n]) for n in m.neighbors(f.id)
                    if group is not None and m.coaxial.get(n) == group and m.faces[n].stype == "cylinder"),
                   default=0.0)
    return 0.0


def planar_start(m, seed, session):
    return m.shell_component(seed, COPLANAR,
                             lambda n: n not in session.labels and not m.faces[n].outer_wall
                             and not m.faces[n].facing_down)


def planar_boundary(m, seed):
    patch = m.shells_for(seed, COPLANAR)
    return patch[0].adjacent_faces if patch else m.neighbors(seed)


def hole_like(m: Model, f, params, max_r: float | None = None) -> bool:
    hp = params["features"]["孔"]
    r_lim = hp["max_radius"] if max_r is None else max_r
    return (f.stype in ("cylinder", "cone") and bool(f.concave) and not f.fillet
            and vertical_axis(f)                      # v0.2：孔沿 Z 轴方向发展
            and f.id in m.coaxial and (f.radius or 0) <= r_lim
            and group_wrap(m, f) >= hp["min_group_wrap_deg"])


def vertical_axis(f) -> bool:
    return f.axis_dir is not None and abs(f.axis_dir[2]) > 0.9


def runner_cylinder(f, params) -> bool:
    rp = params["features"]["流道"]
    return (f.stype == "cylinder" and bool(f.concave)
            and abs(f.axis_dir[2]) <= rp["axis_horizontal_max_nz"]
            and rp["radius_range"][0] <= f.radius <= rp["radius_range"][1]
            and 0 < (f.wrap_deg or 0) <= rp["wrap_range_deg"][1])


def runner_body(f, params) -> bool:
    return (not f.outer_wall and not f.facing_down
            and (runner_cylinder(f, params) or (f.stype == "torus" and bool(f.concave))))


def radial_max(f, axis_loc, axis_dir) -> float:
    pts = f.tris.reshape(-1, 3) if len(f.tris) else f.samples
    rel = pts - axis_loc
    rad = rel - np.outer(rel @ axis_dir, axis_dir)
    return float(np.linalg.norm(rad, axis=1).max())


# ------------------------------------------------------------------ 规则基类
class Rule:
    name = ""

    def __init__(self, params: dict, name: str | None = None):
        self.params = params
        if name:
            self.name = name
        self.P = params["features"][self.name] or {}
        self.passable = set(self.P.get("passable", []))

    def normalize(self, m: Model, seed: int, session) -> tuple[list[int], dict]:
        return [seed], {}

    def step(self, m, frm, to, e, ctx, frm_mode):
        return "reject", "STOP"


# ------------------------------------------------------------------ 孔
class HoleRule(Rule):
    name = "孔"

    def normalize(self, m, seed, session):
        f = m.faces[seed]
        if f.stype == "plane":
            rings = [s for s in m.shells_for(seed, WALL_RING)
                     if s.wall_sense == "inward" and all(m.faces[n].stype == "plane" for n in s.faces)
                     and all(rim.adjacent_faces for rim in s.boundaries)
                     and any(not rim.cap_faces for rim in s.boundaries)]
            if len(rings) == 1:
                ring = rings[0]
                return (list(ring.faces), {"polygonal_ring": ring,
                        "polygonal_bottom": frozenset(f for rim in ring.boundaries for f in rim.cap_faces)})
            cands = [m.faces[n] for n in m.neighbors(seed) if hole_like(m, m.faces[n], self.params)]
            if not cands:
                raise ValueError("种子面附近没有孔壁")
            f = min(cands, key=lambda x: x.radius)
        elif f.stype == "cone":                       # 点到钻尖/倒角 → 取同轴组内最小半径圆柱
            g = m.coaxial.get(f.id)
            cyl = [m.faces[x] for x in m.neighbors(seed)
                   if g is not None and m.coaxial.get(x) == g and m.faces[x].stype == "cylinder"]
            if cyl:
                f = min(cyl, key=lambda x: x.radius)
        if f.stype != "cylinder" or not hole_like(m, f, self.params):
            raise ValueError("种子面不是孔（需为围壁闭合的多边形孔或包角足够的凹圆柱孔）")
        g = m.coaxial[f.id]
        r = f.radius
        tol = self.P["radius_tol"]
        core = m.shell_component(f.id, CONTINUOUS,
                                 lambda x: abs(m.faces[x].radius - r) <= tol and not m.faces[x].fillet)
        ctx = {"group": g, "core_r": r, "axis_dir": f.axis_dir, "axis_loc": f.axis_loc,
               "group_rmax": max(radial_max(m.faces[x], f.axis_loc, f.axis_dir) for x in core)}
        return list(core), ctx

    def step(self, m, frm, to, e, ctx, frm_mode):
        if "polygonal_ring" in ctx:
            if to in ctx["polygonal_bottom"]:
                return "in", "HOLE_BOTTOM"
            return "reject", "POLYGONAL_HOLE_BOUNDARY"
        t = m.faces[to]
        tol = self.P["radius_tol"]
        if m.coaxial.get(to) == ctx["group"]:
            if t.stype == "cylinder":
                if abs(t.radius - ctx["core_r"]) <= tol:
                    return "in", "COAXIAL_GROUP"
                return "reject", "COUNTERBORE"
            if t.stype == "cone":
                if radial_max(t, ctx["axis_loc"], ctx["axis_dir"]) <= ctx["core_r"] + tol:
                    return "in", "DRILL_TIP"
                return "reject", "COUNTERSINK"
        if t.stype == "plane" and abs(float(np.dot(t.normal, ctx["axis_dir"]))) > 0.99:
            rmax = radial_max(t, ctx["axis_loc"], ctx["axis_dir"])
            if rmax <= ctx["core_r"] + tol:
                return "in", "HOLE_BOTTOM"
            if rmax <= ctx["group_rmax"] + tol:
                return "reject", "COUNTERBORE_STEP"
        return "reject", "STOP"


# ------------------------------------------------------------------ 坑位 / 镶件位 / 行位槽
class PocketRule(Rule):
    def normalize(self, m, seed, session):
        cur = m.faces[seed]
        for _ in range(30):                           # 种子归一化：沿凹边/相切边走到底面
            if up(cur, self.params) and not cur.fillet:
                lower = [m.faces[n] for n in m.neighbors(cur.id)
                         if m.edge(cur.id, n).etype == "concave" and up(m.faces[n], self.params)
                         and m.faces[n].zmax < cur.zmin - 1e-3]
                if not lower:
                    break
            nbs = [m.faces[n] for n in m.neighbors(cur.id)
                   if m.edge(cur.id, n).etype in ("concave", "tangent") and not m.faces[n].outer_wall
                   and m.faces[n].centroid[2] <= cur.centroid[2] + 1e-6]
            if not nbs:
                break
            nxt = max(nbs, key=lambda x: (round(x.nz, 3), -x.centroid[2]))
            if nxt.nz <= cur.nz + 1e-6 and nxt.centroid[2] >= cur.centroid[2] - 1e-6:
                break
            cur = nxt
        if not up(cur, self.params):
            raise ValueError("没有找到凹陷特征的底面")
        if m.area_of(cur.id) >= self.params["features"]["虎口"]["large_flat_area_ratio"] * m.total_area:
            raise ValueError("找到的“底面”面积过大，像分型面，不按凹陷特征生长")
        start = planar_start(m, cur.id, session)
        return list(start), {"floor": cur.id, "floor_z": max(m.faces[n].zmax for n in start)}

    def step(self, m, frm, to, e, ctx, frm_mode):
        t, f = m.faces[to], m.faces[frm]
        if t.outer_wall or t.facing_down:
            return "reject", "OUTER"
        if e.etype == "convex":
            return "reject", "CONVEX_RIM"
        floor_level = t.zmax <= ctx["floor_z"] + 1e-3
        if e.etype == "tangent":
            if floor_level and up(t, self.params) and m.same_shell(ctx["floor"], to, COPLANAR):
                return "in", "FLOOR"
            if not up(t, self.params) and m.same_shell(frm, to, WALL_RING):
                return "in", "RING_WALL"
            if t.fillet and t.concave:
                return "in", "FILLET"
            if f.fillet and not up(t, self.params):
                return "in", "FILLET_CHAIN"
            if f.fillet and up(t, self.params) and floor_level:
                return "in", "FLOOR_VIA_FILLET"
            if not up(t, self.params):
                return "reject", "TANGENT_WALL"
            return "reject", "TANGENT_STOP"
        # concave
        if up(t, self.params) and not t.fillet:
            if floor_level:
                return "in", "FLOOR"
            return "reject", "STEP_LEDGE"
        return "in", "CONCAVE_WALL"


# ------------------------------------------------------------------ 虎口
class TigerRule(Rule):
    """虎口。凸虎口：台顶 → （穿过顶部倒角/圆角过渡面）→ 侧壁；凹虎口：底面 → 侧壁。

    种子面必须直接点台顶/底面，不从侧壁或倒角自动回找台顶。
    组合台面按外围共边寻找定位壁，侧壁角度只作初筛。
    """
    name = "虎口"

    def wall_ok(self, f) -> bool:
        lo, hi = self.P["side_wall_angle_to_horizontal"]
        return (not up(f, self.params)) and lo <= wall_angle_to_horizontal(f) <= hi

    def is_flat_top(self, m, f) -> bool:
        return (f.slope_class == "平坦面"
                and m.area_of(f.id) < self.P["large_flat_area_ratio"] * m.total_area)

    def _top_bridge(self, m, top, f):
        """较宽的过渡须由台顶和侧壁从两边支撑，不能沿任意斜面走。"""
        from .chamfer import measure_chamfer_face
        if (f.slope_class == "平坦面" or abs(f.nz) >= 0.98
                or f.zmax > m.faces[top].zmax + self.params["geometry"]["shell_distance_tol"]):
            return False
        walls = {n for n in m.neighbors(f.id) if n != top and self.wall_ok(m.faces[n])
                 and not m.faces[n].outer_wall and n not in m.hole_support_faces}
        if not walls:
            return False
        metric = measure_chamfer_face(m, self.params, f.id)
        if not metric or not metric["convex"]:
            return False
        a, b = set(metric["support_a"]), set(metric["support_b"])
        return bool((top in a and b & walls) or (top in b and a & walls))

    def _bottom_transition_kind(self, m, f) -> str | None:
        """Classify a concave-bottom chamfer/fillet loosely enough for real B-splines."""
        if f.outer_wall:
            return None
        if f.stype == "plane":
            angle = wall_angle_to_horizontal(f)
            if 0.5 <= angle < self.P["side_wall_angle_to_horizontal"][0]:
                longest = max((m.edge(f.id, n).length for n in m.neighbors(f.id)),
                              default=0.0)
                if (longest > 0 and
                        f.area / longest <= self.params["slope"]["chamfer_max_width"] + 1e-6):
                    return "chamfer"
            return None
        if f.stype in ("cylinder", "torus", "sphere", "bspline"):
            limit = float(self.P.get("bottom_fillet_max_radius",
                                     self.params["geometry"]["fillet_max_radius"]))
            if f.radius is not None and f.radius > limit + 1e-6:
                return None
            # 不要求严格相切或相同半径；窄条 B 样条也接受。
            if f.stype != "bspline" and not f.concave and not f.fillet:
                return None
            return "fillet"
        return None

    def _female_patch(self, m, start, session) -> bool:
        """Use the inward/outward normal of nearby walls; robust through fillets."""
        center = np.mean([m.faces[n].centroid for n in start], axis=0)
        seen, frontier, vote = set(start), set(start), 0
        for _ in range(2):
            nxt = set()
            for f in frontier:
                for n in m.neighbors(f):
                    if n in seen or n in session.labels or m.faces[n].outer_wall:
                        continue
                    nxt.add(n)
            for n in nxt:
                face = m.faces[n]
                if not self.wall_ok(face):
                    continue
                vector = np.asarray(face.centroid, dtype=float)[:2] - center[:2]
                normal = np.asarray(face.normal, dtype=float)[:2]
                if float(np.linalg.norm(vector)) <= self.params["geometry"]["shell_distance_tol"]:
                    continue
                dot = float(vector @ normal)
                if dot < 0:
                    vote += 1
                elif dot > 0:
                    vote -= 1
            seen |= nxt
            frontier = nxt
        return vote > 0

    def _wall_direction(self, m, f, ctx) -> str | None:
        center = np.asarray(ctx.get("top_center", f.centroid), dtype=float)[:2]
        vector = np.asarray(f.centroid, dtype=float)[:2] - center
        if float(np.linalg.norm(vector)) <= self.params["geometry"]["shell_distance_tol"]:
            return None
        axis = int(np.argmax(np.abs(vector)))
        return ("+X" if vector[axis] >= 0 else "-X") if axis == 0 else \
               ("+Y" if vector[axis] >= 0 else "-Y")

    def walls_near(self, m, seed) -> list[int]:
        """从台顶出发，隔一层过渡面以内能碰到的、角度合格的侧壁（用于类型推荐）。"""
        out, ring = [], list(m.shell_component(seed, COPLANAR))
        for n in planar_boundary(m, seed):
            if is_transition(m, m.faces[n], self.params):
                ring.append(n)
        for r in ring:
            for n in m.neighbors(r):
                if n not in ring and self.wall_ok(m.faces[n]) and m.faces[n].zmax <= m.faces[seed].zmax + 1e-3:
                    out.append(n)
        return sorted(set(out))

    def normalize(self, m, seed, session):
        picked = list(seed) if isinstance(seed, (list, tuple)) else [seed]
        seed = picked[0]
        f = m.faces[seed]
        big = self.P["large_flat_area_ratio"] * m.total_area
        if any(i not in m.faces or m.faces[i].outer_wall for i in picked):
            raise ValueError("种子面不存在或位于模具外壁，不能作为虎口台面")
        if any(not cap_member(m.faces[i], self.P) and
               (len(picked) == 1 or self.wall_ok(m.faces[i]) or m.faces[i].fillet
                or is_transition(m, m.faces[i], self.params)) for i in picked):
            raise ValueError("虎口种子请选台顶或凹虎口底面，可多选相连斜面；请勿点击侧壁或倒角")
        start = complete_cap(m, picked, self.P, session.labels)
        own = set(start)
        if sum(m.faces[i].area for i in own) >= big:
            raise ValueError("种子区域面积过大，像分型面；请点虎口的台顶或凹虎口底面")
        compound = len(start) > 1 or f.slope_class != "平坦面"
        plan = {}
        if compound:
            female, walls, bridges = wall_plan(self, m, own, session.labels)
            if len(walls) < 2:
                raise ValueError("组合台面外围缺少有效虎口定位壁，请检查选区")
            plan = {"cap_walls": walls, "cap_bridges": bridges}
        else:
            female = self._female_patch(m, start, session)
            if not female:
                etypes = [m.edge(seed, n).etype for n in m.neighbors(seed)]
                female = etypes.count("concave") > etypes.count("convex")
        allow_holes = (seed in m.hole_support_faces or
                       any(seed in opening.support_faces for opening in m.hole_openings))
        return list(start), {
            **plan, "female": female, "tops": own,
            "top_z": max(m.faces[i].zmax for i in own),
            "top_center": np.average([m.faces[i].centroid for i in start], axis=0,
                                     weights=[m.faces[i].area for i in start]),
            "allow_holes": allow_holes,
            "seed": seed,
            "bottom_chamfer_faces": set(), "bottom_fillet_faces": set(),
            "bottom_transition_faces": set(), "wall_directions": set(),
        }

    def step(self, m, frm, to, e, ctx, frm_mode):
        t = m.faces[to]
        tol = max(1e-3, float(self.params["geometry"].get("sew_tolerance", 0.0)))
        if "cap_walls" in ctx:
            if to in ctx["tops"]:
                return "in", "SEED"
            if to in ctx["cap_bridges"]:
                if ctx["female"]:
                    key = "bottom_fillet_faces" if t.fillet else "bottom_chamfer_faces"
                    ctx[key].add(to)
                return "pass", "CAP_TRANSITION"
            if to in ctx["cap_walls"] and not hole_like(m, t, self.params):
                return "in", "CAP_WALL"
            return "reject", "CAP_BOUNDARY"
        if frm in ctx.get("side_ends", ()):
            return "reject", "SIDE_END_STOP"
        if t.outer_wall:
            return "reject", "OUTER"
        # 种子本身可以是孔支撑面；孔壁/孔底保持独立，不随虎口扩散吞并。
        if t.id != ctx.get("seed") and (
                t.id in m.hole_support_faces or hole_like(m, t, self.params)):
            return "reject", "HOLE"
        if self.wall_ok(t):
            if ctx["female"] and t.zmin < ctx["top_z"] - tol:
                return "reject", "SIDE_WALL_BELOW"
            if not ctx["female"] and t.zmax > ctx["top_z"] + tol:
                return "reject", "ABOVE_TOP"
            direction = self._wall_direction(m, t, ctx)
            if direction:
                ctx.setdefault("wall_directions", set()).add(direction)
            reason = "SIDE_WALL_VERTICAL" if t.slope_class == "垂直面" else "SIDE_WALL"
            return "in", "RING_WALL" if m.same_shell(frm, to, WALL_RING) else reason

        from_top_ring = (frm in ctx["tops"] or frm_mode == "pass" or
                         frm in ctx.get("bottom_transition_faces", ()))
        if ctx["female"] and (from_top_ring or
                              to in ctx.get("bottom_transition_faces", ())):
            kind = self._bottom_transition_kind(m, t)
            if kind == "chamfer":
                ctx.setdefault("bottom_chamfer_faces", set()).add(to)
                ctx.setdefault("bottom_transition_faces", set()).add(to)
                return "pass", "BOTTOM_CHAMFER"
            if kind == "fillet":
                ctx.setdefault("bottom_fillet_faces", set()).add(to)
                ctx.setdefault("bottom_transition_faces", set()).add(to)
                return "pass", "BOTTOM_FILLET"

        if t.facing_down:
            return "reject", "OUTER"
        if not ctx["female"] and is_transition(m, t, self.params):
            if from_top_ring:
                ctx.setdefault("top_transitions", set()).add(to)
                return "pass", "TOP_TRANSITION"
            # 窄侧棱末端的小相切片跟随高亮，到此停止，避免进入模框倒角带。
            if (e.etype == "tangent" and self.wall_ok(m.faces[frm])
                    and to not in ctx.get("top_transitions", ())
                    and t.zmax <= ctx["top_z"] + tol
                    and narrow_edge(m, m.faces[frm], self.params)
                    and any(m.edge(to, n).etype == "convex" for n in m.neighbors(to))):
                ctx.setdefault("side_ends", set()).add(to)
                return "pass", "SIDE_END_TRANSITION"
            return "reject", "TRANSITION_STOP"
        if not ctx["female"] and frm in ctx["tops"] and self._top_bridge(m, frm, t):
            return "pass", "TOP_TRANSITION"
        if e.etype == "tangent" and t.fillet:
            return "in", "FILLET"
        if up(t, self.params) and not t.fillet:
            return "reject", "ADJ_PARTING" if not ctx["female"] else "RIM"
        if not ctx["female"] and t.zmax > ctx["top_z"] + 1e-3:
            return "reject", "ABOVE_TOP"
        return "reject", "WALL_ANGLE_OUT"       # 角度不合格的面是硬停止


def narrow_edge(m: Model, f, params) -> bool:
    longest = max((m.edge(f.id, n).length for n in m.neighbors(f.id)), default=0.0)
    return longest > 0 and f.area / longest <= params["slope"]["chamfer_max_width"]


def is_transition(m: Model, f, params) -> bool:
    """顶部倒角/圆角这类窄条过渡面：朝上但不水平，宽度（面积/最长边）不超过 chamfer_max_width。不限曲面类型。"""
    nz = abs(float(geometric_normal(m, f)[2]))
    if nz <= 0.05 or nz >= 0.98:
        return False
    if wall_angle_to_horizontal(f) >= params["features"]["虎口"]["side_wall_angle_to_horizontal"][0]:
        return False                                   # 够陡的面是侧壁，不是过渡面
    return narrow_edge(m, f, params)


# ------------------------------------------------------------------ 流道
class RunnerRule(Rule):
    name = "流道"

    def normalize(self, m, seed, session):
        f = m.faces[seed]
        from .runner_fragments import channels, edge_patches
        for channel in channels(m, self.params, session.labels):
            if seed in channel.faces:
                patches = edge_patches(m, channel, session.labels, self.params)
                return [seed], {"fragment_channel": channel, "runner_attachments": patches}
        if runner_body(f, self.params):
            flow = RoundFlow(self.params)
            flow.observe(m, f)
            return [seed], {"radius": f.radius, "round_flow": flow}
        if f.stype == "bspline" and not self._boundary(f):
            flow = RoundFlow(self.params)
            if flow.spline_ports(m, f):
                return [seed], {"radius": seed_section(m, seed, self.params).radius, "round_flow": flow}
        if not self._boundary(f):
            for n in m.neighbors(seed):
                neighbor = m.faces[n]
                if self._boundary(neighbor):
                    continue
                if runner_body(neighbor, self.params):
                    if self._join(m, f, neighbor, m.edge(seed, n)):
                        return [seed], {"radius": neighbor.radius}
                elif self._spline_blend(m, neighbor, f, m.edge(seed, n)):
                    return [seed], {"radius": self._spline_channels(m, neighbor)[0].radius}
        recovered = recover_groove(m, seed, self.params, session.labels)
        if recovered is not None:
            return [seed], recovered
        recovered = recover_groove(m, seed, self.params, session.labels, relaxed_seed=True)
        if recovered is not None:
            return [seed], recovered
        relaxed = seed_section(m, seed, self.params)
        if relaxed is not None:
            return [seed], {"radius": relaxed.radius, "seed_only": True,
                            "seed_section": relaxed}
        raise ValueError("种子面不是流道面（请点主流道槽面或与槽相连的过渡面）")

    def collect_low_faces(self, m, result, session):
        if "fragment_channel" in result.ctx:
            return
        recovered = result.ctx.get("open_shell_groove")
        if result.ctx.get("seed_only") and (recovered is None or result.ctx.get("relaxed_seed")):
            return
        members = set(result.faces())
        sources = (members.intersection(recovered["section_faces"]) if recovered is not None
                   else {n for n in members if runner_body(m.faces[n], self.params)})
        lettering = {i for group in getattr(session, "text_groups", ()) for i in group}
        flow = result.ctx.get("round_flow")
        if flow and flow.torus_pending:
            flow.complete_torus(m, result, session.labels, lettering)
            members = set(result.faces())
        terminal = {}
        if recovered is None:
            terminal, terminal_log = detect_runner_terminals(
                m, result, session.labels, self.params)
            if terminal_log:
                result.ctx["runner_terminal_candidates"] = terminal_log
            if terminal:
                result.ctx["runner_attachments"] = runner_attachments(result) | terminal
                result.trace = [row for row in result.trace if row["face"] not in terminal]
                for fid, info in sorted(terminal.items()):
                    source = info["from"]
                    edge = m.edge(source, fid)
                    reason = ("RUNNER_TERMINAL_CAP" if info.get("role") == "terminal_cap"
                              else "RUNNER_TERMINAL_SLIVER")
                    result.trace.append({
                        "face": fid, "from": source, "action": "accept", "reason": reason,
                        "mode": "attached", "edge": str(edge), "edge_ids": list(edge.edge_ids),
                        "source_runner": info.get("source"), "terminal_score": info.get("score"),
                        "terminal_scores": info.get("scores")})
                result.trace.sort(key=lambda row: (row["face"], row["action"]))
        seeds, rim = lower_runner_seeds(m, sources, self.params)
        attached = runner_attachments(result)
        structural = members | attached.keys()
        passed = set(result.passed()) - attached.keys()
        # 字底和字壁由会话预先识别，即使没有确认刻字也不能从承载平台回灌。
        hosts = {i for i in seeds if not lettering.isdisjoint(m.neighbors(i))}
        excluded = structural | passed | rim | session.labels.keys() | lettering | hosts
        if "round_flow" in result.ctx:
            excluded.update(result.ctx["round_flow"].rejected - members)
        if not (seeds.keys() - excluded):
            return

        gate_sources = members | {fid for fid, info in attached.items()
                                  if info.get("role") not in ("low_level", "terminal_cap",
                                                               "terminal_sliver")}
        runner_top = max(float(m.faces[f].zmax) for f in members) if members else None
        candidates = gate_candidates(m, structural, passed, session, self.params,
                                     source_faces=gate_sources, runner_top=runner_top)
        candidate_seeds = {info["seed_face"] for info, _ in candidates}
        candidate_outlets = {fid for info, _ in candidates
                             for fid in (*info.get("outlet_faces", ()),
                                         *info.get("end_platform_faces", ()))}
        reserved = gate_reserved_faces(candidates)
        holes = {f.id for f in m.faces.values() if hole_like(m, f, self.params)}
        override_gate = bool(self.params["features"]["流道"].get("low_level_overrides_gate", True))
        if override_gate:
            excluded.update(candidate_outlets)
        else:
            excluded.update(reserved)
        excluded.update(holes)

        use_main_stops = bool(self.params["features"]["流道"].get("low_level_use_main_stops", False))
        limits = {}
        ceilings = {}
        if use_main_stops and recovered is not None:
            for seed, srcs in seeds.items():
                ceiling, stops = low_runner_limits(m, srcs, structural, passed)
                if ceiling is not None:
                    limits[seed] = (ceiling, stops)
                    ceilings[seed] = ceiling
            excluded.update(n for _, stops in limits.values() for n in stops)
        else:
            for seed, srcs in seeds.items():
                tops = [float(m.faces[src].zmax) for src in srcs]
                if tops:
                    ceilings[seed] = max(tops)
        reasons = {}
        for fid in rim:
            reasons[fid] = "LOW_RUNNER_RIM"
        for fid, label in session.labels.items():
            reasons[fid] = f"LABELED_BARRIER:{label}"
        for fid in lettering | hosts:
            reasons[fid] = "RUNNER_TEXT_BARRIER"
        for fid in candidate_seeds:
            reasons[fid] = "GATE_CANDIDATE"
        for fid in candidate_outlets:
            reasons[fid] = "GATE_OUTLET"
        for fid in holes:
            reasons[fid] = "HOLE"
        for _, stops in limits.values():
            for fid in stops:
                reasons[fid] = "LOW_FACE_STOP"
        result.ctx["runner_excluded"] = reasons

        plane_stop = bool(self.params["features"]["流道"].get(
            "low_level_plane_stop_at_cylinder_top", True))
        terminal_stop = bool(self.params["features"]["流道"].get(
            "low_level_terminal_at_ceiling", True))
        low = grow_low_runner_faces(
            m, seeds, excluded, self.params["geometry"]["shell_distance_tol"],
            ceilings=ceilings,
            terminations=({seed: item[1] for seed, item in limits.items()}
                          if use_main_stops else None),
            plane_stop_at_ceiling=plane_stop,
            terminal_at_ceiling=terminal_stop,
            runner_radius=result.ctx.get("radius"),
            params=self.params)
        if low:
            result.ctx["runner_attachments"] = attached | low
            result.trace = [row for row in result.trace if row["face"] not in low]
            for fid, item in sorted(low.items()):
                source = item["from"]
                edge = m.edge(source, fid)
                reason = "RUNNER_LOW_PLANE_SEED" if item["seed"] == fid else "RUNNER_LOW_CONNECTED"
                result.trace.append({"face": fid, "from": source, "action": "accept", "reason": reason,
                                     "mode": "attached", "edge": str(edge), "edge_ids": list(edge.edge_ids),
                                     "source_runner": item["source"], "ceiling_z": item["ceiling_z"]})
            result.trace.sort(key=lambda row: (row["face"], row["action"]))

        claimed = set(low)
        if claimed:
            candidates = [
                (info, gr) for info, gr in candidates
                if not ({info["seed_face"], *info.get("outlet_faces", ()),
                         *info.get("end_platform_faces", ())} & claimed)
            ]
        result.ctx["runner_followups"] = (
            (frozenset(structural | claimed), frozenset(passed),
             tuple(sorted(session.labels.items()))),
            [info for info, _ in candidates])

    def _cylinder(self, f):
        return runner_cylinder(f, self.params)

    def _bend(self, f):
        return f.stype == "torus" and f.concave

    def _boundary(self, f):
        return f.outer_wall or f.facing_down or f.stype == "cone"

    @property
    def _line_tol(self):
        return self.params["geometry"]["coaxial_dist_tol"]

    def _same_radius(self, a, b):
        return abs(a.radius - b.radius) <= self.params["features"]["孔"]["radius_tol"]

    def _parallel(self, a, b):
        angle = self.params["geometry"]["coaxial_angle_tol_deg"]
        return abs(float(a.axis_dir @ b.axis_dir)) >= math.cos(math.radians(angle))

    @staticmethod
    def _axis_distance(f, point):
        rel = point - f.axis_loc
        return float(np.linalg.norm(rel - (rel @ f.axis_dir) * f.axis_dir))

    def _coaxial(self, a, b):
        return self._parallel(a, b) and self._axis_distance(a, b.axis_loc) <= self._line_tol

    @staticmethod
    def _axial_span(f, point, axis=None):
        points = f.tris.reshape(-1, 3) if len(f.tris) else f.samples
        projection = (points - point) @ (f.axis_dir if axis is None else axis)
        return float(projection.min()), float(projection.max())

    def _cylinder_join(self, a, b, hole=None):
        if self._parallel(a, b):
            return self._coaxial(a, b)
        normal = np.cross(a.axis_dir, b.axis_dir)
        shift = float(np.cross(b.axis_loc - a.axis_loc, b.axis_dir) @ normal / (normal @ normal))
        junction = a.axis_loc + shift * a.axis_dir
        if self._axis_distance(b, junction) > self._line_tol:
            return False
        if hole is not None and self._axis_distance(hole, junction) > hole.radius + self._line_tol:
            return False
        reach = max(a.radius, b.radius) + self._line_tol
        spans = [self._axial_span(f, junction) for f in (a, b)]
        return (all(lo <= reach and hi >= -reach for lo, hi in spans)
                and any(min(abs(lo), abs(hi)) <= reach for lo, hi in spans))

    def _spline_channels(self, m, spline):
        if spline.stype != "bspline" or self._boundary(spline):
            return []
        channels = [m.faces[n] for n in m.neighbors(spline.id)
                    if self._cylinder(m.faces[n]) and not self._boundary(m.faces[n])
                    and m.edge(spline.id, n).etype == "tangent"]
        return [a for a in channels if any(
            a.id != b.id and self._coaxial(a, b)
            and float((a.centroid - spline.centroid) @ a.axis_dir)
            * float((b.centroid - spline.centroid) @ a.axis_dir) < 0
            for b in channels)]

    def _spline_blend(self, m, spline, other, edge):
        if edge.etype != "tangent":
            return False
        channels = self._spline_channels(m, spline)
        if not channels:
            return False

        def same_channel(f):
            return any(self._coaxial(a, b) for a in channels for b in self._spline_channels(m, f))

        if other.stype == "bspline":
            return same_channel(other)
        # 只收被同一槽的样条补面包住的相切圆角，避免滑进周边曲面。
        return other.fillet and all(
            m.edge(other.id, n).etype == "tangent" and same_channel(m.faces[n])
            for n in m.neighbors(other.id))

    def _bend_join(self, cylinder, bend):
        if not self._same_radius(cylinder, bend):
            return False
        rel = cylinder.axis_loc - bend.axis_loc
        radial = rel - (rel @ cylinder.axis_dir) * cylinder.axis_dir
        # 圆柱轴线在接头处与圆环的中心线相切。
        return (abs(float(radial @ bend.axis_dir)) <= self._line_tol
                and abs(float(np.linalg.norm(radial)) - bend.major_radius) <= self._line_tol
                and abs(float(cylinder.axis_dir @ bend.axis_dir))
                <= math.sin(math.radians(self.params["geometry"]["coaxial_angle_tol_deg"])))

    def _bend_section(self, m, bend, other):
        """Check a semicircular port in the local frame of a swept arc, including vertical turns."""
        if (not self._bend(bend) or not other.concave or not self._same_radius(bend, other)
                or not bend.major_radius or self._boundary(other)):
            return False
        cfg = self.P["round_flow"]
        r = bend.radius
        tol = self.params["geometry"]["mesh_deflection"] + self._line_tol
        for eid in m.edge(bend.id, other.id).edge_ids:
            seam = m.topology_edges.get(eid)
            if seam is None or len(seam.endpoints) != 2:
                continue
            ends = np.asarray(seam.endpoints)
            if (np.linalg.norm(ends[1] - ends[0]) < 2 * r * cfg["bend_chord_ratio"]
                    or abs(seam.length - math.pi * r) > math.pi * r * cfg["bend_arc_error"] + tol):
                continue
            # On a torus the centreline is the major circle, not the revolution axis.
            mid = ends.mean(axis=0)
            for face in (bend, other):
                if face.stype == "sphere":
                    gap = np.linalg.norm(mid - face.axis_loc)
                elif face.stype == "torus":
                    delta = mid - face.axis_loc
                    height = float(delta @ face.axis_dir)
                    radial = np.linalg.norm(delta - height * face.axis_dir)
                    gap = math.hypot(height, radial - face.major_radius)
                else:
                    gap = self._axis_distance(face, mid)
                if gap > r * cfg["bend_center_ratio"] + tol:
                    break
            else:
                return True
        return False

    def _torus_port(self, m, start, opposite, labels):
        """Find an independent semicircular outlet through trimmed pieces of this arm."""
        seen = {start.id, opposite.id}
        pending = deque([(start, 0)])
        while pending:
            part, depth = pending.popleft()
            for n in m.neighbors(part.id):
                if n == opposite.id or n in labels or m.edge(part.id, n).etype != "tangent":
                    continue
                other = m.faces[n]
                if (other.stype not in ("cylinder", "torus") or not other.concave
                        or self._boundary(other) or not other.radius
                        or (other.stype == "torus" and not other.major_radius)
                        or not self._same_radius(start, other)):
                    continue
                if self._bend_section(m, part, other):
                    return (part.id, n)
                if (n not in seen and other.stype == "torus"
                        and depth + 1 < self.P["round_flow"]["torus_port_hops"]):
                    seen.add(n)
                    pending.append((other, depth + 1))
        return None

    def _swept_join(self, m, a, b, edge):
        # A cut across the mouth of a diving turn may be convex. Require another
        # independently supported port on the bend before crossing that edge.
        if self._bend(b):
            a, b = b, a
        if self._bend(a):
            if b.stype == "sphere":
                return edge.etype == "tangent" and self._bend_section(m, a, b)
            if not self._cylinder(b) or not self._bend_section(m, a, b):
                return False
            return any(n != b.id and m.faces[n].stype in ("torus", "sphere")
                       and m.edge(a.id, n).etype == "tangent"
                       and self._bend_section(m, a, m.faces[n]) for n in m.neighbors(a.id))
        if b.stype == "sphere":
            a, b = b, a
        if a.stype != "sphere" or not self._cylinder(b) or not a.concave:
            return False
        # Cropped spherical elbow between a straight channel and its first swept piece.
        cfg = self.P["round_flow"]
        if (not self._same_radius(a, b)
                or self._axis_distance(b, a.axis_loc) > cfg["sphere_offset"] * b.radius
                or min(map(abs, self._axial_span(b, a.axis_loc))) > b.radius
                or edge.length < cfg["branch_min_edge"] * b.radius):
            return False
        return any(self._bend(m.faces[n]) and m.edge(a.id, n).etype == "tangent"
                   and self._bend_section(m, m.faces[n], a) for n in m.neighbors(a.id))

    def _sphere_join(self, m, sphere, cylinder, edge):
        if not sphere.concave or self._axis_distance(cylinder, sphere.axis_loc) > self._line_tol:
            return False
        if edge.etype == "tangent" and self._same_radius(sphere, cylinder):
            return True
        # 圆头可连接变径段，但需要另一侧确实有同轴的相切圆柱。
        return any(
            self._cylinder(m.faces[n]) and not self._boundary(m.faces[n])
            and self._coaxial(cylinder, m.faces[n]) and self._same_radius(sphere, m.faces[n])
            and m.edge(sphere.id, n).etype == "tangent"
            for n in m.neighbors(sphere.id))

    def _join(self, m, a, b, edge):
        if self._boundary(a) or self._boundary(b):
            return None
        if ((a.stype in ("torus", "sphere") or b.stype in ("torus", "sphere"))
                and self._swept_join(m, a, b, edge)):
            return "ROUND_FLOW_BEND"
        if self._cylinder(b) and not self._cylinder(a):
            a, b = b, a
        if self._cylinder(a):
            if self._cylinder(b):
                if edge.etype == "tangent" and m.same_shell(a.id, b.id, CONTINUOUS):
                    return "CHANNEL_SAME_SURFACE"
                return "CHANNEL_AXIS" if self._cylinder_join(a, b) else None
            if b.stype == "sphere":
                return "CHANNEL_CAP" if self._sphere_join(m, b, a, edge) else None
            if b.stype == "bspline":
                return "CHANNEL_BLEND" if any(f.id == a.id for f in self._spline_channels(m, b)) else None
        if self._bend(a) or self._bend(b):
            if edge.etype == "tangent" and (
                (self._cylinder(a) and self._bend_join(a, b))
                or (self._bend(a) and self._bend(b) and self._same_radius(a, b))
            ):
                return "CHANNEL_BEND"
            return None
        if self._spline_blend(m, a, b, edge) or self._spline_blend(m, b, a, edge):
            return "CHANNEL_BLEND"
        if a.stype == "plane" or b.stype == "plane":
            plane, other = (a, b) if a.stype == "plane" else (b, a)
            if (m.area_of(plane.id) <= self.P["trapezoid_plane_max_area"] and edge.etype != "convex"
                    and (not up(plane, self.params)
                         or plane.zmax < other.zmax + self.params["geometry"]["sew_tolerance"])):
                return "TRAPEZOID_OR_END"
        return None

    def _hole_position(self, hole, channel):
        height = channel.axis_loc[2]
        return hole.axis_loc + hole.axis_dir * ((height - hole.axis_loc[2]) / hole.axis_dir[2])

    def _opens_into(self, channel, hole):
        point = self._hole_position(hole, channel)
        reach = hole.radius + self._line_tol
        lo, hi = self._axial_span(channel, point)
        return self._axis_distance(channel, point) <= reach and min(abs(lo), abs(hi)) <= reach

    def _hole_wall(self, m, hole, inlet):
        lo, hi = self.P["hole_to_runner_radius_ratio"]
        return (hole.stype == "cylinder" and not self._boundary(hole)
                and hole_like(m, hole, self.params, max_r=inlet.radius * hi)
                and hole.radius >= inlet.radius * lo)

    def _hole_outlet(self, inlet, outlet, hole, allow_split_wall=False):
        if (inlet.id == outlet.id or self._boundary(outlet) or not self._cylinder(outlet)
                or not self._same_radius(inlet, outlet) or not self._opens_into(outlet, hole)):
            return False
        if self._parallel(inlet, outlet):
            if not self._coaxial(inlet, outlet):
                return False
            point = self._hole_position(hole, inlet)
            before = float((inlet.centroid - point) @ inlet.axis_dir)
            after = float((outlet.centroid - point) @ inlet.axis_dir)
            if before * after < 0:
                return True
            if allow_split_wall:
                a0, a1 = self._axial_span(inlet, point)
                b0, b1 = self._axial_span(outlet, point, inlet.axis_dir)
                return min(a1, b1) >= max(a0, b0) - self._line_tol
            return False
        return self._cylinder_join(inlet, outlet, hole)

    def _same_bore(self, m, a, b, inlet):
        return (b.stype == "cylinder" and m.coaxial.get(a.id) == m.coaxial.get(b.id)
                and self._same_radius(a, b) and self._hole_wall(m, b, inlet))

    def _has_hole_outlet(self, m, hole, inlet, labels):
        seen = {hole.id}
        pending = [hole.id]
        while pending:
            part = m.faces[pending.pop()]
            for n in m.neighbors(part.id):
                if n in seen or labels.get(n) not in (None, "孔"):
                    continue
                seen.add(n)
                neighbor = m.faces[n]
                if n not in labels and self._hole_outlet(inlet, neighbor, part):
                    return True
                if self._same_bore(m, part, neighbor, inlet):
                    pending.append(n)
        return False

    def route(self, m, frm, to, edge, ctx, origin, labels):
        if "fragment_channel" in ctx:
            if to not in labels and to in ctx["fragment_channel"].faces and edge.etype == "tangent":
                return "in", "RUNNER_SECTION_CHAIN"
            return "reject", "CHANNEL_BOUNDARY"
        recovered = ctx.get("open_shell_groove")
        if recovered is not None:
            flow = ctx.get("round_flow")
            if flow and flow.links.get(tuple(sorted((frm, to)))) == "stop":
                return "reject", "ROUND_FLOW_STOP"
            if (frm, to) in recovered.get("transition_links", ()):
                return "pass", "JUNCTION_TRANSITION"
            if (frm, to) in recovered["links"] and to not in labels:
                if (frm, to) in recovered["branch_links"]:
                    return "in", "SPLINE_GROOVE_JUNCTION"
                return "in", "SPLINE_GROOVE"
            return "reject", "CHANNEL_BOUNDARY"
        a, b = m.faces[frm], m.faces[to]
        labeled_hole = labels.get(to) == "孔"
        if origin != frm:
            inlet = m.faces[origin]
            if self._same_bore(m, a, b, inlet):
                return "pass", "LABELED_PASS:孔" if labeled_hole else "BRIDGE_HOLE"
            if not labeled_hole and self._hole_outlet(inlet, b, a, allow_split_wall=True):
                return "in", "BRIDGE_REJOIN"
            return "reject", "HOLE_NO_REJOIN"
        if labeled_hole or (b.stype == "cylinder" and vertical_axis(b)):
            if self._cylinder(a) and self._hole_wall(m, b, a) and self._opens_into(a, b):
                if self._has_hole_outlet(m, b, a, labels):
                    return "pass", "LABELED_PASS:孔" if labeled_hole else "BRIDGE_HOLE"
            return "reject", "HOLE_NO_REJOIN"
        if (a.stype in ("cylinder", "torus", "bspline")
                and b.stype in ("cylinder", "torus", "bspline")
                and not self._boundary(b) and to not in labels):
            flow = ctx.get("round_flow")
            if flow is None:
                flow = ctx["round_flow"] = RoundFlow(self.params)
            if (edge.etype == "convex" and self._bend(a) and self._bend(b)
                    and not self._boundary(a)):
                if flow.torus_branch(m, a, b, labels, self._torus_port):
                    return "in", "ROUND_FLOW_TORUS_BRANCH"
                return "reject", "ROUND_FLOW_TORUS_STOP"
            if {a.stype, b.stype} == {"cylinder", "bspline"}:
                patch, cylinder = (a, b) if a.stype == "bspline" else (b, a)
                if cylinder.id in flow.spline_ports(m, patch):
                    return "in", "ROUND_FLOW_SPLINE_JUNCTION"
            first = flow.observe(m, a)
            second = flow.observe(m, b)
            if first and second:
                decision = flow.link(m, frm, to, first, second)
                if decision == "stop":
                    return "reject", "ROUND_FLOW_STOP"
                if decision == "branch" or (decision == "advance" and edge.etype == "tangent"):
                    return "in", "ROUND_FLOW_" + decision.upper()
        return self.step(m, frm, to, edge, ctx, "in")

    def step(self, m, frm, to, e, ctx, frm_mode):
        t = m.faces[to]
        if t.outer_wall or t.facing_down:
            return "reject", "OUTER"
        if t.stype == "cone":
            return "reject", "END_TAPER"
        reason = self._join(m, m.faces[frm], t, e)
        if reason:
            return "in", reason
        if e.etype == "convex":
            return "reject", "CONVEX_RIM"
        return "reject", "CHANNEL_BOUNDARY"


# ------------------------------------------------------------------ v0.2 新增特征
def main_parting_face(m, params, ratio: float = 0.08):
    """主分型大平面：朝上水平、面积 ≥ 全模×ratio。"""
    cands = [f for f in m.faces.values()
             if f.stype == "plane" and f.nz > 0.999 and not f.outer_wall
             and m.area_of(f.id) >= ratio * m.total_area]
    return max(cands, key=lambda f: m.area_of(f.id)) if cands else None


def gate_section(f, direction):
    """水口截面尺寸：回转面取直径；其它面投影到进胶方向的法平面。"""
    if f.stype in ("cylinder", "cone", "sphere", "torus") and f.radius is not None:
        d = 2.0 * f.radius
        return d, d
    pts = f.tris.reshape(-1, 3) if len(f.tris) else f.samples
    axis = direction
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = helper - np.dot(helper, axis) * axis
    e1 = e1 / (np.linalg.norm(e1) or 1.0)
    e2 = np.cross(axis, e1)
    rel = pts - pts.mean(axis=0)
    u, v = rel @ e1, rel @ e2
    return float(u.max() - u.min()), float(v.max() - v.min())


def _arc_radius(chord, length):
    """Radius of the minor circular arc with the given chord and length."""
    if chord <= 1e-9 or length <= chord + 1e-9:
        return None
    if length >= math.pi * chord / 2:
        return None
    low, high = chord / 2.0, max(length, chord) * 10.0
    for _ in range(60):
        mid = (low + high) / 2.0
        arc = 2.0 * mid * math.asin(min(1.0, chord / (2.0 * mid)))
        if arc > length:
            low = mid
        else:
            high = mid
    return high


def _cone_contact_area(m, seed, source):
    """Area of the circular runner contact for a cone seed."""
    if m.faces[seed].stype != "cone":
        return None
    edge = m.edge(seed, source)
    for edge_id in edge.edge_ids:
        item = m.topology_edges.get(edge_id)
        if item is None:
            continue
        radius = item.circle_radius
        if radius is None:
            if item.closed:
                radius = item.length / (2.0 * math.pi)
            elif len(item.endpoints) == 2:
                chord = math.dist(item.endpoints[0], item.endpoints[1])
                radius = _arc_radius(chord, item.length)
        if radius is not None:
            return math.pi * float(radius) ** 2
    return None


class GateRule(Rule):
    """从流道的进胶边界扩散，到产品侧台阶或胶位面为止。"""
    name = "水口"

    def _runner_radius(self, m, src, runner=()):
        if src.radius is not None:
            return float(src.radius)
        cache = getattr(self, "_runner_radius_cache", None)
        if cache is None:
            cache = {}
            self._runner_radius_cache = cache
        if src.id in cache:
            return cache[src.id]
        section = seed_section(m, src.id, self.params)
        if section is not None:
            cache[src.id] = float(section.radius)
            return cache[src.id]
        for fid in sorted(set(runner), key=lambda n: m.area_of(n), reverse=True):
            if fid == src.id:
                continue
            section = seed_section(m, fid, self.params)
            if section is not None:
                cache[src.id] = float(section.radius)
                return cache[src.id]
        cache[src.id] = None
        return None

    @staticmethod
    def _unit_axis(value):
        axis = np.asarray(value, dtype=float)
        norm = float(np.linalg.norm(axis))
        if norm <= 1e-9:
            return None
        return axis / norm

    def _runner_axis(self, m, src, runner=()):
        """取来源流道面的局部轴向；优先用槽截面，解析圆柱再退回轴点。"""
        section = seed_section(m, src.id, self.params)
        if section is not None:
            axis = self._unit_axis(section.axis)
            if axis is not None:
                return axis
        if src.stype in ("cylinder", "cone") and src.axis_dir is not None:
            axis = self._unit_axis(src.axis_dir)
            if axis is not None:
                return axis
        for fid in sorted(set(runner), key=lambda n: m.area_of(n), reverse=True):
            if fid == src.id:
                continue
            section = seed_section(m, fid, self.params)
            if section is not None:
                axis = self._unit_axis(section.axis)
                if axis is not None:
                    return axis
        return None

    def _source_alignment(self, m, seed, source, runner):
        face, src = m.faces[seed], m.faces[source]
        direction = np.array(face.centroid - src.centroid, dtype=float)
        if np.linalg.norm(direction[:2]) > 1e-9:
            direction[2] = 0.0
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-9:
            return 0.0
        axis = self._runner_axis(m, src, runner)
        if axis is None:
            return 0.0
        return abs(float((direction / norm) @ axis))

    def _pick_source(self, m, seed, sources, runner):
        """优先选进胶方向最接近流道轴的来源面，再比较共边长度。"""
        return max(sources, key=lambda n: (
            self._source_alignment(m, seed, n, runner),
            m.edge(seed, n).length,
            -n))

    @staticmethod
    def _shared_edge_min_z(m, a, b):
        edge = m.edge(a, b)
        values = []
        for edge_id in edge.edge_ids:
            topo = m.topology_edges.get(edge_id)
            if topo is None:
                continue
            zmin = getattr(m, "topology_edge_zmin", {}).get(edge_id)
            if zmin is not None:
                values.append(float(zmin))
            elif len(topo.endpoints) == 2:
                values.append(min(float(point[2]) for point in topo.endpoints))
        return min(values) if values else None

    def _start(self, m, seed, session, source_runner=None, runner_faces=(), passed=(),
               runner_top=None):
        f = m.faces[seed]
        labels = session.labels
        runner = {n for n, label in labels.items() if label == "流道"} | set(runner_faces)
        src = m.faces.get(source_runner)
        if src is None:
            candidates = [n for n in m.neighbors(seed)
                          if n in runner or (labels.get(n) is None and runner_body(m.faces[n], self.params))]
            if candidates:
                src = m.faces[self._pick_source(m, seed, candidates, runner)]
        if src is None or src.id not in m.neighbors(seed):
            raise ValueError("水口种子面须与流道共边")
        if source_runner is None and src.id not in runner:
            members, through = self._runner_shape(m, src.id, session)
            if seed not in members:
                actual_sources = members.intersection(m.neighbors(seed))
                if actual_sources:
                    source = self._pick_source(m, seed, actual_sources, runner | members)
                    src = m.faces[source]
                    runner_faces = members
                    passed = set(passed) | through
                    runner.update(members)
        runner.add(src.id)
        tol = max(1e-6, self.params["geometry"]["sew_tolerance"])
        direction = np.array(f.centroid - src.centroid, dtype=float)
        cone_faces = self._cone_faces(m, f, runner | labels.keys())
        if cone_faces:
            advance = float(f.axis_dir @ direction)
            if abs(advance) > tol:
                direction = f.axis_dir * np.sign(advance)
        elif np.linalg.norm(direction[:2]) > tol:
            direction[2] = 0.0
        norm = float(np.linalg.norm(direction))
        if norm <= tol:
            raise ValueError("无法从流道确定水口方向")
        runner_zmax = max([src.zmax] + [m.faces[n].zmax for n in m.neighbors(src.id) if n in runner])
        runner_zmin = min([src.zmin] + [m.faces[n].zmin for n in m.neighbors(src.id) if n in runner])
        seed_top_limit = runner_zmax if runner_top is None else float(runner_top)
        if float(f.zmin) > seed_top_limit + tol:
            raise ValueError("水口种子最低点高于流道顶部")
        edge_min_z = self._shared_edge_min_z(m, src.id, seed)
        runner_radius = self._runner_radius(m, src, runner)
        seed_area = m.area_of(seed)
        cone_contact_area = _cone_contact_area(m, seed, src.id)
        if cone_contact_area is not None:
            seed_area = cone_contact_area
        bottom_gate = False
        if runner_radius is not None:
            clearance = (float(self.P.get("gate_seed_min_below_runner_radius_ratio", 0.20))
                         * runner_radius)
            if float(f.zmin) > seed_top_limit - clearance + tol:
                raise ValueError("水口种子最低点未足够低于流道顶部")
            if edge_min_z is not None and edge_min_z >= runner_zmax - tol:
                raise ValueError("水口与流道共享边未低于流道顶部")
            bottom_tol = max(
                tol, float(self.P.get("bottom_gate_z_radius_ratio", 0.25)) * runner_radius)
            if edge_min_z is not None:
                bottom_gate = edge_min_z <= runner_zmin + bottom_tol
        seed_face_angle = math.degrees(math.acos(min(1.0, abs(float(f.nz)))))
        relax_bottom_gate = (
            seed_face_angle <= float(self.P.get(
                "bottom_gate_relax_max_face_angle_deg", 45.0))
        )
        top_z_tolerance = tol
        outlet_plane_limit = None
        relax_bottom_size = (bottom_gate and relax_bottom_gate
                             and bool(self.P.get("bottom_gate_relax_size", True)))
        if runner_radius is not None:
            section_area = math.pi * runner_radius * runner_radius
            top_z_tolerance = max(
                tol, float(self.P.get("top_z_tolerance_radius_ratio", 0.10)) * runner_radius)
            if relax_bottom_size:
                area_limit = (float(self.P.get("bottom_gate_max_seed_area_section_ratio", 8.0))
                              * section_area)
                if seed_area > area_limit:
                    raise ValueError("底部水口种子面积超过放宽上限")
                height = float(f.zmax - f.zmin)
                height_limit = (float(self.P.get(
                    "bottom_gate_max_seed_height_diameter_ratio", 2.0))
                    * 2.0 * runner_radius)
                if abs(float(f.nz)) <= float(self.P.get(
                        "bottom_gate_max_seed_side_nz", 0.30)) and height > height_limit + tol:
                    raise ValueError("底部水口种子是大侧面")
                if height > height_limit + tol:
                    raise ValueError("底部水口种子高度超过流道直径允许范围")
            else:
                if seed_area > float(self.P.get("max_seed_area_section_ratio", 2.0)) * section_area:
                    raise ValueError("水口种子面积大于流道截面允许范围")
                width, depth = gate_section(f, direction / norm)
                if width > float(self.P.get("max_width_radius_ratio", 2.0)) * runner_radius + tol:
                    raise ValueError("水口截面宽度大于流道截面允许范围")
                if depth > float(self.P.get("max_depth_radius_ratio", 2.0)) * runner_radius + tol:
                    raise ValueError("水口截面深度大于流道截面允许范围")
            outlet_plane_limit = (float(self.P.get("max_outlet_plane_section_ratio", 10.0))
                                  * section_area)
        direction /= norm
        runner_axis = self._runner_axis(m, src, runner)
        skip_axis = ((bottom_gate and relax_bottom_gate
                      and bool(self.P.get("bottom_gate_skip_axis", True)))
                     or cone_contact_area is not None)
        if runner_axis is not None and not skip_axis:
            axis_limit = math.cos(math.radians(
                float(self.P.get("runner_axis_tolerance_deg", 45.0))))
            if abs(float(direction @ runner_axis)) < axis_limit:
                raise ValueError("水口方向未沿流道轴向")
        side = np.cross(np.array([0., 0., 1.]), direction)
        side /= np.linalg.norm(side) or 1.0
        points = np.concatenate([m.faces[n].tris.reshape(-1, 3) if len(m.faces[n].tris)
                                 else m.faces[n].samples for n in sorted(cone_faces or {seed})])
        lateral = points @ side
        margin = max(float(np.ptp(lateral)) * self.P.get("side_margin_ratio", 0.5), tol)
        ctx = {"seed": seed, "source_runner": src.id, "runner_faces": runner,
               "runner_network": set(runner_faces), "passed_runner_faces": set(passed),
               "direction": direction, "side": side,
               "side_bounds": (float(lateral.min()) - margin, float(lateral.max()) + margin),
               "cone_faces": cone_faces,
               "runner_zmax": seed_top_limit, "runner_zmin": runner_zmin,
               "runner_radius": runner_radius,
               "bottom_gate": bottom_gate and relax_bottom_gate,
               "runner_axis": runner_axis, "top_z_tolerance": top_z_tolerance,
               "outlet_plane_area_limit": outlet_plane_limit,
               "tol": tol, "session": session}
        ctx["fan_outlets"] = self._fan_outlets(m, f, ctx)
        ctx["channel_sides"] = bool(ctx["fan_outlets"]) or self._channel_sides(
            m, f, runner, direction, side, lateral, tol)
        if self._barrier(m, f, ctx, labels) is not None or self._oversize(f, ctx):
            raise ValueError("水口种子面位于流道、孔、胶位面或通道边界之外")
        return [seed], ctx

    def _cone_faces(self, m, face, excluded):
        if face.stype != "cone" or not face.concave or face.axis_dir is None or vertical_axis(face):
            return set()
        group = m.coaxial.get(face.id)
        faces, pending = {face.id}, [face.id]
        for current in pending:
            for n in m.neighbors(current):
                if (n not in faces and n not in excluded and m.faces[n].stype == "cone"
                        and group is not None and m.coaxial.get(n) == group
                        and m.edge(current, n).etype == "tangent"):
                    faces.add(n)
                    pending.append(n)
        return faces

    def _runner_shape(self, m, seed, session):
        rule = RunnerRule(self.params)
        try:
            start, ctx = rule.normalize(m, seed, session)
        except ValueError:
            return set(), set()
        if set(start).intersection(session.labels):
            return set(), set()
        flow = grow(m, rule, start, ctx, session.labels, rule.passable)
        attached = (ctx.get("open_shell_groove") or {}).get("attached_faces", {})
        return set(flow.faces()) | attached.keys(), set(flow.passed()) - attached.keys()

    def _channel_sides(self, m, face, runner, direction, side, lateral, tol):
        """An inlet's side edges run along the channel on either side of its floor."""
        width = float(np.ptp(lateral))
        if width <= tol:
            return False
        low = float(lateral.min())
        zone = self.P.get("side_edge_zone_ratio", 0.25)
        area_limit = m.area_of(face.id) * self.P["product_area_ratio"]
        sides = set()
        for neighbor in m.neighbors(face.id):
            if neighbor in runner or m.area_of(neighbor) >= area_limit:
                continue
            for edge_id in m.edge(face.id, neighbor).edge_ids:
                ends = np.asarray(m.topology_edges[edge_id].endpoints)
                if len(ends) != 2:
                    continue
                chord = ends[1] - ends[0]
                if abs(float(chord @ direction)) <= max(abs(float(chord @ side)), tol):
                    continue
                fraction = (float(ends.mean(axis=0) @ side) - low) / width
                if fraction <= zone:
                    sides.add(-1)
                if fraction >= 1 - zone:
                    sides.add(1)
        return len(sides) == 2

    def _fan_outlets(self, m, face, ctx):
        """Pair the ends of a narrow inlet and wide outlet through two tangent flanks."""
        inlet_edges, outlet_edges, flanks = [], [], {}
        area_limit = m.area_of(face.id) * self.P["product_area_ratio"]
        for neighbor in m.neighbors(face.id):
            if neighbor in ctx["runner_faces"] and neighbor != ctx["source_runner"]:
                continue
            for edge_id in m.edge(face.id, neighbor).edge_ids:
                edge = m.topology_edges[edge_id]
                if len(edge.vertex_ids) != 2:
                    continue
                ends = np.asarray(edge.endpoints)
                lateral = ends @ ctx["side"]
                width = float(np.ptp(lateral))
                vertices = tuple(edge.vertex_ids[i] for i in np.argsort(lateral))
                reach = (ends - face.centroid) @ ctx["direction"]
                if neighbor == ctx["source_runner"]:
                    if reach.max() < -ctx["tol"]:
                        inlet_edges.append((vertices, width))
                elif (reach.min() > ctx["tol"] and width > float(np.ptp(reach))
                      and m.area_of(neighbor) >= area_limit):
                    outlet_edges.append((neighbor, vertices, width))
                elif edge.etype == "tangent" and m.area_of(neighbor) < area_limit:
                    flanks.setdefault(frozenset(vertices), set()).add(neighbor)

        outlets = set()
        for neighbor, exit_vertices, exit_width in outlet_edges:
            for inlet_vertices, inlet_width in inlet_edges:
                if exit_width <= inlet_width + ctx["tol"]:
                    continue
                left, right = (flanks.get(frozenset(pair), set())
                               for pair in zip(inlet_vertices, exit_vertices))
                if left and right and len(left | right) > 1:
                    outlets.add(neighbor)
        return outlets

    def normalize(self, m, seed, session):
        follow = getattr(session, "active_followup", None) or {}
        if follow.get("feature_type") == self.name:
            return self._start(m, seed, session, follow.get("source_runner"),
                               passed=follow.get("passed_runner_faces", ()),
                               runner_top=follow.get("runner_top"))
        try:
            return self._start(m, seed, session)
        except ValueError as original:
            # A split inlet can be picked on a fragment without a direct runner edge.
            for member in (*planar_start(m, seed, session)[1:],
                           *m.shell_component(seed, CONTINUOUS, lambda n: n not in session.labels)[1:]):
                try:
                    start, ctx = self._start(m, member, session)
                except ValueError:
                    continue
                if all(self._barrier(m, m.faces[n], ctx, session.labels) is None
                       for n in (seed, member)):
                    return start, ctx
            from_shell = self._from_shell_runner(m, seed, session)
            if from_shell is not None:
                return from_shell
            raise original

    def _from_shell_runner(self, m, seed, session):
        """Find an independently verified groove behind a tangent inlet."""
        limit = self.params["features"]["流道"]["junction_group_max_faces"]
        neighbors = set(m.neighbors(seed))
        first = sorted(n for n in neighbors if m.edge(seed, n).etype == "tangent"
                       or m.faces[n].stype == "sphere")
        visited = {seed}
        pending = deque((n, 1) for n in first)
        while pending and len(visited) <= limit * len(first):
            current, depth = pending.popleft()
            if current in visited:
                continue
            visited.add(current)
            face = m.faces[current]
            if (current in session.labels or face.outer_wall
                    or face.stype not in ("cylinder", "bspline", "sphere", "torus")):
                continue
            members, through = self._runner_shape(m, current, session)
            sources = neighbors & members
            if seed not in members and sources:
                source = max(sources, key=lambda n: (m.edge(seed, n).length, -n))
                try:
                    return self._start(m, seed, session, source, members, through)
                except ValueError:
                    pass
            if depth < limit:
                pending.extend((n, depth + 1) for n in m.neighbors(current)
                               if n not in visited and m.edge(current, n).etype == "tangent")
        return None

    def _parting(self, m, f, ctx):
        return (f.stype == "plane" and abs(f.nz) > 0.999
                and m.area_of(f.id) >= self.params["features"]["胶位面"]["large_flat_area_ratio"] * m.total_area)

    def _bore_wall(self, m, f):
        if not hole_like(m, f, self.params):
            return False
        if f.stype == "cylinder":
            return True
        # 锥面可贴着内环，也可以属于胶位侧壁或浇口。只在直接接上同轴孔壁时当作孔。
        group = m.coaxial.get(f.id)
        return any(m.coaxial.get(n) == group and m.faces[n].stype == "cylinder"
                   and hole_like(m, m.faces[n], self.params) for n in m.neighbors(f.id))

    def _barrier(self, m, f, ctx, labels):
        label = labels.get(f.id)
        if f.id in ctx["runner_faces"] or label == "流道":
            return "RUNNER"
        runner_neighbors = {n for n in m.neighbors(f.id) if n in ctx["runner_faces"]}
        if (f.id != ctx["seed"] and len(runner_neighbors) > 1
                and abs(f.nz) >= 0.999 and f.zmax - f.zmin <= ctx["tol"]):
            return "GATE_RUNNER_SIDE"
        if f.id in ctx["passed_runner_faces"] or label == "孔" or self._bore_wall(m, f):
            return "GATE_HOLE_BOUNDARY"
        if label == "胶位面":
            return "GATE_PRODUCT"
        if f.outer_wall:
            return "OUTER"
        if label == "分型面" or self._parting(m, f, ctx):
            return "PARTING_RIM"
        if f.id in m.hole_support_faces and f.id not in ctx["cone_faces"] and not (
                f.id == ctx["seed"] and ctx["channel_sides"]):
            return "GATE_HOLE_BOUNDARY"
        if not ctx["channel_sides"] and not ctx.get("bottom_gate"):
            if f.facing_down:
                return "OUTER"
            if f.zmax > ctx["runner_zmax"] + ctx["tol"]:
                return "GATE_ABOVE_RUNNER"
        if label is not None and label != "水口":
            return "GATE_OTHER_FEATURE"
        return None

    def _section_terminal(self, m, frm, to, ctx, labels):
        """水口末端的孔口/锥形断面：与流道 Z 重叠且面积不大，作为终止面。"""
        f = m.faces[to]
        if f.id == ctx["seed"] or f.id in ctx["runner_faces"] or f.id in ctx.get("cone_faces", ()):
            return False
        if labels.get(f.id) not in (None, "水口"):
            return False
        if f.id in ctx["passed_runner_faces"] or f.outer_wall or self._parting(m, f, ctx):
            return False
        radius = ctx.get("runner_radius")
        if radius is None:
            return False
        if f.zmax < ctx["runner_zmin"] - ctx["tol"] or f.zmin > ctx["runner_zmax"] + ctx["tol"]:
            return False
        hole_walls = getattr(self, "_hole_walls", None)
        if hole_walls is None:
            hole_walls = {n for opening in m.hole_openings for n in opening.wall_faces}
            self._hole_walls = hole_walls
        if not (f.id in m.hole_support_faces
                or (f.stype == "cone" and f.id in hole_walls)
                or self._bore_wall(m, f)):
            return False
        limit = (float(self.P.get("section_terminal_area_section_ratio", 20.0))
                 * math.pi * radius * radius)
        return m.area_of(f.id) <= limit + ctx["tol"]

    def _face_too_large(self, m, face, ctx):
        if ctx.get("bottom_gate") and bool(self.P.get("bottom_gate_relax_size", True)):
            return False
        radius = ctx.get("runner_radius")
        if radius is None:
            return False
        tol = ctx["tol"]
        section_area = math.pi * radius * radius
        if m.area_of(face.id) > float(self.P.get("max_gate_face_area_section_ratio", 2.0)) * section_area + tol:
            return True
        width, depth = gate_section(face, ctx["direction"])
        if width > float(self.P.get("max_gate_face_width_radius_ratio", 2.0)) * radius + tol:
            return True
        if depth > float(self.P.get("max_gate_face_depth_radius_ratio", 2.0)) * radius + tol:
            return True
        return False

    def _oversize(self, f, ctx):
        if ctx.get("bottom_gate") and bool(self.P.get("bottom_gate_relax_size", True)):
            return False
        max_width, max_depth = self.P.get("max_width"), self.P.get("max_depth")
        if max_width is None and max_depth is None:
            return False
        width, depth = gate_section(f, ctx["direction"])
        return ((max_width is not None and width > max_width + ctx["tol"])
                or (max_depth is not None and depth > max_depth + ctx["tol"]))

    def _ahead(self, a, b, ctx):
        return float((b.centroid - a.centroid) @ ctx["direction"]) > ctx["tol"]

    def _inside_sides(self, face, ctx):
        low, high = ctx["side_bounds"]
        points = face.tris.reshape(-1, 3) if len(face.tris) else face.samples
        lateral = points @ ctx["side"]
        return float(lateral.min()) >= low and float(lateral.max()) <= high

    def _product(self, m, face, ctx, labels, area_limit, after_step=False):
        # 阶梯之后接到带闭合孔口的支承面，也可以确认产品侧边界。
        label = labels.get(face.id)
        if face.id in ctx["runner_faces"] or label not in (None, "胶位面"):
            return False
        if label == "胶位面":
            return True
        if face.stype == "plane":
            limit = ctx.get("outlet_plane_area_limit")
            if limit is not None and m.area_of(face.id) > limit + ctx["tol"]:
                return False
        return (not face.outer_wall and not self._parting(m, face, ctx)
                and (ctx["channel_sides"] or ctx.get("bottom_gate") or not face.facing_down)
                and not runner_body(face, self.params)
                and face.id not in ctx["passed_runner_faces"] and not self._bore_wall(m, face)
                and (m.area_of(face.id) >= area_limit or (after_step and face.id in m.hole_support_faces)))

    def _after_step(self, m, frm, to, ctx, labels):
        a, t = m.faces[frm], m.faces[to]
        barrier = self._barrier(m, t, ctx, labels)
        if (barrier not in (None, "GATE_ABOVE_RUNNER", "GATE_HOLE_BOUNDARY") or abs(t.nz) >= 0.999
                or t.zmax - t.zmin <= ctx["tol"]
                or labels.get(to) == "孔" or to in ctx["passed_runner_faces"]
                or to in m.hole_support_faces or self._bore_wall(m, t)
                or any(n in ctx["runner_faces"] for n in m.neighbors(to))):
            return []
        return [n for n in m.neighbors(to) if n != frm and self._ahead(a, m.faces[n], ctx)]

    def _outlet(self, m, frm, to, ctx, labels):
        a, t = m.faces[frm], m.faces[to]
        if not (self._ahead(a, t, ctx) or to in ctx["fan_outlets"]):
            return {}
        limit = max(m.area_of(ctx["seed"]), m.area_of(frm)) * self.P["product_area_ratio"]
        if self._product(m, t, ctx, labels, limit):
            return {to: set()}
        return {n: {to} for n in self._after_step(m, frm, to, ctx, labels)
                if self._product(m, m.faces[n], ctx, labels, limit, after_step=True)}

    def outlets(self, m, faces, ctx, labels):
        selected = set(faces)
        result = {}
        for frm in sorted(selected):
            for to in m.neighbors(frm):
                if to in selected:
                    continue
                for outlet, transitions in self._outlet(m, frm, to, ctx, labels).items():
                    if outlet not in selected:
                        result.setdefault(outlet, set()).update(transitions)
        return result

    def end_platforms(self, m, faces, ctx, labels):
        selected = set(faces)
        terminals = sorted(set(ctx.get("section_terminals") or ()) - selected)
        if not ctx["channel_sides"] and m.faces[ctx["seed"]].stype != "cone" and not terminals:
            return []
        platforms = {to for frm in selected for to in m.neighbors(frm)
                     if to not in selected and self._ahead(m.faces[frm], m.faces[to], ctx)
                     and self._barrier(m, m.faces[to], ctx, labels) == "PARTING_RIM"}
        return sorted(platforms | set(terminals))

    def step(self, m, frm, to, e, ctx, frm_mode):
        t = m.faces[to]
        labels = ctx["session"].labels
        if self._section_terminal(m, frm, to, ctx, labels):
            ctx.setdefault("section_terminals", set()).add(t.id)
            return "reject", "GATE_SECTION"
        barrier = self._barrier(m, t, ctx, labels)
        if barrier is not None:
            return "reject", barrier
        outlets = self._outlet(m, frm, to, ctx, labels)
        if outlets:
            return "reject", "GATE_PRODUCT" if to in outlets else "GATE_PRODUCT_STEP"
        if self._ahead(m.faces[frm], t, ctx) and any(
                self._barrier(m, m.faces[n], ctx, labels) == "GATE_HOLE_BOUNDARY"
                for n in self._after_step(m, frm, to, ctx, labels)):
            return "reject", "GATE_HOLE_STEP"
        top_limit = ctx["runner_zmax"] - ctx.get("top_z_tolerance", ctx["tol"])
        if ctx.get("bottom_gate") and ctx.get("runner_radius") is not None:
            top_limit = ctx["runner_zmax"] + max(
                ctx["tol"],
                float(self.P.get("bottom_gate_top_radius_ratio", 0.25)) * ctx["runner_radius"])
        elif ctx.get("runner_radius") is not None:
            steep_angle = math.degrees(math.acos(min(1.0, abs(float(t.nz)))))
            if steep_angle > float(self.P.get("steep_face_top_angle_deg", 45.0)):
                top_limit = ctx["runner_zmax"] + float(
                    self.P.get("steep_face_top_radius_ratio", 0.10)) * ctx["runner_radius"]
        if (ctx.get("runner_radius") is not None
                and t.id != ctx["seed"] and t.id not in ctx["cone_faces"]
                and t.zmax >= top_limit):
            return "reject", "GATE_TOP_LEVEL"
        if self._face_too_large(m, t, ctx):
            return "reject", "GATE_FACE_TOO_LARGE"
        inlet = m.faces[ctx["source_runner"]]
        if self._ahead(t, inlet, ctx):
            return "reject", "GATE_BEHIND_INLET"
        limit = max(m.area_of(ctx["seed"]), m.area_of(frm)) * self.P["product_area_ratio"]
        if m.area_of(to) >= limit or self._oversize(t, ctx) or not self._inside_sides(t, ctx):
            return "reject", "GATE_SIDE_BOUNDARY"
        return "in", "GATE_CHANNEL"


class PenetrationRule(Rule):
    """碰穿面：岛状补集；生长结果外围必须全部是胶位面或孔。"""
    name = "碰穿面"

    def normalize(self, m, seed, session):
        return list(planar_start(m, seed, session)), {"session": session}

    def step(self, m, frm, to, e, ctx, frm_mode):
        t = m.faces[to]
        if t.outer_wall or t.facing_down:
            return "reject", "OUTER"
        return "in", "ISLAND"


class PillowRule(Rule):
    """枕位面：胶位面与主分型大平面之间的台阶区。"""
    name = "枕位面"

    def normalize(self, m, seed, session):
        main = main_parting_face(m, self.params, self.P["main_parting_area_ratio"])
        main_faces = set(m.shell_component(main.id, COPLANAR)) if main is not None else set()
        if seed in main_faces:
            raise ValueError("种子面是主分型大平面，不能作为枕位面")
        return [seed], {"main": main, "main_faces": main_faces, "session": session}

    def step(self, m, frm, to, e, ctx, frm_mode):
        t = m.faces[to]
        if t.outer_wall or t.facing_down:
            return "reject", "OUTER"
        if t.id in ctx["main_faces"]:
            return "reject", "MAIN_PARTING"
        if m.area_of(t.id) >= self.P["main_parting_area_ratio"] * m.total_area:
            return "reject", "NEAR_MAIN_PARTING"
        return "in", "PILLOW"


class LinkedVentRule(Rule):
    """复用已量测的一级浅台，仅从浅台进入相邻浅壁。"""
    name = "排气口"

    def normalize(self, m, seed, session):
        item = getattr(session, "active_followup", None) or {}
        if item.get("feature_type") != self.name or item.get("seed_face") != seed:
            raise ValueError("请先扩散避空面，从后续候选选择排气口")
        if any(i in session.labels for i in item["vent_faces"]):
            raise ValueError("排气口已有标注，请重新检查候选")
        return [seed], {"vent": item}

    def step(self, m, frm, to, e, ctx, frm_mode):
        if to in ctx["vent"]["vent_faces"]:
            return "in", "PRIMARY_VENT_WALL"
        return "stop", "VENT_BOUNDARY"


class VentRule(Rule):
    """平面/曲面排气口。参数共用 features.排气口；curved 由子类区分。"""
    param_key = "排气口"
    curved = False

    def __init__(self, params, name=None):
        self.params = params
        if name:
            self.name = name
        self.P = params["features"][self.param_key] or {}
        self.passable = set(self.P.get("passable", []))

    def _reference(self, m, seed):
        cands = [f for f in m.faces.values()
                 if f.nz >= 0.05 and not f.outer_wall and not f.facing_down
                 and m.area_of(f.id) >= 0.08 * m.total_area]
        if not cands:
            return None
        s = m.faces[seed]
        return min(cands, key=lambda f: float(np.linalg.norm(f.centroid[:2] - s.centroid[:2])))

    def _parallel(self, ref, f):
        if ref is None:
            return False
        return abs(float(np.dot(ref.normal, f.normal))) >= math.cos(math.radians(self.P["parallel_tol_deg"]))

    def normalize(self, m, seed, session):
        if self.P.get("depth_range") is None:
            raise ValueError("排气口深度范围未配置：请先填写 features.排气口.depth_range")
        f = m.faces[seed]
        ref = self._reference(m, seed)
        if not up(f, self.params):
            cands = [m.faces[n] for n in m.neighbors(seed)
                     if up(m.faces[n], self.params)
                     or (self.curved and self._parallel(ref, m.faces[n]))]
            if cands:
                f = max(cands, key=lambda x: m.area_of(x.id))
        return [f.id], {"reference": ref, "curved": self.curved, "session": session}

    def _depth(self, ref, f):
        if ref is None:
            return None
        return abs(float(np.dot(f.centroid - ref.centroid, ref.normal)))

    def step(self, m, frm, to, e, ctx, frm_mode):
        t = m.faces[to]
        if t.outer_wall or t.facing_down:
            return "reject", "OUTER"
        ref = ctx.get("reference")
        if ref is not None and (t.id == ref.id or m.same_shell(ref.id, to, COPLANAR)):
            return "reject", "PARTING"
        if e.etype == "convex" and up(t, self.params) and m.area_of(to) >= 0.08 * m.total_area:
            return "reject", "VENT_RIM"
        dmax = self.P.get("depth_range")
        rmax = self.P.get("relief_depth_range")
        is_bottom = up(t, self.params) or (self.curved and self._parallel(ref, t))
        if is_bottom:
            d = self._depth(ref, t)
            if d is None or dmax is None or (dmax[0] <= d <= dmax[1]):
                return "in", "VENT_BOTTOM"
            if rmax is not None and (rmax[0] <= d <= rmax[1]):
                return "in", "VENT_RELIEF"
            return "reject", "VENT_DEPTH_OUT"
        if not up(t, self.params):
            zspan = t.zmax - t.zmin
            if dmax is None or zspan <= dmax[1] + 1e-6:
                return "in", "VENT_WALL"
        return "reject", "VENT_STOP"


class CurvedVentRule(VentRule):
    curved = True


class ClearanceRule(Rule):
    """通过已验证的退让结构扩散。配置固定偏移量时兼容原来的平行面模式。"""
    name = "避空面"

    def normalize(self, m, seed, session):
        from .clearance import ClearanceIndex
        if hasattr(session, "clearance_index"):
            index = session.clearance_index()
            auto = list(getattr(index, "auto_seed_faces", ()) or ())
        else:
            auto = session.clearance_slide_seed_faces() if hasattr(session, "clearance_slide_seed_faces") else ()
            index = ClearanceIndex(m, self.params, session.clearance_labels(), slide_seeds=auto)
        try:
            return index.plan([seed, *auto])
        except ValueError:
            if self.P.get("offset_range") is None or seed in session.labels:
                raise
        f = m.faces[seed]
        return list(planar_start(m, seed, session)), {
            "normal": f.normal.copy(), "point": f.centroid.copy(), "session": session}

    def step(self, m, frm, to, e, ctx, frm_mode):
        if "roles" in ctx:
            role = ctx["roles"].get(to)
            if role:
                return ("in", "CLEARANCE_" + role.upper())
            stop = (ctx.get("stop_reasons") or {}).get(to)
            if stop is None:
                stop = (ctx.get("stop_reasons") or {}).get(str(to))
            return ("stop", stop or "CLEARANCE_BOUNDARY")
        t = m.faces[to]
        if t.outer_wall or t.facing_down:
            return "reject", "OUTER"
        cos_lim = math.cos(math.radians(self.P["normal_tol_deg"]))
        if abs(float(np.dot(t.normal, ctx["normal"]))) < cos_lim:
            return "reject", "NORMAL_OUT"
        off = abs(float(np.dot(t.centroid - ctx["point"], ctx["normal"])))
        rng = self.P.get("offset_range")
        if rng is not None and not (rng[0] <= off <= rng[1]):
            return "reject", "OFFSET_OUT"
        return "in", "SAME_NORMAL"


class MatingRule(Rule):
    """配合位：只做同一几何面的延伸，不做语义推断。"""
    name = "配合位"

    def normalize(self, m, seed, session):
        f = m.faces[seed]
        ctx = {"session": session, "kind": f.stype, "seed": seed}
        if f.stype == "plane":
            ctx.update({"normal": f.normal.copy(), "point": f.centroid.copy()})
        elif f.stype == "cylinder":
            ctx.update({"axis": f.axis_dir.copy(), "axis_loc": f.axis_loc.copy(), "radius": f.radius})
        return [seed], ctx

    def step(self, m, frm, to, e, ctx, frm_mode):
        t = m.faces[to]
        if t.outer_wall or t.facing_down:
            return "reject", "OUTER"
        if ctx["kind"] not in ("plane", "cylinder") and m.same_shell(ctx["seed"], to, CONTINUOUS):
            return "in", "SAME_SURFACE"
        ang = math.radians(self.params["geometry"]["coaxial_angle_tol_deg"])
        if ctx["kind"] == "plane":
            if t.stype != "plane":
                return "reject", "NOT_PLANE"
            if abs(float(np.dot(t.normal, ctx["normal"]))) < math.cos(ang):
                return "reject", "NORMAL_OUT"
            off = abs(float(np.dot(t.centroid - ctx["point"], ctx["normal"])))
            if off <= self.P["coplanar_tol"]:
                return "in", "COPLANAR"
            return "reject", "PARALLEL_OFFSET" if off <= self.P["parallel_offset_max"] else "OFFSET_OUT"
        if ctx["kind"] == "cylinder":
            if t.stype != "cylinder":
                return "reject", "NOT_CYLINDER"
            if abs(float(np.dot(t.axis_dir, ctx["axis"]))) < math.cos(ang):
                return "reject", "AXIS_OUT"
            rel = t.axis_loc - ctx["axis_loc"]
            dist = float(np.linalg.norm(rel - np.dot(rel, ctx["axis"]) * ctx["axis"]))
            dr = abs(float((t.radius or 0) - (ctx["radius"] or 0)))
            if dist <= self.P["coplanar_tol"] and dr <= self.P["coplanar_tol"]:
                return "in", "SAME_CYLINDER"
            return "reject", ("PARALLEL_CYLINDER"
                              if dist <= self.P["parallel_offset_max"] and dr <= self.P["parallel_offset_max"]
                              else "OFFSET_OUT")
        return "reject", "NOT_SUPPORTED"


# ------------------------------------------------------------------ 刻字
class TextRule(Rule):
    name = "刻字"

    def normalize(self, m, seed, session):
        # 单击只用于验证种子。复用加载时的全部笔画组，不要求不同组等深或相邻。
        selected = next((g for g in session.text_groups if seed in g), None)
        if selected is None:
            raise ValueError("请点平底凹字的字底或侧壁，字内未切削的平台不属于刻字")
        # 点击组的冲突仍由 start_group 提示。其他组已有标注时整组跳过。
        groups = [g for g in session.text_groups
                  if g is selected or not any(i in session.labels for i in g)]
        start, ctx = self.start_group(sorted(i for g in groups for i in g), session)
        ctx["skipped_text_groups"] = len(session.text_groups) - len(groups)
        return start, ctx

    @staticmethod
    def start_group(group, session):
        blocked = next((i for i in group if i in session.labels), None)
        if blocked is not None:
            raise ValueError(f"刻字组内已有面标注为「{session.labels[blocked]}」")
        # 各笔画互不共边，从组内所有字底同时向侧壁生长。
        floors = {i: session.text_floor_depths[i] for i in group if i in session.text_floor_depths}
        return list(floors) or list(group), {"group": set(group), "floor_depths": floors}

    def step(self, m, frm, to, e, ctx, frm_mode):
        if to in ctx["group"]:
            return "in", "TEXT_WALL"
        return "reject", "STOP"


# ------------------------------------------------------------------ 胶位面
class GlueRule(Rule):
    name = "胶位面"

    def normalize(self, m, seed, session):
        follow = getattr(session, "active_followup", None) or {}
        transitions = follow.get("product_transition_faces", ()) if follow.get("seed_face") == seed else ()
        start = [seed] + [n for n in transitions if n in m.neighbors(seed) and n not in session.labels]
        return start, {"text_faces": {f for g in session.text_groups for f in g}}

    def step(self, m, frm, to, e, ctx, frm_mode):
        t = m.faces[to]
        if t.outer_wall or t.facing_down:
            return "reject", "OUTER"
        if (t.stype in ("cylinder", "cone") and vertical_axis(t)
                and hole_like(m, t, self.params, self.P["hole_max_radius"])):
            return "pass", "HOLE_PASS"
        if to in ctx["text_faces"]:
            return "pass", "TEXT_PASS"
        if (t.stype == "plane" and t.nz > 0.999
                and m.area_of(to) >= self.P["large_flat_area_ratio"] * m.total_area):
            return "reject", "LARGE_FLAT_SUSPECT_PARTING"
        if e.bend_deg > self.P.get("max_bend_deg", 90.0) + 1e-9:
            return "reject", "BEND_OUT"
        return "in", "TANGENT" if e.etype == "tangent" else f"EDGE_{e.etype.upper()}"


# ------------------------------------------------------------------ 分型面
class PartingRule(Rule):
    name = "分型面"

    def normalize(self, m, seed, session):
        from .parting import PartingSearch
        index = PartingSearch(session)
        plan = index.search(seed)
        if not plan["seeds"]:
            raise ValueError("未找到可靠的分型面种子，请在胶位外侧点选分型面")
        return index.plan(plan["seeds"])

    def step(self, m, frm, to, e, ctx, frm_mode):
        if to in ctx.get("runner_side_barriers", {}):
            return "reject", "PARTING_RUNNER_SIDE_CONFLICT"
        if to in ctx["parting_shoulders"]:
            return "reject", "PARTING_SHOULDER"
        if to in ctx["parting_outer_cuts"]:
            return "reject", "PARTING_OUTER_TRANSITION"
        if to in ctx["parting_blocked"]:
            return "reject", "PARTING_CONVEX_WALL"
        reason = ctx["parting_roles"].get(to)
        if reason is None:
            return "reject", "PARTING_BOUNDARY"
        # 普通扩散只能通过规划阶段认可的相切边。下凹组单独允许跨凸棱进入。
        if reason != "PARTING_RECESS" and to not in ctx["parting_smooth"].get(frm, ()):
            return "reject", "PARTING_BOUNDARY"
        return "in", reason


# ------------------------------------------------------------------ 行位槽
class SlideGrooveRule(Rule):
    """行位槽：导向面 + 成对侧壁 + 运动方向 + 截面一致性。

    种子可以是槽底、任一级侧壁、台阶、端壁或圆角；归一化会先找槽底，
    再以槽底为锚点重算同一套坐标系，保证同一槽从不同种子得到相同结果。
    侧向槽先确定主体，再复核窄面和附属面。只有连接壁面和水平面的
    倒角允许从支撑长边穿过。盲槽沿用装拆方向判据。
    """
    name = "行位槽"

    def normalize(self, m, seed, session):
        f = m.faces[seed]
        if f.outer_wall:
            raise ValueError("种子面位于模具外壁，不能作为行位槽种子")
        labels = getattr(session, "labels", {})
        ctx = slide_context(m, seed, self.params, labels)
        frame = ctx["slide_frame"]
        start = {seed}
        try:
            start.update(m.shell_component(seed, COPLANAR))
        except Exception:
            pass
        accepted = []
        for fid in sorted(start):
            if fid not in m.faces:
                continue
            if "slide_plan" in ctx:
                mode = ctx["slide_plan"].get(fid, ("reject",))[0]
            else:
                mode, _ = step_allowed(m, fid, frame, self.params)
            if fid == seed or mode == "in":
                accepted.append(fid)
        return accepted, ctx

    def step(self, m, frm, to, e, ctx, frm_mode):
        if "slide_plan" not in ctx:
            return step_allowed(m, to, ctx["slide_frame"], self.params, frm)
        # 按已验证的邻接关系回放，保留实际点击面、路径日志和标注屏障。
        core = ctx["slide_core"]
        bridges = ctx["slide_bridges"]
        if frm not in core and (frm != ctx["seed"] or to not in core):
            return "stop", "SLIDE_ATTACHMENT_STOP"
        if (frm in bridges and to not in bridges[frm]) or (to in bridges and frm not in bridges[to]):
            return "stop", "SLIDE_BRIDGE_STOP"
        return ctx["slide_plan"].get(to, ("reject", "SLIDE_NO_SUPPORT"))


class InsertPocketRule(Rule):
    """单点和队列沿同一安装轮廓生长。"""
    name = "镶件位"

    def normalize(self, m, seed, session):
        from .insert_pocket import SeatSearch
        from .insert_geometry import InsertPlanner, plan_starts
        from .insert_through import available, through_plans
        if seed in session.labels:
            raise ValueError("请点未标注的安装面")
        for plan in through_plans(m, self.params):
            if seed in plan["insert_plan"]:
                ctx = available(plan, session.labels)
                if ctx is None:
                    raise ValueError("该贯穿安装位包含已标注的面，请先复核归属")
                return [seed], ctx
        # 同一批种子共用一次全模边界分析，已标注范围变化后重新计算。
        key = (id(m), frozenset(session.labels.items()))
        if getattr(self, "_planner_key", None) != key:
            self._planner = InsertPlanner(m, self.params, session.labels)
            self._planner_key = key
        ctx = self._planner.plan(seed)
        if ctx:
            return plan_starts(m, seed, ctx), ctx
        search = self._planner.search
        if search.flat(seed):
            return [seed], search.build(seed)
        try:
            local = search.for_seed(seed)
        except ValueError:
            local = None
        if local is not None:
            return [seed], local.build(seed)
        # 兼容直接点击围壁。只回到能实际长至该壁的底面，优先深层。
        nearby = set(m.neighbors(seed))
        for n in list(nearby):
            if n not in session.labels and search.is_strip(n):
                nearby.update(m.neighbors(n))
        for i in sorted(nearby, key=lambda n: (m.faces[n].zmin, n)):
            if search.flat(i) and i not in session.labels and seed in search.links(i)[0]:
                try:
                    ctx = search.build(i)
                except ValueError:
                    continue
                if seed in ctx["insert_plan"]:
                    return [seed], ctx
        raise ValueError("请点击安装底面、挂台台肩或贯穿安装位侧壁")

    def step(self, m, frm, to, e, ctx, frm_mode):
        owners = ctx.get("seal_owner", {})
        if frm in owners and owners.get(to) != owners[frm]:
            return "stop", "INSERT_SEAL_BOUNDARY"
        if to in owners:
            groove = ctx["seal_grooves"][owners[to]]
            if frm != groove["floor"] and owners.get(frm) != owners[to]:
                return "stop", "INSERT_SEAL_BOUNDARY"
            return "in", ctx["insert_plan"][to]
        if to in ctx["fixing"]:
            return "stop", "INSERT_FIXING"
        reason = ctx["insert_plan"].get(to)
        return ("in", reason) if reason else ("stop", "INSERT_OUTSIDE")


RULES = {
    "孔": HoleRule, "刻字": TextRule,
    "坑位": PocketRule, "行位槽": SlideGrooveRule, "镶件位": InsertPocketRule,
    "虎口": TigerRule, "流道": RunnerRule, "水口": GateRule,
    "胶位面": GlueRule,
    "碰穿面": PenetrationRule, "枕位面": PillowRule,
    "排气口": LinkedVentRule, "平面排气口": VentRule, "曲面排气口": CurvedVentRule,
    "避空面": ClearanceRule, "配合位": MatingRule,
    "分型面": PartingRule,
}


def make_rule(ftype: str, params: dict) -> Rule:
    if ftype not in RULES:
        raise ValueError(f"未知特征类型：{ftype}")
    return RULES[ftype](params, ftype)


# ------------------------------------------------------------------ 流道边界 → 水口候选
def gate_reserved_faces(candidates):
    """Faces reserved by water-gate candidates for the low-level pass.

    Reserve the gate seed and its outlets/platforms, not the whole GateRule
    growth region: that region also contains product and runner-side faces.
    """
    reserved = set()
    for info, _ in candidates:
        reserved.add(info["seed_face"])
        reserved.update(info.get("outlet_faces", ()))
        reserved.update(info.get("end_platform_faces", ()))
    return reserved


def gate_candidates(m, runner_faces, passed, session, params, source_faces=None,
                    runner_top=None):
    """扫描流道边界，把通向型腔的水口候选登记为后续特征。

    ``source_faces`` limits which runner-side faces may be used as a gate
    source.  Low-level attachments are excluded by the caller.
    """
    runner = set(runner_faces)
    sources = set(source_faces) if source_faces is not None else set(runner)
    if runner_top is None and source_faces is None and runner:
        runner_top = max(float(m.faces[f].zmax) for f in runner)
    passed = set(passed)
    labels = session.labels
    runner_rule = RunnerRule(params, "流道")
    gate_rule = GateRule(params, "水口")
    boundary = {n for f in runner for n in m.neighbors(f)} - runner - passed
    sim_labels = dict(labels)
    sim_labels.update({n: "流道" for n in runner})
    prepared = []
    for b in boundary - labels.keys():
        f = m.faces[b]
        src = [n for n in m.neighbors(b) if n in sources]
        if not src:
            continue
        if f.stype != "cone" and any(
                runner_rule._join(m, m.faces[n], f, m.edge(n, b)) is not None for n in src):
            continue
        source = gate_rule._pick_source(m, b, src, runner)
        try:
            start, gctx = gate_rule._start(
                m, b, session, source, runner, passed, runner_top=runner_top)
        except ValueError:
            continue
        min_outlet_area = m.area_of(b) * gate_rule.P["product_area_ratio"]
        front_outlet = any(gate_rule._product(m, m.faces[n], gctx, sim_labels, min_outlet_area)
                           for n in gctx["fan_outlets"])
        priority = (not front_outlet, -f.area, b)
        prepared.append((priority, b, start, gctx))

    found = []
    covered = set()
    fan_covered = set()
    for priority, b, start, gctx in sorted(prepared, key=lambda item: item[0]):
        if b in covered:
            continue
        try:
            gr = grow(m, gate_rule, start, gctx, sim_labels, gate_rule.passable)
        except ValueError:
            continue
        gate_faces = frozenset(gr.faces())
        if gate_faces & fan_covered:
            continue
        outlets = gate_rule.outlets(m, gate_faces, gctx, sim_labels)
        platforms = gate_rule.end_platforms(m, gate_faces, gctx, sim_labels)
        if not outlets and not platforms:
            continue
        kind = "cone" if m.faces[b].stype == "cone" else "small_end"
        info = {
            "feature_type": "水口",
            "seed_face": b,
            "detected_from": b,
            "source_runner": gctx["source_runner"],
            "passed_runner_faces": sorted(passed),
            "gate_kind": kind,
            "confidence": "high" if any(labels.get(n) == "胶位面" for n in outlets) else "medium",
            "outlet_faces": sorted(outlets),
            "end_platform_faces": platforms,
            "parting_suspect_outlets": [],
            "reason": "END_TAPER" if kind == "cone" else "RUNNER_BOUNDARY",
            "status": "pending",
        }
        found.append((info, gr))
        covered.update(gate_faces)
        if not priority[0]:
            fan_covered.update(gate_faces)
    return found


def detect_gate_followups(m, runner_faces, passed, session, params) -> list[dict]:
    return [info for info, _ in gate_candidates(m, runner_faces, passed, session, params)]


# ------------------------------------------------------------------ 坡度四类（全自动）
def auto_slope(m: Model, params) -> dict:
    sp = params["slope"]
    out = {"平坦面": [], "浅滩面": [], "陡峭面": [], "垂直面": [], "朝下面": [], "倒角": [], "坡度混合": []}
    for f in m.faces.values():
        if f.facing_down:
            out["朝下面"].append(f.id)
            continue
        out[f.slope_class].append(f.id)
        if f.slope_mixed:
            out["坡度混合"].append(f.id)
        if f.slope_class == "浅滩面":
            # v0.2：倒角按宽度判定，不限曲面类型（B 样条也需要能标出）
            longest = max((m.edge(f.id, n).length for n in m.neighbors(f.id)), default=0)
            if longest > 0 and f.area / longest <= sp["chamfer_max_width"]:
                f.chamfer = True
                out["倒角"].append(f.id)
    return out


# ------------------------------------------------------------------ 类型推荐（轻量提示）
def recommend(m: Model, seed: int, params, session) -> list[str]:
    f = m.faces[seed]
    recs: list[str] = []
    if any(seed in g for g in session.text_groups):
        recs.append("刻字")
    if hole_like(m, f, params) or (f.stype == "plane" and any(hole_like(m, m.faces[n], params) and
                                                               m.edge(seed, n).etype == "concave"
                                                               for n in m.neighbors(seed))
                                   and f.area < 0.01 * m.total_area):
        recs.append("孔")
    if runner_body(f, params):
        recs.append("流道")
    own = set(m.shell_component(seed, COPLANAR))
    et = [m.edge(i, n).etype for i in own for n in m.neighbors(i) if n not in own]
    tiger = TigerRule(params)
    if up(f, params) and et:
        if et.count("concave") > et.count("convex"):
            recs += list(POCKET_TYPES) + [SLIDE_TYPE]
        elif tiger.is_flat_top(m, f) and tiger.walls_near(m, seed):
            recs.append("虎口")
    elif not up(f, params):
        big = tiger.P["large_flat_area_ratio"] * m.total_area
        if any(m.edge(seed, n).etype == "concave" and up(m.faces[n], params) and m.area_of(n) < big
               for n in m.neighbors(seed)):
            recs += list(POCKET_TYPES) + [SLIDE_TYPE]
    recs.append("胶位面")
    seen, out = set(), []
    for r in recs:
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out[:3]
