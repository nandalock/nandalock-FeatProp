"""各特征规则包：种子归一化 + 单步代价（吸收 / 穿越 / 停止）。

代价约定：0 = 确定属于；0.1–0.6 = 可能属于（由 Tab 预设或 +/- 阈值决定）；
1.0 = 软边界（只会出现在挂起面里）；INF = 硬边界。
"""
from __future__ import annotations

import math

import numpy as np

from .geometry import Model
from .grow import INF

POCKET_TYPES = ("坑位", "镶件位", "行位槽")


# ------------------------------------------------------------------ 公共判据
def up(f, params) -> bool:
    return f.nz >= params["geometry"]["up_facing_nz"]


def wall_angle_to_horizontal(f) -> float:
    return 90.0 - float(np.mean(f.slope_alpha))


def group_wrap(m: Model, f) -> float:
    g = m.coaxial.get(f.id)
    if g is None:
        return 0.0
    return sum(m.faces[x].wrap_deg or 0 for x in m.coaxial_groups[g] if m.faces[x].stype == "cylinder")


def hole_like(m: Model, f, params, max_r: float | None = None) -> bool:
    hp = params["features"]["孔"]
    r_lim = hp["max_radius"] if max_r is None else max_r
    return (f.stype in ("cylinder", "cone") and bool(f.concave) and not f.fillet
            and f.id in m.coaxial and (f.radius or 0) <= r_lim
            and group_wrap(m, f) >= hp["min_group_wrap_deg"])


def vertical_axis(f) -> bool:
    return f.axis_dir is not None and abs(f.axis_dir[2]) > 0.9


def runner_like(f, params) -> bool:
    rp = params["features"]["流道"]
    if f.stype == "torus" and f.concave:
        return True
    return (f.stype == "cylinder" and bool(f.concave) and not f.fillet
            and abs(f.axis_dir[2]) <= rp["axis_horizontal_max_nz"]
            and rp["radius_range"][0] <= f.radius <= rp["radius_range"][1]
            and rp["wrap_range_deg"][0] <= (f.wrap_deg or 0) <= rp["wrap_range_deg"][1])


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
        self.P = params["features"][self.name]
        self.presets = self.P["presets"]
        self.passable = set(self.P.get("passable", []))

    def normalize(self, m: Model, seed: int, session) -> tuple[list[int], dict]:
        return [seed], {}

    def cost(self, m, frm, to, e, ctx, frm_mode):
        return INF, "in", "STOP"


# ------------------------------------------------------------------ 孔
class HoleRule(Rule):
    name = "孔"

    def normalize(self, m, seed, session):
        f = m.faces[seed]
        if f.stype == "plane":                        # 点到孔底 → 找相邻孔壁
            cands = [m.faces[n] for n in m.neighbors(seed) if hole_like(m, m.faces[n], self.params)]
            if not cands:
                raise ValueError("种子面附近没有孔壁")
            f = min(cands, key=lambda x: x.radius)
        elif f.stype == "cone":                       # 点到钻尖/倒角 → 取同轴组内最小半径圆柱
            g = m.coaxial.get(f.id)
            cyl = [m.faces[x] for x in m.coaxial_groups.get(g, []) if m.faces[x].stype == "cylinder"]
            if cyl:
                f = min(cyl, key=lambda x: x.radius)
        if not hole_like(m, f, self.params):
            raise ValueError("种子面不是孔（需为凹圆柱/圆锥，且同轴组总包角足够）")
        g = m.coaxial[f.id]
        r = f.radius
        tol = self.P["radius_tol"]
        core = [x for x in m.coaxial_groups[g]
                if m.faces[x].stype == "cylinder" and abs(m.faces[x].radius - r) <= tol]
        ctx = {"group": g, "core_r": r, "axis_dir": f.axis_dir, "axis_loc": f.axis_loc,
               "group_rmax": max(radial_max(m.faces[x], f.axis_loc, f.axis_dir) for x in m.coaxial_groups[g])}
        return core, ctx

    def cost(self, m, frm, to, e, ctx, frm_mode):
        t = m.faces[to]
        tol = self.P["radius_tol"]
        if m.coaxial.get(to) == ctx["group"]:
            if t.stype == "cylinder":
                if abs(t.radius - ctx["core_r"]) <= tol:
                    return 0.0, "in", "COAXIAL_GROUP"
                return 0.5, "in", "COUNTERBORE"
            if t.stype == "cone":
                if radial_max(t, ctx["axis_loc"], ctx["axis_dir"]) <= ctx["core_r"] + tol:
                    return 0.0, "in", "DRILL_TIP"
                return 0.5, "in", "COUNTERSINK"
        if t.stype == "plane" and abs(float(np.dot(t.normal, ctx["axis_dir"]))) > 0.99:
            rmax = radial_max(t, ctx["axis_loc"], ctx["axis_dir"])
            if rmax <= ctx["core_r"] + tol:
                return 0.1, "in", "HOLE_BOTTOM"
            if rmax <= ctx["group_rmax"] + tol:
                return 0.5, "in", "COUNTERBORE_STEP"
        return INF, "in", "STOP"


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
        return [cur.id], {"floor": cur.id, "floor_z": cur.zmax}

    def cost(self, m, frm, to, e, ctx, frm_mode):
        t, f = m.faces[to], m.faces[frm]
        if t.outer_wall or t.facing_down:
            return INF, "in", "OUTER"
        if e.etype == "convex":
            return INF, "in", "CONVEX_RIM"
        floor_level = t.zmax <= ctx["floor_z"] + 1e-3
        if e.etype == "tangent":
            if t.fillet and t.concave:
                return 0.1, "in", "FILLET"
            if f.fillet and not up(t, self.params):
                return 0.1, "in", "FILLET_CHAIN"
            if f.fillet and up(t, self.params) and floor_level:
                return 0.1, "in", "FLOOR_VIA_FILLET"
            if not up(t, self.params):
                return 0.4, "in", "TANGENT_WALL"
            return INF, "in", "TANGENT_STOP"
        # concave
        if up(t, self.params) and not t.fillet:
            if floor_level:
                return 0.0, "in", "FLOOR"
            return 0.5, "in", "STEP_LEDGE"
        return 0.0, "in", "CONCAVE_WALL"


# ------------------------------------------------------------------ 虎口
class TigerRule(Rule):
    name = "虎口"

    def wall_ok(self, f) -> bool:
        lo, hi = self.P["side_wall_angle_to_horizontal"]
        return (not up(f, self.params)) and lo <= wall_angle_to_horizontal(f) <= hi

    def normalize(self, m, seed, session):
        f = m.faces[seed]
        if up(f, self.params):
            etypes = [m.edge(seed, n).etype for n in m.neighbors(seed)]
            female = etypes.count("concave") > etypes.count("convex")
            return [seed], {"female": female, "top_z": f.zmax}
        tops = [m.faces[n] for n in m.neighbors(seed)
                if m.edge(seed, n).etype == "convex" and up(m.faces[n], self.params) and m.faces[n].zmin >= f.zmax - 1e-3]
        if tops:
            t = max(tops, key=lambda x: x.area)
            return [t.id], {"female": False, "top_z": t.zmax}
        floors = [m.faces[n] for n in m.neighbors(seed)
                  if m.edge(seed, n).etype == "concave" and up(m.faces[n], self.params) and m.faces[n].zmax <= f.zmin + 1e-3]
        if floors:
            t = max(floors, key=lambda x: x.area)
            return [t.id], {"female": True, "top_z": t.zmax}
        raise ValueError("种子面周围没有找到虎口的台顶或底面")

    def cost(self, m, frm, to, e, ctx, frm_mode):
        t = m.faces[to]
        if t.outer_wall or t.facing_down:
            return INF, "in", "OUTER"
        if e.etype == "tangent" and t.fillet:
            return 0.1, "in", "FILLET"
        if up(t, self.params) and not t.fillet:
            return INF, "in", "ADJ_PARTING" if not ctx["female"] else "RIM"
        if self.wall_ok(t):
            return 0.0, "in", "SIDE_WALL"
        return 1.0, "in", "WALL_ANGLE_OUT"


# ------------------------------------------------------------------ 流道
class RunnerRule(Rule):
    name = "流道"

    def normalize(self, m, seed, session):
        f = m.faces[seed]
        if not runner_like(f, self.params):
            cands = [m.faces[n] for n in m.neighbors(seed) if runner_like(m.faces[n], self.params)]
            if not cands:
                raise ValueError("种子面不是流道面（需为沿 XY 延伸的凹圆柱/圆环，或其相邻面）")
            f = cands[0]
        return [f.id], {"radius": f.radius}

    def _bridge_hole(self, m, t) -> bool:
        return t.stype == "cylinder" and bool(t.concave) and vertical_axis(t) and hole_like(m, t, self.params)

    def cost(self, m, frm, to, e, ctx, frm_mode):
        t = m.faces[to]
        rp = self.P
        if t.outer_wall or t.facing_down:
            return INF, "in", "OUTER"
        if frm_mode == "pass":
            if runner_like(t, self.params) and abs(t.radius - ctx["radius"]) <= 0.05:
                return rp["bridge_cost"], "in", "BRIDGE_REJOIN"
            return INF, "in", "STOP"
        if self._bridge_hole(m, t):
            return rp["bridge_cost"], "pass", "BRIDGE_HOLE"
        if t.stype == "cone":
            return INF, "in", "END_TAPER"
        if e.etype == "convex":
            return INF, "in", "CONVEX_RIM"
        if runner_like(t, self.params):
            if t.stype == "torus" or abs(t.radius - ctx["radius"]) <= 0.05:
                return 0.0, "in", "RUNNER"
            return 0.4, "in", "RUNNER_RADIUS_CHANGE"
        if t.stype == "plane" and t.area <= rp["trapezoid_plane_max_area"] and (
                not up(t, self.params) or (e.etype == "concave" and t.zmax < m.faces[frm].zmax + 1e-3)):
            return 0.2, "in", "TRAPEZOID_OR_END"
        if e.etype == "tangent" and not up(t, self.params):
            return 0.3, "in", "TANGENT_CHANNEL"
        return INF, "in", "STOP"


# ------------------------------------------------------------------ 刻字
def text_clusters(m: Model, params) -> list[list[int]]:
    tp = params["features"]["刻字"]
    lo, hi = tp["depth_range"]

    def small(f):
        dim = float(np.max(f.bbox_max - f.bbox_min))
        if f.outer_wall or f.area > tp["face_max_area"] or dim > tp["face_max_dim"]:
            return False
        if abs(f.nz) < 0.05:
            return f.zmax - f.zmin <= hi + 1e-6
        return f.nz > 0.99

    sm = {fid for fid, f in m.faces.items() if small(f)}
    comps, seen = [], set()
    for fid in sorted(sm):
        if fid in seen:
            continue
        comp, st = [], [fid]
        seen.add(fid)
        while st:
            x = st.pop()
            comp.append(x)
            for nb in m.neighbors(x):
                if nb in sm and nb not in seen:
                    seen.add(nb)
                    st.append(nb)
        verts = [m.faces[x] for x in comp if abs(m.faces[x].nz) < 0.05]
        hors = [m.faces[x] for x in comp if m.faces[x].nz > 0.99]
        if not verts or not hors:
            continue
        depth = max(v.zmax for v in verts) - min(v.zmin for v in verts)
        if lo <= depth <= hi:
            comps.append(sorted(comp))

    # 字符簇按 XY 间距合并为同一刻字特征
    def box(c):
        pts = np.array([[m.faces[x].bbox_min, m.faces[x].bbox_max] for x in c]).reshape(-1, 3)
        return pts.min(0), pts.max(0)

    groups = [list(c) for c in comps]
    merged = True
    while merged:
        merged = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                (a0, a1), (b0, b1) = box(groups[i]), box(groups[j])
                gap = np.maximum(0, np.maximum(a0[:2] - b1[:2], b0[:2] - a1[:2]))
                if float(np.linalg.norm(gap)) <= tp["merge_gap"] and abs(a1[2] - b1[2]) <= 0.5:
                    groups[i] = sorted(groups[i] + groups[j])
                    del groups[j]
                    merged = True
                    break
            if merged:
                break
    return groups


class TextRule(Rule):
    name = "刻字"

    def normalize(self, m, seed, session):
        for g in session.text_groups:
            if seed in g:
                return list(g), {"group": set(g)}
        raise ValueError("种子面不在任何刻字小面簇内（检查深度范围与小面尺寸参数）")

    def cost(self, m, frm, to, e, ctx, frm_mode):
        if to in ctx["group"]:
            return 0.0, "in", "TEXT_CLUSTER"
        return INF, "in", "STOP"


# ------------------------------------------------------------------ 胶位面
class GlueRule(Rule):
    name = "胶位面"

    def normalize(self, m, seed, session):
        return [seed], {"text_faces": {f for g in session.text_groups for f in g}}

    def cost(self, m, frm, to, e, ctx, frm_mode):
        t = m.faces[to]
        if t.outer_wall or t.facing_down:
            return INF, "in", "OUTER"
        if (t.stype in ("cylinder", "cone") and vertical_axis(t)
                and hole_like(m, t, self.params, self.P["hole_max_radius"])):
            return 0.0, "pass", "HOLE_PASS"
        if to in ctx["text_faces"]:
            return 0.0, "pass", "TEXT_PASS"
        c = e.bend_deg / 180.0
        if (t.stype == "plane" and t.nz > 0.999
                and t.area >= self.P["large_flat_area_ratio"] * m.total_area):
            return c + self.P["large_flat_penalty"], "in", "LARGE_FLAT_SUSPECT_PARTING"
        return c, "in", "TANGENT" if e.etype == "tangent" else f"EDGE_{e.etype.upper()}"


# ------------------------------------------------------------------ 分型面（补集）
class PartingRule(Rule):
    name = "分型面"

    def ok(self, m, t, session) -> bool:
        return (t.nz >= self.P["min_up_nz"] and not t.outer_wall
                and not hole_like(m, t, self.params) and t.id not in session.labels)

    def normalize(self, m, seed, session):
        glue = [f for f, lab in session.labels.items() if lab == "胶位面"]
        if not glue:
            raise ValueError("请先标注胶位面，分型面按补集生成")
        start = sorted({n for g in glue for n in m.neighbors(g) if self.ok(m, m.faces[n], session)})
        if not start:
            raise ValueError("胶位面周边没有可作为分型面的候选面")
        return start, {"session": session}

    def cost(self, m, frm, to, e, ctx, frm_mode):
        t = m.faces[to]
        if not self.ok(m, t, ctx["session"]):
            return INF, "in", "STOP"
        return e.bend_deg / 180.0, "in", "COMPLEMENT"


RULES = {"孔": HoleRule, "坑位": PocketRule, "镶件位": PocketRule, "行位槽": PocketRule,
         "虎口": TigerRule, "流道": RunnerRule, "刻字": TextRule, "胶位面": GlueRule, "分型面": PartingRule}


def make_rule(ftype: str, params: dict) -> Rule:
    if ftype not in RULES:
        raise ValueError(f"未知特征类型：{ftype}")
    return RULES[ftype](params, ftype)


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
        if f.slope_class == "浅滩面" and f.stype in ("plane", "cone"):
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
    if runner_like(f, params):
        recs.append("流道")
    et = [m.edge(seed, n).etype for n in m.neighbors(seed)]
    tiger = TigerRule(params)
    if up(f, params) and et:
        if et.count("concave") > et.count("convex"):
            recs += list(POCKET_TYPES)
        elif any(tiger.wall_ok(m.faces[n]) for n in m.neighbors(seed)):
            recs.append("虎口")
    elif not up(f, params):
        if any(m.edge(seed, n).etype == "concave" and up(m.faces[n], params) for n in m.neighbors(seed)):
            recs += list(POCKET_TYPES)
        if tiger.wall_ok(f):
            recs.append("虎口")
    recs.append("胶位面")
    seen, out = set(), []
    for r in recs:
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out[:3]
