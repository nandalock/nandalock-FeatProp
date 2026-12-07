"""按规则做区域扩散，不使用数值代价或阈值。

规则对每个邻接面返回动作：

- ``in``：计入特征，并继续从该面扩展；
- ``pass``：只穿越、不计入，并继续从该面扩展；
- ``reject``：不纳入、不继续；
- ``stop``：不纳入、不继续，并在轨迹里记为停止。

扩散是确定性的图遍历：从种子面出发，按邻接顺序扩展；同一面先按 ``pass``
到达、后按 ``in`` 到达时会升级为 ``in`` 并重新扩展，以便规则根据前驱模式
重新判断它的邻接面。
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class GrowthResult:
    feature_type: str
    start: list[int]
    mode: dict[int, str]           # in = 计入特征；pass = 穿越但不计入
    reason: dict[int, str]
    ctx: dict = field(default_factory=dict)
    trace: list[dict] = field(default_factory=list)
    followups: list[dict] = field(default_factory=list)

    def faces(self) -> list[int]:
        return sorted(f for f, m in self.mode.items() if m == "in")

    def passed(self) -> list[int]:
        return sorted(f for f, m in self.mode.items() if m == "pass")

    def log(self) -> list[dict]:
        fs = set(self.faces()) | set(self.passed())
        return [{"face": f, "reason": self.reason[f], "mode": self.mode[f]}
                for f in sorted(fs)]


def grow(model, rule, start: list[int], ctx: dict, labels: dict[int, str],
         passable: set[str]) -> GrowthResult:
    """rule.step(model, frm, to, edge, ctx, frm_mode) -> (mode, reason)。"""
    def entry(face, frm, action, reason, mode, edge=None):
        memberships = model.faces[face].shell_ids
        source = model.faces[frm].shell_ids if frm is not None else ()
        return {"face": face, "from": frm, "action": action, "reason": reason, "mode": mode,
                "edge": str(edge) if edge is not None else None,
                "edge_ids": list(edge.edge_ids) if edge is not None else [],
                "shell_ids": list(memberships),
                "entered_shell_ids": [i for i in memberships if i not in source]}

    mode = {f: "in" for f in start}
    reason = {f: "SEED" for f in start}
    parent: dict[int, int | None] = {f: None for f in start}
    trace: dict[int, dict] = {
        f: entry(f, None, "seed", "SEED", "in")
        for f in start
    }
    stops: dict[int, dict] = {}
    queue = deque(start)
    queued = set(start)
    route = getattr(rule, "route", None)

    while queue:
        f = queue.popleft()
        queued.discard(f)
        origin = f
        if route is not None:
            # 流道跨过多片孔壁时，用进入孔前的槽段核对出口。
            while mode.get(origin) == "pass":
                nxt = parent.get(origin)
                if nxt is None:
                    break
                origin = nxt

        for nb in model.neighbors(f):
            edge = model.edge(f, nb)
            lab = labels.get(nb)
            if lab is not None and lab not in passable:
                if nb not in mode:
                    stops[nb] = entry(nb, f, "stop", f"LABELED_BARRIER:{lab}", "stop", edge)
                continue                       # 已标注的面 = 屏障
            if route is not None:
                md, rs = route(model, f, nb, edge, ctx, origin, labels)
            elif lab is not None:
                md, rs = "pass", f"LABELED_PASS:{lab}"
            else:
                md, rs = rule.step(model, f, nb, edge, ctx, mode[f])
            if md not in ("in", "pass", "reject", "stop"):
                raise ValueError(f"规则 {rule.name} 返回了未知动作：{md}")

            if md in ("reject", "stop"):
                if nb not in mode:
                    stops[nb] = entry(nb, f, md, rs, md, edge)
                continue

            old = mode.get(nb)
            if old == "in":
                continue
            if old == "pass" and md == "pass":
                continue
            # 新面，或由 pass 升级为 in：记录并继续扩展。
            mode[nb] = md
            reason[nb] = rs
            parent[nb] = f
            trace[nb] = entry(nb, f, "accept" if md == "in" else "pass", rs, md, edge)
            stops.pop(nb, None)
            if nb not in queued:
                queue.append(nb)
                queued.add(nb)

    combined = list(trace.values()) + list(stops.values())
    combined.sort(key=lambda x: (x["face"], x["action"]))
    return GrowthResult(rule.name, list(start), mode, reason, ctx, combined)
