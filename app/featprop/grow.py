"""按代价从低到高的区域生长（瓶颈代价 Dijkstra）。

每个面得到一个瓶颈代价 b(f)：从种子到它的所有路径中，路径上最大单步代价的最小值。
区域(τ) = {f | b(f) ≤ τ 且 f 被“吸收”}；调阈值只需重新过滤，不必重新生长。
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

INF = math.inf


@dataclass
class GrowthResult:
    feature_type: str
    start: list[int]
    bottleneck: dict[int, float]
    mode: dict[int, str]           # in = 计入特征；pass = 穿越但不计入
    reason: dict[int, str]
    presets: list[float]
    tau: float
    ctx: dict = field(default_factory=dict)

    def faces(self, tau: float | None = None) -> list[int]:
        t = self.tau if tau is None else tau
        return sorted(f for f, b in self.bottleneck.items() if b <= t + 1e-9 and self.mode[f] == "in")

    def passed(self, tau: float | None = None) -> list[int]:
        t = self.tau if tau is None else tau
        return sorted(f for f, b in self.bottleneck.items() if b <= t + 1e-9 and self.mode[f] == "pass")

    def pending_patches(self, model, band: float, tau: float | None = None) -> list[dict]:
        """挂起面：代价落在 (τ, τ+band] 的面，按相邻关系成片。"""
        t = self.tau if tau is None else tau
        pend = {f for f, b in self.bottleneck.items() if t + 1e-9 < b <= t + band and self.mode[f] == "in"}
        patches, seen = [], set()
        for f in sorted(pend, key=lambda x: self.bottleneck[x]):
            if f in seen:
                continue
            comp, stack = [], [f]
            seen.add(f)
            while stack:
                x = stack.pop()
                comp.append(x)
                for nb in model.neighbors(x):
                    if nb in pend and nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
            patches.append({"faces": sorted(comp), "cost": min(self.bottleneck[x] for x in comp)})
        return sorted(patches, key=lambda p: p["cost"])

    def levels(self) -> list[float]:
        """所有能改变结果的阈值档位（用于 +/- 键逐档调阈值）。"""
        return sorted({round(b, 6) for f, b in self.bottleneck.items() if b < INF})

    def log(self, tau: float | None = None) -> list[dict]:
        fs = set(self.faces(tau)) | set(self.passed(tau))
        return [{"face": f, "reason": self.reason[f], "cost": round(self.bottleneck[f], 4), "mode": self.mode[f]}
                for f in sorted(fs)]


def grow(model, rule, start: list[int], ctx: dict, labels: dict[int, str], passable: set[str],
         max_cost: float) -> GrowthResult:
    """rule.cost(model, frm, to, edge, ctx, frm_mode) -> (cost, mode, reason)"""
    b = {f: 0.0 for f in start}
    mode = {f: "in" for f in start}
    reason = {f: "SEED" for f in start}
    heap = [(0.0, f) for f in start]
    heapq.heapify(heap)
    done = set()
    while heap:
        bf, f = heapq.heappop(heap)
        if f in done or bf > b.get(f, INF):
            continue
        done.add(f)
        for nb in model.neighbors(f):
            if nb in done:
                continue
            lab = labels.get(nb)
            if lab is not None:
                if lab in passable:
                    c, md, rs = 0.0, "pass", f"LABELED_PASS:{lab}"
                else:
                    continue                       # 已标注的面 = 屏障
            else:
                c, md, rs = rule.cost(model, f, nb, model.edge(f, nb), ctx, mode[f])
            if c == INF:
                continue
            nbv = max(bf, c)
            if nbv > max_cost:
                continue
            if nbv < b.get(nb, INF):
                b[nb], mode[nb], reason[nb] = nbv, md, rs
                heapq.heappush(heap, (nbv, nb))
    return GrowthResult(rule.name, list(start), b, mode, reason, list(rule.presets), rule.presets[0], ctx)
