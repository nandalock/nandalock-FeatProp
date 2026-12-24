"""分型面：按胶位轮廓分组寻找种子，沿连续曲面扩散，在退让带处截断。"""
from __future__ import annotations

from math import cos, radians, sqrt

import numpy as np

from .grow import grow
from .parting_glue import glue_from_step


def components(nodes, links):
    seen = set()
    for root in sorted(nodes):
        if root in seen:
            continue
        queue = [root]
        seen.add(root)
        for i in queue:
            for j in links(i):
                if j in nodes and j not in seen:
                    seen.add(j)
                    queue.append(j)
        yield queue


def _bend(edge):
    # 独立曲面壳的法向可能相反，取两切平面的夹角。
    return min(edge.bend_deg, 180.0 - edge.bend_deg)


def _ratio(a, b):
    return min(a, b) / max(a, b, 1e-9)


class PartingSearch:
    def __init__(self, session):
        from .features import hole_like
        self.session = session
        self.params = session.params
        self.m = m = session.m
        self.f = m.faces
        self.p = p = session.params["features"]["分型面"]
        self.labels = session.labels
        self.pull = np.asarray(self.params["pull_direction"], dtype=float)
        if self.pull.shape != (3,) or not np.isfinite(self.pull).all() or not np.any(self.pull):
            raise ValueError("开模方向必须为非零三维向量")
        self.pull = self.pull / np.linalg.norm(self.pull)
        self.glue = {i for i, label in self.labels.items() if label == "胶位面"}
        self.source = "session"
        if not self.glue:
            self.source = "step"
            if session._parting_glue is None:
                session._parting_glue = glue_from_step(m, p["glue_rgb"])
            self.glue = set(session._parting_glue).difference(self.labels)
        if not self.glue:
            raise ValueError("请先确认胶位面，或加载带胶位面颜色的 STEP")
        self.scale = max(1.0, float(min((m.bbox_max - m.bbox_min)[:2])))
        self.nz = {i: abs(f.nz) for i, f in m.faces.items()}
        self.area = {i: max(0., f.area) for i, f in m.faces.items()}
        self.allowed = {i for i, f in m.faces.items() if i not in self.glue
                        and i not in self.labels and not f.outer_wall
                        and self.area[i] > 1e-8 and not hole_like(m, f, session.params)}
        # 已确认行位槽保存的可靠倒角种子留给避空面二次扩散。行位槽孔口倒角不在
        # 该列表中；这里只按已确认行位槽记录判断，不依赖面号或颜色。
        self.slide_chamfer = set()
        records = getattr(session, "records", {}) or {}
        if isinstance(records, dict):
            records = records.values()
        for rec in records:
            if not isinstance(rec, dict) or rec.get("feature_type") != "行位槽":
                continue
            attrs = rec.get("attributes") or {}
            if not isinstance(attrs, dict):
                attrs = {}
            reliable = None
            for key in ("clearance_reliable_seed_faces", "clearance_seed_face_ids"):
                if key in rec:
                    reliable = rec.get(key)
                    break
            if reliable is None:
                reliable = attrs.get("reliable_chamfer_faces")
            if reliable is None:
                reliable = (set(attrs.get("chamfer_faces") or ())
                            - set(attrs.get("hole_chamfer_faces") or ()))
            self.slide_chamfer.update(int(x) for x in (reliable or ())
                                      if int(x) in m.faces)
        self.contact = {i: [m.edge(i, j) for j in m.neighbors(i) if j in self.glue]
                        for i in self.allowed}
        self.rim = {i for i in self.allowed if self.contact[i]}
        self.near = set(self.rim)
        frontier = self.rim
        for _ in range(1, p["remote_hops"]):
            frontier = {j for i in frontier for j in m.neighbors(i)
                        if j in self.allowed and j not in self.near}
            self.near.update(frontier)
        self.cos_limit = cos(radians(p["patch_normal_deg"]))
        self.smooth = {i: [] for i in self.allowed}
        for e in m.edges.values():
            if e.a in self.allowed and e.b in self.allowed and _bend(e) <= p["smooth_deg"]:
                self.smooth[e.a].append(e.b)
                self.smooth[e.b].append(e.a)
        # 胶位包围的封闭小岛只降分。面积较大的独立壳仍可产生种子。
        self.islands = set()
        for part in components(set(m.faces) - self.glue, m.neighbors):
            if sum(self.area[i] for i in part) < p["island_ratio"] * self.scale**2:
                self.islands.update(part)
        # 有些 STEP 壳方向反转。仅阻断从窄接头翻到整块无胶位支撑平台的接缝。
        for i in self.allowed:
            self.smooth[i] = [j for j in self.smooth[i] if self._can_join(i, j)]
        self.core = {i for i in self.allowed if self.nz[i] >= p["patch_min_nz"]}
        self.patch = {}
        self.groups = []
        for part in components(self.core, self._along):
            self.patch.update(dict.fromkeys(part, len(self.groups)))
            self.groups.append(part)
        self.rows = [self._describe(part) for part in self.groups]
        self.runner_reviews, self.runner_barriers = {}, {}
        if "流道" in self.labels.values():
            from .parting_runner import review_banks
            self.runner_reviews, self.runner_barriers = review_banks(self)

    def _can_join(self, i, j):
        e = self.m.edge(i, j)
        if e.bend_deg < 90:
            return True
        large, small = sorted((i, j), key=self.area.get, reverse=True)
        area = self.area[large]
        return (large in self.rim or area < self.scale**2 * self.p["unsupported_area_ratio"]
                or e.length >= sqrt(area) * self.p["neck_ratio"]
                or self.area[small] >= area * self.p["neck_area_ratio"])

    def _along(self, i):
        return (j for j in self.smooth[i]
                if abs(self.f[i].normal @ self.f[j].normal) >= self.cos_limit)

    def _describe(self, group):
        members = set(group)
        area = sum(self.area[i] for i in group)
        rim = [e for i in group for e in self.contact[i]]
        contact = sum(e.length for e in rim)
        smooth = sum(e.length for e in rim if _bend(e) <= self.p["smooth_deg"])
        perimeter = sum(self.m.edge(i, j).length for i in group
                        for j in self.m.neighbors(i) if j not in members)
        width = min(sqrt(area), 2 * area / max(perimeter, 1e-6))
        rep = max(group, key=lambda i: (self.area[i] * self.nz[i], -i))
        return dict(face=rep, area=area, width=width, contact=contact, tangent=smooth,
                    count=len(group), nz=self.nz[rep], enclosed=rep in self.islands)

    def _score(self, row, reference):
        a = row["area"]
        width = row["width"]
        contact = row["contact"]
        span = max(sqrt(a), 1e-6)
        size = min(1., span / (self.scale * self.p["span_ratio"]))
        spread = min(1., width / (self.scale * self.p["width_ratio"]))
        tangent = min(1., row["tangent"] / max(.25 * contact, 1e-6))
        continuation = min(1., contact / span)
        # 参考面相似度仅加分，曲面与平面、不同局部高度可共存。
        similarity = 1.
        if reference:
            similarity = (1 - abs(reference["nz"] - row["nz"]) +
                          sqrt(_ratio(width, reference["width"]))) / 2
        score = (25 * (not row["enclosed"]) + 15 * continuation + 10 * tangent
                 + 20 * size + 15 * spread + 10 * similarity + 5 * row["nz"])
        group = self.groups[self.patch[row["face"]]]
        side = {self.labels.get(j) for i in group for j in self.m.neighbors(i)}
        if width < self.scale * self.p["narrow_ratio"] and not row["tangent"]:
            score -= 10
        if side.intersection({"避空面", "排气口", "平面排气口", "曲面排气口"}):
            score += 5
        if side.intersection({"镶件位", "行位槽", "虎口"}):
            score -= 4
        return round(min(100., score), 2)

    def validate(self, i):
        if i not in self.f:
            raise ValueError(f"面号不存在：{i}")
        if i in self.glue:
            raise ValueError("当前面已归为胶位，请点胶位外侧的分型面")
        if i not in self.allowed:
            raise ValueError("请避开已标注面、孔壁和模具外壁")

    def _wall_height(self, i, wall):
        n = self.f[i].normal
        return float((self.f[wall].centroid - self.f[i].centroid) @ n) * np.sign(n @ self.pull)

    def _profile(self, members):
        """在局部支撑切平面上判断侧壁从种子向上还是向下延伸。"""
        p = self.p
        if not members:
            return "ordinary", set()
        width = self._describe(list(members))["width"]
        votes = {}
        for i in sorted(members):
            n = self.f[i].normal
            if abs(n @ self.pull) < p["profile_base_nz"]:
                continue
            for j in self.smooth[i]:
                if j in members:
                    continue
                # 允许底面与壁面之间有一层相切圆弧。
                direct = self.nz[j] <= p["profile_wall_nz"]
                for wall in ([j] if direct else self.smooth[j]):
                    if wall in members or self.nz[wall] > p["profile_wall_nz"]:
                        continue
                    h = self._wall_height(i, wall)
                    if abs(h) < p["profile_height_ratio"] * width:
                        continue
                    weight = self.m.edge(i, j).length
                    if not direct:
                        weight = min(weight, self.m.edge(j, wall).length)
                    if weight > votes.get(wall, (0., 0.))[0]:
                        votes[wall] = weight, h
        total = sum(w for w, _ in votes.values())
        if total > 0 and total >= p["profile_min_span_ratio"] * width:
            for name, sign in (("recess", 1), ("raised", -1)):
                walls = {i for i, (_, h) in votes.items() if h * sign > 0}
                if sum(votes[i][0] for i in walls) >= p["profile_consensus"] * total:
                    return name, walls
        return "ordinary", set()

    def _seed_profiles(self, seeds, support):
        # 手动种子和自动种子共用同一判据。重算时只看仍保留的主体。
        profiles = []
        for idx in sorted({self.patch[i] for i in seeds if i in self.patch}):
            for group in components(support.intersection(self.groups[idx]), self._along):
                members = set(group)
                starts = members.intersection(seeds)
                if starts:
                    kind, walls = self._profile(members)
                    profiles.append((kind, members, walls))
        return profiles

    def _profile_cuts(self, group, walls):
        """在陡壁另一端截断过渡带和无胶位支撑的大平台，保护内侧缓变转弯。"""
        p = self.p
        indices = {self.patch[i] for i in group if i in self.patch}
        lands = {k for k in indices if not self.rows[k]["contact"]
                 and self.rows[k]["nz"] >= p["profile_base_nz"]
                 and self.rows[k]["width"] >= self.scale * p["profile_land_width_ratio"]}
        cuts = set()
        for k in indices - lands:
            if self.rows[k]["contact"]:
                continue
            strip = group.intersection(self.groups[k])
            neighbors = {j for i in strip for j in self.smooth[i] if j in group and j not in strip}
            if walls.isdisjoint(neighbors):
                continue
            for land in lands.intersection(self.patch.get(j) for j in neighbors):
                if self.rows[k]["width"] <= self.rows[land]["width"] * p["profile_strip_ratio"]:
                    cuts.update(strip)
                    cuts.update(group.intersection(self.groups[land]))
        return cuts

    def _across_channel(self, group, support, width):
        """两条槽唇近似共面且中间有明显槽深。每个槽面只投一次票。"""
        p = self.p
        bridges = {j for i in group for j in self.m.neighbors(i)
                   if j not in group and j not in support and j not in self.glue
                   and self.labels.get(j) != "流道" and j not in self.runner_barriers}
        votes = 0
        low, high = p["channel_depth_range"]
        for j in bridges:
            other = support.intersection(self.m.neighbors(j))
            if not other or self.f[j].outer_wall or not len(getattr(self.f[j], "samples", ())):
                continue
            def longest(ids):
                return max(ids, key=lambda i: (self.m.edge(i, j).length, -i))

            i, b = longest(group.intersection(self.m.neighbors(j))), longest(other)
            lips = [self.m.edge(i, j), self.m.edge(b, j)]
            if any(_bend(e) < p["channel_lip_bend_deg"] for e in lips):
                continue
            n = self.f[i].normal
            if abs(n @ self.f[b].normal) < p["channel_normal_cos"]:
                continue
            ends = [[v for k in e.edge_ids for v in self.m.topology_edges[k].endpoints] for e in lips]
            if not all(ends):
                continue
            u, v = [np.mean(points, axis=0) for points in ends]
            span = np.linalg.norm(v - u)
            if not 0 < span <= width * p["channel_max_width_ratio"]:
                continue
            if abs(n @ (v - u)) > p["channel_offset_ratio"] * span:
                continue
            depth = np.max(((u - self.f[j].samples) @ n) * np.sign(n @ self.pull))
            if low <= depth / span <= high:
                votes += 1
        return votes

    def _indirect_seeds(self, candidates, ref):
        """只从第一轮主体出发。支持被槽隔开或经陡壁接到胶位的种子。"""
        chosen = {self.patch[x["face"]] for x in candidates if x["auto"] and x["face"] in self.patch}
        support = {i for idx in chosen for i in self.groups[idx]}
        p = self.p
        for idx, row in enumerate(self.rows):
            if (idx in chosen or idx in self.runner_reviews
                    or not self.runner_barriers.keys().isdisjoint(self.groups[idx])
                    or row["contact"] or row["enclosed"]
                    or row["nz"] < p["profile_base_nz"]
                    or row["width"] < self.scale * p["channel_min_width_ratio"]
                    or row["area"] > self.scale**2 * p["channel_max_area_ratio"]):
                continue
            group = set(self.groups[idx])
            votes = (self._across_channel(group, support, row["width"])
                     if row["count"] >= p["channel_min_faces"] else 0)
            if votes >= p["channel_min_links"]:
                source = "channel"
            else:
                kind, walls = self._profile(group)
                # 坑底/台顶本身可以远离胶位，但多张同向壁必须接到胶位，
                # 且壁面在不同位置接回已选分型主体，不能仅凭形状收进普通凹槽。
                # 同一支撑被 STEP 拆成多张面时只算一次，防止把独立凹槽当成分型。
                anchors = {self.patch[j] for i in walls for j in self.m.neighbors(i)
                           if j in support and _bend(self.m.edge(i, j)) >= p["step_bend_deg"]}
                if (kind == "ordinary" or len(walls & self.rim) < p["profile_min_walls"]
                        or len(anchors) < p["profile_min_anchors"]):
                    continue
                source = "wall"
            score = min(100., self._score(row, ref) + p["indirect_score_bonus"])
            candidates.append(dict(face=row["face"], score=score, patch_faces=row["count"],
                                   manual=False, auto=score >= p["seed_min_score"],
                                   source=source, channel_links=votes))

    def _profile_rim(self, profiles, available, roles):
        """仅补与胶位共边、由同一局部主体多段支撑的陡壁，不经补入面再扩散。"""
        p = self.p
        for kind, base, _ in profiles:
            if kind == "ordinary":
                continue
            sign = 1 if kind == "recess" else -1
            candidates = {w for i in base for w in self.smooth[i]
                          if w in available and w in self.rim and w not in roles
                          and self.nz[w] <= p["profile_wall_nz"]}
            for w in candidates:
                links = base.intersection(self.smooth[w])
                if len(links) < p["profile_min_anchors"]:
                    continue
                if any(self.f[j].outer_wall for j in self.m.neighbors(w)):
                    continue
                length = sum(self.m.edge(i, w).length for i in links)
                if length < sqrt(self.area[w]) * p["profile_rim_span"]:
                    continue
                if all(self._wall_height(i, w) * sign > 0 for i in links):
                    roles[w] = "PARTING_PROFILE_WALL"

    def _turn_regions(self, available, support, profiles, shoulders):
        """先分离有明确凹凸趋势的口沿，再按局部支撑范围检查规模。"""
        p = self.p
        fringe = {j for i in support for j in self.smooth[i] if j in available and j not in support}
        for raw in components(available - support, self.smooth.get):
            if fringe.isdisjoint(raw):
                continue
            group = set(raw)
            evidence = [(kind, base, walls) for kind, base, walls in profiles
                        if kind != "ordinary" and len(group & walls) >= p["profile_min_walls"]
                        and any(j in base for i in group for j in self.smooth[i])]
            cuts = set()
            if len(group) > p["turn_max_faces"] or sum(self.area[i] for i in group) > self.scale**2 * p["turn_area_ratio"]:
                for _, _, walls in evidence:
                    cuts.update(self._profile_cuts(group, walls))
            shoulders.update(cuts)
            for part in components(group - cuts, self.smooth.get):
                if fringe.isdisjoint(part):
                    continue
                links = {a for i in part for a in self.smooth[i] if a in support}
                limit = self.scale**2 * p["turn_area_ratio"]
                reason = "PARTING_TURN"
                # 多处支撑和胶位边界共同证明这是同一片凹/凸分型带。
                if cuts and not self.rim.isdisjoint(part):
                    for kind, base, walls in evidence:
                        if (len(walls.intersection(part)) >= p["profile_min_walls"]
                                and not base.isdisjoint(links)):
                            limit = max(limit, sum(self.area[i] for i in base) * p["profile_area_ratio"])
                            reason = "PARTING_BOWL" if kind == "recess" else "PARTING_RISE"
                            break
                area = sum(self.area[i] for i in part)
                if len(part) <= p["turn_max_faces"] and area <= limit:
                    yield part, links, area, reason

    def _reference_patch(self, face):
        """点在陡壁时，用同一凹凸区域内的底面或顶面作相似度参考，保留实际点击面。"""
        if face in self.patch:
            return self.rows[self.patch[face]]
        if face is None:
            return None
        weights = {}
        for j in self.smooth[face]:
            for i in (j, *self.smooth[j]):
                if i not in self.patch or self.nz[i] < self.p["profile_base_nz"]:
                    continue
                length = self.m.edge(face, j).length
                if i != j:
                    length = min(length, self.m.edge(j, i).length)
                idx = self.patch[i]
                weights[idx] = max(weights.get(idx, 0.), length)
        for idx in sorted(weights, key=lambda k: (-weights[k], k)):
            _, walls = self._profile(set(self.groups[idx]))
            if face in walls:
                return self.rows[idx]
        return dict(nz=self.nz[face], width=sqrt(self.area[face]))

    @staticmethod
    def _profile_names(profiles, seeds):
        names = dict.fromkeys(seeds, "ordinary")
        for kind, base, walls in profiles:
            for i in names.keys() & (base | walls):
                names[i] = kind
        return names

    def search(self, reference):
        if reference is not None:
            self.validate(reference)
        ref = self._reference_patch(reference)
        candidates = []
        for idx, row in enumerate(self.rows):
            manual = reference is not None and idx == self.patch.get(reference)
            review = self.runner_reviews.get(idx)
            if review is not None:
                # 每侧独立竞争。普通胶位接触、远程候选和跨槽补种均不能绕开复核。
                candidates.append(dict(
                    face=reference if manual else row["face"], score=review["parting"],
                    patch_faces=row["count"], manual=manual, auto=manual or review["supported"],
                    source="runner_side", runner_side=review))
                continue
            if not manual and not self.runner_barriers.keys().isdisjoint(self.groups[idx]):
                continue
            # 当胶位被窄带隔开时，要求大面积、足够宽、由多片组成且仍靠近轮廓。
            remote = (not row["contact"] and not row["enclosed"]
                      and row["area"] >= self.scale**2 * self.p["remote_area_ratio"]
                      and row["width"] >= self.scale * self.p["remote_width_ratio"]
                      and row["count"] >= self.p["remote_min_faces"]
                      and not self.near.isdisjoint(self.groups[idx]))
            if not (manual or row["contact"] or remote):
                continue
            score = min(100., self._score(row, ref) + (8 if remote else 0))
            candidates.append(dict(face=reference if manual else row["face"], score=score,
                                   patch_faces=row["count"], manual=manual,
                                   auto=manual or score >= self.p["seed_min_score"]))
        if reference is not None and reference not in self.patch:
            candidates.append(dict(face=reference, manual=True, auto=True, score=100., patch_faces=1))
        self._indirect_seeds(candidates, ref)
        candidates.sort(key=lambda x: (not x["manual"], -x["score"], x["face"]))
        seeds = [x["face"] for x in candidates if x["auto"]]
        kinds = self._profile_names(self._seed_profiles(seeds, self.core), seeds)
        for item in candidates:
            if item["auto"]:
                item["profile"] = kinds.get(item["face"], "ordinary")
        return dict(seeds=seeds, candidates=candidates, glue_face_count=len(self.glue),
                    glue_source=self.source, runner_side_barriers=self.runner_barriers)

    def _setback(self, a, b):
        """在共边两端沿局部法向量比较下一条边，识别稳定的台阶偏移。"""
        incoming = self.m.edge(a, b)
        if _bend(incoming) < self.p["step_bend_deg"]:
            return False
        for c in self.m.neighbors(b):
            if c == a or c in self.glue:
                continue
            if abs(self.f[a].normal @ self.f[c].normal) < self.p["step_parallel_cos"]:
                continue
            outgoing = self.m.edge(b, c)
            if _ratio(incoming.length, outgoing.length) < .55:
                continue
            for x in incoming.edge_ids:
                start = self.m.topology_edges[x].endpoints
                if len(start) != 2:
                    continue
                u = np.asarray(start)
                for y in outgoing.edge_ids:
                    end = self.m.topology_edges[y].endpoints
                    if len(end) != 2:
                        continue
                    v = np.asarray(end)
                    if np.linalg.norm(v[::-1] - u) < np.linalg.norm(v - u):
                        v = v[::-1]
                    delta = v - u
                    offsets = np.abs(delta @ self.f[a].normal)
                    if (min(offsets) > self.p["offset_tol"]
                            and min(offsets) >= self.p["offset_consistency"] * max(offsets)
                            and np.linalg.norm(delta, axis=1).max() < incoming.length * .5):
                        return True
        return False

    def _convex_section(self, a, strip, wall):
        """沿入口共边取多个截面。以开模侧统一支撑法向，避免反向壳颠倒凹凸。"""
        from .chamfer import _fit_circle, _slice_points, _support_normal_near, _unit

        p = self.p
        entry, exit_edge = self.m.edge(a, strip[0]), self.m.edge(strip[-1], wall)
        if not entry.edge_ids or not exit_edge.edge_ids:
            return False
        limit = cos(radians(p["wall_turn_min_deg"]))
        if abs(self.f[a].normal @ self.f[wall].normal) > limit:
            return False
        seam = max((self.m.topology_edges[k] for k in entry.edge_ids), key=lambda e: e.length)
        if len(seam.endpoints) != 2 or seam.closed:
            return False
        x, y = np.asarray(seam.endpoints)
        tangent = _unit(y - x)
        if not tangent.any():
            return False
        votes = 0
        for position in p["wall_section_positions"]:
            origin = x + position * (y - x)
            normal = _support_normal_near(self.f[a], origin, self.f[a].normal)
            normal = _unit(normal - tangent * (normal @ tangent))
            if abs(normal @ self.pull) < p["wall_support_min_nz"]:
                continue
            if normal @ self.pull < 0:
                normal = -normal
            width = np.cross(tangent, normal)
            sections = [np.asarray(_slice_points(self.f[i], origin, tangent, width, normal, 0.))
                        for i in strip]
            if any(len(pts) < 2 for pts in sections):
                continue
            points = np.concatenate(sections)
            fit = _fit_circle(points)
            if not fit or fit["residual"] > p["wall_fit_error_ratio"] * fit["radius"]:
                continue
            # 从入口至出口的累积转角必须足够大，且圆心位于入口切平面内侧。
            start = min(sections[0], key=np.linalg.norm)
            end = max(sections[-1], key=lambda v: np.linalg.norm(v - start))
            chord = np.linalg.norm(end - start)
            if chord > p["wall_chord_span_ratio"] * min(seam.length, exit_edge.length):
                continue
            radial_in = _unit(start - fit["center"])
            radial_out = _unit(end - fit["center"])
            if radial_in[1] < p["wall_radial_cos"] or radial_in @ radial_out > limit:
                continue
            point = origin + width * end[0] + normal * end[1]
            outer = _support_normal_near(self.f[wall], point, self.f[wall].normal)
            if abs(outer @ (width * radial_out[0] + normal * radial_out[1])) >= p["wall_radial_cos"]:
                votes += 1
                if votes >= p["wall_section_min_votes"]:
                    return True
        return False

    def _turn_barriers(self, group, support):
        """只切断可证实的外翻圆角与终止壁，保留邻接胶位的陡面及其它转弯。"""
        p = self.p
        walls = {i for i in group - self.rim if abs(self.f[i].normal @ self.pull) <= p["wall_max_nz"]
                 and len(getattr(self.f[i], 'sample_normals', ()))
                 and np.max(np.abs(self.f[i].sample_normals @ self.pull)) <= p["wall_max_nz"]}
        if not walls:
            return set()
        blocked = set()
        interior = group - walls - self.rim
        for wall_group in components(walls, self.smooth.get):
            # 另一侧有光顺分型支撑时，不把它当成终止壁。
            if any(a in support for i in wall_group for a in self.smooth[i]):
                continue
            for wall in wall_group:
                # 从壁面反向寻找支撑。跨宽方向被拆分的圆角一起做截面拟合。
                paths = [(j,) for j in self.smooth[wall] if j in interior]
                seen = {path[0] for path in paths}
                strip = None
                for path in paths:
                    i = path[0]
                    if any(a in support and abs(self.f[a].normal @ self.pull) >= p["wall_support_min_nz"]
                           and self._convex_section(a, path, wall) for a in self.smooth[i]):
                        strip = path
                        break
                    if len(path) < p["wall_band_max_faces"]:
                        for j in self.smooth[i]:
                            if j in interior and j not in seen:
                                paths.append((j,) + path)
                                seen.add(j)
                if strip is None:
                    continue
                blocked.update(wall_group)
                # 沿带长方向补圆角碎面。只接收自身也从支撑侧转向该壁面的面。
                band = list(strip)
                blocked.update(band)
                for i in band:
                    for j in self.smooth[i]:
                        if j not in group or j in blocked or j in self.rim:
                            continue
                        projection = np.abs(self.f[j].sample_normals @ self.f[wall].normal)
                        if (len(projection) and projection.min() <= p["wall_band_low_cos"]
                                and projection.max() >= p["wall_band_high_cos"]):
                            blocked.add(j)
                            band.append(j)
        return blocked

    def _manual_support(self, support, manual):
        """仅手动新增种子所在的光顺主体可以为相邻碎面提供额外支撑。"""
        result = set()
        if manual:
            for part in components(support, self.smooth.get):
                if not manual.isdisjoint(part):
                    result.update(part)
        return result

    def _outer_transitions(self, available, support, local_support):
        """手动种子或可靠凹凸主体遇外壁时只截断直接贴外壁的过渡面。"""
        cuts = set()
        if not local_support:
            return cuts
        fringe = {j for i in local_support for j in self.smooth[i]}
        for group in components(available - support, self.smooth.get):
            if fringe.isdisjoint(group):
                continue
            cuts.update(i for i in group if any(self.f[j].outer_wall for j in self.m.neighbors(i)))
        return cuts

    def plan(self, seeds, removed=(), manual_seeds=()):
        seeds = list(dict.fromkeys(int(i) for i in seeds))
        if not seeds:
            raise ValueError("请至少保留一张分型面种子")
        for i in seeds:
            self.validate(i)
        manual = {int(i) for i in (manual_seeds or ())}.intersection(seeds)
        selected = {self.patch[i] for i in seeds if i in self.patch}
        banned = {self.patch[i] for i in removed if i in self.patch} - selected
        excluded = set(removed) - set(seeds)
        for idx in banned:
            excluded.update(self.groups[idx])
        available = self.allowed - excluded
        # 行位槽可靠倒角是避空面二次扩散的种子，分型面不能按相切把它们并入；
        # 工程师明确点选的种子面除外。
        slide_reserved = self.slide_chamfer - set(seeds)
        available.difference_update(slide_reserved)
        # 陡壁可能完全不在种子面组中，须在相切转弯和桥接之前同步保护。
        runner_reserved = {i: why for i, why in self.runner_barriers.items() if i not in seeds}
        available.difference_update(runner_reserved)
        roles = dict.fromkeys(seeds, "PARTING_SEED")
        # 先沿本组的连续面铺开。只保留仍能从种子经光顺共边到达的区域。
        for idx in selected:
            for group in components(available.intersection(self.groups[idx]), self._along):
                if not roles.keys().isdisjoint(group):
                    for i in group:
                        roles.setdefault(i, "PARTING_SMOOTH")

        # 先剥离直接连接外壁的过渡面，再重新计算每个剩余连通块的面积和支撑。
        # 从可用面中移除，避免短过渡和独立下凹区补选时绕回。
        support = set(roles)
        manual_support = self._manual_support(support, manual)
        profiles = self._seed_profiles(seeds, support)
        local_support = manual_support.copy()
        for kind, base, walls in profiles:
            if kind != "ordinary" and len(walls & self.rim) >= self.p["profile_min_walls"]:
                local_support.update(base)
        outer_cuts = self._outer_transitions(available, support, local_support)
        available.difference_update(outer_cuts)
        blocked = set()
        shoulders = set()
        fringe = {j for i in support for j in self.smooth[i] if j in available and j not in roles}
        for group, links, area, reason in self._turn_regions(available, support, profiles, shoulders):
            barriers = self._turn_barriers(set(group), support)
            blocked.update(barriers)
            span = sum(self.m.edge(i, j).length for i in group for j in self.smooth[i] if j in links)
            # 狭窄颈部不能把大块外侧平台拉进来。
            if span < self.p["min_link_width_ratio"] * self.scale and len(links) < 2:
                continue
            if any(self.f[j].outer_wall for i in group for j in self.m.neighbors(i)):
                continue
            touches_glue = not self.rim.isdisjoint(group)
            if not touches_glue and len(links) < 2:
                continue
            area_limit = sum(self.area[i] for i in links)
            if touches_glue and not manual_support.isdisjoint(links):
                area_limit *= self.p["manual_turn_support_ratio"]
            if (not touches_glue or len(links) <= 2) and area > area_limit:
                continue
            if any(self._setback(a, i) for i in group for a in self.m.neighbors(i) if a in links):
                continue
            for part in components(set(group) - barriers, self.smooth.get):
                if not fringe.isdisjoint(part):
                    roles.update(dict.fromkeys(part, reason))
                elif barriers:
                    blocked.update(part)
        # 断开后的外侧残片不能通过短过渡或下凹分区绕回。
        available.difference_update(blocked, shoulders)
        self._profile_rim(profiles, available, roles)

        # 两侧均有已确认的连续面支撑时补短过渡，不以补入面再起一轮扩散。
        boundary = {j for i in roles for j in self.m.neighbors(i) if j in available and j not in roles}
        for i in sorted(boundary):
            links = [a for a in self.m.neighbors(i) if a in support]
            if len(links) < 2 or not any(a in self.smooth[i] for a in links):
                continue
            seam = max(self.m.edge(i, a).length for a in links)
            if self.area[i] > seam * self.scale * self.p["bridge_span_ratio"]:
                continue
            if not any(self._setback(a, i) for a in links):
                roles[i] = "PARTING_BLEND"

        # 独立下凹分型区：只对工程师在找种子后手动添加的种子启用。
        # 仅补入与这些手动种子所在光顺区域相邻、与当前分型区只隔大角度凸边、
        # 直接接触胶位且核心浅滩面占比足够的相切连通块；整块一次纳入，不递归。
        support = set(roles)
        area_lo, area_hi = self.p["recess_area_ratio_range"]
        recess_groups = []
        manual_support = self._manual_support(support, manual)
        if manual_support:
            for part in components(available - support, self.smooth.get):
                group = set(part)
                if not (self.p["recess_min_faces"] <= len(group) <= self.p["recess_max_faces"]):
                    continue
                area = sum(self.area[i] for i in group)
                if not (area_lo * self.scale**2 <= area <= area_hi * self.scale**2):
                    continue
                core = sum(self.area[i] for i in group if i in self.core)
                if core < self.p["recess_core_area_ratio_min"] * area:
                    continue
                if any(j in support for i in group for j in self.smooth[i]):
                    continue
                support_edges = []
                glue_edges = 0
                manual_link = False
                for i in group:
                    for j in self.m.neighbors(i):
                        if j in group:
                            continue
                        e = self.m.edge(i, j)
                        if j in support:
                            support_edges.append(e)
                            if j in manual_support:
                                manual_link = True
                        elif j in self.glue:
                            glue_edges += 1
                if not manual_link:
                    continue
                if (len(support_edges) < self.p["recess_min_support_edges"]
                        or glue_edges < self.p["recess_min_glue_edges"]):
                    continue
                steep_convex = sum(
                    1 for e in support_edges
                    if e.etype == "convex"
                    and _bend(e) >= self.p["recess_support_bend_deg"])
                if steep_convex / len(support_edges) < self.p["recess_support_convex_ratio_min"]:
                    continue
                roles.update(dict.fromkeys(group, "PARTING_RECESS"))
                recess_groups.append({
                    "faces": sorted(group),
                    "area": area,
                    "support_edges": len(support_edges),
                    "glue_edges": glue_edges,
                })
        return seeds, {"glue_face_count": len(self.glue), "glue_source": self.source,
                       "parting_seeds": seeds, "removed_seeds": sorted(set(removed)),
                       "seed_profiles": self._profile_names(profiles, seeds),
                       "manual_seeds": sorted(manual),
                       "parting_shoulders": shoulders,
                       "parting_slide_chamfers": sorted(slide_reserved),
                       "runner_side_barriers": runner_reserved,
                       "runner_side_reviews": [self.runner_reviews[i] for i in sorted(self.runner_reviews)],
                       "parting_blocked": blocked, "parting_outer_cuts": outer_cuts,
                       "parting_smooth": {i: tuple(self.smooth[i]) for i in roles},
                       "parting_roles": roles, "parting_recess_groups": recess_groups}

    def expand(self, seeds, removed=(), manual_seeds=()):
        from .features import make_rule
        start, ctx = self.plan(seeds, removed, manual_seeds)
        rule = make_rule("分型面", self.params)
        return grow(self.m, rule, start, ctx, self.labels, rule.passable)
