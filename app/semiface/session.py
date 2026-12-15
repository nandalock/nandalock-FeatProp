"""标注会话：草稿 → 隐式确认 → 特征记录；埋点；查找相似；补集；覆盖率；导出。"""
from __future__ import annotations

import datetime as _dt
from copy import copy
import json
import math

import numpy as np

from .enclosure import find_enclosed_faces
from .features import (POCKET_TYPES, auto_slope, gate_candidates, hole_like,
                       make_rule, recommend, text_clusters)
from .geometry import Model, load_model
from .grow import GrowthResult, grow
from .measure import common, measure, quality_gate
from .runner_groove import runner_attachments


class _LabelView:
    """Give rules a temporary label overlay without committing session labels."""
    def __init__(self, session, labels, active_followup=None):
        self._session = session
        self.labels = labels
        self.active_followup = active_followup

    def __getattr__(self, name):
        return getattr(self._session, name)


class Draft:
    def __init__(self, ftype, seed, result: GrowthResult, recs):
        self.ftype = ftype
        self.seed = seed
        self.result = result
        self.recs = recs
        self.added: set[int] = set()
        self.removed: set[int] = set()
        self.click_count = 1
        self.type_changed = False
        self.origin = "click"
        self.followups: list[dict] = []
        self.followup_key = None
        self.followup: dict | None = None
        self.related: list[dict] = []
        self.related_key = None
        self.original_context: set[int] | None = None
        self.original_related: list[dict] | None = None
        self.manual = False


class Session:
    def __init__(self, model: Model, params: dict, operator: str = "",
                 *, text_groups=None, slope=None):
        self.m = model
        self.params = params
        self.operator = operator
        self.labels: dict[int, str] = {}          # 面 → 主标签（特征类型）
        self.face_feature: dict[int, str] = {}    # 面 → 主特征记录号
        self.multi_labels: dict[int, list[str]] = {}
        self.records: dict[str, dict] = {}
        self.draft: Draft | None = None
        self.similar_cands: list[dict] = []
        self.text_groups = text_groups if text_groups is not None else text_clusters(model, params)
        self.slope = slope if slope is not None else auto_slope(model, params)
        self._preview_cache: dict = {}
        self._context_cache: dict[frozenset[int], list[int]] = {}
        self._seq = 0
        self.pending_followups: list[dict] = []
        self._followup_seq = 0
        self.active_followup: dict | None = None
        self.batch: dict[str, dict] = {}
        self._batch_seq = 0
        self.global_runner: dict | None = None
        self.global_gate: dict | None = None
        self.global_tiger: dict | None = None
        self.global_slide: dict | None = None
        self.global_insert: dict | None = None

    @classmethod
    def open(cls, path: str, params: dict, operator: str = "") -> "Session":
        return cls(load_model(path, params), params, operator)

    def fresh(self) -> "Session":
        """新建空白标注会话，复用已准备的几何和只读派生结果。"""
        return Session(self.m, self.params, self.operator,
                       text_groups=self.text_groups, slope=self.slope)

    # ------------------------------------------------------------ 生长
    def _grow(self, ftype: str, seed: int | None) -> GrowthResult:
        rule = make_rule(ftype, self.params)
        start, ctx = rule.normalize(self.m, seed, self)
        if any(f in self.labels for f in start) and ftype != "分型面":
            lab = next(self.labels[f] for f in start if f in self.labels)
            raise ValueError(f"种子面已被标注为「{lab}」")
        r = grow(self.m, rule, start, ctx, self.labels, rule.passable)
        if ftype == "流道":
            rule.collect_low_faces(self.m, r, self)
        return r

    def _grow_with_labels(self, ftype: str, seed: int, labels: dict[int, str],
                          active_followup: dict | None = None) -> GrowthResult:
        """Grow one feature against a temporary label overlay (global batches)."""
        rule = make_rule(ftype, self.params)
        view = _LabelView(self, labels, active_followup)
        start, ctx = rule.normalize(self.m, seed, view)
        blocked = next((f for f in start if f in labels), None)
        if blocked is not None and ftype != "分型面":
            raise ValueError(f"种子面已被标注为「{labels[blocked]}」")
        result = grow(self.m, rule, start, ctx, labels, rule.passable)
        if ftype == "流道":
            rule.collect_low_faces(self.m, result, view)
        return result

    def _choose(self, seed: int, ftype: str | None):
        recs = recommend(self.m, seed, self.params, self)
        if ftype:
            return ftype, self._grow(ftype, seed), recs
        last_err = None
        for t in recs:                                   # 默认采用 Top-1；Top-1 长不出来时顺延
            try:
                r = self._grow(t, seed)
            except ValueError as e:
                last_err = e
                continue
            if t in POCKET_TYPES:                        # 凹陷类：量完再定是坑位/镶件位/行位槽
                sug = measure(self.m, t, r, r.faces(), self.params).get("suggested_type", t)
                if sug in ("行位槽", "镶件位") and sug != t:
                    # 分类改变时由目标规则重新生长；
                    # 失败（例如四周封闭的浅坑）则保留原凹陷类结果。
                    try:
                        r = self._grow(sug, seed)
                    except ValueError:
                        sug = t
                r.feature_type = sug
                fam = [sug] + [x for x in (*POCKET_TYPES, "行位槽") if x != sug]
                recs = [x for x in recs if x not in POCKET_TYPES and x != "行位槽"]
                recs = (fam + recs)[:3]
                return sug, r, recs
            return t, r, recs
        raise ValueError(str(last_err) if last_err else "无法生长")

    def grow(self, seed: int, ftype: str | None = None, manual: bool = False) -> dict:
        """点击种子面。若存在草稿，先隐式确认上一个特征。

        manual=True 表示种子由工程师手动选定，质量门只提示不拦截。
        """
        if seed not in self.m.faces:
            raise ValueError(f"面号不存在：{seed}")
        if seed in self.labels:
            raise ValueError(f"该面已标注为「{self.labels[seed]}」（{self.face_feature[seed]}）")
        if self.draft is not None:
            res = self.confirm()
            if res.get("status") == "blocked":
                return res
        t, r, recs = self._choose(seed, ftype)
        self.draft = Draft(t, seed, r, recs)
        self.draft.manual = manual
        return self.view()

    def preview(self, seed: int, ftype: str | None = None) -> dict:
        key = (seed, ftype, len(self.labels))
        if key not in self._preview_cache:
            t, r, recs = self._choose(seed, ftype)
            self._preview_cache[key] = {"feature_type": t, "faces": r.faces(), "recommended": recs}
        return self._preview_cache[key]

    def preview_followup(self, index: int) -> dict:
        """Preview one followup without confirming or replacing the current draft."""
        candidates = []
        if self.draft is not None:
            self.view()                         # populate d.followups from the current draft
            candidates = list(self.draft.followups)
        if not candidates:
            candidates = list(self.pending_followups)
        if not 0 <= index < len(candidates):
            raise ValueError("后续特征编号越界")
        item = candidates[index]
        seed = item.get("seed_face")
        ftype = item.get("feature_type")
        if seed is None or not ftype:
            raise ValueError("后续特征缺少种子面或类型")

        old_draft = self.draft
        old_active = self.active_followup
        try:
            self.active_followup = item
            result = self._grow(ftype, seed)
            preview = Draft(ftype, seed, result, [])
            preview.origin = "preview"
            self.draft = preview
            view = self.view()
            view["preview"] = True
            return view
        finally:
            self.draft = old_draft
            self.active_followup = old_active

    def set_type(self, ftype: str) -> dict:
        d = self._need_draft()
        r = self._grow(ftype, d.seed)
        nd = Draft(ftype, d.seed, r, d.recs)
        nd.click_count, nd.type_changed = d.click_count + 1, True
        nd.manual = d.manual
        self.draft = nd
        return self.view()

    def _face_changes(self, add, remove):
        add, remove = set(add), set(remove)
        if add & remove:
            raise ValueError("同一个面不能同时增加和移除")
        if (add | remove) - self.m.faces.keys():
            raise ValueError("选面不属于当前模型，请重新加载")
        return add, remove

    def edit(self, add=(), remove=()) -> dict:
        old = self._need_draft()
        add, remove = self._face_changes(add, remove)
        # 在副本上重算。取消删除时恢复原有的穿越/附属角色。
        d = copy(old)
        original = set(d.result.faces()) | set(d.result.passed())
        if d.ftype == "流道":
            original.update(runner_attachments(d.result))
        elif d.ftype == "虎口":
            if d.original_context is None:
                d.original_context = set(self._tiger_context(original))
            original.update(d.original_context)
        elif d.ftype == "水口":
            if d.original_related is None:
                d.original_related = d.related
            for item in d.original_related:
                original.update(item["faces"])
        d.added = (old.added | (add - original)) - remove
        d.removed = (old.removed | (remove - old.added)) - add
        d.click_count += len(add) + len(remove)
        if add:
            d.manual = True
        self.draft = d
        try:
            if not self.faces():
                raise ValueError("请保留主体面，或放弃整个草稿")
            return self.view()
        except Exception as exc:
            self.draft = old
            if isinstance(exc, (ValueError, IndexError, KeyError)):
                raise ValueError(f"请保留可测量的主体面。{exc}") from exc
            raise

    def complement_parting(self) -> dict:
        if self.draft is not None:
            res = self.confirm()
            if res.get("status") == "blocked":
                return res
        r = self._grow("分型面", None)
        self.draft = Draft("分型面", None, r, ["分型面"])
        self.draft.origin = "complement"
        return self.view()

    def text_box(self, face_ids: list[int]) -> dict:
        """框选刻字：框中的面所在的刻字簇整体纳入。"""
        if self.draft is not None:
            res = self.confirm()
            if res.get("status") == "blocked":
                return res
        hit = [g for g in self.text_groups if set(g) & set(face_ids)]
        if not hit:
            raise ValueError("框选范围内没有刻字小面簇")
        seed = hit[0][0]
        r = self._grow("刻字", seed)
        d = Draft("刻字", seed, r, ["刻字"])
        for g in hit[1:]:
            d.added |= set(g)
        d.origin = "box"
        self.draft = d
        return self.view()

    # ------------------------------------------------------------ 草稿视图 / 确认
    def faces(self) -> list[int]:
        d = self._need_draft()
        fs = (set(d.result.faces()) | d.added) - d.removed
        if d.ftype == "流道":
            fs.difference_update(d.result.passed())
        return sorted(fs)

    def _tiger_context(self, feature_faces: set[int]) -> list[int]:
        """虎口轮廓围住的未标注面（低台阶等），只进展示/上色，不进质量门。"""
        key = frozenset(feature_faces)
        cached = self._context_cache.get(key)
        if cached is not None:
            return list(cached)
        ratio = self.params["features"]["虎口"]["large_flat_area_ratio"]
        outside = {f.id for f in self.m.faces.values()
                   if f.id not in feature_faces and
                   (f.outer_wall or f.facing_down or
                    (f.nz >= 0.98 and f.area >= ratio * self.m.total_area))}
        result = find_enclosed_faces(self.m, feature_faces, outside)
        self._context_cache[key] = result
        return list(result)

    def _runner_not_included(self, d, faces, attached_map, attrs):
        included = set(faces) | set(attached_map)
        main_faces = set(faces)
        trace_reasons = {}
        for row in d.result.trace:
            fid = row.get("face")
            if fid in included:
                continue
            if row.get("action") in ("reject", "stop"):
                trace_reasons[fid] = row.get("reason") or "REJECTED"
        reasons = dict(d.result.ctx.get("runner_excluded") or {})
        for fid, label in self.labels.items():
            if fid not in included:
                reasons.setdefault(fid, f"LABELED_BARRIER:{label}")

        rp = self.params["features"]["流道"]
        max_hops = int(rp.get("not_included_max_hops", 2))
        near_distance = float(rp.get("not_included_near_distance", 5.0))
        detail_limit = int(rp.get("not_included_detail_limit", 200))

        near = {}
        seen = set(included)
        frontier = list(included)
        for hop in range(1, max_hops + 1):
            following = []
            for src in frontier:
                for n in self.m.neighbors(src):
                    if n in seen:
                        continue
                    seen.add(n)
                    following.append(n)
                    near.setdefault(n, (hop, src, self.m.edge(src, n).etype))
            frontier = following

        bmin = attrs.get("bbox_min")
        bmax = attrs.get("bbox_max")

        def box_gap(face):
            if not bmin or not bmax:
                return 0.0
            gaps = []
            for i in range(3):
                gaps.append(max(0.0, float(face.bbox_min[i]) - float(bmax[i]),
                                float(bmin[i]) - float(face.bbox_max[i])))
            return float(np.linalg.norm(gaps))

        groups: dict[str, list[int]] = {}
        details = []
        for face in self.m.faces.values():
            fid = face.id
            if fid in included:
                continue
            reason = trace_reasons.get(fid) or reasons.get(fid)
            info = near.get(fid)
            if info is not None:
                hop, nearest, edge_type = info
                if reason is None:
                    if edge_type != "tangent":
                        reason = f"NON_TANGENT_EDGE:{edge_type}"
                    elif nearest in attached_map and nearest not in main_faces:
                        reason = "BEYOND_ATTACHED"
                    else:
                        reason = "UNREACHED"
                details.append({
                    "face": fid, "reason": reason, "hops": hop, "nearest": nearest,
                    "edge_type": edge_type, "type": face.stype,
                    "area": round(float(face.area), 3), "zmax": round(float(face.zmax), 3),
                    "label": self.labels.get(fid),
                })
            elif reason is None:
                reason = ("FAR_FROM_RUNNER" if box_gap(face) > near_distance
                          else "UNREACHED")
            groups.setdefault(reason, []).append(fid)

        details.sort(key=lambda item: item["face"])
        return {
            "total": sum(len(v) for v in groups.values()),
            "scope": {"max_hops": max_hops, "near_distance": near_distance},
            "groups": {key: sorted(value) for key, value in sorted(groups.items())},
            "near": details[:detail_limit],
            "truncated": len(details) > detail_limit,
        }

    def view(self) -> dict:
        d = self._need_draft()
        fs = self.faces()
        attrs = measure(self.m, d.ftype, d.result, fs, self.params)
        vertical_faces = (sorted(attrs.get("vertical_wall_faces", ()))
                          if d.ftype == "虎口" else [])
        attached_map = runner_attachments(d.result) if d.ftype == "流道" else {}
        passed = sorted(f for f in d.result.passed()
                        if f not in d.removed and f not in attached_map)
        context: list[int] = []
        if d.ftype == "虎口":
            if d.original_context is None:
                context = self._tiger_context(set(fs) | set(passed))
            else:
                context = sorted(d.original_context - d.removed)
        attached = sorted(f for f in attached_map if f not in d.removed and f not in self.labels)
        if len(attached) != len(attached_map):
            attrs.update(attached_faces=attached, attached_face_count=len(attached),
                         attached_area=round(sum(self.m.faces[f].area for f in attached), 3))
        # 草稿阶段也显示水口候选；确认后会基于最终流道网络重新扫描并入队。
        if d.ftype == "流道":
            attrs["bridged_holes"] = passed
            followups = self._runner_followups(d, fs, passed, attached)
        else:
            followups = self._draft_followups(d, fs, passed, attrs)
        paint = sorted(set(fs) | set(passed) | set(attached) | set(context)) if d.ftype in ("虎口", "流道") else fs
        related = self._related_gate_features(d, fs, attrs)
        if related:
            paint = sorted(set(paint).union(*(item["faces"] for item in related)))
        errors = quality_gate(self.m, d.ftype, attrs)
        if d.original_related is not None:
            for item in related:
                errors.extend(quality_gate(self.m, item["feature_type"], item["attributes"]))
        gate_warnings = []
        if d.manual:
            # 人工选种/人工补面：质量门只提示，不阻止确认。
            gate_warnings = errors
            errors = []
        seed_only = bool(d.result.ctx.get("seed_only")) and len(fs) <= 1
        warnings = ["仅种子面，未找到连续槽段，请确认"] if seed_only else []
        return {"status": "draft", "feature_type": d.ftype, "seed_face_id": d.seed, "recommended": d.recs,
                "faces": fs, "passed_faces": passed, "context_faces": context,
                "attached_faces": attached,
                "attached_roles": {str(f): attached_map[f].get("role") for f in attached},
                "vertical_faces": vertical_faces,
                "seed_only": seed_only, "warnings": warnings,
                "paint_faces": paint,
                "attributes": attrs, "gate_errors": errors,
                "gate_warnings": gate_warnings,
                "click_count": d.click_count, "multi_label_faces": sorted(f for f in fs if f in self.labels),
                "color": self.params["layer_colors"].get(d.ftype),
                "growth_log": d.result.trace,
                "not_included": (self._runner_not_included(d, fs, attached_map, attrs)
                                 if d.ftype == "流道" else {}),
                "related_features": [_jsonable({k: v for k, v in item.items() if k != "result"})
                                     for item in related],
                "followups": _jsonable(followups),
                "pending_followups": _jsonable(self.pending_followups)}

    def confirm(self, status: str = "人工确认") -> dict:
        d = self._need_draft()
        v = self.view()
        if v["gate_errors"]:
            return {"status": "blocked", "gate_errors": v["gate_errors"], "draft": v}
        related = d.related
        paint = sorted(set(v["paint_faces"]).difference(*(x["faces"] for x in related)))
        rec = self._make_record(d.ftype, v["faces"], paint, d.seed, d.result, v["attributes"],
                                d.click_count, d.added, d.removed, d.type_changed, status)
        if d.ftype == "流道":
            self._enqueue_followups(self._scan_runner_gates(d, v), rec["feature_id"])
        else:
            self._enqueue_followups(v.get("followups", []), rec["feature_id"])
        related_records = []
        for item in related:
            feature_type, faces, seed = item["feature_type"], item["faces"], item["seed_face"]
            saved = self._make_record(feature_type, faces, faces, seed, item["result"],
                                      item["attributes"], 0, set(), set(), False, status)
            related_records.append(saved)
            if feature_type == "水口":
                self._enqueue_followups(self._gate_followups(seed, item["attributes"]), saved["feature_id"])
        if d.ftype == "水口":
            self.pending_followups[:] = [item for item in self.pending_followups
                                         if self.labels.get(item["seed_face"]) != item["feature_type"]]
        self.draft = None
        return {"status": "saved", "record": rec,
                "related_records": related_records,
                "pending_followups": _jsonable(self.pending_followups)}

    def discard(self) -> dict:
        self.draft = None
        return {"status": "discarded"}

    # ------------------------------------------------------------ 后续特征队列
    def _draft_followups(self, d: Draft, fs: list[int], passed: list[int], attrs: dict) -> list[dict]:
        if d.ftype == "流道":
            return self._runner_followups(d, fs, passed)
        if d.ftype == "水口":
            return self._gate_followups(d.seed, attrs)
        return []

    def _runner_followups(self, d: Draft, fs: list[int], passed: list[int],
                          attached=()) -> list[dict]:
        key = (frozenset(fs), frozenset(attached), frozenset(passed),
               tuple(sorted(self.labels.items())))
        if d.followup_key == key:
            return list(d.followups)
        gate_view = {"faces": list(fs), "attached_faces": list(attached),
                     "passed_faces": list(passed)}
        d.followups = self._scan_runner_gates(d, gate_view)
        d.followup_key = key
        return list(d.followups)

    def _scan_runner_gates(self, d, v):
        """流道确认后，从最终流道网络边界扫描水口候选。"""
        attached_map = runner_attachments(d.result)
        attached = set(v.get("attached_faces") or ()) & set(attached_map)
        runner_network = set(v["faces"]) | attached
        passed = set(v.get("passed_faces") or ())
        gate_sources = set(v["faces"]) | {
            f for f in attached if attached_map[f].get("role") != "low_level"
        }
        runner_top = max(float(self.m.faces[f].zmax) for f in v["faces"]) if v["faces"] else None
        candidates = [
            info for info, _ in gate_candidates(
                self.m, runner_network, passed, self, self.params,
                source_faces=gate_sources, runner_top=runner_top)
        ]
        claimed = attached
        if claimed:
            candidates = [
                info for info in candidates
                if not ({info["seed_face"], *info.get("outlet_faces", ()),
                         *info.get("end_platform_faces", ())} & claimed)
            ]
        return candidates

    def _gate_runner_network(self, ctx):
        source = ctx["source_runner"]
        network = set(ctx["runner_network"])
        passed = set(ctx["passed_runner_faces"])
        saved = self.records.get(self.face_feature.get(source), {})
        if saved.get("feature_type") == "流道":
            network.update(saved["paint_face_ids"])
            passed.update(saved.get("bridged_hole_face_ids", ()))
        if not network and source not in self.labels:
            try:
                flow = self._grow("流道", source)
            except ValueError:
                pass
            else:
                attached = (flow.ctx.get("open_shell_groove") or {}).get("attached_faces") or {}
                network.update(flow.faces())
                network.update(attached)
                passed.update(set(flow.passed()) - attached.keys())
        return (network or {source}) - passed, passed

    def _related_gate_features(self, d, faces, attrs):
        if d.ftype != "水口" or d.origin != "click" or not faces:
            return []
        if d.original_related is not None:
            # 修改一个关联面时，不重新扩散或丢弃同组的其他高亮面。
            related = []
            for item in d.original_related:
                members = sorted(set(item["faces"]) - d.removed)
                if members:
                    attrs = measure(self.m, item["feature_type"], item["result"], members, self.params)
                    related.append(dict(item, faces=members, attributes=attrs))
            d.related = related
            return related
        key = (frozenset(faces), frozenset(d.removed), tuple(sorted(self.labels.items())))
        if d.related_key == key:
            return d.related
        network, passed = self._gate_runner_network(d.result.ctx)
        occupied = set(faces) | set(self.labels) | d.removed
        gates = set(faces)
        gate_attrs = [attrs]
        related = []
        for info, result in gate_candidates(self.m, network, passed, self, self.params):
            members = result.faces()
            if occupied.intersection(members):
                continue
            attrs = measure(self.m, "水口", result, members, self.params)
            if quality_gate(self.m, "水口", attrs):
                continue
            related.append({"feature_type": "水口", "seed_face": info["seed_face"],
                            "faces": members, "attributes": attrs, "result": result})
            gates.update(members)
            occupied.update(members)
            gate_attrs.append(attrs)

        terminals = {n for attributes in gate_attrs for key in ("outlet_faces", "end_platform_faces")
                     for n in attributes.get(key, ())}
        for attributes in gate_attrs:
            for transitions in attributes.get("product_transition_by_outlet", {}).values():
                terminals.update(transitions)
        occupied.update(terminals)
        boundary = {n for f in gates for n in self.m.neighbors(f)} - occupied
        hole_seeds = {n for n in boundary if hole_like(self.m, self.m.faces[n], self.params)}
        for opening in self.m.hole_openings:
            if opening.support_faces & gates or opening.wall_faces & boundary:
                hole_seeds.update(opening.wall_faces - occupied)
        rule = make_rule("孔", self.params)
        labels = {**self.labels, **dict.fromkeys(network, "流道"),
                  **dict.fromkeys(gates | d.removed | terminals, "水口")}
        for seed in sorted(hole_seeds):
            if seed in occupied:
                continue
            try:
                start, ctx = rule.normalize(self.m, seed, self)
            except ValueError:
                continue
            if occupied.intersection(start) or network.intersection(start):
                continue
            result = grow(self.m, rule, start, ctx, labels, rule.passable)
            members = result.faces()
            attrs = measure(self.m, "孔", result, members, self.params)
            if quality_gate(self.m, "孔", attrs):
                continue
            related.append({"feature_type": "孔", "seed_face": seed,
                            "faces": members, "attributes": attrs, "result": result})
            occupied.update(members)
            labels.update(dict.fromkeys(members, "孔"))
        d.related_key, d.related = key, related
        return related

    def _gate_followups(self, gate_seed, attrs: dict) -> list[dict]:
        seeds = attrs.get("glue_seeds", []) if attrs else []
        outlets = attrs.get("outlet_faces", []) if attrs else []
        out = []
        for s in seeds[:5]:
            transitions = [n for n in attrs.get("product_transition_by_outlet", {}).get(s, [])
                           if n not in self.labels]
            starts = [s] if s not in self.labels else transitions
            for seed in starts:
                out.append({"feature_type": "胶位面", "seed_face": seed,
                            "outlet_faces": list(outlets),
                            "product_transition_faces": transitions if seed == s else [],
                             "source_gate_seed": gate_seed, "status": "pending"})
        return out

    def _enqueue_followups(self, followups: list[dict], source_feature: str):
        for f in followups:
            seed = f.get("seed_face")
            if seed in self.labels:
                continue
            key = (f.get("feature_type"), seed, f.get("source_runner"), f.get("source_gate_seed"))
            if any((x.get("feature_type"), x.get("seed_face"),
                    x.get("source_runner"), x.get("source_gate_seed")) == key
                   for x in self.pending_followups):
                continue
            self._followup_seq += 1
            item = dict(f)
            item["followup_id"] = f"FU-{_dt.date.today():%Y%m%d}-{self._followup_seq:03d}"
            item["source_feature"] = source_feature
            item["status"] = "pending"
            self.pending_followups.append(item)

    def start_followup(self, index: int) -> dict:
        if not 0 <= index < len(self.pending_followups):
            raise ValueError("后续特征编号越界")
        item = self.pending_followups[index]
        if self.draft is not None:
            res = self.confirm()
            if res.get("status") == "blocked":
                return res
        seed = item.get("seed_face")
        if seed in self.labels:
            self._remove_pending(item)
            raise ValueError(f"该面已标注为「{self.labels[seed]}」")
        self.active_followup = item
        try:
            r = self._grow(item["feature_type"], seed)
        finally:
            self.active_followup = None
        self._remove_pending(item)
        d = Draft(item["feature_type"], seed, r, [item["feature_type"]])
        d.origin = "followup"
        d.followup = item
        self.draft = d
        return self.view()

    def get_followups(self) -> list[dict]:
        return _jsonable(self.pending_followups)

    # ------------------------------------------------------------ 批量后续特征
    def _remove_pending(self, item: dict) -> None:
        for i, x in enumerate(self.pending_followups):
            if x is item:
                self.pending_followups.pop(i)
                return

    @staticmethod
    def _public_batch_item(item: dict) -> dict:
        keys = ("batch_id", "followup_id", "feature_type", "seed_face", "faces",
                "passed_faces", "context_faces", "attached_faces", "seed_only", "warnings",
                "paint_faces", "attributes", "gate_errors",
                "growth_log", "recommended", "click_count", "followups", "source_feature",
                "source_runner", "gate_kind", "confidence", "outlet_faces",
                "parting_suspect_outlets", "conflicts", "conflict_faces", "status")
        return {k: item.get(k) for k in keys}

    def grow_followups_batch(self, feature_type: str | None = None) -> dict:
        """一次性把待处理后续特征生成为独立草稿；不占用 self.draft。"""
        if self.draft is not None:
            raise ValueError("当前还有草稿未确认，不能批量生成后续特征")
        if self.batch:
            raise ValueError("已有批量草稿未处理")
        selected = [x for x in self.pending_followups
                    if feature_type is None or x.get("feature_type") == feature_type]
        if not selected:
            return {"status": "batch", "items": [], "errors": [],
                    "pending_followups": _jsonable(self.pending_followups)}

        items: list[dict] = []
        errors: list[dict] = []
        for item in selected:
            seed = item.get("seed_face")
            ftype = item.get("feature_type")
            if seed in self.labels:
                errors.append({"followup_id": item.get("followup_id"), "seed_face": seed,
                               "feature_type": ftype,
                               "message": f"种子面已标注为「{self.labels[seed]}」"})
                self._remove_pending(item)
                continue
            self.active_followup = item
            try:
                r = self._grow(ftype, seed)
                d = Draft(ftype, seed, r, [ftype])
                d.origin = "followup"
                d.followup = item
                old = self.draft
                self.draft = d
                try:
                    v = self.view()
                finally:
                    self.draft = old
            except Exception as e:
                errors.append({"followup_id": item.get("followup_id"), "seed_face": seed,
                               "feature_type": ftype, "message": str(e)})
                self._remove_pending(item)
                continue
            finally:
                self.active_followup = None

            self._remove_pending(item)
            self._batch_seq += 1
            bid = f"B-{_dt.date.today():%Y%m%d}-{self._batch_seq:03d}"
            entry = {
                "batch_id": bid, "followup_id": item.get("followup_id"),
                "feature_type": ftype, "seed_face": seed,
                "faces": v["faces"], "passed_faces": v["passed_faces"],
                "context_faces": v["context_faces"], "attached_faces": v.get("attached_faces", []),
                "seed_only": v.get("seed_only", False), "warnings": v.get("warnings", []),
                "paint_faces": v["paint_faces"],
                "attributes": v["attributes"], "gate_errors": v["gate_errors"],
                "growth_log": v["growth_log"], "recommended": v["recommended"],
                "click_count": v["click_count"], "followups": v["followups"],
                "source_feature": item.get("source_feature"),
                "source_runner": item.get("source_runner"),
                "gate_kind": item.get("gate_kind"), "confidence": item.get("confidence"),
                "outlet_faces": item.get("outlet_faces", []),
                "parting_suspect_outlets": item.get("parting_suspect_outlets", []),
                "status": "ready", "result": r,
                "conflicts": [], "conflict_faces": [],
            }
            self.batch[bid] = entry
            items.append(entry)

        for i, a in enumerate(items):
            for b in items[i + 1:]:
                common = sorted(set(a["paint_faces"]) & set(b["paint_faces"]))
                if common:
                    a["conflicts"].append(b["batch_id"])
                    b["conflicts"].append(a["batch_id"])
                    a["conflict_faces"] = sorted(set(a["conflict_faces"]) | set(common))
                    b["conflict_faces"] = sorted(set(b["conflict_faces"]) | set(common))

        return {"status": "batch",
                "items": [self._public_batch_item(x) for x in items],
                "errors": errors,
                "pending_followups": _jsonable(self.pending_followups)}

    def get_batch(self) -> dict:
        return {"items": [self._public_batch_item(x) for x in self.batch.values()],
                "pending_followups": _jsonable(self.pending_followups)}

    def confirm_batch_item(self, batch_id: str) -> dict:
        it = self.batch.get(batch_id)
        if it is None:
            raise ValueError("批量草稿不存在")
        errs = it.get("gate_errors") or []
        if errs:
            raise ValueError("质量门未通过：" + " | ".join(errs))
        occupied = sorted(f for f in it["paint_faces"] if f in self.labels)
        if occupied:
            raise ValueError("面已被标注：" + ", ".join(str(f) for f in occupied[:10]))
        rec = self._make_record(it["feature_type"], it["faces"], it["paint_faces"],
                                it["seed_face"], it["result"], it["attributes"],
                                it.get("click_count", 1), set(), set(), False,
                                "人工确认(批量后续)")
        self._enqueue_followups(it.get("followups") or [], rec["feature_id"])
        self.batch.pop(batch_id, None)
        return {"status": "saved", "record": rec,
                "pending_followups": _jsonable(self.pending_followups),
                "remaining_batch": len(self.batch)}

    def discard_batch_item(self, batch_id: str) -> dict:
        if batch_id not in self.batch:
            raise ValueError("批量草稿不存在")
        self.batch.pop(batch_id, None)
        return {"status": "discarded", "remaining_batch": len(self.batch)}

    def confirm_batch_all(self) -> dict:
        records, skipped = [], []
        for bid in list(self.batch.keys()):
            try:
                res = self.confirm_batch_item(bid)
                records.append(res["record"])
            except ValueError as e:
                skipped.append({"batch_id": bid, "message": str(e)})
        return {"status": "saved", "count": len(records), "records": records,
                "skipped": skipped,
                "pending_followups": _jsonable(self.pending_followups),
                "remaining_batch": len(self.batch)}

    # ------------------------------------------------------------ 全局流道 / 水口
    def _global_runner_view(self) -> dict:
        g = self.global_runner
        if g is None:
            return {"status": "none"}
        groups = [{k: v for k, v in group.items() if k != "result"}
                  for group in g["groups"]]
        faces = sorted({f for group in g["groups"] for f in group["faces"]})
        attached = sorted({f for group in g["groups"] for f in group["attached_faces"]})
        passed = sorted({f for group in g["groups"] for f in group["passed_faces"]})
        return {
            "status": g["status"],
            "manual_seed": g["manual_seed"],
            "seed_faces": list(g["seed_faces"]),
            "groups": _jsonable(groups),
            "group_count": len(groups),
            "faces": faces,
            "attached_faces": attached,
            "passed_faces": passed,
            "paint_faces": sorted(set(faces) | set(attached) | set(passed)),
            "gate_candidates": _jsonable(g.get("gate_candidates") or []),
            "gate_candidate_count": len(g.get("gate_candidates") or []),
            "errors": _jsonable(g.get("errors") or []),
        }

    def _global_gate_view(self) -> dict:
        g = self.global_gate
        if g is None:
            return {"status": "none", "seeds": [], "groups": []}
        groups = [{k: v for k, v in group.items() if k != "result"}
                  for group in g.get("groups", [])]
        faces = sorted({f for group in groups for f in group["faces"]})
        return {
            "status": g["status"],
            "seeds": _jsonable(g.get("seeds") or []),
            "seed_count": len(g.get("seeds") or []),
            "groups": _jsonable(groups),
            "group_count": len(groups),
            "faces": faces,
            "paint_faces": faces,
            "errors": _jsonable(g.get("errors") or []),
        }

    def _global_tiger_view(self) -> dict:
        g = self.global_tiger
        if g is None:
            return {"status": "none", "groups": []}
        groups = [{k: v for k, v in group.items() if k != "result"}
                  for group in g["groups"]]
        faces = sorted({f for group in groups for f in group["faces"]})
        passed = sorted({f for group in groups for f in group["passed_faces"]})
        return {
            "status": g["status"],
            "manual_seed": g["manual_seed"],
            "seed_faces": list(g["seed_faces"]),
            "groups": _jsonable(groups),
            "group_count": len(groups),
            "faces": faces,
            "passed_faces": passed,
            "paint_faces": sorted(set(faces) | set(passed)),
            "errors": _jsonable(g.get("errors") or []),
        }

    def _global_slide_view(self) -> dict:
        return self._seat_view(self.global_slide)

    def _global_insert_view(self) -> dict:
        return self._seat_view(self.global_insert)

    @staticmethod
    def _seat_view(g) -> dict:
        if g is None:
            return {"status": "none", "groups": []}
        groups = [{k: v for k, v in group.items() if k != "result"}
                  for group in g["groups"]]
        faces = sorted({f for group in groups for f in group["faces"]})
        return {
            "status": g["status"],
            "manual_seed": g["manual_seed"],
            "manual": g.get("manual", False),
            "seed_faces": list(g["seed_faces"]),
            "groups": _jsonable(groups),
            "group_count": len(groups),
            "faces": faces,
            "passed_faces": [],
            "paint_faces": faces,
            "errors": _jsonable(g.get("errors") or []),
        }

    def _global_gate_errors(self, result, faces, attrs):
        gate_errors = list(quality_gate(self.m, "水口", attrs))
        radius = result.ctx.get("runner_radius")
        if radius:
            section_area = math.pi * float(radius) ** 2
            area_limit = (float(self.params["features"]["水口"].get(
                "max_global_gate_area_section_ratio", 30.0)) * section_area)
            width_limit = (float(self.params["features"]["水口"].get(
                "max_global_gate_width_radius_ratio", 6.0)) * float(radius))
            if float(attrs.get("area") or 0.0) > area_limit:
                gate_errors.append("全局水口面积超过上限")
            if float(attrs.get("width") or 0.0) > width_limit:
                gate_errors.append("全局水口宽度超过上限")
        if len(faces) > int(self.params["features"]["水口"].get(
                "max_global_gate_face_count", 80)):
            gate_errors.append("全局水口面数超过上限")
        return gate_errors

    def _assign_extra_faces(self, groups, selected, extra):
        """先按共边传播；不相连的补面归到最近的保留组。"""
        owners = {f: i for i, group in enumerate(groups)
                  for f in group["paint_faces"] if f in selected}
        if not owners:
            raise ValueError("请至少保留一个原结果面，或放弃后重新扩散")
        extra = set(extra)
        while extra:
            step = {}
            for fid in sorted(extra):
                adjacent = [n for n in self.m.neighbors(fid) if n in owners]
                if adjacent:
                    near = min(adjacent, key=lambda n: (math.dist(
                        self.m.faces[fid].centroid, self.m.faces[n].centroid), n))
                    step[fid] = owners[near]
            if not step:
                if len(groups) == 1:
                    owners.update(dict.fromkeys(extra, 0))
                    break
                fid = min(extra)
                near = min(owners, key=lambda n: (math.dist(
                    self.m.faces[fid].centroid, self.m.faces[n].centroid), n))
                step[fid] = owners[near]
            owners.update(step)
            extra.difference_update(step)
        return owners

    def edit_global(self, kind, add=(), remove=()):
        choices = {
            "tigers": ("虎口", self.global_tiger, self._global_tiger_view),
            "runners": ("流道", self.global_runner, self._global_runner_view),
            "gates": ("水口", self.global_gate, self._global_gate_view),
            "inserts": ("镶件位", self.global_insert, self._global_insert_view),
            "slides": ("行位槽", self.global_slide, self._global_slide_view),
        }
        if kind not in choices:
            raise ValueError("不支持该扩散类型")
        feature, preview, view = choices[kind]
        if not preview or preview["status"] != "preview":
            raise ValueError("没有可调整的扩散预览")
        add, remove = self._face_changes(add, remove)
        original = preview.get("original_groups", preview["groups"])
        before = {f for g in preview["groups"] for f in g["paint_faces"]}
        selected = (before | add) - remove
        initial = {f for g in original for f in g["paint_faces"]}
        extra = selected - initial
        if extra & self.labels.keys():
            raise ValueError("补选面已属于其他已确认特征，请取消该面后重试")
        owners = self._assign_extra_faces(original, selected, extra)
        groups = []
        for i, base in enumerate(original):
            added = sorted(f for f in extra if owners[f] == i)
            paint = sorted((selected & set(base["paint_faces"])) | set(added))
            if not paint:
                continue
            faces = sorted((selected & set(base["faces"])) | set(added))
            if not faces:
                raise ValueError("请保留该组的主体面，或取消整组高亮")
            group = dict(base, faces=faces, paint_faces=paint, added=added,
                         removed=sorted(set(base["paint_faces"]) - selected))
            if feature != "水口":
                group["passed_faces"] = sorted(selected & set(base["passed_faces"]))
            result = base["result"]
            attrs = measure(self.m, feature, result, faces, self.params)
            if feature == "流道":
                attached = sorted(selected & set(base["attached_faces"]))
                group.update(attached_faces=attached, attached_roles={
                    str(f): base["attached_roles"].get(str(f)) for f in attached})
                attrs.update(attached_faces=attached, attached_face_count=len(attached),
                             attached_area=round(sum(self.m.faces[f].area for f in attached), 3),
                             bridged_holes=group["passed_faces"])
            group["attributes"] = attrs
            gate = (self._global_gate_errors(result, faces, attrs)
                    if feature == "水口" else quality_gate(self.m, feature, attrs))
            if feature in ("虎口", "行位槽", "镶件位"):
                # 人工补面的虎口/行位槽组：质量门只提示，不阻止确认。
                manual_group = bool(preview.get("manual")) or bool(add)
                group["gate_errors"] = [] if manual_group else gate
                group["gate_warnings"] = gate if manual_group else []
                group["manual"] = manual_group
            else:
                group["gate_errors"] = gate
            groups.append(group)
        # 全部重算成功后才替换预览。原始分组只存一次，便于恢复被删除的面。
        if feature == "流道":
            labels = dict(self.labels)
            for group in groups:
                labels.update(dict.fromkeys(group["faces"] + group["attached_faces"], "流道"))
            preview["gate_candidates"] = self._global_gate_candidates(groups, labels)
        preview.update(original_groups=original, groups=groups)
        return view()

    def global_state(self) -> dict:
        return {"runner": self._global_runner_view(),
                "gate": self._global_gate_view(),
                "tiger": self._global_tiger_view(),
                "insert": self._global_insert_view(),
                "slide": self._global_slide_view()}

    def expand_global_tigers(self, manual_seed: int, seeds=(), manual: bool = False) -> dict:
        """Queue-expand tiger seeds; earlier tiger faces become barriers.

        manual=True 表示队列由工程师人工确认，质量门只提示不拦截。
        """
        if self.draft is not None:
            raise ValueError("当前还有草稿未确认，不能执行虎口队列扩散")
        if self.batch:
            raise ValueError("当前还有批量草稿未处理")
        if self.global_tiger is not None:
            raise ValueError("已有虎口队列结果，请先确认或放弃")
        if manual_seed not in self.m.faces:
            raise ValueError(f"面号不存在：{manual_seed}")
        if manual_seed in self.labels:
            raise ValueError(f"该面已标注为「{self.labels[manual_seed]}」")

        candidates = [int(s) for s in seeds if int(s) in self.m.faces]
        if not candidates:
            from .tiger_search import find_tiger_seeds
            found = find_tiger_seeds(self.m, manual_seed, self.params,
                                     self.labels, self.text_groups)
            candidates = [int(item["face"]) for item in found["candidates"]]
        ordered = [manual_seed]
        for seed in candidates:
            if seed != manual_seed and seed not in ordered:
                ordered.append(seed)
        ordered = ordered[:1] + sorted(ordered[1:],
                                       key=lambda s: (-self.m.area_of(s), s))

        labels = dict(self.labels)
        reserved: set[int] = set()
        consumed: set[int] = set()
        groups: list[dict] = []
        errors: list[dict] = []
        for seed in ordered:
            if seed in labels or seed in reserved or seed in consumed:
                continue
            try:
                result = self._grow_with_labels("虎口", seed, labels)
            except ValueError as exc:
                errors.append({"seed_face": seed, "message": str(exc)})
                continue
            faces = sorted(result.faces())
            passed = sorted(result.passed())
            # 与流道队列一致：穿越面只上色，不作为后续种子的屏障。
            occupied = set(faces)
            overlap = occupied & reserved
            if overlap:
                errors.append({
                    "seed_face": seed,
                    "message": "与已扩展虎口重叠：" +
                               ", ".join(str(f) for f in sorted(overlap)[:10]),
                })
                continue
            consumed.update(s for s in ordered if s in occupied)
            reserved.update(occupied)
            labels.update({f: "虎口" for f in occupied})
            attrs = measure(self.m, "虎口", result, faces, self.params)
            gate = quality_gate(self.m, "虎口", attrs)
            groups.append({
                "group_id": f"GT-{len(groups) + 1:03d}",
                "start_seed": seed,
                "consumed_seeds": sorted(s for s in ordered if s in occupied),
                "faces": faces,
                "passed_faces": passed,
                "paint_faces": sorted(set(faces) | set(passed)),
                "attributes": attrs,
                "gate_errors": [] if manual else gate,
                "gate_warnings": gate if manual else [],
                "manual": manual,
                "result": result,
            })
        if not groups:
            detail = errors[0]["message"] if errors else "没有可用种子"
            raise ValueError("没有可扩展的虎口：" + detail)
        self.global_tiger = {
            "status": "preview", "manual_seed": manual_seed, "manual": manual,
            "seed_faces": ordered, "groups": groups, "errors": errors,
        }
        return self._global_tiger_view()

    def confirm_global_tigers(self) -> dict:
        g = self.global_tiger
        if g is None or g["status"] != "preview":
            raise ValueError("没有待确认的虎口队列预览")
        blocked = [{"group_id": group["group_id"],
                    "seed_face": group["start_seed"],
                    "gate_errors": group["gate_errors"]}
                   for group in g["groups"] if group["gate_errors"]]
        if blocked:
            return {"status": "blocked", "groups": blocked,
                    "global": self._global_tiger_view()}
        records = []
        for group in g["groups"]:
            rec = self._make_record(
                "虎口", group["faces"], group["paint_faces"],
                group["start_seed"], group["result"], group["attributes"],
                1 + len(group.get("added", ())) + len(group.get("removed", ())),
                group.get("added", ()), group.get("removed", ()), False, "人工确认(虎口队列)")
            group["feature_id"] = rec["feature_id"]
            records.append(rec)
        g["status"] = "confirmed"
        g["records"] = [{"feature_id": rec["feature_id"],
                         "seed_face_id": rec["seed_face_id"]}
                        for rec in records]
        result = {"status": "saved", "records": records,
                  "global": self._global_tiger_view()}
        # 虎口队列没有后续阶段；释放队列，允许继续搜索并扩散下一批虎口。
        self.global_tiger = None
        return result

    def discard_global_tigers(self) -> dict:
        self.global_tiger = None
        return {"status": "discarded"}

    def expand_global_slides(self, manual_seed: int, seeds=(), manual: bool = False) -> dict:
        return self._expand_seats("行位槽", manual_seed, seeds, manual)

    def expand_global_inserts(self, manual_seed: int, seeds=(), manual: bool = False) -> dict:
        return self._expand_seats("镶件位", manual_seed, seeds, manual)

    def _expand_seats(self, feature, manual_seed, seeds, manual):
        prefix = "GI" if feature == "镶件位" else "GS"
        if self.draft is not None:
            raise ValueError(f"当前还有草稿未确认，不能执行{feature}队列扩散")
        if self.batch:
            raise ValueError("当前还有批量草稿未处理")
        if self.global_slide is not None or self.global_insert is not None:
            raise ValueError("已有行位槽或镶件位队列结果，请先确认或放弃")
        if manual_seed not in self.m.faces:
            raise ValueError(f"面号不存在：{manual_seed}")
        if manual_seed in self.labels:
            raise ValueError(f"该面已标注为「{self.labels[manual_seed]}」")

        candidates = [int(s) for s in seeds if int(s) in self.m.faces]
        if not candidates:
            if feature == "镶件位":
                from .insert_pocket import find_insert_seeds as find_seeds
            else:
                from .slide_search import find_slide_seeds as find_seeds
            found = find_seeds(self.m, manual_seed, self.params, self.labels)
            candidates = [int(item["face"]) for item in found["candidates"]]
        ordered = [manual_seed]
        for seed in candidates:
            if seed != manual_seed and seed not in ordered:
                ordered.append(seed)
        ordered = ordered[:1] + sorted(ordered[1:],
                                       key=lambda s: (-float(self.m.faces[s].area), s))

        labels = dict(self.labels)
        reserved: set[int] = set()
        consumed: set[int] = set()
        groups: list[dict] = []
        errors: list[dict] = []
        for seed in ordered:
            if seed in labels or seed in reserved or seed in consumed:
                continue
            try:
                result = self._grow_with_labels(feature, seed, labels)
            except ValueError as exc:
                errors.append({"seed_face": seed, "message": str(exc)})
                continue
            faces = sorted(result.faces())
            occupied = set(faces)
            overlap = occupied & reserved
            if overlap:
                errors.append({
                    "seed_face": seed,
                    "message": f"与已扩展{feature}重叠：" +
                               ", ".join(str(f) for f in sorted(overlap)[:10]),
                })
                continue
            consumed.update(s for s in ordered if s in occupied)
            reserved.update(occupied)
            labels.update({f: feature for f in occupied})
            attrs = measure(self.m, feature, result, faces, self.params)
            gate = quality_gate(self.m, feature, attrs)
            groups.append({
                "group_id": f"{prefix}-{len(groups) + 1:03d}",
                "start_seed": seed,
                "consumed_seeds": sorted(s for s in ordered if s in occupied),
                "faces": faces,
                "passed_faces": [],
                "paint_faces": faces,
                "attributes": attrs,
                "gate_errors": [] if manual else gate,
                "gate_warnings": gate if manual else [],
                "manual": manual,
                "result": result,
            })
        if not groups:
            detail = errors[0]["message"] if errors else "没有可用种子"
            raise ValueError(f"没有可扩展的{feature}：" + detail)
        preview = {
            "status": "preview", "manual_seed": manual_seed, "manual": manual,
            "seed_faces": ordered, "groups": groups, "errors": errors,
        }
        if feature == "镶件位":
            self.global_insert = preview
        else:
            self.global_slide = preview
        return self._seat_view(preview)

    def confirm_global_slides(self) -> dict:
        return self._confirm_seats("行位槽", self.global_slide)

    def confirm_global_inserts(self) -> dict:
        return self._confirm_seats("镶件位", self.global_insert)

    def discard_global_inserts(self) -> dict:
        self.global_insert = None
        return {"status": "discarded"}

    def _confirm_seats(self, feature, g):
        if g is None or g["status"] != "preview":
            raise ValueError(f"没有待确认的{feature}队列预览")
        blocked = [{"group_id": group["group_id"],
                    "seed_face": group["start_seed"],
                    "gate_errors": group["gate_errors"]}
                   for group in g["groups"] if group["gate_errors"]]
        if blocked:
            return {"status": "blocked", "groups": blocked,
                    "global": self._seat_view(g)}
        records = []
        for group in g["groups"]:
            rec = self._make_record(
                feature, group["faces"], group["paint_faces"],
                group["start_seed"], group["result"], group["attributes"],
                1 + len(group.get("added", ())) + len(group.get("removed", ())),
                group.get("added", ()), group.get("removed", ()), False,
                f"人工确认({feature}队列)")
            group["feature_id"] = rec["feature_id"]
            records.append(rec)
        g["status"] = "confirmed"
        g["records"] = [{"feature_id": rec["feature_id"],
                         "seed_face_id": rec["seed_face_id"]}
                        for rec in records]
        result = {"status": "saved", "records": records,
                  "global": self._seat_view(g)}
        if feature == "镶件位":
            self.global_insert = None
        else:
            self.global_slide = None
        return result

    def discard_global_slides(self) -> dict:
        self.global_slide = None
        return {"status": "discarded"}

    def _global_gate_candidates(self, groups, labels: dict[int, str]) -> list[dict]:
        """Scan the final runner networks; dedupe gate seeds by face."""
        view = _LabelView(self, labels)
        found: dict[int, dict] = {}
        for group in groups:
            network = set(group["faces"]) | set(group["attached_faces"])
            passed = set(group["passed_faces"])
            roles = group.get("attached_roles") or {}
            sources = set(group["faces"]) | {
                f for f in group["attached_faces"]
                if roles.get(str(f)) != "low_level"
            }
            runner_top = (max(float(self.m.faces[f].zmax) for f in group["faces"])
                          if group["faces"] else None)
            for info, result in gate_candidates(
                    self.m, network, passed, view, self.params,
                    source_faces=sources, runner_top=runner_top):
                seed = info["seed_face"]
                if seed in labels:
                    continue
                item = found.get(seed)
                if item is None:
                    item = dict(info)
                    item["source_runner"] = info.get("source_runner")
                    item["source_runners"] = [info.get("source_runner")]
                    item["source_groups"] = [group["group_id"]]
                    direction = result.ctx.get("direction")
                    item["direction"] = ([round(float(x), 6) for x in direction]
                                         if direction is not None else None)
                    found[seed] = item
                else:
                    if info.get("source_runner") is not None:
                        item["source_runners"] = sorted(
                            set(item.get("source_runners") or ())
                            | {info["source_runner"]})
                    item["source_groups"] = sorted(
                        set(item.get("source_groups") or ())
                        | {group["group_id"]})
                    for key in ("outlet_faces", "end_platform_faces",
                                "passed_runner_faces"):
                        item[key] = sorted(set(item.get(key) or ())
                                           | set(info.get(key) or ()))
        return [found[s] for s in sorted(found,
                                         key=lambda s: (-self.m.area_of(s), s))]

    def expand_global_runners(self, manual_seed: int, seeds=()) -> dict:
        """Phase 1: grow every runner seed against one shared reservation."""
        if self.draft is not None:
            raise ValueError("当前还有草稿未确认，不能执行全局流道扩展")
        if self.batch:
            raise ValueError("当前还有批量草稿未处理")
        if self.global_runner is not None:
            raise ValueError("已有全局流道结果，请先确认或放弃")
        if manual_seed not in self.m.faces:
            raise ValueError(f"面号不存在：{manual_seed}")
        if manual_seed in self.labels:
            raise ValueError(f"该面已标注为「{self.labels[manual_seed]}」")

        candidates = [int(s) for s in seeds if int(s) in self.m.faces]
        if not candidates:
            from .seed_search import find_runner_seeds
            found = find_runner_seeds(self.m, manual_seed, self.params, self.labels)
            candidates = [int(item["face"]) for item in found["candidates"]]
        ordered = [manual_seed]
        for seed in candidates:
            if seed != manual_seed and seed not in ordered:
                ordered.append(seed)
        ordered = ordered[:1] + sorted(ordered[1:],
                                       key=lambda s: (-self.m.area_of(s), s))

        labels = dict(self.labels)
        reserved: set[int] = set()
        consumed: set[int] = set()
        groups: list[dict] = []
        errors: list[dict] = []
        for seed in ordered:
            if seed in labels or seed in reserved or seed in consumed:
                continue
            try:
                result = self._grow_with_labels("流道", seed, labels)
            except ValueError as exc:
                errors.append({"seed_face": seed, "message": str(exc)})
                continue
            faces = sorted(set(result.faces()) - set(result.passed()))
            attached_map = runner_attachments(result)
            attached = sorted(f for f in attached_map
                              if f not in labels and f not in reserved)
            passed = sorted(set(result.passed()) - set(attached_map))
            occupied = set(faces) | set(attached)
            overlap = occupied & reserved
            if overlap:
                errors.append({"seed_face": seed,
                               "message": "与已扩展流道重叠：" +
                                          ", ".join(str(f) for f in sorted(overlap)[:10])})
                continue
            consumed.update(s for s in ordered if s in occupied)
            reserved.update(occupied)
            labels.update({f: "流道" for f in occupied})
            attrs = measure(self.m, "流道", result, faces, self.params)
            groups.append({
                "group_id": f"GR-{len(groups) + 1:03d}",
                "start_seed": seed,
                "consumed_seeds": sorted(s for s in ordered if s in occupied),
                "faces": faces,
                "attached_faces": attached,
                "attached_roles": {str(f): attached_map[f].get("role") for f in attached},
                "passed_faces": passed,
                "paint_faces": sorted(set(faces) | set(attached) | set(passed)),
                "attributes": attrs,
                "gate_errors": quality_gate(self.m, "流道", attrs),
                "result": result,
            })
        if not groups:
            detail = errors[0]["message"] if errors else "没有可用种子"
            raise ValueError("没有可扩展的流道：" + detail)

        gate_preview = self._global_gate_candidates(groups, labels)
        self.global_runner = {
            "status": "preview", "manual_seed": manual_seed,
            "seed_faces": ordered, "groups": groups,
            "errors": errors, "gate_candidates": gate_preview,
        }
        self.global_gate = None
        return self._global_runner_view()

    def confirm_global_runners(self) -> dict:
        g = self.global_runner
        if g is None or g["status"] != "preview":
            raise ValueError("没有待确认的全局流道预览")
        blocked = [{"group_id": group["group_id"], "seed_face": group["start_seed"],
                    "gate_errors": group["gate_errors"]}
                   for group in g["groups"] if group["gate_errors"]]
        if blocked:
            return {"status": "blocked", "groups": blocked,
                    "global": self._global_runner_view()}
        records = []
        for group in g["groups"]:
            rec = self._make_record(
                "流道", group["faces"], group["paint_faces"], group["start_seed"],
                group["result"], group["attributes"],
                1 + len(group.get("added", ())) + len(group.get("removed", ())),
                group.get("added", ()), group.get("removed", ()), False,
                "人工确认(全局流道)")
            group["feature_id"] = rec["feature_id"]
            records.append(rec)
        g["status"] = "confirmed"
        g["records"] = [{"feature_id": rec["feature_id"],
                         "seed_face_id": rec["seed_face_id"]} for rec in records]
        return {"status": "saved", "records": records,
                "global": self._global_runner_view()}

    def discard_global_runners(self) -> dict:
        self.global_runner = None
        self.global_gate = None
        return {"status": "discarded"}

    def search_global_gates(self) -> dict:
        """Phase 2: rescan gate seeds after all runner labels are final."""
        g = self.global_runner
        if g is None or g["status"] != "confirmed":
            raise ValueError("请先确认全局流道，再搜索水口种子")
        seeds = self._global_gate_candidates(g["groups"], dict(self.labels))
        self.global_gate = {"status": "seeds", "seeds": seeds, "groups": [],
                            "errors": []}
        return self._global_gate_view()

    def expand_global_gates(self, seed_faces=()) -> dict:
        """Phase 3: grow all gate seeds against runner and prior-gate barriers."""
        if self.draft is not None:
            raise ValueError("当前还有草稿未确认，不能执行全局水口扩展")
        if self.batch:
            raise ValueError("当前还有批量草稿未处理")
        if self.global_runner is None or self.global_runner["status"] != "confirmed":
            raise ValueError("请先确认全局流道")
        if self.global_gate is None or self.global_gate["status"] not in ("seeds", "preview"):
            self.search_global_gates()
        selected = {int(s) for s in seed_faces}
        seeds = [item for item in self.global_gate["seeds"]
                 if not selected or int(item["seed_face"]) in selected]
        # 手动点选的水口也走正常的种子定位，不能被自动候选白名单过滤。
        for fid in sorted(selected - {item["seed_face"] for item in seeds}):
            if fid not in self.m.faces or fid in self.labels:
                raise ValueError(f"水口种子不存在或已标注：{fid}")
            seeds.append({"seed_face": fid, "manual": True})
        if not seeds:
            raise ValueError("没有可扩展的水口种子")

        ordered = sorted(seeds, key=lambda item: (
            -self.m.area_of(int(item["seed_face"])), int(item["seed_face"])))
        runner_tops = {
            group["group_id"]: max(float(self.m.faces[f].zmax) for f in group["faces"])
            for group in self.global_runner["groups"] if group.get("faces")
        }
        labels = dict(self.labels)
        reserved: set[int] = set()
        consumed: set[int] = set()
        groups: list[dict] = []
        errors: list[dict] = []
        for item in ordered:
            seed = int(item["seed_face"])
            if seed in labels or seed in reserved or seed in consumed:
                continue
            source_tops = [runner_tops[gid] for gid in item.get("source_groups", ())
                           if gid in runner_tops]
            active = {"feature_type": "水口",
                      "source_runner": item.get("source_runner"),
                      "passed_runner_faces": item.get("passed_runner_faces", []),
                      "runner_top": max(source_tops) if source_tops else None}
            try:
                result = self._grow_with_labels("水口", seed, labels, None if item.get("manual") else active)
            except ValueError as exc:
                errors.append({"seed_face": seed, "message": str(exc)})
                continue
            faces = sorted(set(result.faces()))
            overlap = set(faces) & reserved
            if overlap:
                errors.append({"seed_face": seed,
                               "message": "与已扩展水口重叠：" +
                                          ", ".join(str(f) for f in sorted(overlap)[:10])})
                continue
            attrs = measure(self.m, "水口", result, faces, self.params)
            gate_errors = self._global_gate_errors(result, faces, attrs)
            if gate_errors:
                errors.append({
                    "seed_face": seed,
                    "message": "；".join(gate_errors),
                    "face_count": len(faces),
                    "area": round(float(attrs.get("area") or 0.0), 3),
                    "width": round(float(attrs.get("width") or 0.0), 3),
                    "skipped": True,
                })
                continue
            consumed.update(int(other["seed_face"]) for other in ordered
                            if int(other["seed_face"]) in faces)
            reserved.update(faces)
            labels.update({f: "水口" for f in faces})
            direction = result.ctx.get("direction")
            groups.append({
                "group_id": f"GG-{len(groups) + 1:03d}",
                "start_seed": seed,
                "source_runner": result.ctx.get("source_runner", item.get("source_runner")),
                "source_face": item.get("detected_from", seed),
                "source_runners": item.get("source_runners", []),
                "direction": ([round(float(x), 6) for x in direction]
                              if direction is not None else None),
                "faces": faces,
                "paint_faces": faces,
                "passed_faces": sorted(set(result.passed())),
                "attributes": attrs,
                "gate_errors": gate_errors,
                "result": result,
            })
        if not groups:
            detail = errors[0]["message"] if errors else "没有可用种子"
            raise ValueError("没有可扩展的水口：" + detail)
        self.global_gate = {"status": "preview", "seeds": seeds,
                            "groups": groups, "errors": errors}
        return self._global_gate_view()

    def confirm_global_gates(self) -> dict:
        g = self.global_gate
        if g is None or g["status"] != "preview":
            raise ValueError("没有待确认的全局水口预览")
        blocked = [{"group_id": group["group_id"], "seed_face": group["start_seed"],
                    "gate_errors": group["gate_errors"]}
                   for group in g["groups"] if group["gate_errors"]]
        if blocked:
            return {"status": "blocked", "groups": blocked,
                    "global": self._global_gate_view()}
        records = []
        for group in g["groups"]:
            rec = self._make_record(
                "水口", group["faces"], group["paint_faces"], group["start_seed"],
                group["result"], group["attributes"],
                1 + len(group.get("added", ())) + len(group.get("removed", ())),
                group.get("added", ()), group.get("removed", ()), False,
                "人工确认(全局水口)")
            group["feature_id"] = rec["feature_id"]
            records.append(rec)
        g["status"] = "confirmed"
        g["records"] = [{"feature_id": rec["feature_id"],
                         "seed_face_id": rec["seed_face_id"]} for rec in records]
        return {"status": "saved", "records": records,
                "global": self._global_gate_view()}

    def discard_global_gates(self) -> dict:
        self.global_gate = None
        return {"status": "discarded"}

    def _make_record(self, ftype, faces, paint_faces, seed, result, attrs, clicks, added, removed,
                     type_changed, status):
        bridge_faces = []
        attached: list[int] = []
        if ftype == "流道":
            attached = sorted((runner_attachments(result).keys() & set(paint_faces)) - self.labels.keys())
            bridge_faces = sorted(f for f in set(paint_faces) - set(faces) - set(attached)
                                  if self.labels.get(f) in (None, "孔"))
            paint_faces = sorted(set(faces) | set(attached))
        self._seq += 1
        fid = f"F-{_dt.date.today():%Y%m%d}-{self._seq:04d}"
        prio = self.params["label_priority"]
        for f in paint_faces:
            if f in self.labels:
                old = self.labels[f]
                self.multi_labels.setdefault(f, [old]).append(ftype)
                if prio.index(ftype) < prio.index(old):
                    self.labels[f], self.face_feature[f] = ftype, fid
            else:
                self.labels[f], self.face_feature[f] = ftype, fid
        self._preview_cache.clear()
        rec = {"feature_id": fid, "feature_type": ftype, "status": status, "face_ids": list(faces),
               "paint_face_ids": list(paint_faces), "seed_face_id": seed, "growth_log": result.trace,
               "attributes": _jsonable(attrs), "operator": self.operator,
               "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
               "rule_version": self.params["rule_version"], "params_version": self.params["params_version"],
               "click_count": clicks, "correction_faces": {"added": sorted(added), "removed": sorted(removed)},
               "type_changed": type_changed, "layer": ftype,
               "color": self.params["layer_colors"].get(ftype)}
        self.records[fid] = rec
        if ftype in ("行位槽", "镶件位"):
            chamfers = set(attrs.get("chamfer_faces", ())) & set(paint_faces)
            rec["chamfer_face_ids"] = sorted(chamfers)
            key = "slide_body_face_ids" if ftype == "行位槽" else "insert_body_face_ids"
            rec[key] = sorted(set(paint_faces) - chamfers)
            if ftype == "镶件位":
                rec["fixing_face_ids"] = []
                for face, diameter in zip(attrs.get("fixing_faces", ()), attrs.get("fixing_diameters", ())):
                    if face in self.labels:
                        continue
                    hole = GrowthResult("孔", [face], {face: "in"}, {face: "INSERT_FIXING"})
                    data = dict(common(self.m, [face]), diameter=diameter, insert_id=fid)
                    self._make_record("孔", [face], [face], face, hole, data, 0, (), (), False, status)
                    rec["fixing_face_ids"].append(face)
        if ftype == "虎口":
            rec["vertical_face_ids"] = sorted(
                set(attrs.get("vertical_wall_faces", ())) & set(paint_faces))
        if ftype == "流道":
            rec["bridged_hole_face_ids"] = bridge_faces
            rec["attached_runner_face_ids"] = attached
            rec["seed_only"] = bool(result.ctx.get("seed_only")) and len(faces) <= 1
            rec["warnings"] = (["仅种子面，未找到连续槽段，请确认"]
                               if rec["seed_only"] else [])
            if bridge_faces:
                self._save_bridged_holes(bridge_faces, result, status)
        return rec

    def _save_bridged_holes(self, faces, result, status):
        # 同一孔内直接相连的同轴孔壁归成一条孔记录。
        unseen = set(faces)
        trace_by_face = {entry["face"]: entry for entry in result.trace if entry["action"] == "pass"}
        while unseen:
            seed = min(unseen)
            group = self.m.coaxial.get(seed)
            unseen.remove(seed)
            component, pending = {seed}, [seed]
            while pending:
                for n in self.m.neighbors(pending.pop()):
                    if n in unseen and group is not None and self.m.coaxial.get(n) == group:
                        unseen.remove(n)
                        component.add(n)
                        pending.append(n)
            new_faces = sorted(f for f in component if f not in self.labels)
            if not new_faces:
                continue

            trace = [dict(trace_by_face[f], action="accept", mode="in")
                     for f in new_faces if f in trace_by_face]
            existing = next((self.records[self.face_feature[f]] for f in sorted(component)
                             if self.labels.get(f) == "孔" and self.face_feature.get(f) in self.records), None)
            if existing is not None:
                for f in new_faces:
                    self.labels[f] = "孔"
                    self.face_feature[f] = existing["feature_id"]
                for key in ("face_ids", "paint_face_ids"):
                    existing[key] = sorted(set(existing[key]) | set(new_faces))
                existing["attributes"].update(common(self.m, existing["face_ids"]))
                existing["growth_log"].extend(trace)
                continue

            attrs = common(self.m, new_faces)
            attrs["diameter"] = round(2 * self.m.faces[new_faces[0]].radius, 3)
            hole_result = GrowthResult(
                "孔", new_faces[:1],
                {f: "in" for f in new_faces},
                {f: "BRIDGED_HOLE" for f in new_faces},
                trace=trace)
            self._make_record("孔", new_faces, new_faces, new_faces[0], hole_result, attrs,
                              0, set(), set(), False, status)

    def _need_draft(self) -> Draft:
        if self.draft is None:
            raise ValueError("当前没有草稿特征")
        return self.draft

    # ------------------------------------------------------------ 查找相似（F）
    def find_similar(self) -> dict:
        d = self._need_draft()
        base = self.view()
        ftype, ba = d.ftype, base["attributes"]
        own = set(base["paint_faces"])
        seeds = self._similar_seeds(d, own)
        cands, seen = [], set()
        for s in seeds:
            try:
                r = self._grow(ftype, s)
            except ValueError:
                continue
            fs = r.faces()
            passed = r.passed()
            context = self._tiger_context(set(fs) | set(passed)) if ftype == "虎口" else []
            attached = sorted(f for f in runner_attachments(r)
                              if f not in self.labels)
            paint = sorted(set(fs) | set(passed) | set(attached) | set(context)) if ftype in ("虎口", "流道") else fs
            key = frozenset(paint)
            label_faces = sorted(set(fs) | set(attached)) if ftype == "流道" else paint
            if not fs or key in seen or set(label_faces) & own or any(f in self.labels for f in label_faces):
                continue
            seen.add(key)
            at = measure(self.m, ftype, r, fs, self.params)
            if _similar(ftype, ba, at) and not quality_gate(self.m, ftype, at):
                cands.append({"seed": s, "faces": fs, "context_faces": context,
                              "attached_faces": attached,
                              "seed_only": bool(r.ctx.get("seed_only")) and len(fs) <= 1,
                              "paint_faces": paint, "attributes": at, "result": r})
        self.similar_cands = cands
        d.click_count += 1
        return {"count": len(cands), "selected_by_default": list(range(len(cands))),
                "candidates": [{"index": i, "faces": c["faces"], "context_faces": c["context_faces"],
                                "attached_faces": c["attached_faces"],
                                "seed_only": c["seed_only"],
                                "paint_faces": c["paint_faces"], "attributes": _jsonable(c["attributes"])}
                               for i, c in enumerate(cands)]}

    def _similar_seeds(self, d: Draft, own: set) -> list[int]:
        m = self.m
        if d.ftype == "孔":
            r0 = d.result.ctx["core_r"]
            ax = d.result.ctx["axis_dir"]
            out = []
            for g, ids in m.coaxial_groups.items():
                if g == d.result.ctx["group"]:
                    continue
                for x in ids:
                    f = m.faces[x]
                    if (f.stype == "cylinder" and abs(f.radius - r0) <= 0.05 and abs(abs(np.dot(f.axis_dir, ax)) - 1) < 1e-3
                            and hole_like(m, f, self.params)):
                        out.append(x)
                        break
            return out
        s0 = m.faces[d.result.start[0]]
        return [f.id for f in m.faces.values()
                if f.id not in own and f.stype == s0.stype and f.slope_class == s0.slope_class
                and abs(f.area - s0.area) <= 0.05 * s0.area + 1e-6]

    def confirm_similar(self, exclude: list[int] = ()) -> dict:
        """默认全选，只传要剔除的编号。先确认当前草稿，再批量保存候选。"""
        d = self._need_draft()
        n_keep = len(self.similar_cands) - len(set(exclude))
        n_saved = 1 + n_keep
        d.click_count = round((d.click_count + len(set(exclude))) / n_saved, 3)   # 总操作数摊到每个特征
        share = d.click_count
        first = self.confirm()
        if first.get("status") == "blocked":
            return first
        saved = [first["record"]]
        for i, c in enumerate(self.similar_cands):
            label_faces = (set(c["faces"]) | set(c.get("attached_faces", []))
                           if d.ftype == "流道" else c["paint_faces"])
            if i in set(exclude) or any(f in self.labels for f in label_faces):
                continue
            saved.append(self._make_record(d.ftype, c["faces"], c["paint_faces"], c["seed"], c["result"],
                                           c["attributes"], share, set(), set(), False, "人工确认(批量)"))
        self.similar_cands = []
        return {"status": "saved", "count": len(saved), "records": saved}

    # ------------------------------------------------------------ 覆盖率 / 导出
    def coverage(self, top: int = 20) -> dict:
        un = [f for f in self.m.faces.values() if f.id not in self.labels]
        tot = self.m.total_area
        un.sort(key=lambda f: -f.area)
        return {"total_faces": len(self.m.faces), "unlabeled_faces": len(un),
                "unlabeled_area_ratio": round(sum(f.area for f in un) / tot, 4) if tot else 0,
                "largest_unlabeled": [{"face": f.id, "area": round(f.area, 3)} for f in un[:top]]}

    def click_report(self) -> dict:
        by = {}
        for r in self.records.values():
            s = by.setdefault(r["feature_type"], {"features": 0, "clicks": 0.0, "type_changed": 0, "corrected_faces": 0})
            s["features"] += 1
            s["clicks"] += r["click_count"]
            s["type_changed"] += int(r["type_changed"])
            s["corrected_faces"] += len(r["correction_faces"]["added"]) + len(r["correction_faces"]["removed"])
        for s in by.values():
            s["avg_clicks"] = round(s["clicks"] / s["features"], 2)
            s["type_change_rate"] = round(s["type_changed"] / s["features"], 3)
        return by

    def export(self) -> dict:
        layers = {}
        for f, t in self.labels.items():
            layers.setdefault(t, set()).add(f)
        for k in ("平坦面", "浅滩面", "陡峭面", "垂直面", "倒角"):
            faces = layers.setdefault(k, set())
            if not isinstance(faces, set):
                faces = set(faces)
                layers[k] = faces
            faces.update(self.slope[k])
        for rec in self.records.values():
            if rec.get("feature_type") in ("行位槽", "镶件位"):
                # 整槽参与拓扑，导出只拆分本记录最终持有的面。
                owned = {f for f in rec["paint_face_ids"]
                         if self.face_feature.get(f) == rec["feature_id"]}
                chamfers = owned.intersection(rec.get("chamfer_face_ids", ()))
                layers.setdefault(rec["feature_type"], set()).difference_update(chamfers)
                layers["倒角"].difference_update(owned - chamfers)
                layers["倒角"].update(chamfers)
                continue
            if rec.get("feature_type") != "虎口":
                continue
            vertical = set(rec.get("vertical_face_ids") or ())
            if not vertical:
                continue
            layers.setdefault("虎口", set()).difference_update(vertical)
            layers.setdefault("垂直面", set()).update(vertical)
        return {"model": self.m.path, "rule_version": self.params["rule_version"],
                "params_version": self.params["params_version"],
                "layers": {k: {"faces": sorted(v), "color": self.params["layer_colors"].get(k)} for k, v in layers.items()},
                "slope_auto": self.slope, "multi_labels": {str(k): v for k, v in self.multi_labels.items()},
                "records": list(self.records.values()), "coverage": self.coverage(),
                "click_report": self.click_report(),
                "pending_followups": _jsonable(self.pending_followups)}

    def face_table(self) -> list[dict]:
        out = []
        for f in self.m.faces.values():
            out.append({"face": f.id, "type": f.stype, "area": round(f.area, 4),
                        "name": f.name, "step_face_id": f.step_face_id,
                        "bbox_min": [round(float(x), 4) for x in f.bbox_min],
                        "bbox_max": [round(float(x), 4) for x in f.bbox_max],
                        "centroid": [round(x, 4) for x in f.centroid],
                        "sample_point": [round(x, 4) for x in f.samples[len(f.samples) // 2]],
                        "shell_ids": list(f.shell_ids),
                        "slope_class": f.slope_class, "label": self.labels.get(f.id)})
        return out


def _similar(ftype, a, b) -> bool:
    def close(x, y, rel=0.03, ab=0.05):
        if x is None or y is None:
            return x == y
        return abs(x - y) <= max(ab, rel * abs(x))
    if a.get("face_count") != b.get("face_count") or not close(a.get("area"), b.get("area"), 0.05):
        return False
    keys = {"孔": ["diameter", "depth", "through"], "虎口": ["height"], "流道": ["radius"], "刻字": ["depth"]}
    for k in keys.get(ftype, ["depth"]):
        if isinstance(a.get(k), bool) or isinstance(b.get(k), bool):
            if a.get(k) != b.get(k):
                return False
        elif not close(a.get(k), b.get(k)):
            return False
    return True


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def dumps(obj) -> str:
    return json.dumps(_jsonable(obj), ensure_ascii=False, indent=2)
