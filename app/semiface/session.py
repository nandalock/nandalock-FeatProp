"""标注会话：草稿 → 隐式确认 → 特征记录；埋点；查找相似；补集；覆盖率；导出。"""
from __future__ import annotations

import datetime as _dt
from copy import copy
import json
import math
import time

import numpy as np

from .enclosure import find_enclosed_faces
from .features import (POCKET_TYPES, auto_slope, gate_candidates, hole_like,
                       make_rule, narrow_edge, recommend, text_clusters)
from .geometry import Model, load_model
from .grow import GrowthResult, grow
from .measure import common, measure, quality_gate
from .runner_groove import runner_attachments
from .chamfer import CHAMFER_TYPES, ChamferGeometry, feature_chamfer_split, load_chamfer_context


_BODY_KEYS = {"行位槽": "slide_body_face_ids", "镶件位": "insert_body_face_ids",
              "虎口": "tiger_body_face_ids"}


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
        self.text_floor_depths: dict[int, float] = {}
        self.text_groups = (text_groups if text_groups is not None else
                            text_clusters(model, params, floor_depths=self.text_floor_depths))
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
        self._parting_glue = None
        self._chamfer_context = None
        self._chamfer_geom: ChamferGeometry | None = None
        self._chamfer_manual: dict = {"added": {}, "removed": set(), "selected": {}}
        self._chamfer_draft: dict | None = None
        self.chamfer_records: dict[str, dict] = {}
        self.chamfer_face_feature: dict[int, str] = {}
        self._chamfer_seq = 0
        self._chamfer_last_snapshot: dict | None = None
        self._chamfer_conflicts: list[dict] = []
        self.clearance_manual_removed: set[int] = set()
        self._clearance_offered_auto: dict[int, list[int]] = {}

    @classmethod
    def open(cls, path: str, params: dict, operator: str = "") -> "Session":
        return cls(load_model(path, params), params, operator)

    def fresh(self) -> "Session":
        """新建空白标注会话，复用已准备的几何和只读派生结果。"""
        new = Session(self.m, self.params, self.operator,
                      text_groups=self.text_groups, slope=self.slope)
        new._chamfer_geom = self._chamfer_geom
        new.text_floor_depths = self.text_floor_depths
        return new

    # ------------------------------------------------------------ 生长
    def _grow(self, ftype: str, seed: int | None) -> GrowthResult:
        rule = make_rule(ftype, self.params)
        start, ctx = rule.normalize(self.m, seed, self)
        if ftype == "避空面" and "roles" in ctx:
            return grow(self.m, rule, start, ctx, self.clearance_labels(), set())
        if any(f in self.labels for f in start) and ftype != "分型面":
            lab = next(self.labels[f] for f in start if f in self.labels)
            raise ValueError(f"种子面已被标注为「{lab}」")
        r = grow(self.m, rule, start, ctx, self.labels, rule.passable)
        if ftype == "流道":
            rule.collect_low_faces(self.m, r, self)
        return r

    def _grow_with_labels(self, ftype: str, seed: int | list[int], labels: dict[int, str],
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

    def _slide_records(self):
        return [r for r in self.records.values() if r.get("feature_type") == "行位槽"]

    def _slide_record_seed_metadata(self, rec):
        attrs = rec.get("attributes") or {}
        if "clearance_reliable_seed_faces" in rec:
            reliable = rec.get("clearance_reliable_seed_faces") or ()
        elif "clearance_seed_face_ids" in rec:
            reliable = rec.get("clearance_seed_face_ids") or ()
        elif attrs.get("reliable_chamfer_faces") is not None:
            reliable = attrs.get("reliable_chamfer_faces") or ()
        else:
            reliable = (set(attrs.get("chamfer_faces") or ())
                        - set(attrs.get("hole_chamfer_faces") or ()))
            reliable |= set(rec.get("chamfer_face_ids") or ())
        pending = rec.get("clearance_pending_chamfer_faces")
        if pending is None:
            pending = attrs.get("pending_chamfer_faces") or ()
        details = rec.get("clearance_chamfer_details") or attrs.get("chamfer_candidate_details") or {}
        reliable = sorted({int(x) for x in (reliable or ()) if int(x) in self.m.faces})
        pending = sorted({int(x) for x in (pending or ()) if int(x) in self.m.faces})
        return reliable, pending, details

    def _slide_active_seed_faces(self, rec):
        reliable, _, _ = self._slide_record_seed_metadata(rec)
        out = []
        for i in reliable:
            if self.labels.get(i) == "避空面" or "避空面" in self.multi_labels.get(i, ()):
                continue
            if self.labels.get(i) in (None, "行位槽"):
                out.append(i)
        return out

    def clearance_labels(self):
        # 行位已分流至倒角/避空种子的面可重用。行位主体仍是屏障，已确认避空不重复生成。
        labels = dict(self.labels)
        for rec in self._slide_records():
            reliable, _, _ = self._slide_record_seed_metadata(rec)
            seeds = set(reliable) | set(rec.get("chamfer_face_ids") or ())
            for i in seeds:
                if labels.get(i) == "行位槽" and "避空面" not in self.multi_labels.get(i, ()):
                    labels.pop(i, None)
        return labels

    def clearance_slide_contexts(self):
        """每个已确认行位槽实例的坐标系、主体面和可靠/待复核倒角种子。"""
        contexts = []
        for rec in self._slide_records():
            attrs = rec.get("attributes") or {}
            frame = rec.get("slide_frame") or attrs.get("slide_frame")
            if not frame:
                continue
            reliable = self._slide_active_seed_faces(rec)
            _, pending, details = self._slide_record_seed_metadata(rec)
            body = rec.get("slide_body_face_ids") or attrs.get("slide_body_faces")
            if not body:
                body = rec.get("paint_face_ids") or rec.get("face_ids") or ()
            # 写层后保留在行位槽组合的可靠倒角也可作为避空起点。
            # 只在本次计算中解除阻挡，原行位槽记录和组合不变。
            body = sorted({int(x) for x in body if int(x) in self.m.faces} - set(reliable))
            contexts.append({
                "slide_id": rec.get("feature_id") or rec.get("record_id") or "",
                "frame": frame,
                "body_faces": body,
                "reliable_seeds": reliable,
                "pending_seeds": pending,
                "details": details,
            })
        return contexts

    def clearance_slide_seed_faces(self):
        """行位槽扩散过程遇到的非孔口倒角面：避空面自动种子。"""
        seeds = set()
        for rec in self._slide_records():
            for i in self._slide_active_seed_faces(rec):
                if i in self.clearance_manual_removed:
                    continue
                seeds.add(i)
        return sorted(seeds)

    def clearance_manual_removed_faces(self):
        return sorted(i for i in self.clearance_manual_removed if i in self.m.faces)

    def clearance_vent_candidates(self):
        """供后续排气口识别读取：避空草稿及已确认记录中的一级排气候选证据。"""
        out = []
        seen = set()

        def collect(attrs):
            for item in (attrs or ()).get("primary_vent_candidates") or ():
                if not isinstance(item, dict):
                    continue
                key = tuple(sorted(int(x) for x in (item.get("faces") or ())))
                if not key or key in seen:
                    continue
                seen.add(key)
                out.append(dict(item))

        if self.draft is not None and self.draft.ftype == "避空面":
            try:
                attrs = measure(self.m, "避空面", self.draft.result,
                                self.faces(), self.params)
                collect(attrs)
            except Exception:
                pass
        for rec in self.records.values():
            if rec.get("feature_type") == "避空面":
                collect(rec.get("attributes"))
        return sorted(out, key=lambda item: tuple(item.get("faces") or ()))

    def clearance_pending_chamfer_faces(self):
        pending = set()
        for rec in self._slide_records():
            pending.update(self._slide_record_seed_metadata(rec)[1])
        return sorted(pending)

    def clearance_status(self):
        """避空面识别前置状态：是否有已确认行位槽及提醒（不禁止继续）。"""
        slide_faces = {i for i, label in self.labels.items() if label == "行位槽"}
        slide_records = self._slide_records()
        preview = bool((self.draft is not None and self.draft.ftype == "行位槽")
                       or (self.global_slide is not None
                           and self.global_slide.get("status") == "preview"))
        ready = bool(slide_faces or slide_records)
        if ready:
            warning = None
        elif preview:
            warning = ("当前行位槽扩散结果尚未确认；建议先确认行位槽，"
                       "避空面会自动纳入行位槽遇到的倒角种子。"
                       "若本模具没有行位槽，可以继续扩散。")
        else:
            warning = ("尚未检测到已确认的行位槽扩散。建议先完成行位槽扩散，"
                       "避空面会自动纳入行位槽遇到的倒角种子；"
                       "如果本模具没有行位槽，可以继续避空面识别。")
        return {"slide_ready": ready,
                "slide_record_count": len(slide_records),
                "slide_face_count": len(slide_faces),
                "slide_preview_pending": preview,
                "slide_seed_faces": self.clearance_slide_seed_faces(),
                "slide_pending_chamfer_faces": self.clearance_pending_chamfer_faces(),
                "manual_removed_seed_faces": self.clearance_manual_removed_faces(),
                "warning": warning}

    def clearance_index(self):
        from .clearance import ClearanceIndex
        return ClearanceIndex(
            self.m, self.params, self.clearance_labels(),
            slide_seeds=self.clearance_slide_seed_faces(),
            slide_instances=self.clearance_slide_contexts(),
            removed_seeds=self.clearance_manual_removed)

    def find_clearance_seeds(self, seed=None):
        index = self.clearance_index()
        result = index.search(seed)
        status = self.clearance_status()
        pending = set(status.get("slide_pending_chamfer_faces") or ())
        pending.update(index.pending_chamfer_faces or ())
        covered_auto = set()
        for item in getattr(index, "slide_results", ()) or ():
            pending.update(int(k) for k in (item.get("pending_review") or {}))
            covered_auto.update(item.get("network_faces") or ())
        pending -= covered_auto
        result.update({
            "slide_ready": status["slide_ready"],
            "slide_warning": status["warning"],
            "slide_seed_faces": status["slide_seed_faces"],
            "slide_preview_pending": status["slide_preview_pending"],
            "slide_pending_chamfer_faces": status["slide_pending_chamfer_faces"],
            "pending_chamfer_faces": sorted(x for x in pending if x in self.m.faces),
            "manual_removed_seed_faces": status["manual_removed_seed_faces"],
            "vent_auto_seed_faces": sorted(
                int(region.seed) for region in index.regions
                if getattr(region, "vent_evidence", None) and region.auto),
        })
        offered = {}
        for cand in result.get("candidates", ()):
            if not cand.get("auto"):
                continue
            face = int(cand["face"])
            members = cand.get("reliable_seeds") or [face]
            offered[face] = [int(x) for x in members]
        self._clearance_offered_auto = offered
        return result

    def grow_clearances(self, seeds, removed_seeds=(), include_local_relief=True):
        from .clearance import ClearanceIndex
        if self.draft is not None:
            raise ValueError("请先确认或放弃当前结果")
        seeds = [int(s) for s in (seeds or ())]
        contexts = self.clearance_slide_contexts()
        raw_auto = set()
        for rec in self._slide_records():
            raw_auto.update(self._slide_active_seed_faces(rec))
        explicit_removed = {int(x) for x in (removed_seeds or ()) if int(x) in self.m.faces}
        self.clearance_manual_removed.update(explicit_removed & raw_auto)
        for seed in seeds:
            if seed in self.clearance_manual_removed:
                self.clearance_manual_removed.discard(seed)
        auto = sorted(raw_auto - self.clearance_manual_removed)
        all_seeds = list(dict.fromkeys([*seeds, *auto]))
        labels = self.clearance_labels()
        index = ClearanceIndex(
            self.m, self.params, labels, slide_seeds=auto,
            slide_instances=contexts, removed_seeds=self.clearance_manual_removed)
        vent_auto = set()
        for region in index.regions:
            if getattr(region, "vent_evidence", None) and region.auto:
                vent_auto.update(int(x) for x in (getattr(region, "reliable_seeds", ())
                                                  or (region.seed,)))
        newly_removed = explicit_removed & vent_auto
        if newly_removed:
            self.clearance_manual_removed.update(newly_removed)
            index = ClearanceIndex(
                self.m, self.params, labels, slide_seeds=auto,
                slide_instances=contexts, removed_seeds=self.clearance_manual_removed)
        starts, ctx = index.plan(all_seeds, include_local_relief=include_local_relief,
                                 removed_seeds=explicit_removed)
        result = grow(self.m, make_rule("避空面", self.params), starts, ctx, labels, set())
        pending = set(ctx.get("pending_chamfer_faces") or ())
        for item in contexts:
            pending.update(item.get("pending_seeds") or ())
        pending.update(index.pending_chamfer_faces or ())
        for item in getattr(index, "slide_results", ()) or ():
            pending.update(int(k) for k in (item.get("pending_review") or {}))
        selected = ctx["selected_seeds"]
        ctx["include_local_relief"] = include_local_relief
        ctx["local_relief_faces"] = sorted(set(result.faces()).intersection(ctx["local_additions"]))
        ctx["manual_seed_faces"] = sorted(set(selected) - raw_auto)
        ctx["reliable_seed_faces"] = auto
        ctx["removed_seed_faces"] = self.clearance_manual_removed_faces()
        roles = ctx.get("roles") or {}
        ctx["pending_chamfer_faces"] = sorted(
            x for x in pending if x in self.m.faces and x not in roles)
        seed_face = selected[0] if selected else starts[0]
        self.draft = Draft("避空面", seed_face, result, ["避空面"])
        self.draft.manual = True
        return self.view()

    def grow(self, seed: int, ftype: str | None = None, manual: bool = False) -> dict:
        """点击种子面。若存在草稿，先隐式确认上一个特征。

        manual=True 表示种子由工程师手动选定，质量门只提示不拦截。
        """
        if seed not in self.m.faces:
            raise ValueError(f"面号不存在：{seed}")
        if seed in self.labels and not (
                ftype == "避空面" and self.clearance_labels().get(seed) in (None, "孔")):
            raise ValueError(f"该面已标注为「{self.labels[seed]}」（{self.face_feature[seed]}）")
        if self.draft is not None:
            res = self.confirm()
            if res.get("status") == "blocked":
                return res
        t, r, recs = self._choose(seed, ftype)
        if t == "避空面":
            raw_auto = set()
            for rec in self._slide_records():
                raw_auto.update(self._slide_active_seed_faces(rec))
            pending = set(r.ctx.get("pending_chamfer_faces") or ())
            for item in self.clearance_slide_contexts():
                pending.update(item.get("pending_seeds") or ())
            r.ctx["manual_seed_faces"] = [] if seed in raw_auto else [seed]
            r.ctx["reliable_seed_faces"] = sorted(
                raw_auto - self.clearance_manual_removed)
            r.ctx["removed_seed_faces"] = self.clearance_manual_removed_faces()
            roles = r.ctx.get("roles") or {}
            r.ctx["pending_chamfer_faces"] = sorted(
                x for x in pending if x in self.m.faces and x not in roles)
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

    # ------------------------------------------------------------ 倒角识别与归层
    def _chamfer_geometry(self, only_faces=None):
        if only_faces is None:
            if self._chamfer_geom is None:
                self._chamfer_geom = ChamferGeometry(self.m, self.params)
            return self._chamfer_geom
        if self._chamfer_geom is not None:
            return self._chamfer_geom.subset(only_faces)
        return ChamferGeometry(self.m, self.params, only_faces=only_faces)

    def _copy_chamfer_manual(self):
        return {
            "added": dict(self._chamfer_manual.get("added", {})),
            "removed": set(self._chamfer_manual.get("removed", set())),
            "selected": dict(self._chamfer_manual.get("selected", {})),
        }

    def _chamfer_labels(self):
        # Test labels never claim ownership of a face or block feature growth.
        if self._chamfer_context is None:
            self._chamfer_context = load_chamfer_context(self.m)
        return self._chamfer_context | self.labels if self._chamfer_context else self.labels

    def _build_chamfer_result(self, mode, seed_face, include_glue, types):
        start = time.perf_counter()
        labels = self._chamfer_labels()
        cached = self._chamfer_geom is not None
        geom = self._chamfer_geometry()
        result = geom.build_result(
            labels, self.multi_labels, self.records,
            include_glue=bool(include_glue), types=list(types),
            seed_face=seed_face if mode == "seed" else None,
            manual=self._copy_chamfer_manual())
        result["summary"].update(context_faces=len(self._chamfer_context or {}),
                                 geometry_cached=cached,
                                 request_s=round(time.perf_counter() - start, 3))
        return result

    def _decorate_chamfer_view(self, res, status):
        out = dict(res)
        out["status"] = status
        out["chamfer_conflicts"] = _jsonable(self._chamfer_conflicts)
        out["confirmed_face_ids"] = sorted({
            int(f) for rec in self.chamfer_records.values()
            for f in rec.get("written_face_ids", ())
        })
        out["confirmed_records"] = [rec["record_id"] for rec in self.chamfer_records.values()]
        out["manual_correction"] = {
            "added": {str(k): v for k, v in self._chamfer_manual.get("added", {}).items()},
            "removed": sorted(self._chamfer_manual.get("removed", set())),
            "selected": dict(self._chamfer_manual.get("selected", {})),
        }
        return out

    def recognize_chamfers(self, mode: str = "whole", seed_face: int | None = None,
                           include_glue: bool = False, types=None) -> dict:
        """Full-model or reference-seed chamfer recognition with unified ownership."""
        if mode not in ("whole", "seed"):
            raise ValueError("倒角识别模式必须是 whole 或 seed")
        type_list = list(types) if types is not None else list(CHAMFER_TYPES)
        bad = [t for t in type_list if t not in CHAMFER_TYPES]
        if bad:
            raise ValueError(f"不支持的倒角类型：{', '.join(map(str, bad))}")
        if not type_list:
            raise ValueError("至少选择一种倒角类型（斜倒角/圆倒角）")
        if mode == "seed":
            if seed_face is None:
                raise ValueError("参考种子识别需要点击一个倒角面")
            seed_face = int(seed_face)
            if seed_face not in self.m.faces:
                raise ValueError(f"面号不存在：{seed_face}")
        else:
            seed_face = None
        previous = self._chamfer_draft
        if (previous is None or previous.get("status") != "preview"
                or previous.get("mode") != mode or previous.get("seed_face") != seed_face):
            self._chamfer_manual = {"added": {}, "removed": set(), "selected": {}}
        res = self._build_chamfer_result(mode, seed_face, include_glue, type_list)
        res = self._decorate_chamfer_view(res, "preview")
        self._chamfer_draft = {
            "mode": mode, "seed_face": seed_face,
            "include_glue": bool(include_glue), "types": type_list,
            "result": res, "status": "preview",
        }
        return res

    def chamfer_view(self) -> dict:
        if self._chamfer_draft is None:
            return {
                "status": "none", "mode": None, "seed_face": None,
                "options": {"include_glue": False, "types": list(CHAMFER_TYPES)},
                "reference": None, "groups": [],
                "summary": {"geometry_band_count": 0, "group_count": 0,
                            "candidate_face_count": 0, "selected_face_count": 0,
                            "pending_face_count": 0},
                "candidate_face_ids": [], "selected_face_ids": [], "pending_face_ids": [],
                "chamfer_conflicts": _jsonable(self._chamfer_conflicts),
                "confirmed_face_ids": sorted({
                    int(f) for rec in self.chamfer_records.values()
                    for f in rec.get("written_face_ids", ())}),
                "confirmed_records": [rec["record_id"] for rec in self.chamfer_records.values()],
            }
        return self._decorate_chamfer_view(self._chamfer_draft["result"],
                                           self._chamfer_draft["status"])

    def edit_chamfers(self, group_id: str | None = None, add=(), remove=(),
                      select_groups=(), deselect_groups=(), reset: bool = False) -> dict:
        """Adjust the unconfirmed chamfer draft: per-face add/remove and group toggles."""
        if self._chamfer_draft is None or self._chamfer_draft.get("status") != "preview":
            raise ValueError("当前没有待确认的倒角识别结果")
        result = self._chamfer_draft["result"]
        groups = {g["group_id"]: g for g in result.get("groups", [])}
        if group_id is not None and group_id not in groups:
            raise ValueError(f"倒角结果组不存在：{group_id}")
        add_set = {int(f) for f in add or ()}
        remove_set = {int(f) for f in remove or ()}
        if add_set & remove_set:
            raise ValueError("同一个面不能同时增加和移除")
        if (add_set | remove_set) - self.m.faces.keys():
            raise ValueError("选面不属于当前模型，请重新加载")
        if select_groups or deselect_groups:
            for gid in list(select_groups or ()) + list(deselect_groups or ()):
                if gid not in groups:
                    raise ValueError(f"倒角结果组不存在：{gid}")
        if reset:
            self._chamfer_manual = {"added": {}, "removed": set(), "selected": {}}
        else:
            for f in sorted(add_set):
                gid = group_id
                if gid is None:
                    gid = next((g["group_id"] for g in groups.values()
                                if f in g["candidate_faces"]), None)
                if gid is None:
                    raise ValueError(f"面 {f} 不在当前结果组中，请先选择要加入的组")
                self._chamfer_manual["added"][f] = gid
                self._chamfer_manual["removed"].discard(f)
            for f in sorted(remove_set):
                self._chamfer_manual["added"].pop(f, None)
                self._chamfer_manual["removed"].add(f)
            for gid in select_groups or ():
                self._chamfer_manual["selected"][gid] = True
            for gid in deselect_groups or ():
                self._chamfer_manual["selected"][gid] = False
        draft = self._chamfer_draft
        res = self._build_chamfer_result(draft["mode"], draft["seed_face"],
                                         draft["include_glue"], draft["types"])
        res = self._decorate_chamfer_view(res, "preview")
        draft["result"] = res
        return res

    def discard_chamfers(self) -> dict:
        """Drop only the current temporary chamfer draft/selection."""
        if self._chamfer_draft is not None and self._chamfer_draft.get("status") == "preview":
            self._chamfer_draft = None
            self._chamfer_manual = {"added": {}, "removed": set(), "selected": {}}
        return {"status": "discarded", "chamfer": self.chamfer_view()}

    def confirm_chamfers(self) -> dict:
        """Confirm selected chamfer groups and record their final written layer faces."""
        if self._chamfer_draft is None or self._chamfer_draft.get("status") != "preview":
            raise ValueError("当前没有待确认的倒角识别结果")
        draft = self._chamfer_draft
        # Re-evaluate against the latest labels/records before confirming.
        res = self._build_chamfer_result(draft["mode"], draft["seed_face"],
                                         draft["include_glue"], draft["types"])
        res = self._decorate_chamfer_view(res, "preview")
        draft["result"] = res
        chosen = [g for g in res["groups"] if g.get("selected_faces")]
        if not chosen:
            raise ValueError("没有已选中的倒角面，请先选择结果组或手工补面")
        snapshot = {
            "draft": {
                "mode": draft["mode"], "seed_face": draft["seed_face"],
                "include_glue": draft["include_glue"], "types": list(draft["types"]),
                "result": res, "status": "preview",
            },
            "manual": self._copy_chamfer_manual(),
            "record_ids": set(self.chamfer_records.keys()),
            "conflicts": list(self._chamfer_conflicts),
            "multi_labels": {k: list(v) for k, v in self.multi_labels.items()},
            "chamfer_face_feature": dict(self.chamfer_face_feature),
        }
        self._chamfer_last_snapshot = snapshot
        records = []
        now = _dt.datetime.now().isoformat(timespec="seconds")
        for group in chosen:
            self._chamfer_seq += 1
            rid = f"CH-{_dt.date.today():%Y%m%d}-{self._chamfer_seq:04d}"
            written = sorted(int(f) for f in group["selected_faces"])
            assocs = group.get("functional_associations") or []
            source_ids = sorted({a.get("feature_id") for a in assocs if a.get("feature_id")})
            source_types = sorted({a.get("feature_type") for a in assocs if a.get("feature_type")})
            mc = group.get("manual_correction") or {}
            manual_used = bool(mc.get("selected_override") is not None
                               or mc.get("added_faces") or mc.get("removed_faces"))
            rec = {
                "record_id": rid, "feature_id": rid, "feature_type": "倒角",
                "group_id": group["group_id"],
                "geometry_group_id": group["geometry_group_id"],
                "type": group["type"], "status": "人工确认",
                "face_ids": written, "paint_face_ids": written,
                "written_face_ids": written,
                "candidate_face_ids": list(group["candidate_faces"]),
                "main_face_ids": list(group["main_face_ids"]),
                "connector_face_ids": list(group["connector_face_ids"]),
                "layer": "倒角",
                "color": self.params["layer_colors"].get("倒角"),
                "seed_face_id": draft.get("seed_face"),
                "attributes": {
                    "type": group["type"],
                    "dimensions": group["dimensions"],
                    "fit_quality": group["fit_quality"],
                    "supports": group["supports"],
                },
                "dimensions": group["dimensions"],
                "fit_quality": group["fit_quality"],
                "supports": group["supports"],
                "functional_associations": assocs,
                "source_feature_ids": source_ids,
                "source_feature_types": source_types,
                "region": group["region"],
                "glue_status": group["glue_status"],
                "default_decision": group["default_decision"],
                "default_reason": group["reason"],
                "reason": group["reason"],
                "reasons": group.get("reasons", []),
                "decision_source": "manual" if manual_used else "default",
                "manual_correction": mc,
                "options": dict(res["options"]),
                "operator": self.operator,
                "timestamp": now,
                "rule_version": self.params["rule_version"],
                "params_version": self.params["params_version"],
            }
            self.chamfer_records[rid] = rec
            records.append(rec)
            for f in written:
                self.chamfer_face_feature[f] = rid
                labels = self.multi_labels.setdefault(f, [])
                if self.labels.get(f) == "避空面" and "避空面" not in labels:
                    labels.append("避空面")
                if "倒角" not in labels:
                    labels.append("倒角")
        write_faces = sorted({f for rec in records for f in rec["written_face_ids"]})
        layer_plan = {
            "write": [{"layer": "倒角", "faces": write_faces}],
            "remove_from": {},
            "records": [{"record_id": rec["record_id"], "feature_type": "倒角",
                         "layer": "倒角", "layer_face_ids": rec["written_face_ids"],
                         "chamfer_face_ids": rec["written_face_ids"]} for rec in records],
        }
        res = self._decorate_chamfer_view(res, "confirmed")
        res["layer_plan"] = layer_plan
        draft["result"] = res
        draft["status"] = "confirmed"
        return {"status": "saved", "records": records, "layer_plan": layer_plan,
                "chamfer": res, "conflicts": _jsonable(self._chamfer_conflicts)}

    def restore_last_chamfer_confirm(self) -> dict:
        """Restore the unconfirmed draft if writing the confirmed combo failed."""
        snap = self._chamfer_last_snapshot
        if snap is None:
            raise ValueError("没有可恢复的倒角确认")
        for rid in list(self.chamfer_records):
            if rid not in snap["record_ids"]:
                self.chamfer_records.pop(rid, None)
            else:
                # Earlier records were not modified by this confirmation.
                pass
        self.multi_labels = {k: list(v) for k, v in snap["multi_labels"].items()}
        self.chamfer_face_feature = dict(snap["chamfer_face_feature"])
        self._chamfer_draft = snap["draft"]
        self._chamfer_manual = snap["manual"]
        self._chamfer_conflicts = snap["conflicts"]
        self._chamfer_last_snapshot = None
        out = self.chamfer_view()
        return {"status": "restored", "chamfer": out}

    def set_type(self, ftype: str) -> dict:
        d = self._need_draft()
        if d.origin == "box" and d.ftype == ftype == "刻字":
            return self.view()  # 重选同一类型时保持框选范围和手动修正。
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
                d.original_context = set(self._tiger_preview_context(original, d.result))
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

    def find_parting_seeds(self, seed: int) -> dict:
        from .parting import PartingSearch
        if self.draft is not None:
            raise ValueError("请先确认或放弃当前草稿")
        return PartingSearch(self).search(seed)

    def grow_parting(self, seeds, removed_seeds=(), manual_seeds=()) -> dict:
        from .parting import PartingSearch
        if self.draft is not None:
            raise ValueError("请先确认或放弃当前草稿")
        result = PartingSearch(self).expand(seeds, removed_seeds, manual_seeds)
        self.draft = Draft("分型面", result.start[0], result, ["分型面"])
        return self.view()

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
        selected = set(face_ids)
        hit = [g for g in self.text_groups if not selected.isdisjoint(g)]
        if not hit:
            raise ValueError("框选范围内没有刻字小面簇")
        group = sorted(i for g in hit for i in g)
        seed = next(i for i in group if i in selected)
        rule = make_rule("刻字", self.params)
        start, ctx = rule.start_group(group, self)
        r = grow(self.m, rule, start, ctx, self.labels, rule.passable)
        d = Draft("刻字", seed, r, ["刻字"])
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

    def _tiger_preview_context(self, feature_faces: set[int], result) -> list[int]:
        # 组合台面仅展示从台面到定位壁的已验证路径，与批量扩散一致。
        if "cap_walls" in result.ctx:
            return []
        return self._tiger_context(feature_faces)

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

    def _tiger_transitions(self, result, attrs, passed):
        """保留操作员当前选中的穿越面，不改变主体计数和质量门。"""
        selected = set(passed)
        for key in ("bottom_chamfer_faces", "bottom_fillet_faces"):
            attrs[key] = sorted(selected.intersection(result.ctx.get(key, ())))
        attrs["transition_faces"] = sorted(selected)
        # 侧棱窄斜面可能因接近竖直先被当作侧壁。只检查接到过渡带的窄棱。
        edges = {i for i in attrs.get("wall_faces", ())
                 if result.reason.get(i) in ("SIDE_WALL", "RING_WALL", "SIDE_WALL_VERTICAL")
                 and selected.intersection(self.m.neighbors(i))
                 and narrow_edge(self.m, self.m.faces[i], self.params)}
        attrs["chamfer_faces"] = sorted(selected | edges)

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
            self._tiger_transitions(d.result, attrs, passed)
            if d.original_context is None:
                context = self._tiger_preview_context(set(fs) | set(passed), d.result)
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
        if d.ftype == "刻字" and d.result.ctx.get("skipped_text_groups"):
            warnings.append(f"已跳过 {d.result.ctx['skipped_text_groups']} 组含已标注面的刻字")
        if d.ftype == "避空面":
            st = self.clearance_status()
            attrs["slide_ready"] = st["slide_ready"]
            if st["warning"]:
                warnings.append(st["warning"])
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
        if d.ftype == "避空面":
            from .vent_clearance import primary_candidates
            d.followups = primary_candidates(self.m, attrs.get("vent_evidence") or {},
                                            fs, self.labels, self.params)
            return d.followups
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
            f for f in attached
            if attached_map[f].get("role") not in ("low_level", "terminal_cap",
                                                   "terminal_sliver")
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
                attached = runner_attachments(flow)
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
        # 水口以孔壁为终点时，孔仍能独立归层。型腔出口和大内环不能作为孔种子。
        terminals = {n for n in terminals if not hole_like(self.m, self.m.faces[n], self.params)}
        occupied.update(terminals)
        boundary = {n for f in gates for n in self.m.neighbors(f)} - occupied
        hole_seeds = {n for n in boundary if hole_like(self.m, self.m.faces[n], self.params)}
        for opening in self.m.hole_openings:
            if opening.wall_faces.intersection(gates | network):
                continue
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

    def discard_followups(self, followup_ids: list[str]) -> dict:
        """只移除用户选定的待生成候选，按 ID 匹配以免列表过滤或刷新导致错删。"""
        if self.draft is not None or self.batch:
            raise ValueError("请先处理当前草稿或批量结果")
        requested = set(followup_ids)
        if not requested or not all(requested):
            raise ValueError("请选择要放弃的后续候选")
        if not requested.issubset(item["followup_id"] for item in self.pending_followups):
            raise ValueError("后续候选已变化，请刷新后重新选择")
        self.pending_followups[:] = [item for item in self.pending_followups
                                     if item["followup_id"] not in requested]
        return {"status": "discarded", "count": len(requested),
                "pending_followups": self.get_followups()}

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
            "paint_faces": sorted({f for group in groups for f in group["paint_faces"]}),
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
            if feature == "镶件位" and groups and groups[0]["start_seed"] == preview.get("reference_seed"):
                from .insert_pocket import apply_insert_reference
                apply_insert_reference(groups[0]["attributes"], attrs, self.params)
            if feature == "虎口":
                self._tiger_transitions(result, attrs, group["passed_faces"])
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
                # 镶件位只放宽实际手选或调整过的组，不影响同一批其他自动组。
                if feature == "镶件位":
                    manual_group = bool(base.get("manual") or added or group["removed"])
                    if not manual_group and not gate and attrs.get("confidence") != "high":
                        gate.append("该组重新测量后未达到自动确认条件，请人工复核")
                else:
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

    def expand_global_tigers(self, manual_seed: int, seeds=(), manual: bool = False, removed_seeds=()) -> dict:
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

        from .tiger_cap import connected_seeds
        if not seeds:
            from .tiger_search import find_tiger_seeds
            found = find_tiger_seeds(self.m, manual_seed, self.params,
                                     self.labels, self.text_groups)
            seeds = [i for group in found["seed_groups"] for i in group]
        ordered = list(dict.fromkeys([manual_seed, *map(int, seeds)]))
        components = connected_seeds(self.m, ordered)

        labels = dict(self.labels)
        for i in set(removed_seeds).difference(ordered):
            labels.setdefault(i, "人工移除")
        reserved: set[int] = set()
        consumed: set[int] = set()
        groups: list[dict] = []
        errors: list[dict] = []
        for component in components:
            seed = component[0]
            if consumed.issuperset(component):
                continue
            try:
                selected = seed if len(component) == 1 else component
                result = self._grow_with_labels("虎口", selected, labels)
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
            self._tiger_transitions(result, attrs, passed)
            gate = quality_gate(self.m, "虎口", attrs)
            groups.append({
                "group_id": f"GT-{len(groups) + 1:03d}",
                "start_seed": seed, "seed_faces": list(result.start),
                "selected_faces": component,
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

    def expand_global_inserts(self, manual_seed: int, seeds=(), manual: bool = False,
                              manual_seeds=None, expected_faces=None) -> dict:
        return self._expand_seats("镶件位", manual_seed, seeds, manual, manual_seeds, expected_faces)

    def _insert_batch_plans(self, seeds):
        """标记占用前先核对底面归属，允许先点台阶、后点下层底面。"""
        rule = make_rule("镶件位", self.params)
        plans = {}
        for seed in seeds:
            if seed in self.labels:
                continue
            try:
                _, ctx = rule.normalize(self.m, seed, self)
            except ValueError:
                # 失败的面仍交给正常扩散路径报告，或由另一座的已验证轮廓收进。
                continue
            plans[seed] = ctx
        choices = {}
        for seed, own in plans.items():
            if "through" in own:
                choices[seed] = own
                continue
            floor = own["floor"]
            # 共用一张墙不足以合并。父轮廓须实际到达点击面，并把子底面认作支撑。
            eligible = [ctx for ctx in plans.values() if "through" not in ctx
                        and seed in ctx["insert_plan"]
                        and ctx["insert_plan"].get(floor) in ("INSERT_FLOOR", "INSERT_STEP")]
            if eligible:
                choices[seed] = min(eligible, key=lambda c: (
                    -sum(i in c["insert_plan"] for i in seeds),
                    float(self.m.faces[c["floor"]].zmin),
                    -len(c["insert_plan"]), c["floor"]))
        return choices

    def _expand_seats(self, feature, manual_seed, seeds, manual, manual_seeds=None,
                      expected_faces=None):
        prefix = "GI" if feature == "镶件位" else "GS"
        explicit = None if manual_seeds is None else set(manual_seeds)
        reference_seed = (manual_seed if feature == "镶件位" and
                          (explicit is None or manual_seed in explicit) else None)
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

        plans = self._insert_batch_plans(ordered) if feature == "镶件位" and len(ordered) > 1 else {}
        labels = dict(self.labels)
        reserved: set[int] = set()
        consumed: set[int] = set()
        groups: list[dict] = []
        errors: list[dict] = []
        for seed in ordered:
            if seed in labels or seed in reserved or seed in consumed:
                continue
            try:
                ctx = plans.get(seed)
                if ctx is not None and reserved.isdisjoint(ctx["insert_plan"]):
                    rule = make_rule(feature, self.params)
                    ctx = dict(ctx, blocked=frozenset(labels))
                    from .insert_geometry import plan_starts
                    result = grow(self.m, rule, plan_starts(self.m, seed, ctx), ctx, labels, rule.passable)
                else:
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
            if feature == "镶件位":
                attrs["merged_seeds"] = sorted(occupied.intersection(ordered))
            if reference_seed is not None and groups and groups[0]["start_seed"] == reference_seed:
                from .insert_pocket import apply_insert_reference
                apply_insert_reference(groups[0]["attributes"], attrs, self.params)
            gate = quality_gate(self.m, feature, attrs)
            by_hand = bool(manual) if explicit is None else seed in explicit
            if (feature == "镶件位" and not by_hand and not gate
                    and attrs.get("confidence") != "high"):
                gate.append("该组重新测量后未达到自动确认条件，请人工复核")
            groups.append({
                "group_id": f"{prefix}-{len(groups) + 1:03d}",
                "start_seed": seed,
                "consumed_seeds": sorted(s for s in ordered if s in occupied),
                "faces": faces,
                "passed_faces": [],
                "paint_faces": faces,
                "attributes": attrs,
                "gate_errors": [] if by_hand else gate,
                "gate_warnings": gate if by_hand else [],
                "manual": by_hand,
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
            if expected_faces is not None and set(expected_faces) != reserved:
                raise ValueError("镶件位选面归属已变化，请重新查找种子并核对勾选区域")
            preview["reference_seed"] = reference_seed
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
        if feature == "镶件位" and any(
                i in self.labels for group in g["groups"] for i in group["paint_faces"]):
            raise ValueError("镶件位候选面已有其他归属，请放弃后重新核对")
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
                if roles.get(str(f)) not in ("low_level", "terminal_cap",
                                             "terminal_sliver")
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
                if ftype == "避空面" and f in self.multi_labels and ftype not in self.multi_labels[f]:
                    self.multi_labels[f].append(ftype)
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
        if ftype in _BODY_KEYS:
            if ftype == "虎口":
                self._tiger_transitions(result, rec["attributes"], set(result.passed()) & set(paint_faces))
            if ftype == "镶件位":
                rec["fixing_face_ids"] = []
                for face, diameter in zip(attrs.get("fixing_faces", ()), attrs.get("fixing_diameters", ())):
                    members = attrs.get("fixing_groups", {}).get(str(face), [face])
                    if any(i in self.labels for i in members):
                        continue
                    hole = GrowthResult("孔", [face], dict.fromkeys(members, "in"),
                                        dict.fromkeys(members, "INSERT_FIXING"))
                    data = dict(common(self.m, members), diameter=diameter, insert_id=fid)
                    self._make_record("孔", members, members, face, hole, data, 0, (), (), False, status)
                    rec["fixing_face_ids"].extend(members)
            candidates = set(rec["attributes"].get("chamfer_faces", ())) & set(paint_faces)
            try:
                split = feature_chamfer_split(
                    self.m, self.params, self._chamfer_labels(), self.multi_labels, self.records, rec, self._chamfer_geom)
                split_ch = set(split.get("chamfer", ())) & candidates
                split_reasons = split.get("reasons", {})
            except Exception:
                # Conservative fallback: keep transitions in the source feature.
                split_ch = set()
                split_reasons = {"error": "SPLIT_FALLBACK"}
            rec["chamfer_candidate_face_ids"] = sorted(candidates)
            rec["chamfer_face_ids"] = sorted(split_ch)
            rec["kept_chamfer_face_ids"] = sorted(candidates - split_ch)
            rec["chamfer_split_reasons"] = split_reasons
            vertical = set()
            if ftype == "虎口":
                vertical = (set(attrs.get("vertical_wall_faces", ())) & set(paint_faces)) - split_ch
                rec["vertical_face_ids"] = sorted(vertical)
            key = _BODY_KEYS[ftype]
            rec[key] = sorted(set(paint_faces) - split_ch - vertical)
            rec["layer_face_ids"] = rec[key]
        if ftype == "行位槽":
            hole_chamfers = set(attrs.get("hole_chamfer_faces") or ())
            if attrs.get("reliable_chamfer_faces") is not None:
                reliable = sorted(
                    int(x) for x in (attrs.get("reliable_chamfer_faces") or ())
                    if int(x) in self.m.faces and int(x) not in hole_chamfers)
            else:
                reliable = sorted(
                    (set(attrs.get("chamfer_faces") or ()) & set(paint_faces)) - hole_chamfers)
            pending = sorted(
                int(x) for x in (attrs.get("pending_chamfer_faces") or ())
                if int(x) in self.m.faces and int(x) not in hole_chamfers
                and int(x) not in reliable)
            rec["clearance_seed_face_ids"] = reliable
            rec["clearance_reliable_seed_faces"] = reliable
            rec["clearance_pending_chamfer_faces"] = pending
            rec["clearance_chamfer_details"] = attrs.get("chamfer_candidate_details") or {}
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
            context = self._tiger_preview_context(set(fs) | set(passed), r) if ftype == "虎口" else []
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

    def _resolve_confirmed_chamfer_record(self, rec: dict):
        candidates = set(int(f) for f in (rec.get("candidate_face_ids")
                                          or rec.get("face_ids") or ()))
        if not candidates:
            return [], rec.get("default_decision"), rec.get("reason"), rec.get("region"), None
        main_faces = set(int(f) for f in (rec.get("main_face_ids") or ())) or candidates
        geom = self._chamfer_geometry(main_faces)
        mc = rec.get("manual_correction") or {}
        overlay_added = {int(f) for f in mc.get("added_faces", ())}
        overlay_removed = {int(f) for f in mc.get("removed_faces", ())}
        group_id = rec.get("group_id")
        manual = {
            "added": {f: group_id for f in overlay_added},
            "removed": set(overlay_removed),
            "selected": {},
        }
        if group_id and mc.get("selected_override") is not None:
            manual["selected"][group_id] = bool(mc["selected_override"])
        opts = rec.get("options") or {}
        res = geom.build_result(
            self._chamfer_labels(), self.multi_labels, self.records,
            include_glue=bool(opts.get("include_glue", False)),
            types=opts.get("types") or list(CHAMFER_TYPES),
            seed_face=None, manual=manual)
        seg, best = None, (-1, -1)
        for g in res["groups"]:
            overlap = len(candidates & set(g["candidate_faces"]))
            if (g["group_id"] == group_id or g["geometry_group_id"] == rec.get("geometry_group_id")
                    or overlap > 0):
                score = (overlap, 1 if g["group_id"] == group_id else 0)
                if score > best:
                    seg, best = g, score
        if seg is not None:
            effective = set(seg["selected_faces"])
            for f in overlay_added:
                if f in self.m.faces and f not in overlay_removed:
                    effective.add(f)
            effective -= overlay_removed
            decision, reason, region = seg["default_decision"], seg["reason"], seg["region"]
        else:
            effective = set(rec.get("written_face_ids") or ())
            decision = rec.get("default_decision")
            reason = rec.get("reason")
            region = rec.get("region")
        prior = set(int(f) for f in (rec.get("written_face_ids") or ()))
        conflict = None
        # 独立倒角工序可以与避空重叠，保留工程师已确认的倒角。
        effective.update(f for f in prior if self.labels.get(f) == "避空面")
        if effective != prior:
            conflict = {
                "record_id": rec.get("record_id"), "group_id": group_id,
                "previous_faces": sorted(prior), "current_faces": sorted(effective),
                "reason": "后续功能标注或规则变化改变了已确认倒角的归层结果，请复核",
            }
        return sorted(effective), decision, reason, region, conflict

    def _resolve_all_layers(self):
        layers = {}
        for f, t in self.labels.items():
            layers.setdefault(t, set()).add(f)
        for i, types in self.multi_labels.items():
            if "避空面" in types:
                layers.setdefault("避空面", set()).add(i)
        for k in ("平坦面", "浅滩面", "陡峭面", "垂直面", "倒角"):
            layers.setdefault(k, set())
            if k != "倒角":
                layers[k].update(self.slope[k])
        # Legacy slope chamfer candidates are diagnostic only; never re-enter
        # the exported chamfer layer automatically.
        plan_records = {}
        conflicts = []
        for rec in self.records.values():
            ftype = rec.get("feature_type")
            fid = rec.get("feature_id")
            if ftype in _BODY_KEYS:
                owned = {f for f in rec.get("paint_face_ids", ())
                         if self.face_feature.get(f) == fid}
                at = rec.get("attributes") or {}
                candidates = set(int(f) for f in (
                    rec.get("chamfer_candidate_face_ids")
                    or rec.get("chamfer_face_ids")
                    or at.get("chamfer_faces") or ()))
                try:
                    split = feature_chamfer_split(
                        self.m, self.params, self._chamfer_labels(), self.multi_labels,
                        self.records, rec, self._chamfer_geom)
                    chamfers = owned & set(split.get("chamfer", ()))
                    keep_ch = owned & set(split.get("keep", ()))
                except Exception:
                    chamfers, keep_ch = set(), owned & candidates
                if ftype == "行位槽":
                    shared = {i for i in rec.get("chamfer_face_ids", ())
                              if i in owned and "避空面" in self.multi_labels.get(i, ())}
                    chamfers.update(shared)
                    keep_ch.difference_update(shared)
                rec["chamfer_face_ids"] = sorted(chamfers)
                rec["kept_chamfer_face_ids"] = sorted(keep_ch)
                key = _BODY_KEYS[ftype]
                vertical = set()
                if ftype == "虎口":
                    vertical = owned.intersection(at.get("vertical_wall_faces", ())) - chamfers
                    rec["vertical_face_ids"] = sorted(vertical)
                    layers["垂直面"].update(vertical)
                    layers["垂直面"].difference_update(chamfers)
                rec[key] = sorted(owned - chamfers - vertical)
                rec["layer_face_ids"] = rec[key]
                layers.setdefault(ftype, set()).difference_update(chamfers | vertical)
                layers["倒角"].update(chamfers)
                plan_records[fid] = {
                    "record_id": fid, "feature_type": ftype, "layer": ftype,
                    "layer_face_ids": rec[key], "chamfer_face_ids": sorted(chamfers),
                    "kept_chamfer_face_ids": sorted(keep_ch),
                }
                if ftype == "虎口":
                    plan_records[fid]["vertical_face_ids"] = sorted(vertical)
                continue
            if ftype:
                rec.setdefault("layer_face_ids", list(rec.get("paint_face_ids", ())))
                plan_records[fid] = {
                    "record_id": fid, "feature_type": ftype, "layer": ftype,
                    "layer_face_ids": rec["layer_face_ids"],
                    "chamfer_face_ids": list(rec.get("chamfer_face_ids") or ()),
                }
        # Confirmed independent chamfer records are re-evaluated against current
        # labels/records; changes are exposed as conflicts rather than silently
        # rewriting the engineer's choice.
        for rid, rec in self.chamfer_records.items():
            effective, decision, reason, region, conflict = self._resolve_confirmed_chamfer_record(rec)
            prior = list(rec.get("written_face_ids") or ())
            rec["layer_face_ids"] = effective
            rec["resolved_face_ids"] = effective
            rec["current_default_decision"] = decision
            rec["current_reason"] = reason
            rec["current_region"] = region
            rec["conflicts"] = [conflict] if conflict else []
            if conflict:
                conflicts.append(conflict)
            layers["倒角"].update(effective)
            plan_records[rid] = {
                "record_id": rid, "feature_type": "倒角", "layer": "倒角",
                "group_id": rec.get("group_id"),
                "layer_face_ids": effective, "chamfer_face_ids": effective,
                "written_face_ids": prior,
                "conflicts": [conflict] if conflict else [],
            }
        layers.setdefault("倒角", set())
        self._chamfer_conflicts = conflicts
        plan = {
            "layers": {k: {"faces": sorted(v), "color": self.params["layer_colors"].get(k)}
                       for k, v in layers.items()},
            "records": plan_records,
            "write": [{"layer": "倒角", "faces": sorted(layers["倒角"])}],
            "conflicts": _jsonable(conflicts),
        }
        return layers, plan, conflicts

    def export(self) -> dict:
        layers, plan, conflicts = self._resolve_all_layers()
        return {"model": self.m.path, "rule_version": self.params["rule_version"],
                "params_version": self.params["params_version"],
                "layers": {k: {"faces": sorted(v), "color": self.params["layer_colors"].get(k)} for k, v in layers.items()},
                "layer_plan": plan,
                "slope_auto": self.slope,
                "slope_chamfer_candidates": sorted(self.slope.get("倒角", ())),
                "multi_labels": {str(k): v for k, v in self.multi_labels.items()},
                "records": _jsonable(list(self.records.values())),
                "chamfer_records": _jsonable(list(self.chamfer_records.values())),
                "chamfer": {"records": _jsonable(list(self.chamfer_records.values())),
                            "conflicts": _jsonable(conflicts),
                            "selected_face_ids": sorted(layers.get("倒角", ()))},
                "coverage": self.coverage(),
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
