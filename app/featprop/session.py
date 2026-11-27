"""标注会话：草稿 → 隐式确认 → 特征记录；埋点；查找相似；补集；覆盖率；导出。"""
from __future__ import annotations

import datetime as _dt
import json

import numpy as np

from .features import POCKET_TYPES, auto_slope, hole_like, make_rule, recommend, text_clusters
from .geometry import Model, load_model
from .grow import GrowthResult, grow
from .measure import measure, quality_gate


class Draft:
    def __init__(self, ftype, seed, result: GrowthResult, recs):
        self.ftype = ftype
        self.seed = seed
        self.result = result
        self.tau = result.tau
        self.preset_idx = 0
        self.recs = recs
        self.added: set[int] = set()
        self.removed: set[int] = set()
        self.click_count = 1
        self.type_changed = False
        self.origin = "click"


class Session:
    def __init__(self, model: Model, params: dict, operator: str = ""):
        self.m = model
        self.params = params
        self.operator = operator
        self.labels: dict[int, str] = {}          # 面 → 主标签（特征类型）
        self.face_feature: dict[int, str] = {}    # 面 → 主特征记录号
        self.multi_labels: dict[int, list[str]] = {}
        self.records: dict[str, dict] = {}
        self.draft: Draft | None = None
        self.similar_cands: list[dict] = []
        self.text_groups = text_clusters(model, params)
        self.slope = auto_slope(model, params)
        self._preview_cache: dict = {}
        self._seq = 0

    @classmethod
    def open(cls, path: str, params: dict, operator: str = "") -> "Session":
        return cls(load_model(path, params), params, operator)

    # ------------------------------------------------------------ 生长
    def _grow(self, ftype: str, seed: int | None) -> GrowthResult:
        rule = make_rule(ftype, self.params)
        start, ctx = rule.normalize(self.m, seed, self)
        if any(f in self.labels for f in start) and ftype != "分型面":
            lab = next(self.labels[f] for f in start if f in self.labels)
            raise ValueError(f"种子面已被标注为「{lab}」")
        r = grow(self.m, rule, start, ctx, self.labels, rule.passable, self.params["grow"]["max_cost"])
        r.ctx = ctx
        return r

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
                r.feature_type = sug
                fam = [sug] + [x for x in POCKET_TYPES if x != sug]
                recs = [x for x in recs if x not in POCKET_TYPES]
                recs = (fam + recs)[:3]
                return sug, r, recs
            return t, r, recs
        raise ValueError(str(last_err) if last_err else "无法生长")

    def grow(self, seed: int, ftype: str | None = None) -> dict:
        """点击种子面。若存在草稿，先隐式确认上一个特征。"""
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
        return self.view()

    def preview(self, seed: int, ftype: str | None = None) -> dict:
        key = (seed, ftype, len(self.labels))
        if key not in self._preview_cache:
            t, r, recs = self._choose(seed, ftype)
            self._preview_cache[key] = {"feature_type": t, "faces": r.faces(), "recommended": recs}
        return self._preview_cache[key]

    def set_type(self, ftype: str) -> dict:
        d = self._need_draft()
        r = self._grow(ftype, d.seed)
        nd = Draft(ftype, d.seed, r, d.recs)
        nd.click_count, nd.type_changed = d.click_count + 1, True
        self.draft = nd
        return self.view()

    def next_alternative(self) -> dict:
        """Tab：在预设阈值间轮换，只停在结果不同的档位。"""
        d = self._need_draft()
        presets = d.result.presets
        cur = set(self.faces())
        for k in range(1, len(presets) + 1):
            idx = (d.preset_idx + k) % len(presets)
            d.tau = presets[idx]
            if set(self.faces()) != cur or k == len(presets):
                d.preset_idx = idx
                break
        d.click_count += 1
        return self.view()

    def step_threshold(self, direction: int) -> dict:
        """+/- 键：逐档调阈值（PowerMill 侧没有滚轮回调，按键计入操作次数）。"""
        d = self._need_draft()
        lv = d.result.levels()
        cur = set(self.faces())
        seq = [x for x in lv if x > d.tau + 1e-9] if direction > 0 else [x for x in reversed(lv) if x < d.tau - 1e-9] + [-1.0]
        old_tau = d.tau
        for x in seq:                                   # 跳到第一个让结果变化的档位
            d.tau = x
            if set(self.faces()) != cur:
                break
        else:
            d.tau = old_tau
        d.click_count += 1
        return self.view()

    def set_threshold(self, tau: float, counted: bool = False) -> dict:
        d = self._need_draft()
        d.tau = float(tau)
        if counted:
            d.click_count += 1
        return self.view()

    def include_patch(self, index: int) -> dict:
        d = self._need_draft()
        patches = d.result.pending_patches(self.m, self.params["grow"]["pending_band"], d.tau)
        if not 0 <= index < len(patches):
            raise ValueError("挂起片编号越界")
        d.added |= set(patches[index]["faces"])
        d.removed -= set(patches[index]["faces"])
        d.click_count += 1
        return self.view()

    def edit(self, add=(), remove=()) -> dict:
        d = self._need_draft()
        d.added |= set(add)
        d.removed |= set(remove)
        d.added -= set(remove)
        d.click_count += len(add) + len(remove)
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
        fs = (set(d.result.faces(d.tau)) | d.added) - d.removed
        return sorted(fs)

    def view(self) -> dict:
        d = self._need_draft()
        fs = self.faces()
        attrs = measure(self.m, d.ftype, d.result, fs, self.params)
        band = self.params["grow"]["pending_band"]
        return {"status": "draft", "feature_type": d.ftype, "seed_face_id": d.seed, "recommended": d.recs,
                "faces": fs, "passed_faces": d.result.passed(d.tau), "tau": round(d.tau, 4),
                "presets": d.result.presets, "preset_index": d.preset_idx,
                "pending_patches": d.result.pending_patches(self.m, band, d.tau),
                "attributes": attrs, "gate_errors": quality_gate(self.m, d.ftype, attrs),
                "click_count": d.click_count, "multi_label_faces": sorted(f for f in fs if f in self.labels),
                "color": self.params["layer_colors"].get(d.ftype)}

    def confirm(self, status: str = "人工确认") -> dict:
        d = self._need_draft()
        v = self.view()
        if v["gate_errors"]:
            return {"status": "blocked", "gate_errors": v["gate_errors"], "draft": v}
        rec = self._make_record(d.ftype, v["faces"], d.seed, d.result, v["attributes"], d.click_count,
                                d.added, d.removed, d.type_changed, status, d.tau)
        self.draft = None
        return {"status": "saved", "record": rec}

    def discard(self) -> dict:
        self.draft = None
        return {"status": "discarded"}

    def _make_record(self, ftype, faces, seed, result, attrs, clicks, added, removed, type_changed, status, tau):
        self._seq += 1
        fid = f"F-{_dt.date.today():%Y%m%d}-{self._seq:04d}"
        prio = self.params["label_priority"]
        for f in faces:
            if f in self.labels:
                old = self.labels[f]
                self.multi_labels.setdefault(f, [old]).append(ftype)
                if prio.index(ftype) < prio.index(old):
                    self.labels[f], self.face_feature[f] = ftype, fid
            else:
                self.labels[f], self.face_feature[f] = ftype, fid
        self._preview_cache.clear()
        rec = {"feature_id": fid, "feature_type": ftype, "status": status, "face_ids": list(faces),
               "seed_face_id": seed, "growth_log": [x for x in result.log(tau) if x["face"] in set(faces) or x["mode"] == "pass"],
               "attributes": _jsonable(attrs), "operator": self.operator,
               "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
               "rule_version": self.params["rule_version"], "params_version": self.params["params_version"],
               "click_count": clicks, "correction_faces": {"added": sorted(added), "removed": sorted(removed)},
               "type_changed": type_changed, "tau": round(tau, 4), "layer": ftype,
               "color": self.params["layer_colors"].get(ftype)}
        self.records[fid] = rec
        return rec

    def _need_draft(self) -> Draft:
        if self.draft is None:
            raise ValueError("当前没有草稿特征")
        return self.draft

    # ------------------------------------------------------------ 查找相似（F）
    def find_similar(self) -> dict:
        d = self._need_draft()
        base = self.view()
        ftype, ba = d.ftype, base["attributes"]
        own = set(base["faces"])
        seeds = self._similar_seeds(d, own)
        cands, seen = [], set()
        for s in seeds:
            try:
                r = self._grow(ftype, s)
            except ValueError:
                continue
            fs = r.faces(d.tau)
            key = frozenset(fs)
            if not fs or key in seen or key & own or any(f in self.labels for f in fs):
                continue
            seen.add(key)
            at = measure(self.m, ftype, r, fs, self.params)
            if _similar(ftype, ba, at) and not quality_gate(self.m, ftype, at):
                cands.append({"seed": s, "faces": fs, "attributes": at, "result": r})
        self.similar_cands = cands
        d.click_count += 1
        return {"count": len(cands), "selected_by_default": list(range(len(cands))),
                "candidates": [{"index": i, "faces": c["faces"], "attributes": _jsonable(c["attributes"])}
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
            if i in set(exclude) or any(f in self.labels for f in c["faces"]):
                continue
            saved.append(self._make_record(d.ftype, c["faces"], c["seed"], c["result"], c["attributes"], share,
                                           set(), set(), False, "人工确认(批量)", d.tau))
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
            layers.setdefault(t, []).append(f)
        for k in ("平坦面", "浅滩面", "陡峭面", "垂直面"):
            layers.setdefault(k, list(self.slope[k]))
        return {"model": self.m.path, "rule_version": self.params["rule_version"],
                "params_version": self.params["params_version"],
                "layers": {k: {"faces": sorted(v), "color": self.params["layer_colors"].get(k)} for k, v in layers.items()},
                "slope_auto": self.slope, "multi_labels": {str(k): v for k, v in self.multi_labels.items()},
                "records": list(self.records.values()), "coverage": self.coverage(), "click_report": self.click_report()}

    def face_table(self) -> list[dict]:
        out = []
        for f in self.m.faces.values():
            out.append({"face": f.id, "type": f.stype, "area": round(f.area, 4),
                        "centroid": [round(x, 4) for x in f.centroid],
                        "sample_point": [round(x, 4) for x in f.samples[len(f.samples) // 2]],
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
