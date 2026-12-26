"""只读参数汇总。沿用会话的确认记录，不加载 STEP、不调用导出或重新识别。"""
from __future__ import annotations

from collections import defaultdict
from math import cos, isfinite, radians

from .parting import components

SLOPES = ("平坦面", "浅滩面", "陡峭面", "垂直面")


def _positive(values):
    return min((float(v) for v in values if v is not None and isfinite(v) and v > 0), default=None)


def _measure(model, kind, ids, attrs, tolerance):
    faces = [model.faces[i] for i in ids]
    # 凹内角 <= 90°，仅检查本组两面间的真实折边，排除相切缝、外轮廓。
    sharp = any(e.etype == "concave" and e.bend_deg >= 90 - tolerance
                for i in ids for j in model.neighbors(i) if j in ids and j > i
                for e in (model.edge(i, j),))
    blends = [f for f in faces if f.fillet and f.concave and kind != "孔"]
    radii = [f.radius for f in blends]
    # 竖轴内圆角限制刀身直径，底部圆角约束刀尖 R，不能一概按 2R 卡刀身。
    wall_r = _positive(f.radius for f in blends if f.stype == "cylinder"
                       and f.axis_dir is not None and abs(f.axis_dir[2]) >= cos(radians(tolerance)))
    width = _positive([attrs.get(key) for key in ("width", "floor_width", "body_width")])
    depth = attrs.get("depth")
    if kind == "孔":
        width = _positive([attrs.get("diameter")]) or width
    elif kind == "行位槽":
        width = _positive([x.get("width") for x in attrs.get("section_data", ())]) or width
    elif kind == "流道" and attrs.get("section") == "圆形/半圆":
        rs = [model.faces[i].radius for i in attrs.get("runner_faces", ()) if i in ids
              and model.faces[i].stype in ("cylinder", "torus") and model.faces[i].concave]
        r = _positive([attrs.get("radius"), *rs])
        if r:
            radii.append(r)
            width = width or 2 * r
    elif kind == "虎口":
        depth = attrs.get("height")
    elif kind == "避空面":
        depth = attrs.get("sink")
    elif kind == "倒角":
        radii.append((attrs.get("dimensions") or {}).get("radius"))
        # 倒角带的宽度不是可进刀的槽宽。
        width = None

    z_span = depth is None
    if z_span:
        depth = max(f.zmax for f in faces) - min(f.zmin for f in faces)
    r = _positive(radii)
    profile = "flat"
    if kind == "孔":
        profile = "hole"
    elif kind == "流道" and attrs.get("section") == "圆形/半圆":
        profile = "ball"
    elif kind in ("倒角", "浅滩面", "陡峭面", "分型面") and r:
        profile = "ball"
    return dict(min_r=r, depth=max(0., float(depth)), width=width, wall_r=wall_r,
                profile=profile, sharp=sharp, z_span=z_span)


def feature_parameters(session):
    """同名特征一行。先分组测量，避免把两处不相连特征的高度差算成切深。"""
    m = session.m
    tolerance = session.params["geometry"]["tangent_tol_deg"]
    groups = defaultdict(list)
    classified = set()
    extra_chamfers, verticals = set(), set()

    def add(kind, ids, attrs):
        if ids:
            groups[kind].append(_measure(m, kind, ids, attrs, tolerance))
            classified.update(ids)

    for rec in list(session.records.values()):
        kind = rec["feature_type"]
        ids = set(rec.get("layer_face_ids", rec["paint_face_ids"]))
        add(kind, ids, rec.get("attributes") or {})
        extra_chamfers.update(rec.get("chamfer_face_ids", ()))
        verticals.update(rec.get("vertical_face_ids", ()))
    for rec in list(session.chamfer_records.values()):
        ids = set(rec["written_face_ids"])
        add("倒角", ids, rec.get("attributes") or {})
        extra_chamfers.difference_update(ids)
    for group in components(extra_chamfers, m.neighbors):
        add("倒角", set(group), {})
    for kind in SLOPES:
        ids = set(session.slope.get(kind, ())) - classified - verticals
        if kind == "垂直面":
            ids.update(verticals - classified)
        for group in components(ids, m.neighbors):
            add(kind, set(group), {})

    rows = []
    for kind, parts in groups.items():
        deepest = max(parts, key=lambda p: p["depth"])
        # 保留独立约束，禁止把 A 槽的最小宽度和 B 槽的最大深度拼成虚构工况。
        cuts = [p for p in parts if p["width"] or p["wall_r"] or
                (p["profile"] == "ball" and p["min_r"])]
        rows.append(dict(name=kind, count=len(parts), min_r=_positive(p["min_r"] for p in parts),
                         max_depth=deepest["depth"], depth_is_span=deepest["z_span"],
                         min_width=_positive(p["width"] for p in parts),
                         sharp=any(p["sharp"] for p in parts), cuts=cuts))
    return rows
