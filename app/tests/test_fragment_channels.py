"""用真实手工上色对照表核对分片流道，颜色不传入识别算法。"""
import csv
from pathlib import Path

import numpy as np
import pytest

from semiface import load_params
from semiface.model_cache import PreparedModels
from semiface.geometry import Edge, Face, Model, TopologyEdge
from semiface.runner_fragments import _advance, _section, channels
from semiface.runner_terminal import _fit_circle, _stitch_port_edges
from semiface.seed_search import find_runner_seeds, find_runner_start
from semiface.session import Session


@pytest.mark.parametrize("part,click,minimum,errors", [
    ("CB82-CA2", 783, 173, 0), ("CC08-CO1", 1945, 1223, 1),
])
def test_several_sides_and_split_floor(part, click, minimum, errors):
    folder = Path(__file__).resolve().parents[4] / "模具" / ("塑胶模具-" + part)
    step = folder / (folder.name + "-全部上色.step")
    if not step.is_file() or not step.with_suffix(".csv").is_file():
        pytest.skip("本机没有对应的 STEP 与人工归属表")
    p = load_params()
    m = PreparedModels(disk_cache=True, max_disk=12).get(str(step), p)
    with step.with_suffix(".csv").open(encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh))[1:]
        expected = {int(r[1]) for r in rows if "流道" in r[-1].split("、")}
        parting = {int(r[1]) for r in rows if "分型面" in r[-1].split("、")}
    gold = {i for i, f in m.faces.items() if f.step_face_id in expected}
    s = Session(m, p)
    start = find_runner_start(m, p)
    found = find_runner_seeds(m, start, p)
    out = s.expand_global_runners(start, [start] + [i["face"] for i in found["candidates"]])
    got = set(out["paint_faces"])
    assert len(got & gold) >= minimum and len(got - gold) <= errors
    assert not out["errors"] and s.confirm_global_runners()["status"] == "saved"
    assert set(s.export()["layers"]["流道"]["faces"]) == got
    s = Session(m, p)
    group = next(c for c in channels(m, p, {}) if click in c.faces)
    for seed in [click, min(group.faces, key=lambda i: m.faces[i].area)]:
        assert set(s.grow(seed, "流道")["faces"]) == group.faces
        s.discard()
    assert not any(click in c.faces for c in channels(m, p, {click: "胶位面"}))
    assert group.advances > 0 and group in channels(m, p, {})

    # 只提供人工分型边界。单独核对自动找起点、同类种子、全局生长和缓存隔离。
    guided = Session(m, p)
    guided.labels.update({i: "分型面" for i, f in m.faces.items() if f.step_face_id in parting})
    start = find_runner_start(m, p, guided.labels)
    result = guided.expand_global_runners(start)
    selected = set(result["paint_faces"])
    assert not result["errors"] and selected.isdisjoint(guided.labels)
    assert gold <= selected and len(selected - gold) <= errors
    assert group in channels(m, p, {})


@pytest.mark.parametrize("width, continues", [(4., True), (7., False)])
def test_section_progression_at_split(width, continues):
    """同一批拓扑连接，后半段保持槽宽时能前进，截面突然变宽时必须停。"""
    faces, edges, adj = {}, {}, {}

    def link(i, j):
        edges[i, j] = Edge(i, j, "tangent", 0., 1.)
        adj[i].append(j)
        adj[j].append(i)

    for offset, y, span in [(0, 0., 4.), (5, 6., width)]:
        section = [(0., 3.), (0., 1.), (1., 0.), (span-1, 0.), (span, 1.), (span, 3.)]
        for k, ((x, z), (end_x, end_z)) in enumerate(zip(section, section[1:])):
            i = offset + k
            pts = np.array([[x,y,z], [x,y+6,z], [end_x,y+6,end_z], [end_x,y,end_z]])
            normal = np.array([z-end_z, 0., end_x-x])
            normal /= np.linalg.norm(normal)
            faces[i] = Face(i, "bspline", 6., pts.mean(axis=0), normal, pts, normal[None,:],
                            pts.min(axis=0), pts.max(axis=0), pts[[[0,1,2],[0,2,3]]])
            adj[i] = []
            if k:
                link(i-1, i)
            if offset:
                link(i-offset, i)
    m = Model("split", faces, edges, adj)
    up, axis, side = np.eye(3)[[2,1,0]]
    cfg = load_params()["features"]["流道"]["fragment_channel"]
    hit = _section(m, faces, 0, 5., axis, side, up, cfg, (1.,20.), .01)
    assert hit and hit.width == 4.
    stops = set()
    next_step = _advance(m, faces, hit, axis, up, cfg, (1.,20.), .01, set(), stops, set())
    if continues:
        assert next_step and set(next_step[0].path) == set(range(5,10))
        assert not stops
    else:
        assert not next_step and stops == set(range(5,10))


def test_terminal_port_stitches_semicircle_edges():
    """两条圆弧共边按端点拼成半圆入口；无关共边不能直接累加。"""
    r = 1.5
    p0, p1, p2 = [r, 0., 0.], [0., r, 0.], [-r, 0., 0.]
    half = np.pi * r / 2.0
    edges = [
        TopologyEdge((1, 2), (1, 2), (tuple(p0), tuple(p1)), half, None, None, r, False),
        TopologyEdge((2, 3), (2, 3), (tuple(p1), tuple(p2)), half, None, None, r, False),
    ]
    ordered, total, radii, reason = _stitch_port_edges(None, edges, 0.01)
    assert reason == "" and radii == [r, r]
    assert len(ordered) == 3 and abs(total - np.pi * r) < 1e-9
    center, radius, normal, residual = _fit_circle(ordered)
    assert np.linalg.norm(center) < 1e-6
    assert abs(radius - r) < 1e-6 and residual < 1e-6
    assert abs(abs(float(normal[2])) - 1.0) < 1e-6
    unrelated = [
        TopologyEdge((1, 2), (1, 2), ((0., 0., 0.), (1., 0., 0.)), 1., None, None, r, False),
        TopologyEdge((3, 4), (3, 4), ((5., 0., 0.), (6., 0., 0.)), 1., None, None, r, False),
    ]
    ordered, _, _, reason = _stitch_port_edges(None, unrelated, 0.01)
    assert ordered is None and reason


def test_variable_branches_diving_turn_and_engraved_land():
    step = Path(__file__).resolve().parents[4] / "模具/工艺库/分模图/流道/CX-004-A1C1.step"
    if not step.is_file():
        pytest.skip("本机没有带变径分支及下弯流道的样例")
    p = load_params()
    m = PreparedModels(disk_cache=True, max_disk=12).get(str(step), p)
    session = Session(m, p)
    text = {fid for group in session.text_groups for fid in group}
    assert 1164 in text

    def grow(seed):
        view = session.grow(seed, "流道")
        assert not view["gate_errors"]
        if seed == 438 and not session.labels:
            rows = view["attributes"]["torus_branches"]
            assert any({r["from"], r["to"]} == {438, 588} and r["reason"] == "branch"
                       and r["score"] >= p["features"]["流道"]["round_flow"]["torus_min_score"]
                       for r in rows)
        session.discard()
        return set(view["paint_faces"])

    main = grow(517)
    assert {517, 548, 1354, 780, 1423, 171, 319, 1072, 214, 136, 114, 90, 1340} <= main
    arms = {588, 1547, 105, 1195}
    assert arms | {1060, 1150} <= main
    terminal = {866, 983, 985, 297}
    assert terminal <= main
    assert main.isdisjoint({1616, 219})
    view = session.grow(1195, "流道")
    roles = view["attached_roles"]
    assert {roles.get(str(f)) for f in (866, 983)} == {"terminal_cap"}
    assert {roles.get(str(f)) for f in (985, 297)} == {"terminal_sliver"}
    assert set(view["paint_faces"]).isdisjoint({1616, 219})
    min_score = p["features"]["流道"]["terminal_cap"]["min_score"]
    candidates = view["attributes"]["terminal_candidates"]
    accepted = [c for c in candidates if c["accepted"]]
    assert {f for c in accepted for f in c["cap_faces"]} == {866, 983}
    assert all(c["score"] >= min_score for c in accepted)
    rejected = [c for c in candidates if not c["accepted"]]
    assert {180, 943} <= {c["seed_face"] for c in rejected}
    assert all(c["reason"] and len(c["scores"]) == 7 for c in candidates)
    trace = {row["face"]: row for row in view["growth_log"] if row.get("action") == "accept"}
    assert trace[866]["reason"] == "RUNNER_TERMINAL_CAP"
    assert trace[983]["reason"] == "RUNNER_TERMINAL_CAP"
    assert trace[985]["reason"] == "RUNNER_TERMINAL_SLIVER"
    assert trace[297]["reason"] == "RUNNER_TERMINAL_SLIVER"
    assert {432, 1632, 943, 180} <= {item["seed_face"] for item in view["followups"]}
    session.discard()
    assert 1174 not in main
    assert all(grow(seed) == main for seed in (548, 1354, 319, 1423, 214, 438, 588, 1547))
    bend = grow(705)
    assert {705, 523, 388, 150, 1149, 1169, 489, 897} <= bend
    assert all(grow(seed) == bend for seed in (523, 388, 1149, 897))
    assert main.isdisjoint(bend)
    assert (main | bend).isdisjoint(text | {550, 308, 496, 671, 589, 1244, 808, 215})

    result = session.expand_global_runners(517)
    assert not result["errors"] and len(result["groups"]) == 2
    assert set(result["paint_faces"]) == main | bend
    session.discard_global_runners()
    session.labels.update({588: "水口", 1547: "分型面"})
    assert grow(548).isdisjoint(arms)
    session.labels.clear()
    session.labels[1174] = "胶位面"
    view = session.grow(548, "流道")
    assert arms.isdisjoint(view["paint_faces"])
    assert any(r["reason"] == "possible_gate" for r in view["attributes"]["torus_branches"])
    session.discard()
    session.labels.clear()
    session.labels[523] = "水口"
    assert grow(705).isdisjoint({523, 388, 150, 1149, 1169, 489, 897})


def test_side_outlet_from_short_transition():
    step = Path(__file__).resolve().parents[4] / "gu" / "CC54-CO1上色.step"
    if not step.is_file():
        pytest.skip("本机没有对应的开放壳流道样例")
    p = load_params()
    m = PreparedModels(disk_cache=True, max_disk=12).get(str(step), p)
    for seed in (1073, 4760):
        result = Session(m, p).grow(seed, "流道")
        assert {1073, 3350, 4760, 619} <= set(result["paint_faces"])
    for seed, required, gate in [
        (776, {1045, 1338, 3124, 4466, 2083, 3517, 1464, 1300}, None),
        (343, {3409, 951, 1477, 602, 2377}, 1169),
        (3472, {1854, 4441, 2914, 3518, 967}, 3437),
    ]:
        view = Session(m, p).grow(seed, "流道")
        assert required <= set(view["paint_faces"])
        assert view["attributes"]["flow_steps"] > 0
        if gate:
            assert gate not in view["paint_faces"]
            assert gate in {item["seed_face"] for item in view["followups"]}
    s = Session(m, p)
    s.labels[3350] = "分型面"
    assert {3350, 4760}.isdisjoint(s.grow(1073, "流道")["paint_faces"])
