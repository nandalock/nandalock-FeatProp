"""分型面下凹分区、凸圆角和跨边扩散的合成回归测试。"""
from types import SimpleNamespace

import numpy as np
import pytest

from semiface import load_params
from semiface.parting import PartingSearch
from semiface.session import Session


def _model(*, boundary_bend=70.0, glue_contact=True):
    faces = {}

    def add(fid, area):
        faces[fid] = SimpleNamespace(
            id=fid, area=area, nz=1.0, normal=np.array([0.0, 0.0, 1.0]),
            centroid=np.zeros(3), bbox_min=np.zeros(3), bbox_max=np.ones(3),
            zmin=0.0, zmax=0.0, stype="plane", outer_wall=False, facing_down=False)

    add(1, 1000.0)          # 胶位
    add(2, 500.0)           # 已确认的主分型区
    for fid in range(10, 15):
        add(fid, 200.0)     # 下凹分型块：5 面，合计面积 1000

    edges = {}

    def link(a, b, etype="tangent", bend=0.0, length=10.0):
        key = (min(a, b), max(a, b))
        edges[key] = SimpleNamespace(
            a=key[0], b=key[1], etype=etype, bend_deg=bend,
            length=length, edge_ids=())

    for fid in range(10, 15):
        link(2, fid, "convex", boundary_bend)
    for a, b in zip(range(10, 14), range(11, 15)):
        link(a, b, "tangent", 0.0)
    if glue_contact:
        link(1, 10, "convex", 70.0)

    neighbors = {fid: [] for fid in faces}
    for edge in edges.values():
        neighbors[edge.a].append(edge.b)
        neighbors[edge.b].append(edge.a)
    return SimpleNamespace(
        faces=faces, edges=edges, neighbors=lambda fid: neighbors[fid],
        edge=lambda a, b: edges[(min(a, b), max(a, b))],
        bbox_min=np.array([0.0, 0.0, 0.0]),
        bbox_max=np.array([100.0, 100.0, 10.0]))


def _session(model):
    session = Session(model, load_params(), text_groups=[], slope={})
    session.labels[1] = "胶位面"
    return session


def test_independent_sunken_parting_group_is_added_for_manual_seed_only():
    search = PartingSearch(_session(_model()))
    _, ctx = search.plan([2])
    assert "PARTING_RECESS" not in ctx["parting_roles"].values()
    assert ctx["parting_recess_groups"] == []

    seeds, ctx = search.plan([2], manual_seeds=[2])
    roles = ctx["parting_roles"]
    assert seeds == [2]
    assert roles[2] == "PARTING_SEED"
    assert {fid for fid, role in roles.items() if role == "PARTING_RECESS"} == set(range(10, 15))
    assert ctx["manual_seeds"] == [2]
    group, = ctx["parting_recess_groups"]
    assert group["faces"] == list(range(10, 15))
    assert group["area"] == pytest.approx(1000.0)
    assert group["support_edges"] == 5
    assert group["glue_edges"] == 1


def test_smoothly_attached_group_does_not_use_recess_mode():
    search = PartingSearch(_session(_model(boundary_bend=2.0)))
    _, ctx = search.plan([2], manual_seeds=[2])
    assert "PARTING_RECESS" not in ctx["parting_roles"].values()



def _round_to_wall(*, concave=False, split=False):
    """从平面经四分之一圆弧到立壁，立壁也与另一种子共用锐边。"""
    model = _model()
    faces = model.faces
    edges = model.edges
    edges.clear()
    faces.clear()
    sign = 1 if concave else -1

    def add(i, normal, area, samples=None, tris=()):
        normal = np.asarray(normal, dtype=float)
        normals = np.asarray(samples) if samples is not None else normal[None, :]
        faces[i] = SimpleNamespace(
            id=i, normal=normal, nz=float(normals[:, 2].mean()), area=area, centroid=np.zeros(3),
            sample_normals=normals, samples=np.zeros_like(normals), tris=np.asarray(tris),
            stype="bspline", outer_wall=False, shell_ids=(), facing_down=False)

    add(1, [0, 0, 1], 200)
    add(2, [0, 0, -1], 500)  # 反向壳
    add(3, [0, 0, 1], 300)
    add(4, [0, 1, 0], 100)
    adjacency = {i: [] for i in range(1, 7)}
    model.neighbors = adjacency.__getitem__
    model.topology_edges = {}

    def link(a, b, angle=None):
        key = tuple(sorted((a, b)))
        eid = len(edges)
        tangent = angle is not None
        theta = np.deg2rad(angle or 0.)
        endpoints = tuple((x, np.sin(theta), sign * (1 - np.cos(theta))) for x in (0., 10.))
        model.topology_edges[eid] = SimpleNamespace(endpoints=endpoints, closed=False, length=10.)
        edges[key] = SimpleNamespace(a=key[0], b=key[1], length=10., edge_ids=(eid,),
                                     bend_deg=0. if tangent else 90.,
                                     etype="tangent" if tangent else "concave")
        adjacency[a].append(b)
        adjacency[b].append(a)

    link(1, 2)
    link(3, 4)
    link(3, 5, 0)  # 第二段相切支撑，满足原有 TURN 的双侧支撑要求
    prev = 2
    for i, lo, hi in ([(5, 0, 60), (6, 60, 90)] if split else [(5, 0, 90)]):
        theta = np.deg2rad(np.linspace(lo, hi, 13))
        normals = np.column_stack((np.zeros_like(theta), np.sin(theta), -sign * np.cos(theta)))
        rings = np.array([[(x, np.sin(t), sign * (1 - np.cos(t))) for x in (0., 10.)]
                          for t in theta])
        mesh = []
        for (a, b), (c, d) in zip(rings, rings[1:]):
            mesh.extend(((a, b, c), (b, c, d)))
        add(i, normals[len(theta) // 2], 15, normals, mesh)
        link(prev, i, lo)
        prev = i
    link(prev, 4, 90)
    return model


@pytest.mark.parametrize("split", [False, True])
def test_convex_turn_stops_before_wall_even_with_another_seed(split):
    index = PartingSearch(_session(_round_to_wall(split=split)))
    result = index.expand([2, 3])
    assert result.faces() == [2, 3]
    assert {4, 5} <= result.ctx["parting_blocked"]
    assert any(row["face"] == 5 and row["reason"] == "PARTING_CONVEX_WALL" for row in result.trace)


def test_concave_turn_kept_but_sharp_shortcut_blocked():
    index = PartingSearch(_session(_round_to_wall(concave=True)))
    result = index.expand([3, 2])
    assert result.faces() == [2, 3, 4, 5]
    assert result.reason[4] == "PARTING_TURN"
    assert next(row for row in result.trace if row["face"] == 4)["from"] == 5


def _manual_corner(*, glue_contact=True, area=200.0):
    model = _model(boundary_bend=0., glue_contact=glue_contact)
    # 主体与碎面相切，但平均法向差超过同组阈值。末片连接外壁。
    for i in range(10, 14):
        face = model.faces[i]
        face.normal = np.array([0.8, 0., 0.6])
        face.nz = 0.6
        face.area = area
        model.edge(2, i).etype = "tangent"
    model.faces[14].outer_wall = True
    for face in model.faces.values():
        face.shell_ids = ()
    return PartingSearch(_session(model))


def test_manual_turn_recomputes_support_after_local_wall_cut():
    search = _manual_corner()
    assert search.expand([2]).faces() == [2]
    result = search.expand([2], manual_seeds=[2])
    assert result.faces() == [2, 10, 11, 12]
    assert result.ctx["parting_outer_cuts"] == {13}
    assert any(e["face"] == 13 and e["reason"] == "PARTING_OUTER_TRANSITION"
               for e in result.trace)


def test_manual_turn_still_requires_glue_and_bounded_area():
    assert _manual_corner(glue_contact=False).expand([2], manual_seeds=[2]).faces() == [2]
    assert _manual_corner(area=230.).expand([2], manual_seeds=[2]).faces() == [2]



def _stepped_model(heights):
    """主体、两张连续陡壁、窄过渡、独立的大平台。高差可正可负。"""
    model = _model()
    del model.faces[14]
    model.edges.clear()
    adj = {i: [] for i in model.faces}
    model.neighbors = adj.__getitem__
    for i, face in model.faces.items():
        face.shell_ids = ()
        face.area = {1: 100., 2: 800., 10: 130., 11: 130., 12: 15., 13: 3000.}[i]
        if i in (10, 11):
            face.nz = 0.2
            face.normal = np.array([np.sqrt(0.96), 0., 0.2])
            face.centroid[2] = heights[i - 10]
        if i == 12:
            face.nz = 0.7
            face.normal = np.array([np.sqrt(0.51), 0., 0.7])
        if i == 2:
            face.normal *= -1
            face.nz = -1.
    for i, j in [(1, 10), (1, 11), (2, 10), (2, 11), (10, 11), (10, 12), (12, 13)]:
        model.edges[i, j] = SimpleNamespace(a=i, b=j, etype="tangent", bend_deg=0.,
                                            length=10., edge_ids=())
        adj[i].append(j)
        adj[j].append(i)
    return model


@pytest.mark.parametrize("heights, kind, role", [
    ((12, 12), "recess", "PARTING_BOWL"),
    ((-12, -12), "raised", "PARTING_RISE"),
    ((12, -12), "ordinary", None),
])
def test_local_profile_before_turn_size_gate(heights, kind, role):
    index = PartingSearch(_session(_stepped_model(heights)))
    result = index.expand([2])
    assert result.ctx["seed_profiles"][2] == kind
    assert result.faces() == ([2, 10, 11] if role else [2])
    if role:
        assert result.reason[10] == result.reason[11] == role
        assert index._reference_patch(10)["face"] == 2
        assert result.ctx["parting_shoulders"] == {12, 13}


def test_across_channel_requires_depth_below_both_lips():
    model = _stepped_model((12, 12))
    model.faces[1].normal = model.faces[2].normal.copy()
    model.topology_edges = {}
    for i in (1, 2):
        edge = model.edge(i, 10)
        edge.bend_deg = 90.
        edge.edge_ids = (i,)
        model.topology_edges[i] = SimpleNamespace(endpoints=((0., i, 0.), (10., i, 0.)))
    model.faces[10].samples = np.array([[5., 1.5, -0.5]])
    index = PartingSearch(_session(model))
    assert index._across_channel({1}, {2}, 5.) == 1
    model.faces[10].samples[:, 2] *= -1
    assert index._across_channel({1}, {2}, 5.) == 0


def test_group_without_glue_contact_does_not_use_recess_mode():
    search = PartingSearch(_session(_model(glue_contact=False)))
    _, ctx = search.plan([2], manual_seeds=[2])
    assert "PARTING_RECESS" not in ctx["parting_roles"].values()
