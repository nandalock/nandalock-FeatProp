import math
from types import SimpleNamespace

import numpy as np
import pytest
from OCP.BRep import BRep_Builder
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_NurbsConvert,
)
from OCP.TopoDS import TopoDS, TopoDS_Compound
from OCP.gp import gp_Ax2, gp_Ax3, gp_Circ, gp_Cylinder, gp_Dir, gp_Pln, gp_Pnt, gp_Torus

from semiface import load_params
from semiface.geometry import Edge, Face, Model, build_model
from semiface.features import gate_reserved_faces
from semiface.runner_groove import (
    _fit_profile,
    _narrows_to_end,
    _sampled_section,
    grow_low_runner_faces,
    low_runner_limits,
)
from semiface.session import Session


def test_runner_low_contacts_are_added_with_the_local_height_ceiling():
    def face(fid, kind, area, xy, bottom, top, **surface):
        normal = np.array([0., 0., 1.])
        points = np.array([(*xy, bottom), (*xy, top)])
        return Face(fid, kind, area, points.mean(axis=0), normal, points, normal[None, :],
                    points.min(axis=0), points.max(axis=0), np.empty((0, 3, 3)),
                    slope_alpha=np.array([90.]), slope_class="平坦面", **surface)

    faces = {
        1: face(1, "cylinder", 30, (0., 0.), 6, 10, axis_dir=np.array([1., 0., 0.]),
                radius=2., wrap_deg=180., concave=True),
        2: face(2, "plane", 60, (3., 0.), 10, 10),
        3: face(3, "plane", 8, (0., 2.), 8, 8),
        4: face(4, "bspline", 5, (0., 3.), 7, 10),
        5: face(5, "bspline", 4, (0., 4.), 7, 9.9),
        6: face(6, "plane", 5, (0., 5.), 7, 7),
        7: face(7, "plane", 6, (0., 6.), 12, 12),
        8: face(8, "plane", 7, (5., 0.), 7, 7),
        9: face(9, "bspline", 4, (-1., 3.), 7, 9),
    }
    adj = {i: [] for i in faces}
    edges = {}
    for a, b in ((1, 2), (1, 3), (1, 7), (2, 8), (3, 4), (4, 5), (4, 9), (5, 6)):
        adj[a].append(b)
        adj[b].append(a)
        edges[a, b] = Edge(a, b, "convex", 90., 1.)
    above_ceiling = BRepBuilderAPI_MakeFace(
        gp_Pln(gp_Pnt(0, 0, 10.4), gp_Dir(0, 0, 1)), 0, 1, 0, 1).Face()
    session = Session(Model("", faces, edges, adj, topo_faces={5: above_ceiling}), load_params())

    draft = session.grow(1, "流道")
    assert draft["faces"] == [1]
    # 4 是顶边过渡面：收下后停止，不再进入第二层 9。
    assert draft["attached_faces"] == [3, 4]
    assert draft["attributes"]["attached_faces"] == [3, 4]
    assert draft["paint_faces"] == [1, 3, 4]
    assert {row["ceiling_z"] for row in draft["growth_log"] if row["mode"] == "attached"} == {10}

    queue = session.fresh()
    queue.expand_global_runners(1, [1])
    edited = queue.edit_global("runners", remove=[4], add=[5])
    assert edited["attached_faces"] == [3]
    assert edited["paint_faces"] == [1, 3, 5]
    saved = queue.confirm_global_runners()["records"][0]
    assert saved["attached_runner_face_ids"] == [3]
    assert saved["paint_face_ids"] == [1, 3, 5]
    assert saved["attributes"]["attached_faces"] == [3]
    assert saved["correction_faces"] == {"added": [5], "removed": [4]}

    session.edit(remove=[9])
    record = session.confirm()["record"]
    assert record["attached_runner_face_ids"] == [3, 4]
    assert record["attributes"]["attached_faces"] == [3, 4]
    assert record["paint_face_ids"] == [1, 3, 4]
    assert session.labels == {1: "流道", 3: "流道", 4: "流道"}


def test_low_runner_limits_use_highest_stop_face():
    def face(fid, top):
        return SimpleNamespace(id=fid, zmax=top, outer_wall=False)

    faces = {1: face(1, 10), 2: face(2, 8), 3: face(3, 12)}
    model = Model("", faces, {}, {1: [2, 3], 2: [1], 3: [1]})
    ceiling, stops = low_runner_limits(model, {1}, structural={2})
    assert ceiling == 12
    assert stops == {3}


def test_low_growth_uses_stop_ceiling_and_ends_at_stop_contact():
    def face(fid, top):
        return SimpleNamespace(id=fid, zmax=top, outer_wall=False)

    faces = {1: face(1, 10), 2: face(2, 7), 3: face(3, 8),
             4: face(4, 12), 5: face(5, 7)}
    model = Model("", faces, {}, {1: [2], 2: [1, 3], 3: [2, 4], 4: [3, 5], 5: [4]})
    low = grow_low_runner_faces(
        model, {2: {1}}, {1}, 0.01,
        ceilings={2: 12}, terminations={2: {4}})
    assert set(low) == {2, 3}
    assert low[3]["ceiling_z"] == 12


def test_gate_reservation_excludes_only_seed_and_outlets():
    info = {"seed_face": 10, "outlet_faces": [20], "end_platform_faces": [30]}
    candidate = SimpleNamespace(faces=lambda: {10, 20, 30, 40})
    assert gate_reserved_faces([(info, candidate)]) == {10, 20, 30}


def runner_session(upper_half=False, both_lips=True):
    shape = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(shape)
    cylinder = gp_Cylinder(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 1, 0), gp_Dir(1, 0, 0)), 5)
    land = gp_Pln(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
    arc = (-math.pi, 0) if upper_half else (0, math.pi)
    sides = [(-8, -5), (5, 8)] if both_lips else [(-8, -5)]
    for start in (0, 10):
        face = BRepBuilderAPI_MakeFace(cylinder, *arc, start, start + 10).Face()
        nurbs = BRepBuilderAPI_NurbsConvert(face, True).Shape()
        builder.Add(shape, TopoDS.Face(nurbs))
        for side in sides:
            builder.Add(shape, BRepBuilderAPI_MakeFace(land, *side, start, start + 10).Face())
    params = load_params()
    return Session(build_model(shape, params), params)


def test_open_shell_bspline_groove_recovers_both_sections():
    session = runner_session()
    sections = [f.id for f in session.m.faces.values() if f.stype == "bspline"]
    assert len(sections) == 2
    for seed in sections:
        view = session.grow(seed, "流道")
        assert view["faces"] == sections
        assert view["attributes"]["radius"] == 5.0
        assert view["attributes"]["length_approx"] == 20.0
        assert view["gate_errors"] == []
        assert any(row["reason"] == "SPLINE_GROOVE" for row in view["growth_log"])
        session.discard()

    session.labels[sections[1]] = "孔"
    assert session.grow(sections[0], "流道")["faces"] == sections[:1]


def test_open_shell_rejects_wrong_opening():
    session = runner_session(upper_half=True, both_lips=True)
    seed = next(f.id for f in session.m.faces.values() if f.stype == "bspline")
    with pytest.raises(ValueError, match="种子面不是流道面"):
        session.grow(seed, "流道")


def test_open_shell_single_lip_starts_as_seed_only():
    session = runner_session(upper_half=False, both_lips=False)
    seed = next(f.id for f in session.m.faces.values() if f.stype == "bspline")
    view = session.grow(seed, "流道")
    assert view["seed_only"] is True
    assert view["faces"] == [seed]
    assert view["warnings"]
    assert view["gate_errors"] == []


def _annular_lip(axis, inner, outer, start, end):
    outer_edge = BRepBuilderAPI_MakeEdge(gp_Circ(axis, outer), start, end).Edge()
    inner_edge = BRepBuilderAPI_MakeEdge(gp_Circ(axis, inner), start, end).Edge()
    inner_edge.Reverse()
    start_inner, start_outer, end_inner, end_outer = (
        gp_Pnt(radius * math.cos(angle), radius * math.sin(angle), 0)
        for angle in (start, end)
        for radius in (inner, outer)
    )
    wire = BRepBuilderAPI_MakeWire()
    wire.Add(outer_edge)
    wire.Add(BRepBuilderAPI_MakeEdge(end_outer, end_inner).Edge())
    wire.Add(inner_edge)
    wire.Add(BRepBuilderAPI_MakeEdge(start_inner, start_outer).Edge())
    return BRepBuilderAPI_MakeFace(wire.Wire()).Face()


@pytest.mark.parametrize("upper_half", [False, True])
def test_open_shell_bspline_bend_as_seed(upper_half):
    shape = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(shape)
    axis = gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0))
    torus = gp_Torus(gp_Ax3(axis), 15, 5)
    low, high = (0, math.pi) if upper_half else (math.pi, math.tau)
    for start, end in ((0, math.pi / 4), (math.pi / 4, math.pi / 2)):
        face = BRepBuilderAPI_MakeFace(torus, start, end, low, high).Face()
        nurbs = BRepBuilderAPI_NurbsConvert(face, True).Shape()
        builder.Add(shape, TopoDS.Face(nurbs))
        builder.Add(shape, _annular_lip(axis, 7, 10, start, end))
        builder.Add(shape, _annular_lip(axis, 20, 23, start, end))
    params = load_params()
    session = Session(build_model(shape, params), params)
    sections = sorted(f.id for f in session.m.faces.values() if f.stype == "bspline")
    assert len(sections) == 2
    for seed in sections:
        if upper_half:
            with pytest.raises(ValueError, match="种子面不是流道面"):
                session.grow(seed, "流道")
            continue
        result = session.grow(seed, "流道")
        assert result["seed_face_id"] == seed
        assert result["faces"] == sections
        assert result["seed_only"] is False
        assert result["attributes"]["radius"] == pytest.approx(5, abs=0.05)
        session.discard()


def _mesh(grid):
    a, b = grid[:-1, :-1], grid[1:, :-1]
    c, d = grid[1:, 1:], grid[:-1, 1:]
    return np.concatenate((np.stack((a, b, c), axis=2).reshape(-1, 3, 3),
                           np.stack((a, c, d), axis=2).reshape(-1, 3, 3)))


@pytest.mark.parametrize(("axial_scale", "accepted"), [(1.0, True), (1.5, False)])
def test_round_end_checks_shape_when_the_floor_rises(axial_scale, accepted):
    radius = 6
    angles = np.linspace(0, math.pi, 49)
    station, angle = np.meshgrid(np.linspace(-8, 0, 17), angles, indexing="ij")
    groove = _mesh(np.stack((radius * np.cos(angle), station, -radius * np.sin(angle)), axis=2))
    latitude, angle = np.meshgrid(np.linspace(0, math.pi / 2, 25), angles, indexing="ij")
    width = radius * np.cos(latitude)
    cap = _mesh(np.stack((width * np.cos(angle), axial_scale * radius * np.sin(latitude),
                          -width * np.sin(angle)), axis=2))
    model = SimpleNamespace(
        faces={1: SimpleNamespace(tris=groove), 2: SimpleNamespace(tris=cap)},
        topology_edges={1: SimpleNamespace(endpoints=((-radius, 0, 0), (radius, 0, 0)))},
        edge=lambda a, b: SimpleNamespace(etype="tangent", edge_ids=(1,)),
    )
    pull = np.array([0.0, 0.0, 1.0])
    assert _narrows_to_end(model, 1, 2, load_params(), pull, radius) is accepted


def test_sampled_section_accepts_sloped_round_groove_with_two_lips():
    radius, slope = 5, 0.15
    x, angle = np.meshgrid(np.linspace(0, 40, 13), np.linspace(0, math.pi, 33), indexing="ij")
    groove = _mesh(np.stack((x, radius * np.cos(angle), slope * x - radius * np.sin(angle)), axis=2))
    face = SimpleNamespace(id=1, tris=groove)
    faces = {1: face}
    for fid, rims in ((2, (5, 8)), (3, (-8, -5))):
        along, across = np.meshgrid(np.linspace(0, 40, 13), rims, indexing="ij")
        faces[fid] = SimpleNamespace(tris=_mesh(np.stack((along, across, slope * along), axis=2)))
    model = SimpleNamespace(faces=faces, neighbors=lambda _: [2, 3])
    section = _sampled_section(model, face, np.array([0.0, 0.0, 1.0]), load_params())
    assert section is not None
    assert section.radius == pytest.approx(radius, abs=0.05)
    assert abs(section.axis[2]) == pytest.approx(slope / math.hypot(1, slope), abs=0.005)


def test_seed_profile_allows_narrow_arc():
    params = load_params()
    rp, gp = params["features"]["流道"], params["geometry"]
    angles = np.linspace(np.radians(240), np.radians(300), 12)
    cut = np.column_stack((5 * np.cos(angles), 5 * np.sin(angles), np.zeros_like(angles)))
    side = np.array([1.0, 0.0, 0.0])
    vertical = np.array([0.0, 1.0, 0.0])

    assert _fit_profile(cut, side, vertical, rp, gp) is None
    relaxed = _fit_profile(cut, side, vertical, rp, gp, strict=False)
    assert relaxed is not None
    _, radius, wrap, _ = relaxed
    assert radius == pytest.approx(5.0, abs=0.05)
    assert math.degrees(wrap) == pytest.approx(60.0, abs=5.0)
