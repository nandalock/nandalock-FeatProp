"""Regression tests for OCC topology and shell-aware feature growth."""
import math

import pytest
from fastapi.testclient import TestClient
from OCP.BRep import BRep_Builder
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.TopoDS import TopoDS_Compound
from OCP.gp import gp_Ax3, gp_Cylinder, gp_Dir, gp_Pln, gp_Pnt

from semiface import load_params
from semiface.features import group_wrap
from semiface.geometry import build_model
from semiface.patches import CONTINUOUS, COPLANAR, WALL_RING
from semiface.service import SESSIONS, app
from semiface.session import Session


def compound(*shapes):
    builder = BRep_Builder()
    shape = TopoDS_Compound()
    builder.MakeCompound(shape)
    for child in shapes:
        builder.Add(shape, child)
    return shape


def test_split_plane_has_boundary_edges_and_respects_label_barrier(monkeypatch):
    support = gp_Pln(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
    faces = [BRepBuilderAPI_MakeFace(support, i, i + 1., 0., 1.).Face() for i in range(3)]
    params = load_params()
    model = build_model(compound(*faces), params)
    patch, = model.shells_for(1, COPLANAR)
    assert patch.faces == (1, 2, 3)
    assert patch.area == pytest.approx(3)
    assert patch.length == pytest.approx(3)
    assert patch.width == pytest.approx(1)
    assert patch.boundaries[0].role == "outer"
    assert patch.boundaries[0].projected_area == pytest.approx(3)
    shared = model.edge(1, 2).edge_ids
    assert shared and all(i not in patch.boundary_edge_ids for i in shared)
    assert model.topology_edges[shared[0]].faces == (1, 2)
    s = Session(model, params)
    assert s.grow(1, "配合位")["faces"] == [1, 2, 3]
    s.discard()
    s.labels[2] = "胶位面"
    v = s.grow(1, "配合位")
    assert v["faces"] == [1]
    stopped = next(r for r in v["growth_log"] if r["face"] == 2)
    assert stopped["action"] == "stop"
    assert stopped["edge_ids"] == list(shared)
    assert stopped["shell_ids"] == [patch.id]
    monkeypatch.setitem(SESSIONS, "split-plane", s)
    with TestClient(app) as client:
        root = "/models/split-plane"
        assert client.get(root + "/faces").json()[0]["shell_ids"] == [patch.id]
        assert client.get(root + "/small_shells").json()[0]["faces"] == [1, 2, 3]
        raw = {e["id"]: e for e in client.get(root + "/topology_edges").json()}
        assert raw[shared[0]]["faces"] == [1, 2]


@pytest.mark.parametrize("stacked, expected", [(False, 360), (True, 180)])
def test_cylinder_wrap_uses_a_single_cross_section(stacked, expected):
    cylinder = gp_Cylinder(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 2)
    intervals = [(0., math.pi, 0., 2.),
                 (0., math.pi, 2., 4.) if stacked else (math.pi, 2 * math.pi, 0., 2.)]
    faces = [BRepBuilderAPI_MakeFace(cylinder, *region).Face().Reversed() for region in intervals]
    params = load_params()
    model = build_model(compound(*faces), params)
    patch, = model.shells_for(1, CONTINUOUS)
    assert patch.section_wrap_deg == pytest.approx(expected, abs=0.1)
    assert group_wrap(model, model.faces[1]) == pytest.approx(expected, abs=0.1)
    if stacked:
        with pytest.raises(ValueError, match="种子面不是孔"):
            Session(model, params).grow(1, "孔")
    else:
        assert Session(model, params).grow(1, "孔")["faces"] == [1, 2]


@pytest.mark.parametrize("blind", [False, True])
def test_square_hole_rims_are_measured_and_wall_ring_can_grow(blind):
    block = BRepPrimAPI_MakeBox(20, 20, 20).Shape()
    tool = BRepPrimAPI_MakeBox(gp_Pnt(5, 5, 5 if blind else -1), 10, 10, 30).Shape()
    params = load_params()
    model = build_model(BRepAlgoAPI_Cut(block, tool).Shape(), params)
    ring, = [s for s in model.small_shells.values() if WALL_RING in s.kinds and s.wall_sense == "inward"]
    assert len(ring.faces) == 4
    assert [b.projected_area for b in ring.boundaries] == pytest.approx([100, 100])
    assert ring.length == pytest.approx(15 if blind else 20)
    assert ring.area == pytest.approx(600 if blind else 800)
    caps = {f for b in ring.boundaries for f in b.cap_faces}
    assert len(caps) == int(blind)
    s = Session(model, params)
    v = s.grow(ring.faces[0], "孔")
    assert set(v["faces"]) == set(ring.faces) | caps
    assert v["attributes"]["through"] is not blind
    assert v["gate_errors"] == []
    assert s.confirm()["status"] == "saved"
