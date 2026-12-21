import math

import numpy as np
import pytest
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf
from semiface import load_params
from semiface.geometry import build_model
from semiface.insert_pocket import SeatSearch, describe, find_insert_seeds
from semiface.measure import quality_gate
from semiface.session import Session


def make_seat(x, y, hole=True, tilt=0):
    def box(*args):
        return BRepPrimAPI_MakeBox(gp_Pnt(*args[:3]), gp_Pnt(*args[3:])).Shape()

    block = box(0, 0, 0, 120, 100, 60)
    notch = box(x, y, 40, 40, 40, 65)
    shape = BRepAlgoAPI_Cut(block, notch).Shape()
    if hole:
        axis = gp_Ax2(gp_Pnt(20, 20, 25), gp_Dir(0, 0, 1))
        drill = BRepPrimAPI_MakeCylinder(axis, 3, 20).Shape()
        shape = BRepAlgoAPI_Cut(shape, drill).Shape()
    angle = math.radians(tilt)
    if tilt:
        transform = gp_Trsf()
        transform.SetRotation(gp_Ax1(gp_Pnt(), gp_Dir(0, 1, 0)), angle)
        shape = BRepBuilderAPI_Transform(shape, transform, True).Shape()
    params = load_params()
    model = build_model(shape, params)
    axis = np.array([math.sin(angle), 0., math.cos(angle)])
    seed = next(i for i, f in model.faces.items() if np.allclose(f.tris @ axis, 40.))
    return model, seed, params


def test_inclined_installation_uses_local_height_only_for_explicit_floors():
    m, seed, p = make_seat(5, 5, tilt=28)
    original = m.faces[seed].tris.copy()
    with pytest.raises(ValueError, match="没有高置信"):
        find_insert_seeds(m, None, p)
    info = find_insert_seeds(m, seed, p)["reference"]["feature"]
    assert info["inclination_deg"] == 28 and info["depth"] == 20
    assert info["fixing_diameters"] == [6.] and info["confidence"] == "high"
    assert len(Session(m, p).grow(seed, "镶件位")["faces"]) == 5
    np.testing.assert_array_equal(m.faces[seed].tris, original)
    with pytest.raises(ValueError):
        find_insert_seeds(m, info["fixing_faces"][0], p)
    with pytest.raises(ValueError):
        find_insert_seeds(m, seed, p, {seed: "行位槽"})


def test_corner_independent_walls_and_hole_layer():
    model, seed, params = make_seat(-5, -5)
    found = find_insert_seeds(model, None, params)
    feature = found["reference"]["feature"]
    assert found["reference"]["face"] == seed
    assert feature["seat_type"] == "转角开放式"
    assert feature["main_wall_count"] == 2
    assert feature["boundary_coverage"] == 0.5 and feature["effective_coverage"] == 1.
    assert set(feature["wall_heights"].values()) == {20.}
    s = Session(model, params)
    batch = s.expand_global_inserts(seed, [seed], manual_seeds=[])
    assert set(batch["faces"]) == {seed, *feature["wall_faces"]}
    assert not batch["groups"][0]["gate_errors"]
    assert s.confirm_global_inserts()["status"] == "saved"
    assert s.export()["layers"]["孔"]["faces"] == feature["fixing_faces"]


def test_corner_without_mounting_is_review_only():
    m, seed, p = make_seat(-5, -5, False)
    a = find_insert_seeds(m, seed, p)["reference"]["feature"]
    assert a["seat_supported"] and a["confidence"] == "review"
    assert quality_gate(m, "镶件位", a)


def test_no_virtual_boundary_for_missing_outer_wall():
    m, seed, p = make_seat(-5, -5)
    s = SeatSearch(m, p, {})
    ctx = s.build(seed)
    # 丢掉一侧连接关系，但保留自由边。不能把缺边当成已验证的开口。
    outside = min(ctx["exits"])
    m.adj[seed].remove(outside)
    m.adj[outside].remove(seed)
    ctx = SeatSearch(m, p, {}).build(seed)
    assert not describe(m, ctx, ctx["insert_plan"], p)["seat_supported"]


def test_sliding_channel_and_manual_review():
    model, seed, params = make_seat(-5, 5)
    s = Session(model, params)
    auto = s.expand_global_inserts(seed, [seed], manual_seeds=[])
    group = auto["groups"][0]
    assert group["attributes"]["seat_type"] == "单侧开放式"
    assert group["attributes"]["slide_conflict"] and group["gate_errors"]
    assert s.confirm_global_inserts()["status"] == "blocked"
    s.discard_global_inserts()
    picked = s.expand_global_inserts(seed, [seed], manual_seeds=[seed])["groups"][0]
    assert picked["gate_warnings"] and not picked["gate_errors"]


def test_enclosed_seat_stays_enclosed():
    m, seed, params = make_seat(5, 5)
    a = find_insert_seeds(m, None, params)["reference"]
    assert a["face"] == seed and a["feature"]["seat_type"] == "封闭式"
    assert not a["feature"]["exit_faces"]
