import math
from types import SimpleNamespace

import numpy as np
import pytest
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf
from semiface import load_params
from semiface.geometry import build_model
from semiface.insert_pocket import SeatSearch, describe, find_insert_seeds
from semiface.insert_support import insertability, wall_support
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


def _wall_face(fid, x0, x1, normal=(1., 0., 0.), *, y0=-5., y1=5., z0=0., z1=10.):
    def corner(x, y, z):
        return [x, y, z]

    a = corner(x0, y0, z0)
    b = corner(x0, y1, z0)
    c = corner(x1, y1, z1)
    d = corner(x1, y0, z1)
    tris = np.array([[a, b, c], [a, c, d]], dtype=float)
    pts = tris.reshape(-1, 3)
    normal = np.asarray(normal, dtype=float)
    normal /= np.linalg.norm(normal)
    return SimpleNamespace(
        id=fid, normal=normal, centroid=pts.mean(axis=0), area=10.0,
        tris=tris, zmin=float(min(z0, z1)), zmax=float(max(z0, z1)))


def test_nonparallel_wall_support_and_insertability_evidence():
    params = load_params()
    p = params["features"]["镶件位"]
    seed = SimpleNamespace(
        id=1, normal=np.array([0., 0., 1.]), centroid=np.array([0., 0., 0.]),
        area=100.0, tris=np.empty((0, 3, 3)), zmin=0., zmax=0.)
    # 两面互相垂直的侧壁，没有后壁、不与任何开口方向匹配。
    wall_x = _wall_face(10, 10., 10., (1., 0., 0.))
    wall_y = _wall_face(20, -5., 5., (0., 1., 0.), y0=10., y1=10.)
    model = SimpleNamespace(faces={1: seed, 10: wall_x, 20: wall_y})
    support = wall_support(model, {10, 20}, 1, 20., params)
    assert support["wall_count"] == 2
    assert support["height_ratio"] >= p["side_support"]["min_height_ratio"]
    assert support["direction_dispersion"] >= p["side_support"]["min_direction_dispersion"]

    vertical = insertability(model, {10, 20}, 1, 20., params)
    assert vertical["feasible"] and vertical["score"] == 1.0
    assert not vertical["undercut_faces"]

    undercut = _wall_face(30, 10., 7., (1., 0., 0.))
    model.faces[30] = undercut
    bad = insertability(model, {30, 20}, 1, 20., params)
    assert not bad["feasible"] and 30 in bad["undercut_faces"]
    assert bad["score"] < 1.0

    expanded = _wall_face(31, 7., 10., (1., 0., 0.))
    model.faces[31] = expanded
    good = insertability(model, {31, 20}, 1, 20., params)
    assert good["feasible"] and 31 in good["expansion_faces"]
