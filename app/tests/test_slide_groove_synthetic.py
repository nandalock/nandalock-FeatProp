"""行位槽合成件：直槽、台阶槽、燕尾槽、圆角、分割面、旋转、镜像、孔、盲槽与负例。"""
import math
from types import SimpleNamespace

import numpy as np
import pytest
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon,
                                BRepBuilderAPI_Transform)
from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec

from semiface import load_params, slide_search
from semiface.features import make_rule
from semiface.geometry import build_model
from semiface.grow import grow
from semiface.measure import measure


def box(x0, y0, z0, x1, y1, z1):
    return BRepPrimAPI_MakeBox(gp_Pnt(x0, y0, z0), gp_Pnt(x1, y1, z1)).Shape()


def cut(a, b):
    return BRepAlgoAPI_Cut(a, b).Shape()


def prism_yz(points, x0, x1):
    poly = BRepBuilderAPI_MakePolygon()
    for y, z in points:
        poly.Add(gp_Pnt(x0, y, z))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(x1 - x0, 0, 0)).Shape()


def through_shape():
    return cut(box(0, 0, 0, 120, 80, 40), box(-5, 35, 30, 125, 45, 45))


def stepped_shape():
    s = box(0, 0, 0, 120, 80, 40)
    s = cut(s, box(-5, 36, 20, 125, 44, 45))
    s = cut(s, box(-5, 34, 28, 125, 46, 45))
    return s


def dovetail_shape():
    return cut(box(0, 0, 0, 120, 80, 40),
               prism_yz([(36, 20), (44, 20), (46, 40), (34, 40)], -5, 125))


def filleted_shape():
    s = through_shape()
    mk = BRepFilletAPI_MakeFillet(s)
    ex = TopExp_Explorer(s, TopAbs_EDGE)
    while ex.More():
        e = TopoDS.Edge(ex.Current())
        b = Bnd_Box()
        BRepBndLib.Add_s(e, b)
        if (abs(b.CornerMin().Z() - 30) < 1e-6 and
                abs(b.CornerMax().Z() - 30) < 1e-6 and
                b.CornerMax().X() - b.CornerMin().X() > 50):
            mk.Add(2.0, e)
        ex.Next()
    return mk.Shape()


def split_floor_shape():
    s = box(0, 0, 0, 120, 80, 40)
    s = cut(s, box(-5, 35, 30, 60, 45, 45))
    s = cut(s, box(60, 35, 30, 125, 45, 45))
    return s


def rotated_shape():
    tr = gp_Trsf()
    tr.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), math.radians(30))
    return BRepBuilderAPI_Transform(through_shape(), tr, True).Shape()


def mirrored_shape():
    # 关于 YZ 平面镜像：法向翻转，但槽底仍在 z=30。
    tr = gp_Trsf()
    tr.SetValues(-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0)
    return BRepBuilderAPI_Transform(through_shape(), tr, True).Shape()


def blind_shape():
    return cut(box(0, 0, 0, 120, 80, 40), box(25, 30, 35, 65, 36, 45))


def hole_shape():
    s = through_shape()
    return cut(s, BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(60, 40, 20), gp_Dir(0, 0, 1)), 3.0, 25.0).Shape())


def pocket_shape():
    return cut(box(0, 0, 0, 120, 80, 40), box(40, 30, 30, 60, 45, 45))


@pytest.fixture(scope="module")
def params():
    return load_params()


@pytest.fixture(scope="module")
def models(params):
    return {name: build_model(shape(), params, path=name) for name, shape in {
        "through": through_shape,
        "stepped": stepped_shape,
        "dovetail": dovetail_shape,
        "filleted": filleted_shape,
        "split": split_floor_shape,
        "rotated": rotated_shape,
        "mirrored": mirrored_shape,
        "blind": blind_shape,
        "hole": hole_shape,
        "pocket": pocket_shape,
    }.items()}


def _grow(m, params, seed):
    rule = make_rule("行位槽", params)
    start, ctx = rule.normalize(m, seed, SimpleNamespace(labels={}))
    result = grow(m, rule, start, ctx, {}, rule.passable)
    attrs = measure(m, "行位槽", result, result.faces(), params)
    return set(result.faces()), ctx["slide_frame"], attrs


def _horizontal_floor(m, z, x=None, y=None):
    for fid, f in m.faces.items():
        if abs(f.normal[2]) < 0.9 or abs(f.centroid[2] - z) > 0.1:
            continue
        if x is not None and not (x[0] <= f.centroid[0] <= x[1]):
            continue
        if y is not None and not (y[0] <= f.centroid[1] <= y[1]):
            continue
        return fid
    raise AssertionError("找不到指定槽底")


def test_global_floor_prefilter(models, params, monkeypatch):
    from copy import deepcopy

    m = models["through"]
    floor_id = _horizontal_floor(m, 30)
    floor = m.faces[floor_id]
    settings = deepcopy(params)
    sp = settings["features"]["行位槽"]
    # 合成件只有一条贯通槽，槽底占总面积比实际模板大。
    sp["search_max_floor_area_ratio"] = 1.0
    ref = {"floor_area": floor.area, "step_heights": [], "depth": 10.0}

    def eligible():
        return floor_id in slide_search._floor_candidates(m, settings, {}, ref)

    assert eligible()
    assert floor_id not in slide_search._floor_candidates(m, settings, {floor_id: "孔"}, ref)
    monkeypatch.setattr(floor, "normal", -floor.normal)
    monkeypatch.setattr(floor, "stype", "bspline")
    assert eligible()
    samples = floor.samples.copy()
    samples[0] += floor.normal * (2 * sp["search_floor_flatness"])
    monkeypatch.setattr(floor, "samples", samples)
    assert not eligible()
    monkeypatch.setattr(floor, "stype", "cylinder")
    assert not eligible()


def test_through_slot(models, params):
    m = models["through"]
    floor = _horizontal_floor(m, 30)
    faces, frame, attrs = _grow(m, params, floor)
    assert len(faces) == 3
    assert frame.mode == "lateral"
    assert np.dot(frame.D, np.array([1.0, 0.0, 0.0])) > 0.999
    assert attrs["width"] == pytest.approx(10.0, abs=0.05)
    assert attrs["depth"] == pytest.approx(10.0, abs=0.05)
    assert attrs["section_consistent"] is True
    assert attrs["sliding_space_ok"] is True
    assert attrs["reliable_chamfer_faces"] == []
    assert attrs["pending_chamfer_faces"] == []
    assert attrs["chamfer_candidate_details"] == {}
    snapshot = attrs["slide_frame"]
    assert snapshot["mode"] == frame.mode
    assert snapshot["d_min"] == pytest.approx(frame.d_min, abs=1e-4)
    assert snapshot["floor_faces"] == frame.floor_faces


def test_stepped_slot_all_seed_kinds(models, params):
    m = models["stepped"]
    floors = [_horizontal_floor(m, 20), _horizontal_floor(m, 28, y=(30, 35)),
              _horizontal_floor(m, 28, y=(45, 50))]
    results = [_grow(m, params, seed) for seed in floors]
    assert all(r[0] == results[0][0] for r in results)
    assert len(results[0][0]) == 7
    attrs = results[0][2]
    assert attrs["width"] == pytest.approx(12.0, abs=0.05)
    assert attrs["depth"] == pytest.approx(20.0, abs=0.05)
    assert attrs["step_heights"] == pytest.approx([8.0], abs=0.1)
    assert attrs["section_consistent"] is True
    assert attrs["sliding_space_ok"] is True


def test_dovetail_slot_and_slanted_seeds(models, params):
    m = models["dovetail"]
    floor = _horizontal_floor(m, 20)
    slanted = [fid for fid, f in m.faces.items()
               if f.stype == "plane" and 0.03 < abs(f.normal[2]) < 0.6
               and f.centroid[2] > 25]
    assert len(slanted) == 2
    results = [_grow(m, params, seed) for seed in [floor, *slanted]]
    assert all(r[0] == results[0][0] for r in results)
    assert len(results[0][0]) == 3
    attrs = results[0][2]
    assert attrs["width"] == pytest.approx(12.0, abs=0.05)
    assert attrs["depth"] == pytest.approx(20.0, abs=0.05)
    assert attrs["section_consistent"] is True
    assert attrs["sliding_space_ok"] is True


def test_filleted_slot_includes_fillets(models, params):
    m = models["filleted"]
    floor = _horizontal_floor(m, 30)
    faces, _, attrs = _grow(m, params, floor)
    assert len(faces) == 5
    assert any(m.faces[f].stype == "cylinder" for f in faces)
    assert attrs["width"] == pytest.approx(10.0, abs=0.1)
    assert attrs["section_consistent"] is True
    assert attrs["sliding_space_ok"] is True


def test_split_coplanar_floor(models, params):
    m = models["split"]
    left = _horizontal_floor(m, 30, x=(20, 40))
    right = _horizontal_floor(m, 30, x=(80, 100))
    a = _grow(m, params, left)
    b = _grow(m, params, right)
    assert a[0] == b[0]
    assert len(a[0]) == 6
    assert left in a[0] and right in a[0]
    assert a[2]["section_consistent"] is True
    assert a[2]["sliding_space_ok"] is True


def test_rotated_slot_finds_rotated_axis(models, params):
    m = models["rotated"]
    floor = _horizontal_floor(m, 30)
    faces, frame, attrs = _grow(m, params, floor)
    assert len(faces) == 3
    expected = np.array([math.cos(math.radians(30)), math.sin(math.radians(30)), 0.0])
    assert abs(float(frame.D @ expected)) > 0.999
    assert attrs["width"] == pytest.approx(10.0, abs=0.05)
    assert attrs["section_consistent"] is True
    assert attrs["sliding_space_ok"] is True


def test_mirrored_normals(models, params):
    m = models["mirrored"]
    floor = _horizontal_floor(m, 30)
    faces, frame, attrs = _grow(m, params, floor)
    assert len(faces) == 3
    assert abs(float(frame.D[0])) > 0.999
    assert attrs["width"] == pytest.approx(10.0, abs=0.05)
    assert attrs["section_consistent"] is True
    assert attrs["sliding_space_ok"] is True


def test_blind_top_open_slot(models, params):
    m = models["blind"]
    floor = _horizontal_floor(m, 35, x=(25, 65), y=(30, 36))
    walls = [fid for fid, f in m.faces.items()
             if abs(f.normal[2]) < 0.1 and 35 <= f.zmin <= 36 and f.area > 20]
    results = [_grow(m, params, seed) for seed in [floor, *walls]]
    assert all(r[0] == results[0][0] for r in results)
    faces, frame, attrs = results[0]
    assert len(faces) == 5
    assert frame.mode == "blind"
    assert attrs["width"] == pytest.approx(6.0, abs=0.05)
    assert attrs["length"] == pytest.approx(40.0, abs=0.05)
    assert attrs["depth"] == pytest.approx(5.0, abs=0.05)
    assert attrs["aspect"] == pytest.approx(40.0 / 6.0, rel=0.01)
    assert attrs["section_consistent"] is True
    assert attrs["sliding_space_ok"] is True


def test_hole_wall_not_swallowed(models, params):
    m = models["hole"]
    floor = _horizontal_floor(m, 30)
    hole_walls = [fid for fid, f in m.faces.items()
                  if f.stype == "cylinder" and f.centroid[0] == pytest.approx(60, abs=0.5)
                  and f.centroid[1] == pytest.approx(40, abs=0.5)]
    assert hole_walls
    faces, _, attrs = _grow(m, params, floor)
    assert not (set(hole_walls) & faces)
    assert len(faces) == 3
    assert attrs["section_consistent"] is True
    assert attrs["sliding_space_ok"] is True


def test_closed_pocket_rejected(models, params):
    m = models["pocket"]
    floor = _horizontal_floor(m, 30)
    with pytest.raises(ValueError):
        make_rule("行位槽", params).normalize(m, floor, SimpleNamespace(labels={}))


def test_large_parting_face_rejected(models, params):
    m = models["through"]
    top = max((fid for fid, f in m.faces.items() if abs(f.centroid[2] - 40) < 0.1),
              key=lambda fid: m.faces[fid].area)
    with pytest.raises(ValueError):
        make_rule("行位槽", params).normalize(m, top, SimpleNamespace(labels={}))
