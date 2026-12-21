"""平底刻字的真实 B-rep 回归，不依赖客户 STEP 文件。"""
import math

import pytest
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf

from semiface import load_params
from semiface.geometry import build_model
from semiface.session import Session


def box(x, y, z, dx, dy, dz):
    return BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), dx, dy, dz).Shape()


def letter(shape, x, depth, raised=False):
    # 分两刀做出 L，故意保留共面字底拆片。
    for dx, dy, width, height in [(0, 0, .6, 5), (.6, 0, 2.4, .6)]:
        z = 10 if raised else 10 - depth
        tool = box(x + dx, 5 + dy, z, width, height, depth if raised else depth + 1)
        shape = (BRepAlgoAPI_Fuse if raised else BRepAlgoAPI_Cut)(shape, tool).Shape()
    return shape


def session(shape):
    params = load_params()
    return Session(build_model(shape, params), params)


@pytest.mark.parametrize("angle", [0, 90, 137, 180])
def test_floor_and_wall_seeds_follow_local_plane(angle):
    shape = letter(box(0, 0, 0, 40, 20, 10), 5, 1.)
    tr = gp_Trsf()
    tr.SetRotation(gp_Ax1(gp_Pnt(), gp_Dir(1, 0, 0)), math.radians(angle))
    s = session(BRepBuilderAPI_Transform(shape, tr, True).Shape())
    group, = s.text_groups
    assert len(s.text_floor_depths) >= 2
    assert set(group) == {i for i, f in s.m.faces.items() if f.area < 25}
    for seed in group:
        v = s.fresh().grow(seed, "刻字", manual=True)
        assert v["paint_faces"] == group
        assert v["attributes"]["depth"] == pytest.approx(1.)
        assert v["attributes"]["engraved"]


def test_exclude_raised_deep_hole_open_notch_and_plain_slots():
    shape = box(0, 0, 0, 60, 20, 10)
    shape = letter(shape, 5, .4, raised=True)
    shape = letter(shape, 15, 1.2)
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(25, 7, 9.7), gp_Dir(0, 0, 1)), 2, 1).Shape()
    shape = BRepAlgoAPI_Cut(shape, hole).Shape()
    axis = gp_Ax2(gp_Pnt(45, 7, 9.7), gp_Dir(0, 0, 1))
    ring = BRepAlgoAPI_Cut(BRepPrimAPI_MakeCylinder(axis, 2, 1).Shape(),
                           BRepPrimAPI_MakeCylinder(axis, 1.5, 1).Shape()).Shape()
    shape = BRepAlgoAPI_Cut(shape, ring).Shape()
    for x in (32, 34, 36):
        shape = BRepAlgoAPI_Cut(shape, box(x, 5, 9.6, .5, 5, 1)).Shape()
    shape = letter(shape, 58, .4)
    assert session(shape).text_groups == []


def test_depth_and_distance_separate_groups_box_unions_with_barriers():
    shape = box(0, 0, 0, 60, 20, 10)
    for x, depth in [(5, .35), (9, .35), (13, .5), (42, .35)]:
        shape = letter(shape, x, depth)
    s = session(shape)
    assert len(s.text_groups) == 3
    all_faces = sorted(i for g in s.text_groups for i in g)
    selected = [g[-1] for g in s.text_groups]
    for seed in selected:
        view = s.grow(seed, "刻字", manual=True)
        assert view["paint_faces"] == all_faces
        assert view["seed_face_id"] == seed
        assert view["attributes"]["depth"] == pytest.approx(.5)
        s.discard()
    with pytest.raises(ValueError, match="平底凹字"):
        s.grow(max(s.m.faces, key=lambda i: s.m.faces[i].area), "刻字")
    first = s.text_groups[0]
    assert s.text_box(first[:2])["paint_faces"] == first
    assert s.set_type("刻字")["paint_faces"] == first
    s.discard()
    assert s.text_box([first[0]])["paint_faces"] == first
    s.discard()
    view = s.text_box(selected)
    assert view["paint_faces"] == all_faces
    assert view["attributes"]["depth"] == pytest.approx(.5)
    assert view["attributes"]["stroke_floor_faces"] == len(s.text_floor_depths)
    s.discard()
    s.labels[selected[-1]] = "孔"
    with pytest.raises(ValueError, match="已.*标注"):
        s.text_box(selected)
    with pytest.raises(ValueError, match="已.*标注"):
        s.grow(s.text_groups[-1][0], "刻字")
    view = s.grow(selected[0], "刻字")
    assert view["warnings"] and view["paint_faces"] == sorted(set(all_faces) - set(s.text_groups[-1]))
    assert selected[1] not in s.edit(remove=[selected[1]])["paint_faces"]
    assert s.edit(add=[selected[1]])["paint_faces"] == view["paint_faces"]
    assert s.confirm()["record"]["paint_face_ids"] == view["paint_faces"]
    assert s.labels[selected[-1]] == "孔"
