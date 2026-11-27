"""引擎测试：按 make_parts.py 中的特征坐标表断言。"""
from pathlib import Path

import numpy as np
import pytest

from featprop import load_params
from featprop.session import Session

HERE = Path(__file__).parent
STEP = HERE / "test_part.step"


@pytest.fixture(scope="module")
def params():
    return load_params()


@pytest.fixture(scope="module")
def base(params):
    if not STEP.exists():
        from make_parts import build_test_part, write_step
        write_step(build_test_part(), str(STEP))
    return Session.open(str(STEP), params)


@pytest.fixture()
def s(base, params):
    return Session(base.m, params)          # 共用几何，每个用例独立标注状态


def faces_in(m, x0, y0, x1, y1, z0=-1, z1=99):
    return [f.id for f in m.faces.values()
            if x0 - 1e-6 <= f.bbox_min[0] and f.bbox_max[0] <= x1 + 1e-6
            and y0 - 1e-6 <= f.bbox_min[1] and f.bbox_max[1] <= y1 + 1e-6
            and z0 - 1e-6 <= f.bbox_min[2] and f.bbox_max[2] <= z1 + 1e-6]


def assert_seed_invariant(s, ftype, region):
    results = {}
    for seed in region:
        s.draft = None
        try:
            v = s.grow(seed, ftype)
        except ValueError:
            continue
        results[seed] = tuple(v["faces"])
    assert results, "没有一个面能作种子"
    sets = set(results.values())
    assert len(sets) == 1, f"种子不变性失败：{results}"
    return next(iter(sets))


# ---------------------------------------------------------------- 预处理
def test_edge_types_on_top_face(s):
    m = s.m
    top = max((f for f in m.faces.values() if f.nz > 0.99), key=lambda f: f.area)
    assert top.zmax == pytest.approx(40)
    for n in m.neighbors(top.id):
        boss_wall = 85 - 1e-6 <= m.faces[n].bbox_min[0] and m.faces[n].bbox_max[1] <= 17 + 1e-6 and m.faces[n].zmin >= 40 - 1e-6
        # 顶面与下沉特征/外壁是凸边；与凸台(虎口)侧壁是凹边
        assert m.edge(top.id, n).etype == ("concave" if boss_wall else "convex"), n


def test_slope_auto(s):
    m = s.m
    top = max((f for f in m.faces.values() if f.nz > 0.99), key=lambda f: f.area)
    assert top.id in s.slope["平坦面"]
    outer = [f.id for f in m.faces.values() if f.outer_wall and abs(f.nz) < 0.01]
    assert outer and all(x in s.slope["垂直面"] for x in outer)
    assert s.slope["朝下面"]                       # 底面单列，不进四类


# ---------------------------------------------------------------- 孔
def test_blind_hole_one_click_and_similar(s):
    m = s.m
    hole = faces_in(m, 7.9, 7.9, 12.1, 12.1, 29.9, 40.1)
    faces = assert_seed_invariant(s, "孔", hole)
    s.draft = None
    v = s.grow(faces[0])
    a = v["attributes"]
    assert v["feature_type"] == "孔"
    assert a["diameter"] == pytest.approx(4) and a["depth"] == pytest.approx(10) and a["through"] is False
    assert a["axis_direction"] == "Z" and a["entry_point"][2] == pytest.approx(40)
    sim = s.find_similar()
    assert sim["count"] == 2                      # 另外两个 Ø4 深10 盲孔
    res = s.confirm_similar()
    assert res["count"] == 3
    assert all(r["click_count"] <= 1 for r in res["records"])


def test_through_hole(s):
    m = s.m
    f = [x for x in faces_in(m, 6.9, 56.9, 13.1, 63.1) if m.faces[x].stype == "cylinder"][0]
    a = s.grow(f)["attributes"]
    assert a["through"] is True and a["depth"] == pytest.approx(40) and a["diameter"] == pytest.approx(6)


# ---------------------------------------------------------------- 凹陷类
def test_insert_pocket_vertical_walls(s):
    region = faces_in(s.m, 25, 5, 45, 20, 32, 40)
    faces = assert_seed_invariant(s, None, region)
    assert set(faces) == set(region)
    s.draft = None
    v = s.grow(region[0])
    a = v["attributes"]
    assert v["feature_type"] == "镶件位"
    assert a["all_walls_vertical"] and not a["is_pit"] and a["wall_count"] == 4
    assert a["depth"] == pytest.approx(8) and v["gate_errors"] == []


def test_filleted_pocket_seed_invariance(s):
    region = faces_in(s.m, 55, 5, 75, 19, 34, 40)
    faces = assert_seed_invariant(s, "坑位", region)
    assert set(faces) == set(region)              # 底面＋圆角＋围壁全收，一个面不漏
    a = s.view()["attributes"]
    assert len(a["fillet_faces"]) >= 8 and a["wall_count"] == 4


def test_cone_pit(s):
    region = faces_in(s.m, 102.9, 57.9, 117.1, 72.1, 31.9, 40.1)
    faces = assert_seed_invariant(s, None, region)
    assert set(faces) == set(region)
    s.draft = None
    v = s.grow(region[0])
    a = v["attributes"]
    assert v["feature_type"] == "坑位" and a["is_pit"]
    assert "开口/底部面积比" in a["pit_reason"]


def test_slot(s):
    region = faces_in(s.m, 25, 30, 65, 36, 35, 40)
    s.draft = None
    v = s.grow(region[0])
    a = v["attributes"]
    assert set(v["faces"]) == set(region)
    assert v["feature_type"] == "行位槽" and a["aspect"] == pytest.approx(40 / 6, rel=0.01)


# ---------------------------------------------------------------- 虎口
def test_tiger_boss(s):
    region = faces_in(s.m, 85, 5, 101, 17, 40, 46)
    faces = assert_seed_invariant(s, "虎口", region)
    assert set(faces) == set(region)
    a = s.view()["attributes"]
    assert a["male"] and a["wall_count"] == 4
    assert a["height"] == pytest.approx(6)
    assert 70 <= a["side_wall_angle_min"] <= a["side_wall_angle_max"] <= 87


# ---------------------------------------------------------------- 流道
def test_runner_bridges_hole(s):
    m = s.m
    pieces = [f.id for f in m.faces.values() if f.stype == "cylinder" and f.axis_dir is not None
              and abs(f.axis_dir[0]) > 0.99 and abs(f.radius - 3) < 1e-6]
    assert len(pieces) == 2                       # 被 Ø8 孔切成两段
    v = s.grow(pieces[0], "流道")
    assert set(pieces) <= set(v["faces"])         # 跨过孔，不断开
    hole = [f.id for f in m.faces.values() if f.stype == "cylinder" and abs(f.radius - 4) < 1e-6]
    assert hole[0] in v["passed_faces"] and hole[0] not in v["faces"]
    assert v["attributes"]["radius"] == pytest.approx(3)
    assert v["attributes"]["length_approx"] == pytest.approx(2 * (40 - 7 ** 0.5), abs=0.1)  # 孔切断处按交线计


# ---------------------------------------------------------------- 刻字
def test_text_cluster_merge_and_box(s):
    m = s.m
    letters = faces_in(m, 85, 40, 103, 48, 39.6, 40.1)
    assert len(s.text_groups) == 1 and set(s.text_groups[0]) == set(letters)   # “73 B” 合并为一个刻字
    v = s.grow(letters[0])
    assert v["feature_type"] == "刻字" and v["attributes"]["depth"] == pytest.approx(0.3)
    s.draft = None
    v2 = s.text_box(letters[:2])
    assert set(v2["faces"]) == set(letters)


# ---------------------------------------------------------------- 屏障 / 胶位面 / 分型面补集
def test_labels_are_barriers_and_complement(s):
    m = s.m
    # 把圆角坑当作“胶位面”标注（测试用），再用补集生成分型面
    region = faces_in(m, 55, 5, 75, 19, 34, 40)
    s.grow(region[0], "坑位")
    s.discard()
    s.grow(region[0], "胶位面")
    s.set_threshold(0.55)
    v = s.view()
    assert set(region) <= set(v["faces"])
    assert s.confirm()["status"] == "saved"
    p = s.complement_parting()
    top = max((f for f in m.faces.values() if f.nz > 0.99), key=lambda f: f.area)
    assert top.id in p["faces"]
    assert not set(p["faces"]) & set(region)      # 已标注面不会被再次吞掉
    assert all(not m.faces[f].outer_wall for f in p["faces"])


def test_threshold_and_tab(s):
    m = s.m
    region = faces_in(m, 55, 5, 75, 19, 34, 40)
    v = s.grow(region[0], "坑位")
    n0 = len(v["faces"])
    v = s.step_threshold(-1)
    assert len(v["faces"]) < n0                   # 降一档：圆角之后的面先退出
    v = s.set_threshold(v["presets"][0])
    assert len(v["faces"]) == n0
    assert v["click_count"] == 2                  # 种子 1 次 + 按键 1 次；滚轮式 set_threshold 不计


def test_gate_blocks_incomplete_pocket(s):
    region = faces_in(s.m, 25, 5, 45, 20, 32, 40)
    v = s.grow(region[0], "镶件位")
    walls = v["attributes"]["wall_faces"]
    s.edit(remove=walls[:2])
    res = s.confirm()
    assert res["status"] == "blocked" and "围壁不足" in res["gate_errors"][0]


def test_record_fields(s):
    m = s.m
    hole = faces_in(m, 7.9, 7.9, 12.1, 12.1, 29.9, 40.1)
    s.grow(hole[0])
    rec = s.confirm()["record"]
    for k in ("feature_id", "feature_type", "status", "face_ids", "seed_face_id", "growth_log", "attributes",
              "rule_version", "click_count", "correction_faces", "type_changed"):
        assert k in rec
    assert rec["click_count"] == 1 and rec["type_changed"] is False
    exp = s.export()
    assert "孔" in exp["layers"] and exp["click_report"]["孔"]["avg_clicks"] == 1


# ---------------------------------------------------------------- 缝合（PowerMill 导出的独立曲面）
def test_sewing_restores_adjacency_and_face_ids(params, base, tmp_path):
    from OCP.BRep import BRep_Builder
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS_Compound
    from make_parts import write_step
    from featprop.geometry import build_model, load_step

    solid = load_step(str(STEP))
    comp, bb = TopoDS_Compound(), BRep_Builder()
    bb.MakeCompound(comp)
    ex = TopExp_Explorer(solid, TopAbs_FACE)
    while ex.More():                                   # 拆成互不相连的独立曲面
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy
        bb.Add(comp, BRepBuilderAPI_Copy(ex.Current()).Shape())
        ex.Next()
    p = tmp_path / "loose.step"
    write_step(comp, str(p))
    raw = dict(params, geometry=dict(params["geometry"], sew_tolerance=0))
    assert len(build_model(load_step(str(p)), raw).edges) < 5     # 不缝合：几乎没有共享边
    m = build_model(load_step(str(p)), params)
    assert m.sew_info["sewn"]
    assert len(m.edges) == len(base.m.edges)
    for fid, f in base.m.faces.items():                # 面号保持原始顺序
        assert np.allclose(m.faces[fid].centroid, f.centroid, atol=1e-6)
    s = Session(m, params)
    hole = faces_in(m, 7.9, 7.9, 12.1, 12.1, 29.9, 40.1)
    assert s.grow(hole[0])["attributes"]["depth"] == pytest.approx(10)
