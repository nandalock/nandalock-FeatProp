"""v0.2 规则书对齐测试：层名、规则注册、坡度边界、倒角、流道穿越孔。"""
from pathlib import Path

import pytest

from semiface import load_params
from semiface.features import (ANNOTATION_ORDER, FEATURE_TYPES, LAYER_NAMES, RULES,
                               auto_slope, make_rule)
from semiface.geometry import classify_slope
from semiface.session import Session

HERE = Path(__file__).parent
STEP = HERE / "test_part.step"

EXPECTED_LAYERS = {
    "平坦面", "浅滩面", "陡峭面", "垂直面", "倒角",
    "刻字", "坑位", "行位槽", "镶件位", "虎口", "流道", "水口",
    "胶位面", "碰穿面", "枕位面", "排气口", "平面排气口", "曲面排气口", "避空面", "配合位", "分型面",
}


@pytest.fixture(scope="module")
def params():
    return load_params()


def test_layer_names_and_rule_registry(params):
    assert len(LAYER_NAMES) == 21  # 避空联动的排气口与两个兼容层分别注册
    assert set(LAYER_NAMES) == EXPECTED_LAYERS
    assert set(EXPECTED_LAYERS) - (set(FEATURE_TYPES) - {"孔"}) == {
        "平坦面", "浅滩面", "陡峭面", "垂直面", "倒角"}
    assert set(FEATURE_TYPES) <= set(RULES)
    assert set(FEATURE_TYPES) <= set(params["label_priority"])
    assert EXPECTED_LAYERS <= set(params["layer_colors"])
    assert isinstance(params["params_version"], str) and params["params_version"]
    assert isinstance(params["rule_version"], str) and params["rule_version"]
    assert params["features"]["流道"]["passable"] == ["孔"]
    for t in FEATURE_TYPES:
        make_rule(t, params)                      # 每个层名都能实例化规则
    assert set(ANNOTATION_ORDER) == set(FEATURE_TYPES)


def test_slope_boundaries(params):
    sp = params["slope"]
    assert classify_slope(0.0, sp) == "垂直面"
    assert classify_slope(0.099, sp) == "垂直面"
    assert classify_slope(0.1, sp) == "陡峭面"
    assert classify_slope(19.999, sp) == "陡峭面"
    assert classify_slope(20.0, sp) == "浅滩面"
    assert classify_slope(88.999, sp) == "浅滩面"
    assert classify_slope(89.0, sp) == "平坦面"     # v0.2：[89°, 90°] 为平坦面
    assert classify_slope(90.0, sp) == "平坦面"


class _E:
    length = 3.0


class _F:
    id = 1
    slope_class = "浅滩面"
    slope_mixed = False
    facing_down = False
    stype = "bspline"
    area = 6.0
    chamfer = False


class _M:
    faces = {1: _F()}

    def edge(self, a, b):
        return _E()

    def neighbors(self, fid):
        return [2]


def test_chamfer_detects_bspline(params):
    m = _M()
    out = auto_slope(m, params)
    assert 1 in out["倒角"] and m.faces[1].chamfer   # B 样条浅滩窄条也能标倒角


def test_runner_passes_labeled_hole(params):
    s = Session.open(str(STEP), params)
    m = s.m
    hole = next(f for f in m.faces.values()
                if f.stype == "cylinder" and f.radius is not None and abs(f.radius - 4) < 1e-6
                and abs(f.centroid[0] - 40) < 1e-3 and abs(f.centroid[1] - 50) < 1e-3)
    v = s.grow(hole.id)
    assert v["feature_type"] == "孔"
    assert s.confirm()["status"] == "saved"

    runner = next(f for f in m.faces.values()
                  if f.stype == "cylinder" and f.axis_dir is not None and abs(f.axis_dir[0]) > 0.99
                  and abs(f.radius - 3) < 1e-6)
    v = s.grow(runner.id, "流道")
    assert hole.id in v["passed_faces"] and hole.id not in v["faces"]


def test_export_has_chamfer_layer(params):
    s = Session.open(str(STEP), params)
    exp = s.export()
    # 旧版“浅滩面+宽度”只保留为候选，导出时不得自动塞进倒角层。
    assert "倒角" in exp["layers"]
    assert exp["layers"]["倒角"]["faces"] == []
    assert exp["slope_chamfer_candidates"]
    assert exp["layers"]["倒角"]["color"] is None


def test_tbd_params_are_guarded(params):
    s = Session.open(str(STEP), params)
    top = max((f for f in s.m.faces.values() if f.nz > 0.99), key=lambda f: f.area)
    with pytest.raises(ValueError, match="depth_range"):
        s.grow(top.id, "平面排气口")
    with pytest.raises(ValueError, match="未找到避空结构"):
        s.grow(top.id, "避空面")
