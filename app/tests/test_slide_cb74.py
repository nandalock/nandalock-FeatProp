"""CB74 上的转角旁支、倒角跨接与点击位置回归。"""
from pathlib import Path

import pytest

from semiface import load_params
from semiface.measure import measure
from semiface.model_cache import PreparedModels
from semiface.slide_search import _grow


STEP = (Path(__file__).resolve().parents[4] / "模具" / "塑胶模具-CB74-CA2"
        / "塑胶模具-CB74-CA2-行位槽上色.step")


@pytest.mark.skipif(not STEP.is_file(), reason="本机没有 CB74 原始 STEP")
def test_corner_branch_stops_without_losing_step():
    params = load_params()
    model = PreparedModels(disk_cache=True).get(str(STEP), params)
    result = _grow(model, 32, params, {})
    assert {4765, 3613, 2142, 5308, 1874, 28, 1903} <= set(result.faces())
    assert not {1862, 4584, 2260, 2022, 5517}.intersection(result.faces())
    assert result.ctx["profile_rejections"][1862]["support"] == [1874]
    assert result.reason[3613] == "SLIDE_CHAMFER_BRIDGE"
    attrs = measure(model, "行位槽", result, result.faces(), params)
    assert attrs["swept_profile_faces"] == [1172]
    assert attrs["sweep_end_faces"] == [44, 1778]
    assert set(attrs["slide_body_faces"]) == {
        28, 32, 44, 267, 767, 1002, 1172, 1778, 1874, 2142, 2255, 2513,
        4476, 4765, 4784, 4891, 5308, 5592, 5924,
    }
    for seed in (1874, 2142, 3613, 1903, 1172, 44, 1778):
        assert _grow(model, seed, params, {}).faces() == result.faces()
    blocked = _grow(model, 32, params, {3613: "孔"})
    assert not {3613, 2142}.intersection(blocked.faces())
    blocked = _grow(model, 32, params, {44: "孔"})
    assert 1172 in blocked.faces()
    assert not {44, 1778}.intersection(blocked.faces())
    blocked = _grow(model, 32, params, {1172: "孔"})
    assert not {1172, 44, 1778}.intersection(blocked.faces())
