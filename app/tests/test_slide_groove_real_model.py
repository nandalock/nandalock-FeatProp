"""CC54 行位槽回归：三处槽的精确面集、种子不变性、全局相似搜索与批量确认。"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from semiface import load_params, slide_search
from semiface.features import make_rule
from semiface.grow import grow
from semiface.measure import measure
from semiface.model_cache import PreparedModels
from semiface.session import Session
from semiface.slide_search import find_slide_seeds, find_slide_start

STEP = Path(r"D:\jk\Code\work\dekangkeji\gu\CC54-CO1上色.step")
pytestmark = pytest.mark.skipif(not STEP.exists(), reason="CC54 STEP 不在本机")

GOLD = {
    781: [781, 1020, 1252, 1430, 1820, 2448, 2552, 2705, 2921, 2970, 3270, 3285, 3874, 4437],
    169: [169, 382, 888, 1742, 1870, 2055, 2341, 2389, 2426, 2548, 2564, 2786, 3036, 3287, 4194, 4203],
    4773: [125, 852, 995, 1281, 1684, 1734, 1751, 1875, 2264, 3007, 3905, 4019, 4195, 4773],
}
# 槽底、下侧壁、上侧壁、台阶、端壁、孔口锥面、圆角/转角面
SEEDS = {
    781: [781, 3874, 2705, 2921, 1252, 2552, 1820],
    169: [169, 1870, 2341, 888, 3036, 2389, 4194],
    4773: [4773, 852, 1751, 1734, 995, 1875, 4019],
}


@pytest.fixture(scope="module")
def model():
    params = load_params()
    return PreparedModels(disk_cache=True).get(str(STEP), params), params


def _grow(m, params, seed):
    rule = make_rule("行位槽", params)
    start, ctx = rule.normalize(m, seed, SimpleNamespace(labels={}))
    result = grow(m, rule, start, ctx, {}, rule.passable)
    attrs = measure(m, "行位槽", result, result.faces(), params)
    return set(result.faces()), ctx["slide_frame"], attrs


@pytest.mark.parametrize("reference", [781, 169, 4773])
def test_exact_gold_faces_and_seed_invariance(model, reference):
    m, params = model
    gold = set(GOLD[reference])
    for seed in SEEDS[reference]:
        faces, frame, attrs = _grow(m, params, seed)
        assert faces == gold, f"seed {seed} 应收敛到参照槽 {reference}"
        assert np.dot(frame.D, np.array([0.0, -1.0, 0.0])) > 0.999
        assert frame.mode == "lateral"
        assert attrs["width"] == pytest.approx(47.0, abs=0.1)
        assert 26.0 <= attrs["depth"] <= 28.0
        assert attrs["step_heights"] == pytest.approx([11.0], abs=0.1)
        assert attrs["section_consistent"] is True
        assert attrs["sliding_space_ok"] is True
        assert attrs["axis_source"] == "inner_end_wall"
        assert attrs["wall_count"] >= 2


def test_three_slots_are_disjoint_and_total_44(model):
    m, params = model
    sets = {seed: _grow(m, params, seed)[0] for seed in (781, 169, 4773)}
    assert sets[781].isdisjoint(sets[169])
    assert sets[781].isdisjoint(sets[4773])
    assert sets[169].isdisjoint(sets[4773])
    assert sum(len(v) for v in sets.values()) == 44


def test_global_similar_search_finds_other_two_slots(model):
    m, params = model
    found = find_slide_seeds(m, 169, params, {})
    assert found["reference"]["faces"] == GOLD[169]
    by_seed = {item["face"]: item for item in found["candidates"]}
    assert set(by_seed) == {781, 4773}
    assert set(by_seed[781]["faces"]) == set(GOLD[781])
    assert set(by_seed[4773]["faces"]) == set(GOLD[4773])
    assert all(item["score"] >= 80 and item["confidence"] == "high"
               for item in found["candidates"])
    assert found["counts"]["high"] == 2
    union = set(found["reference"]["faces"])
    for item in found["candidates"]:
        assert union.isdisjoint(item["faces"])
        union.update(item["faces"])
    assert len(union) == 44


@pytest.mark.parametrize("seed", [781, 169, 4773, None, 1870])
def test_floor_search_does_not_regrow_steps(model, monkeypatch, seed):
    m, params = model
    calls = []
    original = slide_search._grow

    def counted(model, fid, *args):
        calls.append(fid)
        return original(model, fid, *args)

    monkeypatch.setattr(slide_search, "_grow", counted)
    found = find_slide_seeds(m, seed, params, {})
    groups = [found["reference"], *found["candidates"]]
    assert len(groups) == 3
    assert {tuple(group["faces"]) for group in groups} == {tuple(g) for g in GOLD.values()}
    assert found["counts"]["high"] == 2
    # 比较几何求解次数，避免依赖机器速度。手工点侧壁时仍然只需解三个槽。
    assert len(calls) == 3 and len(set(calls)) == 3
    assert set(calls[1:]) <= GOLD.keys()


def test_auto_start_is_a_real_slide(model):
    m, params = model
    seed = find_slide_start(m, params, {})
    assert seed in {781, 169, 4773}
    found = find_slide_seeds(m, seed, params, {})
    assert len(found["candidates"]) == 2


def test_global_queue_confirm_writes_44_faces(model):
    m, params = model
    s = Session(m, params, "test")
    queue = s.expand_global_slides(169, [781, 4773], manual=True)
    assert queue["group_count"] == 3
    assert len(queue["faces"]) == 44
    assert all(not group["gate_errors"] for group in queue["groups"])
    assert all(group["attributes"]["section_consistent"] is True
               for group in queue["groups"])
    saved = s.confirm_global_slides()
    assert saved["status"] == "saved"
    assert len(saved["records"]) == 3
    assert len(s.labels) == 44
    assert all(s.labels[f] == "行位槽" for f in queue["faces"])


def test_manual_seed_and_result_edit_bypass_gate(model):
    m, params = model
    s = Session(m, params, "test")
    draft = s.grow(169, "行位槽", manual=True)
    assert draft["gate_errors"] == []
    extra = 2102  # 中槽槽口外侧的倒角面
    edited = s.edit(add=[extra])
    assert extra in edited["faces"]
    assert edited["gate_errors"] == []
    restored = s.edit(remove=[extra])
    assert extra not in restored["faces"]
    assert s.confirm()["status"] == "saved"


def test_queue_edit_add_and_remove_keeps_manual_bypass(model):
    m, params = model
    s = Session(m, params, "test")
    s.expand_global_slides(169, [781, 4773], manual=True)
    added = s.edit_global("slides", add=[2102])
    assert 2102 in added["faces"]
    assert all(not group["gate_errors"] for group in added["groups"])
    restored = s.edit_global("slides", remove=[2102])
    assert 2102 not in restored["faces"]
    assert s.confirm_global_slides()["status"] == "saved"
