"""Regression checks for tiger seed scoring on the CX-004-A1C1 model."""
from pathlib import Path

import pytest

from semiface import load_params
from semiface.model_cache import PreparedModels
from semiface.session import Session
from semiface.tiger_search import find_tiger_seeds

STEP = Path(r"D:\jk\Code\work\dekangkeji\模具\工艺库\分模图\流道\CX-004-A1C1.step")
pytestmark = pytest.mark.skipif(not STEP.exists(), reason="CX-004-A1C1 STEP 不在本机")


@pytest.fixture(scope="module")
def model():
    params = load_params()
    return PreparedModels(disk_cache=True).get(str(STEP), params), params


def test_tiger_scoring_finds_four_corners(model):
    m, params = model
    result = find_tiger_seeds(m, 1540, params, {}, None)
    high = {item["face"] for item in result["candidates"]}
    review = {item["face"] for item in result["pending"]}
    assert {869, 1324, 1165} <= high
    assert 1130 not in high and 1130 not in review

    reference = result["reference"]["feature"]
    assert reference["height"] == pytest.approx(5.34, abs=0.05)
    assert reference["base_z"] == pytest.approx(-6.3, abs=0.05)

    hole = next(item for item in result["candidates"] if item["face"] == 1165)
    assert hole["has_hole"] is True
    assert hole["score"] >= 80
    assert "底面存在孔" in hole["reasons"]


def test_tiger_height_and_queue(model):
    m, params = model
    draft = Session(m, params, "test").grow(1540, "虎口", True)
    assert draft["attributes"]["height"] == pytest.approx(5.34, abs=0.05)
    assert draft["attributes"]["height_source"] in ("base_plane", "wall_range")

    queue = Session(m, params, "test").expand_global_tigers(
        1540, [869, 1324, 1165], True)
    assert queue["group_count"] == 4
    assert len(queue["faces"]) == 24
    assert all(not group["gate_errors"] for group in queue["groups"])
