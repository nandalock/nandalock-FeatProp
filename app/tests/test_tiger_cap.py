"""组合种子按共边分组，CC08 以外部人工色卡作为独立对照。"""
import csv
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from semiface import load_params
from semiface.session import Session
from semiface.tiger_cap import connected_seeds
from semiface.tiger_search import find_tiger_seeds


def test_groups_only_cross_selected_edges():
    model = SimpleNamespace(faces={0, 1, 2, 3}, neighbors={0: [1], 1: [0, 2], 2: [1], 3: []}.__getitem__)
    assert connected_seeds(model, [2, 0, 2]) == [[2], [0]]
    assert connected_seeds(model, [2, 0, 1, 3]) == [[2, 1, 0], [3]]
    assert connected_seeds(model, []) == []
    with pytest.raises(ValueError):
        connected_seeds(model, [0, 4])


@pytest.fixture(scope="module")
def cc08():
    root = Path(__file__).resolve().parents[4] / "模具"
    step = next(root.glob("*CC08*/*全部上色.step"), None)
    if not step or not step.with_suffix(".csv").exists():
        pytest.skip("缺少 CC08 STEP 或人工色卡")
    from semiface.service import PREPARED_MODELS
    params = load_params()
    model, _ = PREPARED_MODELS.get_with_source(str(step), params)
    with step.with_suffix(".csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        next(rows)
        colors = {int(row[1]): row[2] for row in rows}
    return model, params, {i: colors.get(f.step_face_id) for i, f in model.faces.items()}


@pytest.mark.parametrize("picks", [[183], [3316], [3490], [468], [183, 3759, 3490]])
def test_cc08_tigers(cc08, picks):
    model, params, colors = cc08
    s = Session(model, params, "test")
    found = find_tiger_seeds(model, picks[0], params, seed_faces=picks)
    assert len(found["selected_groups"]) == (2 if len(picks) > 1 else 1)
    assert [len(g) for g in found["seed_groups"]] == [3] * 4
    queue = [i for group in found["seed_groups"] for i in group]
    result = s.expand_global_tigers(picks[0], queue)
    assert result["group_count"] == 4 and not result["errors"]
    assert all(len(g["faces"]) == 8 and not g["gate_errors"] for g in result["groups"])
    assert set(result["faces"]) == {i for i, name in colors.items() if name == "虎口"}
    assert len(result["passed_faces"]) == 28
    assert all(colors[i] == "倒角" for i in result["passed_faces"])
    single = Session(model, params, "test").grow(picks[0], "虎口", True)
    group = next(g for g in result["groups"] if picks[0] in g["faces"])
    assert set(single["paint_faces"]) == set(group["paint_faces"])


def test_cc08_queue_removal(cc08):
    m, params, _ = cc08
    result = Session(m, params, "test").expand_global_tigers(183, [183, 3759], True, [3316])
    assert not result["errors"] and {183, 3759}.issubset(result["faces"])
    assert 3316 not in result["paint_faces"]


def test_cc08_reversed(cc08):
    from semiface.geometry import (_auto_orient, gp_Trsf, gp_Ax1, gp_Pnt, gp_Dir,
                                   BRepBuilderAPI_Transform)
    m, params, _ = cc08
    assert not m.orientation["flipped"]
    rotation = gp_Trsf()
    rotation.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)), math.pi)
    reversed_shape = BRepBuilderAPI_Transform(m.shape, rotation, True).Shape()
    _, info = _auto_orient(reversed_shape, params)
    assert info["flipped"]
