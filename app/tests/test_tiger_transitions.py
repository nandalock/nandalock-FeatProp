"""用已标注模型检查虎口过渡面。识别过程不读取面色。"""
from pathlib import Path

import pytest

from semiface import load_params
from semiface.model_cache import PreparedModels
from semiface.session import Session


STEP = (Path(__file__).resolve().parents[4] / "模具" / "塑胶模具-CB78-CA1"
        / "塑胶模具-CB78-CA1-全部上色.step")
pytestmark = pytest.mark.skipif(not STEP.is_file(), reason="本机没有 CB78")


@pytest.fixture(scope="module")
def model():
    p = load_params()
    return PreparedModels(disk_cache=True).get(str(STEP), p), p


def test_single_transition_highlight_and_manual_removal(model):
    s = Session(*model)
    preview = s.grow(122, "虎口")
    assert {426, 513, 1443, 725, 1753} <= set(preview["passed_faces"])
    assert set(preview["paint_faces"]) == set(preview["faces"]) | set(preview["passed_faces"])
    assert not {517, 2194}.intersection(preview["paint_faces"])
    edited = s.edit(remove=[426])
    assert 426 not in edited["paint_faces"] and 426 not in edited["attributes"]["transition_faces"]
    assert edited["faces"] == preview["faces"]
    rec = s.confirm()["record"]
    assert 426 not in rec["chamfer_face_ids"]
    assert {206, 513, 1443} <= set(rec["chamfer_face_ids"])
    assert 426 not in s.export()["layers"]["倒角"]["faces"]


def test_queue_separates_bevels_from_walls_and_keeps_insert_seats(model):
    s = Session(*model)
    s.expand_global_inserts(1953, [1953, 2364], manual_seeds=[1953])
    s.confirm_global_inserts()
    preview = s.expand_global_tigers(122, [122, 478])
    body = {122, 429, 1181, 2324, 478, 49, 260, 709}
    bevels = {20, 206, 426, 513, 630, 725, 1443, 1579, 1753, 1771, 2003, 2213, 2556,
              97, 839, 922, 1013, 1062, 1123, 1372, 1435, 1463, 1465, 1773, 1818, 2234}
    assert set(preview["paint_faces"]) == body | bevels
    assert len(preview["passed_faces"]) == 20
    assert 922 not in s.edit_global("tigers", remove=[922])["paint_faces"]
    assert s.edit_global("tigers", add=[922])["paint_faces"] == preview["paint_faces"]
    records = s.confirm_global_tigers()["records"]
    assert {i for r in records for i in r["chamfer_face_ids"]} == bevels
    assert {i for r in records for i in r["layer_face_ids"]} == body
    layers = s.export()["layers"]
    assert set(layers["虎口"]["faces"]) == body
    assert bevels.issubset(layers["倒角"]["faces"])
    assert bevels.isdisjoint(layers["垂直面"]["faces"])
    assert {1638, 299}.issubset(layers["镶件位"]["faces"])
