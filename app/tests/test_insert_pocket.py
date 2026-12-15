"""用 CB74 上独立标注的 STEP 样式校对，不向识别规则传递颜色。"""
from pathlib import Path
import re

import pytest

from semiface import load_params
from semiface.insert_pocket import find_insert_seeds, competes_with_tiger
from semiface.model_cache import PreparedModels
from semiface.session import Session


STEP = (Path(__file__).resolve().parents[4] / "模具" / "塑胶模具-CB74-CA2"
        / "塑胶模具-CB74-CA2-镶件位上色.step")


@pytest.mark.skipif(not STEP.is_file(), reason="本机没有 CB74 镶件位标注 STEP")
def test_insert_seats_and_fixings():
    params = load_params()
    model = PreparedModels(disk_cache=True).get(str(STEP), params)
    with STEP.open("rb") as fh:
        green = {int(m[1]) for line in fh
                 if (m := re.search(rb"STYLED_ITEM\('',\(#1442717\),#(\d+)\)", line))}
    expected = {i for i, face in model.faces.items() if face.step_face_id in green}
    assert len(expected) == 156
    session = Session(model, params)
    found = find_insert_seeds(model, None, params)
    seeds = [c["face"] for c in [found["reference"], *found["candidates"]]]
    assert set(seeds) == {4173, 2040, 2544, 836, 954, 5197}
    assert competes_with_tiger(model, 954, params, {})
    assert not competes_with_tiger(model, 32, params, {})
    manual = session.grow(4173, "镶件位")
    assert len(manual["faces"]) == 35 and not manual["gate_errors"]
    session.discard()
    first = session.expand_global_inserts(4173, [4173])
    assert first["group_count"] == 1
    assert {1435, 1770, 2991, 5401} <= set(first["faces"])
    assert not {4288, 2268, 2584}.intersection(first["faces"])
    trimmed = session.edit_global("inserts", remove=[1435])
    assert 1435 not in trimmed["groups"][0]["attributes"]["wall_faces"]
    session.discard_global_inserts()
    batch = session.expand_global_inserts(4173, seeds)
    assert set(batch["faces"]) == expected
    assert not batch["errors"]
    assert session.confirm_global_inserts()["status"] == "saved"
    layers = {k: v["faces"] for k, v in session.export()["layers"].items()}
    assert set(layers["孔"]) == {5193, 1917, 49, 202, 5689, 2268, 2584}
    assert set(layers["镶件位"]) == expected - set(layers["倒角"])
    assert {1471, 4540} <= set(layers["倒角"])
