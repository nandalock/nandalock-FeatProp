"""用真实手工上色对照表核对分片流道，颜色不传入识别算法。"""
import csv
from pathlib import Path

import pytest

from semiface import load_params
from semiface.model_cache import PreparedModels
from semiface.runner_fragments import channels
from semiface.seed_search import find_runner_seeds, find_runner_start
from semiface.session import Session


@pytest.mark.parametrize("part,click,minimum,errors", [
    ("CB82-CA2", 783, 172, 0), ("CC08-CO1", 1945, 1196, 1),
])
def test_several_sides_and_split_floor(part, click, minimum, errors):
    folder = Path(__file__).resolve().parents[4] / "模具" / ("塑胶模具-" + part)
    step = folder / (folder.name + "-全部上色.step")
    if not step.is_file() or not step.with_suffix(".csv").is_file():
        pytest.skip("本机没有对应的 STEP 与人工归属表")
    p = load_params()
    m = PreparedModels(disk_cache=True, max_disk=12).get(str(step), p)
    with step.with_suffix(".csv").open(encoding="utf-8-sig") as fh:
        expected = {int(r[1]) for r in list(csv.reader(fh))[1:] if "流道" in r[-1].split("、")}
    gold = {i for i, f in m.faces.items() if f.step_face_id in expected}
    s = Session(m, p)
    start = find_runner_start(m, p)
    found = find_runner_seeds(m, start, p)
    out = s.expand_global_runners(start, [start] + [i["face"] for i in found["candidates"]])
    got = set(out["paint_faces"])
    assert len(got & gold) >= minimum and len(got - gold) <= errors
    assert not out["errors"] and s.confirm_global_runners()["status"] == "saved"
    assert set(s.export()["layers"]["流道"]["faces"]) == got
    s = Session(m, p)
    group = next(c for c in channels(m, p, {}) if click in c.faces)
    for seed in [click, min(group.faces, key=lambda i: m.faces[i].area)]:
        assert set(s.grow(seed, "流道")["faces"]) == group.faces
        s.discard()
    assert not any(click in c.faces for c in channels(m, p, {click: "胶位面"}))
    assert group in channels(m, p, {})
