"""镶件位的手选、全模找种、扩散和人工调整共用同一座的边界。"""
import csv
from pathlib import Path

import pytest

from semiface import load_params
from semiface.insert_geometry import _outside_branches
from semiface.insert_pocket import SeatSearch, find_insert_seeds
from semiface.model_cache import PreparedModels
from semiface.session import Session


def test_outside_branch_requires_external_contact_and_no_anchor():
    graph = {1: {2}, 2: {1, 3, 4, 5}, 3: {2, 6}, 4: {2}, 5: {2, 6}, 6: {3, 5}}
    group = {1, 2, 3, 4, 5}
    assert _outside_branches(graph, group, {1, 5}, {6}) == {3}
    assert _outside_branches(graph, group, {1, 5}, set()) == set()
    graph[3].add(1)
    graph[1].add(3)
    assert _outside_branches(graph, group, {1, 5}, {6}) == set()


def _sample(name):
    directory = Path(__file__).resolve().parents[4] / "模具" / ("塑胶模具-" + name)
    step = directory / f"塑胶模具-{name}-全部上色.step"
    if not step.is_file() or not step.with_suffix(".csv").is_file():
        pytest.skip(f"本机没有 {name} 全部上色样本")
    params = load_params()
    m = PreparedModels(disk_cache=True).get(str(step), params)
    with step.with_suffix(".csv").open(encoding="utf-8-sig") as fp:
        marked = {int(row["STEP面实体号"]) for row in csv.DictReader(fp)
                  if "镶件位" in row["全部人工归属"].split("、")}
    return Session(m, params), {i for i, f in m.faces.items() if f.step_face_id in marked}


def _expand(s, groups):
    ids = [g["start_seed"] for g in groups]
    manual = [g["start_seed"] for g in groups if g["source"] != "high"]
    expected = {i for g in groups for i in g["faces"]}
    result = s.expand_global_inserts(ids[0], ids, manual_seeds=manual, expected_faces=expected)
    assert not result["errors"]
    assert {g["start_seed"]: g["faces"] for g in result["groups"]} == {
        g["start_seed"]: g["faces"] for g in groups}
    return result


def test_same_boundary_in_search_preview_edit_and_confirm():
    s, target = _sample("CC08-CO1")
    found = find_insert_seeds(s.m, None, s.params)
    default = [g for g in found["groups"] if g["checked"]]
    assert [g["start_seed"] for g in default] == [1393, 3264]
    assert all(g["checked"] == (g["source"] == "high") for g in found["groups"])
    assert found["group_count"] == 21 and len(target) == 816
    assert found["counts"]["review"] == len(found["pending"]) == 19
    assert set(found["faces"]) == target and sum(len(g["faces"]) for g in found["groups"]) == 816
    assert s.global_insert is None and not s.records
    pair = next(g for g in found["groups"] if 2763 in g["seed_faces"])
    assert pair["seed_faces"] == [944, 2763] and len(pair["faces"]) == 31
    with pytest.raises(ValueError, match="归属已变化"):
        s.expand_global_inserts(2763, [2763], manual_seeds=[2763], expected_faces=[])
    assert s.global_insert is None
    automatic = s.expand_global_inserts(2763, [2763], manual_seeds=[])
    assert automatic["groups"][0]["gate_errors"]
    s.discard_global_inserts()
    preview = _expand(s, [pair])
    assert preview["groups"][0]["manual"] and not s.labels
    assert preview["groups"][0]["attributes"]["confidence"] == "review"
    edited = s.edit_global("inserts", remove=[944])
    assert 944 not in edited["faces"]
    assert edited["groups"][0]["attributes"]["floor_faces"] == [2763]
    assert edited["groups"][0]["gate_warnings"]
    s.discard_global_inserts()
    assert not s.labels
    original = _expand(s, default)
    assert len(original["faces"]) == 90
    assert all(not g["manual"] for g in original["groups"])
    assert s.confirm_global_inserts()["status"] == "saved"
    before = dict(s.labels)
    extra = find_insert_seeds(s.m, None, s.params, s.labels)
    assert set(extra["faces"]) == target - before.keys()
    assert not any(g["checked"] for g in extra["groups"])
    assert extra["reference"] is None
    preview = _expand(s, extra["groups"])
    assert not set(preview["faces"]) & before.keys()
    assert s.confirm_global_inserts()["status"] == "saved"
    assert {i for i, kind in s.labels.items() if kind == "镶件位"} == target
    assert all(s.labels[i] == "孔" for i in s.labels.keys() - target)
    assert all(s.labels[i] == kind for i, kind in before.items())


def test_partial_seats_only_offer_the_unconfirmed_remainder():
    s, target = _sample("CC08-CO1")
    search = SeatSearch(s.m, s.params, {})
    previous = set(search.build(1393)["insert_plan"]) | set(search.build(3264)["insert_plan"])
    assert len(previous) == 45
    s.labels.update(dict.fromkeys(previous, "镶件位"))
    found = find_insert_seeds(s.m, None, s.params, s.labels)
    assert set(found["faces"]) == target - previous
    assert not any(g["checked"] for g in found["groups"])
    assert {i for g in found["groups"] for i in g["confirmed_faces"]} == previous
    assert len(_expand(s, found["groups"])["faces"]) == 771
    assert set(s.labels) == previous


def test_inclined_and_horizontal_floors_share_one_seat_without_raising_confidence():
    s, target = _sample("CC08-CO1")
    found = find_insert_seeds(s.m, 734, s.params)
    checked = [g for g in found["groups"] if g["checked"]]
    assert [(g["start_seed"], g["source"]) for g in checked] == [
        (734, "manual"), (1393, "high"), (3264, "high")]
    assert set(found["faces"]) == target and len(found["groups"]) == 21
    assert checked[0]["seed_faces"] == [734, 1799]
    assert len(_expand(s, checked)["faces"]) == 138
    s.discard_global_inserts()
    for pair, size in [([734, 1799], 48), ([2878, 3420], 46)]:
        expected = next(g["faces"] for g in found["groups"] if pair[0] in g["faces"])
        for seed in pair:
            direct = s.grow(seed, "镶件位", manual=True)
            assert len(direct["faces"]) == size and direct["faces"] == expected
            assert direct["gate_warnings"] and direct["attributes"]["confidence"] != "high"
            s.discard()
        batch = s.expand_global_inserts(pair[0], pair, manual_seeds=pair)
        assert len(batch["groups"]) == 1 and batch["faces"] == expected
        assert batch["groups"][0]["consumed_seeds"] == pair
        s.discard_global_inserts()


@pytest.mark.parametrize("name,weak", [("CB78-CA1", 605), ("CB82-CA2", 874)])
def test_weak_seats_require_review_and_oversize_is_omitted(name, weak):
    s, target = _sample(name)
    found = find_insert_seeds(s.m, None, s.params)
    assert not s.global_insert and not s.labels
    suspect = next(g for g in found["groups"] if g["start_seed"] == weak)
    assert suspect["review_reason"] and not suspect["checked"]
    default = [g for g in found["groups"] if g["checked"]]
    assert set(_expand(s, default)["faces"]) <= target
    if name.startswith("CB78"):
        assert {282, 927} <= {e["seed_face"] for e in found["errors"]}
        assert not {282, 927}.intersection(found["faces"])
    else:
        sealed = next(g for g in default if g["start_seed"] == 490)
        assert len(sealed["faces"]) == 41 and 23 not in sealed["faces"]
        by_reference = find_insert_seeds(s.m, 359, s.params)
        assert {g["start_seed"] for g in by_reference["groups"] if g["checked"]} == {
            359, 372, 414, 490, 870}
