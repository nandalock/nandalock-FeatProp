"""CC54 避空面第四阶段：排气关联二级避空槽（离线真实模型回归）。"""
from pathlib import Path

import pytest

from semiface import load_params
from semiface.model_cache import PreparedModels
from semiface.session import Session


STEP = Path(r"D:\jk\Code\work\dekangkeji\gu\CC54-CO1上色.step")
pytestmark = pytest.mark.skipif(not STEP.exists(), reason="CC54 STEP 不在本机")

REQUIRED = [531, 796, 1834, 1848, 2623, 2674, 3608, 3665,
            3924, 4090, 4462, 4588, 4691, 4746]
PRIMARY = [176, 115, 56, 879, 3380, 1277, 2229]


@pytest.fixture(scope="module")
def model():
    params = load_params()
    return PreparedModels(disk_cache=True).get(str(STEP), params), params


def test_band_search_merges_secondary_vent_and_stops_at_primary(model):
    m, params = model
    s = Session(m, params, "test")
    all_found = s.find_clearance_seeds()
    band = next(c for c in all_found["candidates"] if c["kind"] == "外围退让带")
    found = s.find_clearance_seeds(band["face"])
    vents = [c for c in found["candidates"] if c["kind"] == "排气关联避空"]
    assert vents
    assert all(c.get("vent_evidence") for c in vents)

    out = s.grow_clearances(found["seeds"], include_local_relief=False)
    paint = set(out["paint_faces"])
    assert set(REQUIRED) <= paint
    assert {3781, 2369, 1838, 3460} <= paint
    assert 589 in paint and 497 in paint
    assert not (set(PRIMARY) & paint)

    attrs = out["attributes"]
    assert attrs["vent_seed_faces"]
    assert attrs["primary_vent_candidates"]
    assert attrs["stop_reasons"].get(176) == "PRIMARY_VENT_FLOOR"
    assert attrs["stop_reasons"].get(115) == "PRIMARY_VENT_FLOOR"
    assert attrs["vent_evidence"]
    assert s.clearance_vent_candidates()
    s.discard()


def test_linked_vents_preview_batch_and_layers(model):
    s = Session(*model)
    preview = s.grow_clearances(s.find_clearance_seeds()["seeds"])
    links = preview["followups"]
    assert len(links) == 26 and not s.get_followups()
    mouths = {i for item in links for i in item["vent_faces"]}
    assert len(mouths) == 78 and mouths.isdisjoint(preview["paint_faces"])
    assert {176, 771, 2567, 1964, 2711, 2005} <= mouths
    assert 2306 not in mouths
    check = s.preview_followup(0)
    assert set(check["paint_faces"]) == set(links[0]["vent_faces"])
    assert s.view()["feature_type"] == "避空面" and not s.labels
    assert s.confirm()["status"] == "saved"
    assert len(s.get_followups()) == len(links)
    batch = s.grow_followups_batch("排气口")
    assert not batch["errors"] and len(batch["items"]) == 26
    assert all(not x["conflicts"] and not x["gate_errors"] for x in batch["items"])
    assert s.confirm_batch_all()["count"] == 26
    layers = s.export()["layers"]
    assert set(layers["排气口"]["faces"]) == mouths
    assert mouths.isdisjoint(layers["避空面"]["faces"])


def test_clearance_edits_refresh_vent_candidates(model):
    s = Session(*model)
    start = s.grow(531, "避空面")
    assert {c["seed_face"] for c in start["followups"]} == {176}
    assert not s.edit(remove=[531])["followups"]
    s.edit(add=[531])
    assert s.confirm()["status"] == "saved"
    vent = s.start_followup(0)
    assert set(vent["faces"]) == {176, 56, 879}
    assert s.confirm()["status"] == "saved" and not s.get_followups()


def test_manual_vent_floor_seed_and_split_boundary(model):
    m, params = model
    s = Session(m, params, "test")
    for seed in (531, 2674):
        out = s.grow(seed, "避空面", manual=True)
        paint = set(out["paint_faces"])
        assert seed in paint
        assert not out["gate_errors"]
        assert 176 not in paint and 115 not in paint
        if seed == 531:
            assert {3781, 2369, 1838, 3460} <= paint
            assert out["attributes"]["stop_reasons"].get(176) == "PRIMARY_VENT_FLOOR"
        s.discard()
    split = s.grow_clearances([4691], include_local_relief=False)
    assert {4691, 589, 497, 1119, 4166, 542, 1770} <= set(split["paint_faces"])
    assert not ({4725, 1944, 2814} & set(split["paint_faces"]))
    s.discard()


def test_vent_floor_seed_search_and_manual_removal(model):
    m, params = model
    s = Session(m, params, "test")
    found = s.find_clearance_seeds(531)
    assert found["seeds"] and 531 in found["seeds"]
    assert all(c["kind"] == "排气关联避空" for c in found["candidates"])
    assert len(found["seeds"]) >= 2

    all_found = s.find_clearance_seeds()
    band = next(c for c in all_found["candidates"] if c["kind"] == "外围退让带")
    band_found = s.find_clearance_seeds(band["face"])
    vent = next(c for c in band_found["candidates"] if c["kind"] == "排气关联避空")
    vent_face = int(vent["face"])
    members = [int(x) for x in (vent.get("reliable_seeds") or [vent_face])]
    seeds = [int(x) for x in band_found["seeds"] if int(x) != vent_face]

    first = s.grow_clearances(seeds, removed_seeds=members,
                              include_local_relief=False)
    assert vent_face not in first["paint_faces"]
    assert set(members) & set(first["attributes"]["removed_seed_faces"])
    s.discard()

    again = s.grow_clearances(seeds, include_local_relief=False)
    assert vent_face not in again["paint_faces"]
    s.discard()

    readd = s.grow_clearances([vent_face], include_local_relief=False)
    assert vent_face in readd["paint_faces"]
    assert not (set(members) & set(readd["attributes"]["removed_seed_faces"]))
    s.discard()


def test_local_relief_checkbox_does_not_gate_stage_four(model):
    m, params = model
    s = Session(m, params, "test")
    all_found = s.find_clearance_seeds()
    vents = [c for c in all_found["candidates"] if c["kind"] == "排气关联避空"]
    vent = next(c for c in vents
                if c["vent_evidence"].get("parent_region_seeds"))
    parent = int(vent["vent_evidence"]["parent_region_seeds"][0])
    out = s.grow_clearances([parent], include_local_relief=False)
    assert int(vent["face"]) in out["paint_faces"]
    assert out["attributes"]["include_local_relief"] is False
    s.discard()


def test_tangent_transition_does_not_pull_in_parting_fillets(model):
    m, params = model
    s = Session(m, params, "test", text_groups=[], slope={})
    s.expand_global_slides(781, [4773, 169], manual=True)
    assert s.confirm_global_slides()["status"] == "saved"
    out = s.grow(3090, "避空面")
    paint = set(out["paint_faces"])
    blocked = {1598, 3318, 3614, 4684}
    assert not (blocked & paint)
    rejections = out["attributes"].get("tangent_transition_rejections") or {}
    assert blocked <= {int(k) for k in rejections}
    assert all(rejections[str(f)]["reason_code"] == "TANGENT_SHORT_EDGE_BRIDGE"
               for f in blocked)
    assert all(out["attributes"].get("stop_reasons", {}).get(f) ==
               "TANGENT_SHORT_EDGE_BRIDGE" for f in blocked)
    s.discard()
