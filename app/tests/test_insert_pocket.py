"""用 CB74 上独立标注的 STEP 样式校对，不向识别规则传递颜色。"""
import csv
from pathlib import Path
import re

import pytest

from semiface import load_params
from semiface.insert_pocket import find_insert_seeds, competes_with_tiger, SeatSearch, describe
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
    # 镶件位内部配合/让位过渡保留在镶件位层，不再直接拆到倒角层。
    assert {1471, 4540} <= set(layers["镶件位"])
    assert not ({1471, 4540} & set(layers["倒角"]))
    insert_recs = [r for r in session.records.values() if r["feature_type"] == "镶件位"]
    assert insert_recs
    assert {1471, 4540} <= set(insert_recs[0]["chamfer_candidate_face_ids"])
    assert not ({1471, 4540} & set(insert_recs[0]["chamfer_face_ids"]))
    assert set(layers["镶件位"]) == expected - set(layers["倒角"])


CORNER_STEP = STEP.parents[1] / "塑胶模具-CB78-CA1" / "塑胶模具-CB78-CA1-全部上色.step"
OPEN_STEP = STEP.parents[1] / "塑胶模具-CB82-CA2" / "塑胶模具-CB82-CA2-全部上色.step"


@pytest.mark.skipif(not OPEN_STEP.is_file(), reason="本机没有 CB82 开口模型")
def test_horizontal_openings_are_evidence_without_inventing_hole_faces():
    p = load_params()
    m = PreparedModels(disk_cache=True).get(str(OPEN_STEP), p)
    found = find_insert_seeds(m, 359, p)
    items = [found["reference"], *found["candidates"]]
    assert {x["face"] for x in items} == {359, 372, 414, 870}
    for item in items:
        a = item["feature"]
        assert a["confidence"] == "high" and a["floor_fixing_count"] == 1
        opening, = a["opening_evidence"]
        assert opening["kind"] == ("bare" if item["face"] in {414, 870} else "chamfer")
        assert opening["diameter"] == pytest.approx(12, abs=.01)
        assert not a["fixing_faces"] and not a["fixing_groups"]
    review = next(x for x in found["pending"] if x["face"] == 396)
    assert not review["feature"]["opening_evidence"]
    s = Session(m, p)
    batch = s.expand_global_inserts(359, [x["face"] for x in items])
    assert not batch["errors"] and len(batch["faces"]) == 129
    assert {g["start_seed"]: len(g["faces"]) for g in batch["groups"]} == {
        359: 21, 372: 29, 414: 44, 870: 35}
    # 仅在验收时读取人工归属，比较四个底面各自的完整连通区域。
    source = OPEN_STEP.with_suffix(".csv")
    if source.is_file():
        with source.open(encoding="utf-8-sig", newline="") as fh:
            ids = {int(row[1]) for row in csv.reader(fh) if row[1].isdigit()
                   and "镶件位" in row[-1].split("、")}
        marked = {i for i, face in m.faces.items() if face.step_face_id in ids}
        for group in batch["groups"]:
            expected = {group["start_seed"]}
            queue = list(expected)
            for i in queue:
                added = marked.intersection(m.neighbors(i)) - expected
                queue.extend(added)
                expected.update(added)
            assert set(group["faces"]) == expected
    assert {942, 792, 505, 639, 238, 384, 479} <= set(batch["paint_faces"])
    assert not {688, 468, 952}.intersection(batch["paint_faces"])
    assert 942 not in SeatSearch(m, p, {942: "胶位面"}).build(359)["insert_plan"]
    # 两条相切路径都被已标注功能面截断时，不能跳过去收入后面的面。
    stopped = SeatSearch(m, p, {149: "分型面", 316: "胶位面"}).build(414)["insert_plan"]
    assert not {149, 316, 505}.intersection(stopped)
    assert not {296, 368, 329, 805}.intersection(batch["paint_faces"])
    assert s.confirm_global_inserts()["status"] == "saved"
    assert set(s.export()["layers"]["镶件位"]["faces"]) == set(batch["paint_faces"])
    assert not any(r["feature_type"] == "孔" for r in s.records.values())
    search = SeatSearch(m, p, {})
    ctx = search.build(490)
    a = describe(m, ctx, ctx["insert_plan"], p)
    assert a["fixing_groups"]["401"] == [401, 642]
    assert a["seat_type"] == "单侧开放式" and a["seat_supported"]
    assert a["confidence"] == "high" and a["insert_score"] >= p["features"]["镶件位"]["auto_score"]
    assert a["seal_count"] == 2 and len(a["seal_faces"]) == 10
    assert {round(g["width"], 2) for g in a["seal_grooves"]} == {3.2}
    assert {round(g["depth"], 2) for g in a["seal_grooves"]} == {1.8}
    assert {round(g["hole_diameter"], 1) for g in a["seal_grooves"]} == {8.0}
    assert not any(e["kind"] == "step" for e in a["opening_evidence"])
    assert not {254, 323, 563, 689}.intersection(a["fixing_faces"])
    assert not {401, 642}.intersection(ctx["insert_plan"])
    assert a["support_wall_count"] >= p["features"]["镶件位"]["side_support"]["min_effective_walls"]
    assert a["support_direction_dispersion"] >= p["features"]["镶件位"]["side_support"]["min_direction_dispersion"]
    assert a["insertion_feasible"] and a["insertion_score"] == 1.0
    auto = find_insert_seeds(m, None, p)
    assert 490 in {x["face"] for x in [auto["reference"], *auto["candidates"]]}
    assert not SeatSearch(m, p, {296: "分型面"}).has_fixing(359)


@pytest.mark.skipif(not CORNER_STEP.is_file(), reason="本机没有 CB78 转角安装位模型")
def test_corner_floor_reference_and_mixed_queue():
    params = load_params()
    m = PreparedModels(disk_cache=True).get(str(CORNER_STEP), params)
    found = find_insert_seeds(m, 1953, params)
    assert [v["face"] for v in found["candidates"]] == [2364]
    assert found["reference"]["feature"]["seat_type"] == "转角开放式"
    s = Session(m, params)
    result = s.expand_global_inserts(1953, [1953, 2364], manual_seeds=[1953])
    assert [g["manual"] for g in result["groups"]] == [True, False]
    assert len(result["faces"]) == 14 and {1638, 299} <= set(result["faces"])
    assert not {468, 2542, 336, 1894}.intersection(result["faces"])
    edited = s.edit_global("inserts", remove=[1638])
    assert [g["manual"] for g in edited["groups"]] == [True, False]
    assert edited["groups"][0]["gate_warnings"]
    s.discard_global_inserts()
    s.expand_global_inserts(1953, [1953, 2364], manual_seeds=[])
    assert s.confirm_global_inserts()["status"] == "saved"
    assert set(s.export()["layers"]["孔"]["faces"]) == {58, 644, 1213, 1380}


@pytest.mark.skipif(not CORNER_STEP.is_file(), reason="本机没有 CB78 斜底安装位模型")
def test_tilted_reference_manual_add_and_split_holes():
    p = load_params()
    m = PreparedModels(disk_cache=True).get(str(CORNER_STEP), p)
    auto = find_insert_seeds(m, None, p)
    assert {g["face"] for g in [auto["reference"], *auto["candidates"]]} == {1953, 2364}
    found = find_insert_seeds(m, 48, p)
    assert [g["face"] for g in found["candidates"]] == [327]
    expected = {48: {48, 22, 63, 565, 603, 1273, 1706, 1978, 2064},
                327: {327, 656, 714, 948, 1026, 1288, 1658, 1843, 2484}}
    s = Session(m, p)
    batch = s.expand_global_inserts(1953, [1953, 2364, 48, 327], manual_seeds=[48, 327])
    assert not batch["errors"] and len(batch["faces"]) == 32
    groups = {g["start_seed"]: g for g in batch["groups"]}
    for seed, body in expected.items():
        group = groups[seed]
        a = group["attributes"]
        assert set(group["faces"]) == body and group["manual"]
        assert not {348, 500, 1409, 1439, 2088, 2141, 755, 1336}.intersection(group["faces"])
        assert a["inclination_deg"] == 20 and a["boundary_coverage"] == 1.
        assert len(a["floor_fixing_faces"]) == len(a["fixing_groups"]) == 4
        assert sorted(a["fixing_diameters"][:4]) == [16., 16., 24., 24.]
    edited = s.edit_global("inserts", remove=[22])
    a = next(g["attributes"] for g in edited["groups"] if g["start_seed"] == 48)
    assert 22 not in a["wall_faces"] and a["inclination_deg"] == 20
    s.discard_global_inserts()
    preview = s.expand_global_inserts(48, manual_seeds=[48])
    assert len(preview["faces"]) == 18 and not preview["errors"]
    assert s.confirm_global_inserts()["status"] == "saved"
    holes = [set(r["face_ids"]) for r in s.records.values() if r["feature_type"] == "孔"]
    assert {529, 613, 898, 1816} in holes
    assert set(preview["faces"]).isdisjoint(set().union(*holes))
