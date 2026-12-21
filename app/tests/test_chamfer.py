"""倒角面半自动识别与加工归层的合成回归测试。"""
from __future__ import annotations

import math

import numpy as np
import pytest
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.TopAbs import TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Pnt

from semiface import load_params
from semiface.chamfer import ChamferGeometry, feature_chamfer_split
from semiface.geometry import build_model
from semiface.session import Session


def test_exposure_index_ignores_support_and_checks_3d_distance():
    from types import SimpleNamespace
    from semiface.chamfer import _blocked_rays

    tri = np.array([[[0., 0., 1.], [1., 0., 1.], [0., 1., 1.]]])
    face = SimpleNamespace(id=42, tris=np.repeat(tri, 17, axis=0),
                           bbox_min=tri.min(axis=(0, 1)), bbox_max=tri.max(axis=(0, 1)))
    model = SimpleNamespace(faces={42: face})
    samples = np.tile([.2, .2, 0.], (132, 1))
    normals = np.tile([0., 0., 1.], (132, 1))
    distances = np.full(len(samples), 2.)
    distances[1] = .5
    normals[2, 2] = -1
    samples[3, :2] = .8
    exclude = [{42} if i == 128 else set() for i in range(len(samples))]
    blocked = _blocked_rays(model, samples, normals, distances, .001, exclude)
    assert np.flatnonzero(~blocked).tolist() == [1, 2, 3, 128]


def test_chamfer_context_is_bound_to_step_and_does_not_claim_labels(chamfer_model, params, tmp_path):
    import hashlib
    import json
    from semiface.chamfer import load_chamfer_context

    from dataclasses import replace
    source, _ = chamfer_model
    model = replace(source, faces={i: replace(f) for i, f in source.faces.items()})
    step = tmp_path / "sample.step"
    step.write_bytes(b"geometry")
    model.path = str(step)
    assert not load_chamfer_context(model)
    fid = next(iter(model.faces))
    model.faces[fid].step_face_id = 4701
    cfg = {"format": "FeatProp.chamfer.context.v1",
           "sha256": hashlib.sha256(step.read_bytes()).hexdigest(),
           "labels": {"分型面": [4701]}}
    context = step.with_suffix(".chamfer-context.json")
    context.write_text(json.dumps(cfg), encoding="utf8")
    session = Session(model, params)
    assert session._chamfer_labels()[fid] == "分型面"
    assert not session.labels
    session.labels[fid] = "镶件位"
    assert session._chamfer_labels()[fid] == "镶件位"
    cfg["labels"] = {"倒角": [4701]}
    context.write_text(json.dumps(cfg), encoding="utf8")
    with pytest.raises(ValueError, match="功能面标签"):
        load_chamfer_context(model)
    step.write_bytes(b"changed")
    with pytest.raises(ValueError, match="不匹配"):
        load_chamfer_context(model)


def _box_with_edges(kind: str, edges):
    """100×80×40 box; edges = [(x, y, size), ...] vertical edges to bevel."""
    shape = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), gp_Pnt(100, 80, 40)).Shape()
    maker = BRepFilletAPI_MakeChamfer(shape) if kind == "chamfer" else BRepFilletAPI_MakeFillet(shape)
    targets = {(round(x, 3), round(y, 3)): size for x, y, size in edges}
    ex = TopExp_Explorer(shape, TopAbs_EDGE)
    while ex.More():
        edge = TopoDS.Edge(ex.Current())
        box = Bnd_Box()
        BRepBndLib.Add_s(edge, box)
        lo, hi = box.CornerMin(), box.CornerMax()
        if (abs((hi.Z() - lo.Z()) - 40.0) < 1e-3
                and abs(hi.X() - lo.X()) < 1e-3 and abs(hi.Y() - lo.Y()) < 1e-3):
            key = (round(lo.X(), 3), round(lo.Y(), 3))
            if key in targets:
                size = targets[key]
                if kind == "chamfer":
                    maker.Add(size, edge)
                else:
                    maker.Add(size, edge)
        ex.Next()
    return maker.Shape()


@pytest.fixture(scope="module")
def params():
    return load_params()


@pytest.fixture(scope="module")
def chamfer_model(params):
    m = build_model(_box_with_edges("chamfer", [(100, 80, 2.0)]), params, path="synthetic_chamfer")
    return m, ChamferGeometry(m, params)


@pytest.fixture(scope="module")
def fillet_model(params):
    m = build_model(_box_with_edges("fillet", [(100, 80, 3.0)]), params, path="synthetic_fillet")
    return m, ChamferGeometry(m, params)


def test_slant_chamfer_section_and_outer_default(chamfer_model):
    m, geom = chamfer_model
    assert len(geom.face_metrics) == 1
    fid, metric = next(iter(geom.face_metrics.items()))
    assert metric["type"] == "斜倒角"
    assert metric["width"] == pytest.approx(2 * math.sqrt(2), abs=0.05)
    assert metric["angles_deg"] == pytest.approx([45.0, 45.0], abs=1.0)
    assert metric["setbacks"] == pytest.approx([2.0, 2.0], abs=0.05)
    assert metric["convex"] is True and metric["exposed"] is True
    res = geom.build_result({}, {}, {})
    group = next(g for g in res["groups"] if fid in g["candidate_faces"])
    assert group["type"] == "斜倒角"
    assert group["default_decision"] == "include"
    assert group["reason_code"] == "OUTER_EXPOSED_EDGE"
    assert group["dimensions"]["radius"] is None
    assert len(group["supports"]["side_a"]["faces"]) == 1
    assert len(group["supports"]["side_b"]["faces"]) == 1


def test_round_fillet_radius_and_arc(fillet_model):
    m, geom = fillet_model
    assert len(geom.face_metrics) == 1
    fid, metric = next(iter(geom.face_metrics.items()))
    assert metric["type"] == "圆倒角"
    assert metric["radius"] == pytest.approx(3.0, abs=0.05)
    assert metric["setbacks"] == pytest.approx([3.0, 3.0], abs=0.05)
    assert metric["arc_angle_deg"] == pytest.approx(90.0, abs=2.0)
    assert metric["convex"] is True and metric["exposed"] is True
    res = geom.build_result({}, {}, {})
    group = res["groups"][0]
    assert group["dimensions"]["radius"] == pytest.approx(3.0, abs=0.05)
    assert group["dimensions"]["angle_deg"] is None
    assert group["default_decision"] == "include"


def test_glue_option_and_parting_policy(chamfer_model):
    m, geom = chamfer_model
    fid, metric = next(iter(geom.face_metrics.items()))
    sa = metric["support_a"][0]
    sb = metric["support_b"][0]
    # Confirmed glue chamfer excluded by default; included only with option.
    excluded = geom.build_result({fid: "胶位面"}, {}, {})
    g = excluded["groups"][0]
    assert g["default_decision"] == "keep" and g["reason_code"] == "GLUE_EXCLUDED"
    assert g["glue_status"] == "明确胶位"
    included = geom.build_result({fid: "胶位面"}, {}, {}, include_glue=True)
    g2 = included["groups"][0]
    assert g2["default_decision"] == "include"
    assert g2["reason_code"] == "GLUE_CHAMFER_INCLUDED"
    # Candidate itself in parting interior stays with parting.
    parting = geom.build_result({fid: "分型面", sa: "分型面", sb: "分型面"}, {}, {})
    gp = parting["groups"][0]
    assert gp["default_decision"] == "keep"
    assert gp["reason_code"] == "PARTING_INTERIOR"
    # Parting boundary with exposed other side is included.
    boundary = geom.build_result({sa: "分型面", sb: "避空面"}, {}, {})
    gb = boundary["groups"][0]
    assert gb["default_decision"] == "include"
    assert gb["reason_code"] == "PARTING_BOUNDARY_EXPOSED"
    # Seed on default-excluded parting interior is still inspectable.
    seed = geom.build_result({fid: "分型面", sa: "分型面", sb: "分型面"}, {},
                             seed_face=fid)
    assert seed["reference"]["default_decision"] == "keep"
    assert seed["reference"]["default_reason"]


def test_insert_internal_vs_exposed_outer(chamfer_model):
    m, geom = chamfer_model
    fid, metric = next(iter(geom.face_metrics.items()))
    sa = metric["support_a"][0]
    sb = metric["support_b"][0]
    # Both support sides inside insert pocket -> keep in insert.
    internal = geom.build_result(
        {fid: "镶件位", sa: "镶件位", sb: "镶件位"}, {}, {})
    gi = internal["groups"][0]
    assert gi["default_decision"] == "keep"
    assert gi["reason_code"] == "INSERT_INTERNAL"
    # One support outside -> outer mouth exposure decides independently.
    outer = geom.build_result({sa: "镶件位", sb: "分型面"}, {}, {})
    go = outer["groups"][0]
    assert go["default_decision"] == "include"
    assert go["reason_code"] in ("INSERT_OUTER_EXPOSED", "PARTING_BOUNDARY_EXPOSED")


def test_feature_split_keeps_internal_insert_transition(params):
    m = build_model(_box_with_edges("chamfer", [(100, 80, 2.0)]), params, path="split_insert")
    fid = next(f.id for f in m.faces.values() if f.stype == "plane" and f.area < 200)
    geom = ChamferGeometry(m, params)
    metric = geom.face_metrics[fid]
    sa, sb = metric["support_a"][0], metric["support_b"][0]
    rec = {
        "feature_id": "F-1", "feature_type": "镶件位",
        "face_ids": [fid, sa, sb], "paint_face_ids": [fid, sa, sb],
        "attributes": {"chamfer_faces": [fid]},
    }
    labels = {fid: "镶件位", sa: "镶件位", sb: "镶件位"}
    split = feature_chamfer_split(m, params, labels, {}, {"F-1": rec}, rec, geom=geom)
    assert split["chamfer"] == [] and split["keep"] == [fid]
    # Slide body root transitions likewise stay in the feature; exposed mouth
    # transitions with a non-feature support side can move to chamfer.
    labels_outer = {sa: "镶件位"}
    rec_outer = {
        "feature_id": "F-1", "feature_type": "镶件位",
        "face_ids": [fid, sa], "paint_face_ids": [fid, sa],
        "attributes": {"chamfer_faces": [fid]},
    }
    split_outer = feature_chamfer_split(m, params, labels_outer, {}, {"F-1": rec_outer},
                                        rec_outer, geom=geom)
    assert split_outer["chamfer"] == [fid]


def test_reference_seed_matches_rotated_mirror_and_size(params):
    shape = _box_with_edges("chamfer", [(0, 0, 2.0), (100, 80, 2.0), (100, 0, 5.0)])
    m = build_model(shape, params, path="seed_match")
    geom = ChamferGeometry(m, params)
    assert len(geom.geometry_groups) == 3
    by_width = sorted(geom.geometry_groups, key=lambda g: g["width"])
    small = [g for g in by_width if abs(g["width"] - 2 * math.sqrt(2)) < 0.2]
    big = [g for g in by_width if abs(g["width"] - 5 * math.sqrt(2)) < 0.4]
    assert len(small) == 2 and len(big) == 1
    seed = small[0]["faces"][0]
    res = geom.build_result({}, {}, {}, seed_face=seed)
    matched = {f for g in res["groups"] for f in g["candidate_faces"]}
    assert matched == set(small[0]["faces"]) | set(small[1]["faces"])
    assert not (matched & set(big[0]["faces"]))
    assert res["reference"]["type"] == "斜倒角"
    # Clicking a non-candidate face is rejected with a clear message.
    other = next(f for f in m.faces if f not in geom.face_metrics
                 and all(f not in g["connector_faces"] for g in geom.geometry_groups))
    with pytest.raises(ValueError, match="参考种子"):
        geom.build_result({}, {}, {}, seed_face=other)


def test_session_manual_edit_confirm_discard_restore_and_conflict(params):
    m = build_model(_box_with_edges("chamfer", [(100, 80, 2.0)]), params, path="session_chamfer")
    s = Session(m, params)
    res = s.recognize_chamfers(mode="whole")
    assert res["groups"] and res["selected_face_ids"]
    g = res["groups"][0]
    fid = g["candidate_faces"][0]
    other_face = next(f for f in m.faces if f != fid)
    # Group deselect -> no selected faces; re-select and add a face manually.
    s.edit_chamfers(deselect_groups=[g["group_id"]])
    assert s.chamfer_view()["selected_face_ids"] == []
    edited = s.edit_chamfers(group_id=g["group_id"], select_groups=[g["group_id"]],
                             add=[other_face])
    assert other_face in edited["selected_face_ids"]
    confirmed = s.confirm_chamfers()
    assert confirmed["status"] == "saved"
    assert set(confirmed["layer_plan"]["write"][0]["faces"]) == {fid, other_face}
    rec = confirmed["records"][0]
    assert rec["manual_correction"]["added_faces"] == [other_face]
    # Discard a new draft must not remove confirmed chamfer records.
    s.recognize_chamfers(mode="whole")
    d = s.discard_chamfers()
    assert d["status"] == "discarded"
    assert len(s.chamfer_records) == 1
    exp = s.export()
    assert {fid, other_face} <= set(exp["layers"]["倒角"]["faces"])
    # Restore last confirmation returns to the unconfirmed preview state.
    restored = s.restore_last_chamfer_confirm()
    assert restored["status"] == "restored"
    assert s.chamfer_view()["status"] == "preview"
    assert not s.chamfer_records
    # Confirm again, then change the face to confirmed glue: ownership changes
    # and is reported as a conflict rather than silently rewriting the choice.
    s.edit_chamfers(group_id=g["group_id"], select_groups=[g["group_id"]], reset=True)
    s.confirm_chamfers()
    s.labels[fid] = "胶位面"
    exp2 = s.export()
    assert fid not in exp2["layers"]["倒角"]["faces"]
    assert exp2["chamfer"]["conflicts"]
    assert exp2["chamfer"]["conflicts"][0]["record_id"] == s.chamfer_records[next(iter(s.chamfer_records))]["record_id"]


def test_export_uses_layer_plan_and_manual_slide_split(params):
    # A deliberately labeled synthetic chamfer verifies feature split + export
    # layer naming use the unified "倒角" layer.
    m = build_model(_box_with_edges("chamfer", [(100, 80, 2.0)]), params, path="export_layer")
    s = Session(m, params)
    fid = next(f.id for f in m.faces.values() if f.stype == "plane" and f.area < 200)
    geom = ChamferGeometry(m, params)
    metric = geom.face_metrics[fid]
    sa, sb = metric["support_a"][0], metric["support_b"][0]
    # Emulate a confirmed insert record holding an internal transition.
    s.labels.update({fid: "镶件位", sa: "镶件位", sb: "镶件位"})
    s.face_feature.update({fid: "F-X", sa: "F-X", sb: "F-X"})
    rec = {
        "feature_id": "F-X", "feature_type": "镶件位", "status": "人工确认",
        "face_ids": [fid, sa, sb], "paint_face_ids": [fid, sa, sb],
        "seed_face_id": fid, "growth_log": [], "attributes": {"chamfer_faces": [fid]},
        "operator": "", "timestamp": "", "rule_version": params["rule_version"],
        "params_version": params["params_version"], "click_count": 1,
        "correction_faces": {"added": [], "removed": []}, "type_changed": False,
        "layer": "镶件位", "color": None,
    }
    s.records["F-X"] = rec
    exp = s.export()
    assert fid in exp["layers"]["镶件位"]["faces"]
    assert fid not in exp["layers"]["倒角"]["faces"]
    assert "倒角面" not in exp["layers"]
