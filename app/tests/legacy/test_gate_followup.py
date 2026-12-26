"""流道 → 水口 → 胶位面 的后续特征链测试。"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

from semiface import load_params
from semiface.features import GateRule, gate_candidates
from semiface.geometry import Edge, Face, Model, TopologyEdge
from semiface.service import app
from semiface.session import Session

HERE = Path(__file__).parent
STEP = HERE / "test_part.step"


@pytest.fixture(scope="module")
def params():
    return load_params()


@pytest.fixture(scope="module")
def gate_step(tmp_path_factory):
    """A tapered gate ending in a cavity, with a separate parting plane."""
    def axis(x):
        return gp_Ax2(gp_Pnt(x, 20, 20), gp_Dir(1, 0, 0))

    block = BRepPrimAPI_MakeBox(70, 50, 20).Shape()
    runner = BRepPrimAPI_MakeCylinder(axis(-1), 3, 26).Shape()
    gate = BRepPrimAPI_MakeCone(axis(25), 3, 1, 5).Shape()
    cavity = BRepPrimAPI_MakeBox(gp_Pnt(30, 8, 16), 35, 24, 5).Shape()
    for tool in (runner, gate, cavity):
        block = BRepAlgoAPI_Cut(block, tool).Shape()
    path = tmp_path_factory.mktemp("gate-followup") / "gate.step"
    writer = STEPControl_Writer()
    writer.Transfer(block, STEPControl_AsIs)
    writer.Write(str(path))
    return path


def _runner_face(m):
    return next(f for f in m.faces.values()
                if f.stype == "cylinder" and f.axis_dir is not None
                and abs(f.axis_dir[0]) > 0.99 and abs(f.radius - 3) < 1e-6)


def _glue_followup(view):
    return next(x for x in view["followups"] if x["feature_type"] == "胶位面")


def test_closed_taper_has_no_gate_followup(params):
    s = Session.open(str(STEP), params)
    v = s.grow(_runner_face(s.m).id, "流道")
    assert v["faces"]
    assert not v["followups"]
    assert s.confirm()["status"] == "saved"
    assert not s.get_followups()


def test_runner_detects_gate_followup(params, gate_step):
    s = Session.open(str(gate_step), params)
    v = s.grow(_runner_face(s.m).id, "流道")
    gate = next(x for x in v["followups"] if x["feature_type"] == "水口")
    assert gate["gate_kind"] == "cone"
    assert gate["source_runner"] in v["faces"]
    assert gate["seed_face"] not in v["faces"]
    assert gate["outlet_faces"]
    assert v["pending_followups"] == []

    saved = s.confirm()
    assert saved["status"] == "saved"
    assert any(x["feature_type"] == "水口" and x["seed_face"] == gate["seed_face"]
               for x in s.get_followups())


def test_manual_gate_seed_and_preview_edit(params, gate_step):
    s = Session.open(str(gate_step), params)
    runner = _runner_face(s.m).id
    s.expand_global_runners(runner, [runner])
    assert s.confirm_global_runners()["status"] == "saved"
    gate = s.search_global_gates()["seeds"][0]["seed_face"]
    s.global_gate["seeds"] = []  # 模拟自动搜索漏掉该水口
    original = s.expand_global_gates([gate])
    assert gate in original["paint_faces"]
    extra = next(fid for fid in s.m.faces if fid not in original["paint_faces"] and fid not in s.labels)
    assert extra in s.edit_global("gates", add=[extra])["paint_faces"]
    assert s.edit_global("gates", remove=[extra])["paint_faces"] == original["paint_faces"]
    assert s.confirm_global_gates()["status"] == "saved"


def test_gate_without_glue_and_glue_seed(params, gate_step):
    s = Session.open(str(gate_step), params)
    s.grow(_runner_face(s.m).id, "流道")
    assert s.confirm()["status"] == "saved"

    gv = s.start_followup(0)
    assert gv["feature_type"] == "水口"
    assert gv["gate_errors"] == []
    a = gv["attributes"]
    assert a["connects_runner"] is True
    assert a["connects_glue"] is False
    assert a["outlet_faces"]
    assert a["glue_seeds"]

    glue = _glue_followup(gv)
    assert glue["seed_face"] in a["glue_seeds"]
    assert s.confirm()["status"] == "saved"
    assert any(x["feature_type"] == "胶位面" and x["seed_face"] == glue["seed_face"]
               for x in s.get_followups())


def test_direct_gate_confirms_sibling_gate_and_hole(tmp_path, params):
    def axis(x, direction=1):
        return gp_Ax2(gp_Pnt(x, 20, 20), gp_Dir(direction, 0, 0))

    block = BRepPrimAPI_MakeBox(70, 50, 20).Shape()
    runner = BRepPrimAPI_MakeCylinder(axis(25), 3, 20).Shape()
    right_gate = BRepPrimAPI_MakeCone(axis(45), 3, 1, 5).Shape()
    left_gate = BRepPrimAPI_MakeCone(axis(25, -1), 3, 1, 5).Shape()
    left_cavity = BRepPrimAPI_MakeBox(gp_Pnt(5, 8, 16), 15, 24, 5).Shape()
    right_cavity = BRepPrimAPI_MakeBox(gp_Pnt(50, 8, 16), 15, 24, 5).Shape()
    drill_axis = gp_Ax2(gp_Pnt(47, 20, -1), gp_Dir(0, 0, 1))
    bore = BRepPrimAPI_MakeCylinder(drill_axis, 0.5, 22).Shape()
    for tool in (runner, right_gate, left_gate, left_cavity, right_cavity, bore):
        block = BRepAlgoAPI_Cut(block, tool).Shape()
    path = tmp_path / "two-gates.step"
    writer = STEPControl_Writer()
    writer.Transfer(block, STEPControl_AsIs)
    writer.Write(str(path))

    s = Session.open(str(path), params)
    seed = next(f.id for f in s.m.faces.values() if f.stype == "cone" and f.centroid[0] < 30)
    left_gate_ids = {f.id for f in s.m.faces.values() if f.stype == "cone" and f.centroid[0] < 30}
    right_gate_ids = {f.id for f in s.m.faces.values() if f.stype == "cone" and f.centroid[0] > 45}
    bore_id = next(f.id for f in s.m.faces.values() if f.stype == "cylinder" and f.radius == 0.5)
    runner_id = _runner_face(s.m).id
    view = s.grow(seed, "水口")
    assert not view["gate_errors"] and not s.labels
    assert set(view["faces"]) == left_gate_ids
    assert sorted(f["feature_type"] for f in view["related_features"]) == ["孔", "水口"]
    confirmed = s.confirm()
    related = {r["feature_type"]: r["paint_face_ids"] for r in confirmed["related_records"]}
    assert confirmed["status"] == "saved"
    assert set(related["水口"]) == right_gate_ids
    assert related["孔"] == [bore_id]
    assert s.labels == {**dict.fromkeys(left_gate_ids | right_gate_ids, "水口"), bore_id: "孔"}
    assert runner_id not in s.labels

    labeled = Session(s.m, params)
    labeled.grow(runner_id, "流道")
    labeled.confirm()
    assert sum(item["feature_type"] == "水口" for item in labeled.get_followups()) == 2
    labeled.grow(seed, "水口")
    assert labeled.confirm()["status"] == "saved"
    assert all(item["feature_type"] != "水口" for item in labeled.get_followups())


def test_fan_gate_uses_shared_outlet_edge_when_product_centroid_is_behind(params):
    inlet_left, inlet_right = (-1., 0., 0.), (1., 0., 0.)
    outlet_left, outlet_right = (-4., 2., 0.), (4., 2., 0.)
    outline = [inlet_left, inlet_right, outlet_left, outlet_right]

    def face(fid, area, centroid, points):
        center, samples = np.asarray(centroid), np.asarray(points)
        normal = np.array([0., 0., -1.])
        return Face(fid, "bspline", area, center, normal, samples, normal[None, :],
                    samples.min(axis=0), samples.max(axis=0), np.empty((0, 3, 3)), facing_down=True)

    faces = {
        1: face(1, 5, (0., -1., 0.), [inlet_left, inlet_right]),
        2: face(2, 10, (0., 1., 0.), outline),
        3: face(3, 4, (-2.5, 1., 0.), [inlet_left, outlet_left]),
        4: face(4, 4, (2.5, 1., 0.), [inlet_right, outlet_right]),
        5: face(5, 100, (0., -3., 0.), [outlet_left, outlet_right]),
    }
    edges, topology = {}, {}
    vertex_ids = {point: i for i, point in enumerate(outline, 1)}
    for eid, pair, etype, endpoints in (
        (1, (1, 2), "concave", (inlet_left, inlet_right)),
        (2, (2, 3), "tangent", (inlet_left, outlet_left)),
        (3, (2, 4), "tangent", (inlet_right, outlet_right)),
        (4, (2, 5), "concave", (outlet_left, outlet_right)),
    ):
        length = float(np.linalg.norm(np.subtract(*endpoints)))
        edges[pair] = Edge(*pair, etype, 0., length, (eid,))
        topology[eid] = TopologyEdge(pair, tuple(vertex_ids[point] for point in endpoints), endpoints, length, etype, 0.)
    model = Model("", faces, edges, {1: [2], 2: [1, 3, 4, 5], 3: [2], 4: [2], 5: [2]},
                  topology_edges=topology)
    [(metadata, result)] = gate_candidates(model, {1}, (), SimpleNamespace(labels={}), params)
    assert metadata["seed_face"] == 2
    assert metadata["outlet_faces"] == [5]
    assert result.faces() == [2, 3, 4]


def test_gate_barrier_rejects_flat_shoulder_touching_two_runner_faces(params):
    face = SimpleNamespace(id=3, nz=-1.0, zmax=-94.0, zmin=-94.0)
    model = SimpleNamespace(neighbors=lambda fid: [1, 2])
    rule = GateRule(params)
    ctx = {"seed": 10, "runner_faces": {1, 2}, "tol": 0.01}
    assert rule._barrier(model, face, ctx, {}) == "GATE_RUNNER_SIDE"


def test_glue_starts_from_gate_outlet(params, gate_step):
    s = Session.open(str(gate_step), params)
    s.grow(_runner_face(s.m).id, "流道")
    s.confirm()
    runner_record = list(s.records.values())[-1]
    gv = s.start_followup(0)
    gate_face_ids = set(gv["faces"])
    glue_seed = _glue_followup(gv)["seed_face"]
    s.confirm()
    gate_record = list(s.records.values())[-1]

    gv2 = s.start_followup(0)
    assert gv2["feature_type"] == "胶位面"
    assert glue_seed in gv2["faces"]
    assert not (set(gv2["faces"]) & gate_face_ids)
    assert not (set(gv2["faces"]) & set(runner_record["face_ids"]))
    assert gate_record["face_ids"] == sorted(gate_face_ids)


def test_followup_http_endpoints(gate_step):
    c = TestClient(app)
    mid = c.post("/models/load", json={"path": str(gate_step), "operator": "测试"}).json()["model_id"]
    faces = c.get(f"/models/{mid}/faces").json()
    runner = next(f["face"] for f in faces if f["type"] == "cylinder")
    v = c.post(f"/models/{mid}/grow", json={"seed_face": runner, "feature_type": "流道"}).json()
    assert any(x["feature_type"] == "水口" for x in v["followups"])
    confirmed = c.post(f"/models/{mid}/draft/confirm").json()
    assert confirmed["status"] == "saved"
    assert any(x["feature_type"] == "水口" for x in confirmed["pending_followups"])
    q = c.get(f"/models/{mid}/followups").json()
    assert any(x["feature_type"] == "水口" for x in q)
    gv = c.post(f"/models/{mid}/followups/0/grow").json()
    assert gv["feature_type"] == "水口" and gv["gate_errors"] == []
    assert c.post(f"/models/{mid}/draft/confirm").json()["status"] == "saved"
    q = c.get(f"/models/{mid}/followups").json()
    assert any(x["feature_type"] == "胶位面" for x in q)


def test_discard_pending_followups_http(gate_step):
    c = TestClient(app)
    mid = c.post("/models/load", json={"path": str(gate_step)}).json()["model_id"]
    base = f"/models/{mid}"
    runner = next(f["face"] for f in c.get(base + "/faces").json() if f["type"] == "cylinder")
    c.post(base + "/grow", json={"seed_face": runner, "feature_type": "流道"}).raise_for_status()
    saved = c.post(base + "/draft/confirm").json()
    records = c.get(base + "/records").json()
    q = saved["pending_followups"]
    ids = [x["followup_id"] for x in q if x["feature_type"] == "水口"]
    assert ids and records
    url = base + "/followups/discard"
    assert c.post(url, json={"followup_ids": ids + ["stale"]}).status_code == 400
    assert c.get(base + "/followups").json() == q
    result = c.post(url, json={"followup_ids": ids}).json()
    remaining = [x for x in q if x["followup_id"] not in ids]
    assert result["count"] == len(ids)
    assert result["pending_followups"] == c.get(base + "/followups").json() == remaining
    assert c.get(base + "/records").json() == records


def test_batch_grow_confirm_discard(params, gate_step):
    s = Session.open(str(gate_step), params)
    s.grow(_runner_face(s.m).id, "流道")
    assert s.confirm()["status"] == "saved"
    assert s.get_followups()

    b = s.grow_followups_batch()
    assert b["status"] == "batch"
    assert b["errors"] == []
    assert b["items"]
    assert all(x["feature_type"] == "水口" for x in b["items"])
    assert all(x["batch_id"] for x in b["items"])

    first = b["items"][0]
    res = s.confirm_batch_item(first["batch_id"])
    assert res["status"] == "saved"
    assert res["record"]["paint_face_ids"] == first["paint_faces"]

    remaining = s.get_batch()["items"]
    assert len(remaining) == len(b["items"]) - 1
    for item in remaining:
        assert s.discard_batch_item(item["batch_id"])["status"] == "discarded"
    assert s.get_batch()["items"] == []


def test_batch_http_endpoints(gate_step):
    c = TestClient(app)
    mid = c.post("/models/load", json={"path": str(gate_step), "operator": "测试"}).json()["model_id"]
    faces = c.get(f"/models/{mid}/faces").json()
    runner = next(f["face"] for f in faces if f["type"] == "cylinder")
    c.post(f"/models/{mid}/grow", json={"seed_face": runner, "feature_type": "流道"})
    assert c.post(f"/models/{mid}/draft/confirm").json()["status"] == "saved"

    b = c.post(f"/models/{mid}/followups/grow_all", json={}).json()
    assert b["status"] == "batch" and b["items"]
    item = b["items"][0]
    listed = c.get(f"/models/{mid}/batch").json()
    assert any(x["batch_id"] == item["batch_id"] for x in listed["items"])

    saved = c.post(f"/models/{mid}/batch/{item['batch_id']}/confirm").json()
    assert saved["status"] == "saved"
    assert saved["record"]["paint_face_ids"] == item["paint_faces"]

    for x in c.get(f"/models/{mid}/batch").json()["items"]:
        assert c.post(f"/models/{mid}/batch/{x['batch_id']}/discard").json()["status"] == "discarded"
    assert c.get(f"/models/{mid}/batch").json()["items"] == []


def test_batch_confirm_all_http(gate_step):
    c = TestClient(app)
    mid = c.post("/models/load", json={"path": str(gate_step), "operator": "测试"}).json()["model_id"]
    faces = c.get(f"/models/{mid}/faces").json()
    runner = next(f["face"] for f in faces if f["type"] == "cylinder")
    c.post(f"/models/{mid}/grow", json={"seed_face": runner, "feature_type": "流道"})
    assert c.post(f"/models/{mid}/draft/confirm").json()["status"] == "saved"

    b = c.post(f"/models/{mid}/followups/grow_all", json={}).json()
    assert b["items"]
    res = c.post(f"/models/{mid}/batch/confirm_all").json()
    assert res["status"] == "saved"
    assert res["count"] == len(b["items"])
    assert res["skipped"] == []
    assert c.get(f"/models/{mid}/batch").json()["items"] == []
