"""PowerCAM 本地接口和 HTTP 共用同一套操作语义，两个模型会话互不修改。"""
import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from semiface import load_params
from semiface.bridge import dispatch
from semiface.insert_through import describe_through
from semiface.service import app
from semiface.runtime import OPERATIONS

STEP = str(Path(__file__).parent / "legacy/test_part.step")


def request(method, path, data=None):
    reply = json.loads(dispatch(method, path, json.dumps(data or {}, ensure_ascii=False)))
    assert reply["ok"], reply
    return reply["data"]


def test_transport_routes_and_errors():
    registered = {(verb, url) for url, actions in app.openapi()["paths"].items()
                  for verb in map(str.upper, actions)}
    assert registered == set(OPERATIONS)
    assert json.loads(dispatch("GET", "models/absent/faces"))["status"] == 404
    assert json.loads(dispatch("POST", "models/load", "{}"))["status"] == 422
    assert json.loads(dispatch("POST", "models/load", "{"))["status"] == 422
    assert json.loads(dispatch("GET", "models/load"))["status"] == 404
    assert json.loads(dispatch("POST", "models/no/unknown"))["status"] == 404


def test_bridge_and_http():
    api = TestClient(app)
    body = {"path": STEP, "operator": "集成验证"}
    first = request("POST", "models/load", body)
    second = api.post("/models/load", json=body).raise_for_status().json()
    local = "/models/" + first["model_id"]
    remote = "/models/" + second["model_id"]
    try:
        assert first["model_id"] != second["model_id"]
        seeds = json.loads(dispatch("POST", local + "/insert/seeds", "{}"))
        reply = api.post(remote + "/insert/seeds", json={})
        assert reply.status_code == seeds.get("status", 200) in (200, 400)
        if seeds["ok"]:
            assert seeds["data"]["groups"] == reply.json()["groups"]
        assert api.post(remote + "/insert/geometry", json={}).status_code == 404
        faces = request("GET", local + "/faces")
        assert faces == api.get(remote + "/faces").json()
        assert request("GET", local + "/coverage?top=2") == api.get(remote + "/coverage?top=2").json()
        hole = next(f["face"] for f in faces if f["type"] == "cylinder"
                    and abs(f["centroid"][0] - 10) < 1e-3 and abs(f["centroid"][1] - 10) < 1e-3)
        seed = {"seed_face": hole, "feature_type": "孔", "manual": True}
        result = request("POST", local + "/grow", seed)
        assert result["feature_type"] == "孔"
        assert request("GET", local + "/draft")["faces"] == result["faces"]
        assert result["faces"] == api.post(remote + "/grow", json=seed).json()["faces"]
        request("POST", local + "/draft/confirm")
        assert api.get(remote + "/records").json() == []
        assert request("GET", local + "/records")
        assert request("GET", local + "/feature_parameters")
        new = request("POST", local + "/reset")
        assert new["closed_model_id"] == first["model_id"]
        assert json.loads(dispatch("GET", local + "/faces"))["status"] == 404
        local = "/models/" + new["model_id"]
        assert not request("GET", local + "/records")
    finally:
        request("DELETE", local)
        api.delete(remote).raise_for_status()
    assert json.loads(dispatch("GET", local + "/faces"))["status"] == 404


def test_through_seat_count_after_edit():
    model = SimpleNamespace(neighbors={1: [2, 3], 2: [1], 3: [1]}.__getitem__)
    ctx = dict(through=dict(body_ids=[2], rear_ids=[3], ledges=[1], width=12., length=14.,
                            depth=10., contact=1., circular=False, clear=1., rear_depth=2.,
                            installation_axis=[0, 0, 1]),
               insert_plan={1: "INSERT_STEP", 2: "INSERT_WALL", 3: "INSERT_REAR_WALL"},
               glue=set(), chamfers=[])
    params = load_params()
    assert describe_through(model, ctx, [1, 2, 3], params)["insertion_measured_walls"] == 2
    assert describe_through(model, ctx, [1, 2], params)["insertion_measured_walls"] == 1
