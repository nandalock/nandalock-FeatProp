"""服务接口测试：模拟 PowerCAM 的一轮标注流程。"""
from pathlib import Path

from fastapi.testclient import TestClient

from semiface.service import app

STEP = str(Path(__file__).parent / "test_part.step")


def test_powercam_flow(tmp_path):
    c = TestClient(app)
    r = c.post("/models/load", json={"path": STEP, "operator": "测试"}).json()
    mid = r["model_id"]
    assert r["name_mapping"]["mode"] == "transfer"
    assert r["name_mapping"]["transferred"] == r["face_count"]
    assert r["name_mapping"]["named"] == r["face_count"]
    faces = c.get(f"/models/{mid}/faces").json()
    assert all(f.get("name") for f in faces)
    assert all(f.get("bbox_min") and f.get("bbox_max") for f in faces)
    hole = next(f["face"] for f in faces if f["type"] == "cylinder" and abs(f["centroid"][0] - 10) < 1e-3
                and abs(f["centroid"][1] - 10) < 1e-3)

    v = c.post(f"/models/{mid}/grow", json={"seed_face": hole}).json()       # 1 次点击
    assert v["feature_type"] == "孔" and v["attributes"]["diameter"] == 4
    sim = c.post(f"/models/{mid}/similar").json()                             # F
    assert sim["count"] == 2
    res = c.post(f"/models/{mid}/similar/confirm", json={"exclude": []}).json()
    assert res["count"] == 3

    slot = next(f["face"] for f in faces if f["type"] == "plane" and abs(f["centroid"][2] - 35) < 1e-3
                and 25 < f["centroid"][0] < 65 and 30 < f["centroid"][1] < 36)
    v = c.post(f"/models/{mid}/grow", json={"seed_face": slot}).json()
    assert v["feature_type"] == "行位槽"
    assert v["click_count"] == 1

    bad = c.post(f"/models/{mid}/grow", json={"seed_face": hole})              # 已标注的面
    assert bad.status_code == 400 and "已标注" in bad.json()["detail"]
    assert c.get(f"/models/{mid}/draft").json()["feature_type"] == "行位槽"   # 误点不会触发隐式确认

    out = tmp_path / "export.json"
    exp = c.post(f"/models/{mid}/export", json={"path": str(out)}).json()
    assert out.exists() and "孔" in exp["layers"]
    assert exp["click_report"]["孔"]["avg_clicks"] <= 1
    assert c.get(f"/models/{mid}/coverage").json()["unlabeled_faces"] > 0
