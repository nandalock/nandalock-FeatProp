"""PowerMill 点选增删：用真实会话、HTTP 接口和受控的扩散面集。"""
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from semiface import load_params
from semiface.grow import GrowthResult
from semiface.service import SESSIONS, app
from semiface.session import Session


@pytest.fixture
def session(monkeypatch):
    faces = {}
    for fid in range(16):
        x = (fid // 6) * 20
        dx, dy = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (2, 0)][fid % 6]
        pt = np.array([float(x + dx), float(dy), 0.])
        faces[fid] = SimpleNamespace(
            id=fid, area=1., centroid=pt, bbox_min=pt, bbox_max=pt + 1,
            zmin=0., zmax=1., fillet=False, nz=1. if fid % 6 == 0 else 0.,
            slope_class="平坦面" if fid % 6 == 0 else "垂直面",
            slope_alpha=np.zeros(1), stype="plane", outer_wall=False, facing_down=False)
    m = SimpleNamespace(faces=faces, neighbors=lambda fid: {5: [1], 11: [7]}.get(fid, []),
                        shells_for=lambda *_: [], area_of=lambda _: 1.)
    s = Session(m, load_params(), text_groups=[], slope={})

    def result(kind, seed, *_):
        mode = {fid: "in" for fid in range(seed, seed + 4)}
        mode[seed + 4] = "pass"
        return GrowthResult(kind, [seed], mode, {}, {})

    monkeypatch.setattr(s, "_grow_with_labels", result)
    monkeypatch.setattr(s, "_grow", result)
    monkeypatch.setattr("semiface.session.recommend", lambda *_: [])
    monkeypatch.setattr(s, "_tiger_context", lambda _: [12])
    monkeypatch.setitem(SESSIONS, "editing", s)
    return s


def test_tiger_requires_picked_reference(session):
    response = TestClient(app).post("/models/editing/seeds/auto", json={"feature_type": "虎口"})
    assert response.status_code == 400
    assert "点选" in response.json()["detail"]


def test_tiger_edit_and_confirm(session):
    client = TestClient(app)
    route = "/models/editing/global/tigers/"
    preview = client.post(route + "expand", json={"seed_face": 0, "seeds": [0, 6]}).json()
    assert preview["group_count"] == 2
    changes = {"add": [5, 5, 11], "remove": [4, 10]}
    edited = client.post(route + "edit", json=changes).json()
    assert edited["paint_faces"] == [0, 1, 2, 3, 5, 6, 7, 8, 9, 11]
    assert edited["passed_faces"] == []
    assert not session.labels and not session.records
    for bad in ({"add": [100]}, {"add": [5], "remove": [5]}, {"remove": edited["paint_faces"]}):
        assert client.post(route + "edit", json=bad).status_code == 400
        assert session.global_state()["tiger"] == edited
    records = client.post(route + "confirm").json()["records"]
    assert records[0]["paint_face_ids"] == [0, 1, 2, 3, 5]
    assert records[1]["paint_face_ids"] == [6, 7, 8, 9, 11]
    assert records[0]["attributes"]["area"] == 5
    assert records[0]["correction_faces"] == {"added": [5], "removed": [4]}
    assert set(session.labels) == set(edited["paint_faces"])
    assert client.post(route + "edit", json=changes).status_code == 400


def test_tiger_restore_group_and_gate(session):
    initial = session.expand_global_tigers(0, [0, 6])
    group = initial["groups"][0]["paint_faces"]
    assert session.edit_global("tigers", remove=group)["group_count"] == 1
    assert session.edit_global("tigers", add=group)["paint_faces"] == initial["paint_faces"]
    session.edit_global("tigers", remove=[0])
    assert session.confirm_global_tigers()["status"] == "blocked"
    session.edit_global("tigers", add=[0], remove=[6, 7, 8, 9, 10])
    records = session.confirm_global_tigers()["records"]
    assert len(records) == 1 and records[0]["paint_face_ids"] == group


def test_single_draft_restores_roles(session):
    original = session.grow(0, "虎口")
    assert session.edit(add=[5], remove=[4, 12])["paint_faces"] == [0, 1, 2, 3, 5]
    with pytest.raises(ValueError):
        session.edit(remove=[0, 1, 2, 3, 5])
    restored = session.edit(remove=[5], add=[4, 12])
    assert restored["paint_faces"] == original["paint_faces"]
    assert restored["passed_faces"] == [4] and restored["context_faces"] == [12]
    record = session.confirm()["record"]
    assert record["correction_faces"] == {"added": [], "removed": []}
