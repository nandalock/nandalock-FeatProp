from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from semiface import load_params, model_cache, step_names
from semiface.geometry import Model
from semiface.session import Session


def test_bbox_match_keeps_runner_up_above_acceptance_threshold(monkeypatch):
    def face(i, x):
        return SimpleNamespace(id=i, name="", bbox_min=np.array([x, 0, 0]),
                               bbox_max=np.array([x + 1, 1, 1]))

    faces = [face(1, 0.19), face(2, 0.21), face(3, 5.0)]
    model = Model("", {f.id: f for f in faces}, {}, {})
    records = [
        step_names.StepFaceRecord("ambiguous", 1, 1, "sbsm", (0, 0, 0), (1, 1, 1)),
        step_names.StepFaceRecord("unique", 2, 2, "sbsm", (5, 0, 0), (6, 1, 1)),
    ]
    monkeypatch.setattr(step_names, "read_step_faces", lambda *args, **kwargs: records)

    result = step_names.attach_step_face_names(model, "fixture.step", tol=0.2)

    assert result["mode"] == "bbox"
    assert result["ambiguous"] == 1
    assert result["matched"] == 1
    assert result["step_ids"] == 1
    assert [f.name for f in faces] == ["", "", "unique"]
    assert model.step_face_map == {2: 3}
    assert faces[2].step_face_id == 2


def test_simultaneous_loads_share_geometry_and_keep_session_state_separate(monkeypatch, tmp_path):
    source = tmp_path / "sample.step"
    source.write_text("model", encoding="ascii")
    building, waiting, release = Event(), Event(), Event()
    params = load_params()
    calls = []

    class ObservedFuture(Future):
        def result(self, *args, **kwargs):
            waiting.set()
            return super().result(*args, **kwargs)

    def prepare(path, config):
        calls.append(path)
        building.set()
        assert release.wait(5)
        return Model(path, {}, {}, {})

    monkeypatch.setattr(model_cache, "Future", ObservedFuture)
    monkeypatch.setattr(model_cache, "load_model", prepare)
    cache = model_cache.PreparedModels()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(cache.get, str(source), params)
        try:
            assert building.wait(5)
            second = pool.submit(cache.get, str(source), params)
            assert waiting.wait(5)
        finally:
            release.set()
        a = Session(first.result(), params, "first")
        b = Session(second.result(), params, "second")

    a.labels[1] = "孔"
    assert b.labels == {}
    assert a.m.faces is b.m.faces is cache.get(str(source), params).faces
    assert calls == [str(source)]


def test_model_change_invalidates_cached_geometry_and_failed_load_can_retry(monkeypatch, tmp_path):
    source = tmp_path / "sample.step"
    source.write_text("model", encoding="ascii")
    cache = model_cache.PreparedModels()
    calls = []

    def prepare(path, config):
        calls.append(path)
        if len(calls) == 2:
            source.write_text("changed during the load", encoding="ascii")
        return Model(path, {}, {}, {})

    monkeypatch.setattr(model_cache, "load_model", prepare)
    geometry_a = {"geometry": {"mesh_deflection": 1.0}}
    geometry_b = {"geometry": {"mesh_deflection": 2.0}}
    initial = cache.get(str(source), geometry_a)
    assert cache.get(str(source), geometry_a).faces is initial.faces

    source.write_text("larger model", encoding="ascii")
    with pytest.raises(ValueError, match="加载期间"):
        cache.get(str(source), geometry_a)
    updated = cache.get(str(source), geometry_a)
    assert updated.faces is not initial.faces
    assert cache.get(str(source), geometry_b).faces is not updated.faces
    same_geometry_new_rules = {
        "geometry": {"mesh_deflection": 2.0},
        "features": {"水口": {"max_width": 9.0}},
    }
    assert cache.get(str(source), same_geometry_new_rules).faces is (
        cache.get(str(source), geometry_b).faces)
    assert len(calls) == 4
