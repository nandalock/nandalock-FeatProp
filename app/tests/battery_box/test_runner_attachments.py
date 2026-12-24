import math
from types import SimpleNamespace

import numpy as np

from semiface import load_params
import semiface.runner_groove as runner_groove
from semiface.runner_groove import GrooveSection, _bridge_exits, _find_attachments


def _face(fid, points):
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    return SimpleNamespace(
        id=fid, stype="bspline", outer_wall=False, facing_down=True,
        area=float(np.prod(np.ptp(points, axis=0)) + 1e-6),
        samples=points, tris=np.empty((0, 3, 3)),
        centroid=points.mean(axis=0))


def _arc_points(y0=0.0, y1=10.0):
    y, theta = np.meshgrid(np.linspace(y0, y1, 5), np.linspace(0, math.pi, 17), indexing="ij")
    return np.stack((5 * np.cos(theta), y, 10 + 5 * np.sin(theta)), axis=2)


def _cap_points():
    phi, theta = np.meshgrid(np.linspace(0, math.pi / 2, 9), np.linspace(0, math.tau, 33), indexing="ij")
    return np.stack((5 * np.sin(phi) * np.cos(theta), 10 + 5 * np.cos(phi),
                     10 + 5 * np.sin(phi) * np.sin(theta)), axis=2)


def _model(faces, neighbors, edges):
    return SimpleNamespace(
        faces={f.id: f for f in faces},
        neighbors=lambda fid: neighbors.get(fid, []),
        edge=lambda a, b: edges[(a, b)])


def _edge(etype="tangent", length=0.0):
    return SimpleNamespace(etype=etype, length=length)


def _section():
    return GrooveSection(
        radius=5.0, axis=np.array([0.0, 1.0, 0.0]), wrap=math.pi,
        origin=np.array([0.0, 0.0, 10.0]), span=(0.0, 10.0), sampled=True,
        side=np.array([1.0, 0.0, 0.0]), vertical=np.array([0.0, 0.0, 1.0]))


def test_end_cap_is_attached_at_groove_end():
    main, cap = _face(1, _arc_points()), _face(2, _cap_points())
    model = _model([main, cap], {1: [2], 2: [1]},
                   {(1, 2): _edge(length=math.pi * 5), (2, 1): _edge(length=math.pi * 5)})
    attached = _find_attachments(model, {1}, {1: _section()}, load_params(),
                                 np.array([0.0, 0.0, 1.0]), {})
    assert attached == {2: {"role": "end_cap", "from": 1}}


def test_outside_tangent_face_is_not_attached():
    main, cap, outside = _face(1, _arc_points()), _face(2, _cap_points()), _face(3, _arc_points())
    model = _model([main, cap, outside], {1: [2], 2: [1, 3], 3: [2]},
                   {(1, 2): _edge(length=math.pi * 5), (2, 1): _edge(length=math.pi * 5),
                    (2, 3): _edge(length=2.0), (3, 2): _edge(length=2.0)})
    attached = _find_attachments(model, {1}, {1: _section()}, load_params(),
                                 np.array([0.0, 0.0, 1.0]), {})
    assert attached == {}


def test_junction_wall_strip_is_attached():
    main1, main2 = _face(1, _arc_points()), _face(2, _arc_points())
    strip = _face(3, _arc_points(0.0, 2.0)[:, 8:10, :])
    model = _model([main1, main2, strip], {1: [3], 2: [3], 3: [1, 2]},
                   {(1, 3): _edge(length=5.0), (3, 1): _edge(length=5.0),
                    (2, 3): _edge(length=5.0), (3, 2): _edge(length=5.0)})
    attached = _find_attachments(model, {1, 2}, {1: _section(), 2: _section()}, load_params(),
                                 np.array([0.0, 0.0, 1.0]), {})
    assert attached == {3: {"role": "wall_transition", "from": 1}}


def test_wall_strip_may_border_the_surrounding_face():
    main = _face(1, _arc_points())
    strip = _face(2, _arc_points(0.0, 2.0)[:, 8:10, :])
    outside = _face(3, _arc_points(2.0, 10.0))
    model = _model([main, strip, outside], {1: [2], 2: [1, 3], 3: [2]},
                   {(1, 2): _edge(length=5.0), (2, 1): _edge(length=5.0),
                    (2, 3): _edge(length=5.0), (3, 2): _edge(length=5.0)})
    attached = _find_attachments(model, {1}, {1: _section()}, load_params(),
                                 np.array([0.0, 0.0, 1.0]), {})
    assert attached == {2: {"role": "wall_transition", "from": 1}}


def test_bridge_crosses_unfitted_transition_to_next_section(monkeypatch):
    monkeypatch.setattr(runner_groove, "_seam_evidence", lambda *a, **k: True)
    main, bridge, target = _face(1, _arc_points()), _face(2, _arc_points()), _face(3, _arc_points())
    model = _model([main, bridge, target], {1: [2], 2: [1, 3], 3: [2]},
                   {(1, 2): _edge(length=20.0), (2, 1): _edge(length=20.0),
                    (2, 3): _edge(length=20.0), (3, 2): _edge(length=20.0)})
    first = GrooveSection(
        radius=5.0, axis=np.array([1.0, 0.0, 0.0]), wrap=math.pi,
        origin=np.array([0.0, 0.0, 10.0]), span=(-10.0, 10.0), sampled=True,
        side=np.array([0.0, 1.0, 0.0]), vertical=np.array([0.0, 0.0, 1.0]))
    second = GrooveSection(
        radius=5.0, axis=np.array([0.0, 1.0, 0.0]), wrap=math.pi,
        origin=np.array([0.0, 0.0, 10.0]), span=(0.0, 10.0), sampled=False,
        side=np.array([1.0, 0.0, 0.0]), vertical=np.array([0.0, 0.0, 1.0]))
    sections = {1: first, 3: second}
    profiles = {1: first, 2: None, 3: second}
    result, = _bridge_exits(model, 1, 2, first, profiles, sections, load_params(),
                            np.array([0.0, 0.0, 1.0]), {})
    assert result is not None
    found, found_section, path, group = result
    assert found == 3 and found_section is second
    assert path == [2] and group == {2}
