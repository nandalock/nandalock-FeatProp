"""构造单件几何，不依赖外部 STEP、面序、颜色或现场服务。"""
from types import SimpleNamespace

import numpy as np
import pytest
from OCP.gp import gp_Pnt, gp_Ax2, gp_Dir
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder

from semiface import load_params
from semiface.geometry import build_model
from semiface.session import Session


def box(a, b):
    return BRepPrimAPI_MakeBox(gp_Pnt(*a), gp_Pnt(*b)).Shape()


def cut(a, b):
    return BRepAlgoAPI_Cut(a, b).Shape()


def make_session(length=15, step=False):
    shape = box((0, 0, 0), (100, 100, 40))
    if step:
        shape = cut(shape, box((-1, -1, 39), (101, 12, 41)))
    else:
        shape = cut(shape, box((38, -1, 28), (62, length, 41)))
        axis = gp_Ax2(gp_Pnt(50, -1, 28), gp_Dir(0, 1, 0))
        shape = cut(shape, BRepPrimAPI_MakeCylinder(axis, 5, length+10).Shape())
    params = load_params()
    m = build_model(shape, params, path="clearance")
    return Session(m, params, text_groups=[], slope={})


def relief_session(*, start=-1, depth=12, with_band=False):
    shape = box((0, 0, 0), (100, 100, 40))
    shape = cut(shape, box((38, start, 40-depth), (62, 15, 41)))
    if with_band:
        shape = cut(shape, box((-1, 88, 39), (101, 101, 41)))
    params = load_params()
    return Session(build_model(shape, params, path="open-notch"), params, text_groups=[], slope={})


def test_no_hole_local_relief_follows_band_and_is_independently_editable():
    s = relief_session(with_band=True)
    candidates = s.find_clearance_seeds()["candidates"]
    assert [g["kind"] for g in candidates] == ["外围退让带", "局部退让"]
    first, last = candidates
    assert not last["reference_faces"]
    assert last["relief_depth"] == pytest.approx(12)
    evidence = last["relief_evidence"]
    assert evidence["open_neighbors"] and evidence["upper_supports"]
    assert evidence["platform_faces"] == [last["face"]]
    assert len(evidence["wall_faces"]) == 3
    assert last["face"] not in s.grow_clearances(
        [first["face"]], include_local_relief=False)["paint_faces"]
    s.discard()
    s.grow_clearances([last["face"]])
    assert s.confirm()["status"] == "saved"
    assert s.find_clearance_seeds()["seeds"] == [first["face"]]


def test_local_relief_checkbox_controls_batch_only():
    s = relief_session(with_band=True)
    band, local = s.find_clearance_seeds()["seeds"]
    seeds = s.find_clearance_seeds(band)["seeds"]
    assert seeds == [band]
    single = s.grow(band, "避空面", manual=True)
    assert local not in single["paint_faces"]
    s.discard()
    off = s.grow_clearances([local, band], include_local_relief=False)
    assert off["paint_faces"] == single["paint_faces"]
    assert off["seed_face_id"] == band
    assert off["attributes"]["local_relief_faces"] == []
    assert off["attributes"]["include_local_relief"] is False
    s.discard()
    on = s.grow_clearances(seeds)
    added = set(on["paint_faces"]) - set(off["paint_faces"])
    assert local in added
    assert on["attributes"]["local_relief_faces"] == sorted(added)
    assert on["attributes"]["include_local_relief"] is True
    assert local not in s.edit(remove=[local])["attributes"]["local_relief_faces"]
    s.discard()
    assert s.grow_clearances(seeds, removed_seeds=[local])["paint_faces"] == off["paint_faces"]
    s.discard()
    with pytest.raises(ValueError, match="勾选局部避空"):
        s.grow_clearances([local], include_local_relief=False)
    assert s.draft is None


def test_closed_pocket_and_missing_retreat_are_not_clearances():
    assert not relief_session(start=2).find_clearance_seeds()["seeds"]
    assert not relief_session(depth=2).find_clearance_seeds()["seeds"]


@pytest.mark.parametrize("feature", ["行位槽", "镶件位", "胶位面", "虎口", "分型面"])
def test_confirmed_floor_cannot_be_reused_as_local_relief(feature):
    s = relief_session()
    seed, = s.find_clearance_seeds()["seeds"]
    s.labels[seed] = feature
    assert not s.find_clearance_seeds()["seeds"]


def test_slide_membership_does_not_block_its_own_reliable_chamfer():
    s = make_session(step=True)
    body, bevel = sorted(s.m.faces)[:2]
    s.labels.update(dict.fromkeys([body, bevel], "行位槽"))
    s.records["test"] = {"feature_type": "行位槽", "slide_frame": {"mode": "blind"},
                         "slide_body_face_ids": [body, bevel],
                         "clearance_reliable_seed_faces": [bevel]}
    ctx, = s.clearance_slide_contexts()
    assert ctx["body_faces"] == [body]
    assert ctx["reliable_seeds"] == [bevel]
    assert s.labels[bevel] == "行位槽"
    assert s.records["test"]["slide_body_face_ids"] == [body, bevel]


def test_side_opening_reference_and_both_platforms():
    s = make_session()
    cyl = next(i for i, f in s.m.faces.items() if f.stype == "cylinder")
    s.labels[cyl] = "孔"
    r = s.grow(cyl, "避空面")
    attrs = r["attributes"]
    assert attrs["reference_faces"] == [cyl]
    assert len(attrs["body_faces"]) == 2 and len(attrs["wall_faces"]) == 3
    assert cyl not in r["paint_faces"]
    s.discard()
    for i in r["paint_faces"]:
        assert s.grow(i, "避空面")["paint_faces"] == r["paint_faces"]
        s.discard()
    seeds = s.find_clearance_seeds(cyl)["seeds"]
    assert len(seeds) == 1 and seeds[0] in attrs["body_faces"]
    assert s.grow_clearances(seeds + [cyl])["paint_faces"] == r["paint_faces"]
    with pytest.raises(ValueError, match="确认或放弃"):
        s.grow_clearances(seeds)
    removed = attrs["wall_faces"][0]
    assert removed not in s.edit(remove=[removed])["attributes"]["wall_faces"]
    s.confirm()
    assert removed not in s.labels and s.labels[cyl] == "孔"
    assert not s.find_clearance_seeds()["seeds"]


def test_long_guide_floor_rejected():
    s = make_session(length=45)
    assert not s.find_clearance_seeds()["seeds"]


def test_band_stops_at_contact_and_preserves_chamfer_membership():
    s = make_session(step=True)
    item, = s.find_clearance_seeds()["candidates"]
    assert item["step_height"] == pytest.approx(1.0)
    seed = item["face"]
    s.multi_labels[seed] = ["倒角"]
    result = s.grow_clearances([seed])
    assert len(result["paint_faces"]) == 2
    assert all(s.m.faces[i].zmin == 39 for i in result["paint_faces"])
    s.confirm()
    assert set(s.multi_labels[seed]) == {"倒角", "避空面"}


def test_invalid_seed_cannot_partially_expand():
    s = make_session(step=True)
    top = max(s.m.faces, key=lambda i: s.m.faces[i].centroid[2])
    with pytest.raises(ValueError, match="未找到避空结构"):
        s.grow_clearances(s.find_clearance_seeds()["seeds"] + [top])
    assert s.draft is None


def test_slide_rim_requires_confirmed_guide_and_connected_bevels():
    from types import SimpleNamespace
    from semiface.clearance import ClearanceIndex
    # Two small bevels share a guide. A separate bevel cannot start a chain.
    neighbors = {1: [2, 3, 4], 2: [1, 3, 5], 3: [1, 2, 5], 4: [1, 5], 5: [2, 3, 4]}
    idx = ClearanceIndex.__new__(ClearanceIndex)
    idx.cfg = load_params()["features"]["避空面"]
    idx.short, idx.tol = 100., .01
    idx.regions, idx.labels = [], {}
    idx.free = {2, 3, 4}
    idx.faces = {i: SimpleNamespace(area=10.) for i in neighbors}
    idx.model = SimpleNamespace(neighbors=neighbors.get,
                                edge=lambda i, j: SimpleNamespace(length=10., bend_deg=45.))
    idx._slide_rims()
    assert not idx.regions
    idx.labels[1] = "行位槽"
    idx._slide_rims()
    group, = idx.regions
    assert set(group.roles) == {2, 3}
    assert idx.search(1)["seeds"] == [group.seed]


def test_slide_seed_chamfers_group_without_bevel_checks():
    from types import SimpleNamespace
    from semiface.clearance import ClearanceIndex
    neighbors = {1: [2, 5], 2: [1, 3], 3: [2, 4], 4: [3, 5], 5: [1, 4]}
    idx = ClearanceIndex.__new__(ClearanceIndex)
    idx.cfg = load_params()["features"]["避空面"]
    idx.tol = .01
    idx.regions = []
    idx.labels = {1: "行位槽", 5: "行位槽"}
    idx.slide_seeds = (2, 3, 4)
    idx.faces = {i: SimpleNamespace(area=10.) for i in neighbors}
    idx.model = SimpleNamespace(neighbors=neighbors.get,
                                edge=lambda i, j: SimpleNamespace(length=10.))
    idx._slide_seeds()
    group, = idx.regions
    assert group.kind == "行位槽口窄边" and group.auto
    assert set(group.roles) == {2, 3, 4}
    assert set(group.roles.values()) == {"chamfer"}
    assert group.slides == (1, 5)
    found = idx.search(2)
    assert found["seeds"] == [group.seed]
    assert found["candidates"][0]["auto"] is True


def test_clearance_status_warns_without_slide_without_blocking():
    s = make_session(step=True)
    status = s.clearance_status()
    assert status["slide_ready"] is False
    assert status["slide_seed_faces"] == []
    assert "行位槽" in status["warning"] and "可以继续" in status["warning"]

    item, = s.find_clearance_seeds()["candidates"]
    seed = item["face"]
    found = s.find_clearance_seeds(seed)
    assert found["slide_ready"] is False
    assert found["slide_warning"] == status["warning"]
    assert found["slide_seed_faces"] == []

    draft = s.grow_clearances([seed])
    assert draft["attributes"]["slide_ready"] is False
    assert any("行位槽" in text for text in draft["warnings"])
    s.discard()

    s.global_slide = {"status": "preview"}
    pending = s.clearance_status()
    assert pending["slide_ready"] is False
    assert pending["slide_preview_pending"] is True
    assert "尚未确认" in pending["warning"]
    s.global_slide = None

    s.labels[seed] = "行位槽"
    ready = s.clearance_status()
    assert ready["slide_ready"] is True
    assert ready["warning"] is None


def test_slide_chamfer_faces_become_automatic_clearance_seeds():
    s = make_session(step=True)
    item, = s.find_clearance_seeds()["candidates"]
    band_seed = item["face"]
    band_paint = set(s.grow_clearances([band_seed])["paint_faces"])
    s.discard()

    auto = next(i for i in sorted(s.m.faces)
                if s.m.faces[i].outer_wall and abs(s.m.faces[i].nz) < 0.1)
    s.labels[auto] = "行位槽"
    s.multi_labels[auto] = ["行位槽", "倒角"]
    s.records["R-SLIDE"] = {"feature_type": "行位槽",
                            "clearance_seed_face_ids": [auto],
                            "chamfer_face_ids": [auto]}

    assert s.clearance_labels().get(auto) is None
    status = s.clearance_status()
    assert status["slide_ready"] is True
    assert status["slide_seed_faces"] == [auto]

    one = s.find_clearance_seeds(auto)
    assert one["seeds"] == [auto]
    assert one["candidates"][0]["auto"] is True
    found = s.find_clearance_seeds()
    assert set(found["seeds"]) == {band_seed, auto}
    auto_item = next(c for c in found["candidates"] if c["face"] == auto)
    assert auto_item["auto"] is True and auto_item["face_count"] == 1

    only_auto = s.grow_clearances([])
    assert only_auto["paint_faces"] == [auto]
    assert only_auto["attributes"]["slide_seed_faces"] == [auto]
    s.discard()

    combined = s.grow_clearances([band_seed])
    assert set(combined["paint_faces"]) == band_paint | {auto}
    assert combined["attributes"]["slide_seed_faces"] == [auto]
    s.discard()

    direct = s.grow(band_seed, "避空面", manual=True)
    assert set(direct["paint_faces"]) == band_paint | {auto}
    assert direct["attributes"]["slide_seed_faces"] == [auto]
    s.discard()

    s.grow_clearances([band_seed])
    result = s.confirm()
    assert result["status"] == "saved"
    assert "避空面" in s.multi_labels[auto]
    assert auto not in s.clearance_slide_seed_faces()


def test_manual_removed_auto_seed_persists_until_explicitly_readded():
    s = make_session(step=True)
    item, = s.find_clearance_seeds()["candidates"]
    band_seed = item["face"]
    auto = next(i for i in sorted(s.m.faces)
                if s.m.faces[i].outer_wall and abs(s.m.faces[i].nz) < 0.1)
    s.labels[auto] = "行位槽"
    s.multi_labels[auto] = ["行位槽", "倒角"]
    s.records["R-SLIDE"] = {"feature_type": "行位槽",
                            "clearance_seed_face_ids": [auto],
                            "chamfer_face_ids": [auto]}

    first = s.grow_clearances([band_seed], removed_seeds=[auto])
    assert auto not in first["paint_faces"]
    assert first["attributes"]["removed_seed_faces"] == [auto]
    assert first["attributes"]["reliable_seed_faces"] == []
    assert band_seed in first["attributes"]["manual_seed_faces"]
    s.discard()

    again = s.grow_clearances([band_seed])
    assert auto not in again["paint_faces"]
    assert again["attributes"]["removed_seed_faces"] == [auto]
    s.discard()

    readd = s.grow_clearances([auto])
    assert readd["paint_faces"] == [auto]
    assert readd["attributes"]["removed_seed_faces"] == []
    assert readd["attributes"]["reliable_seed_faces"] == [auto]
    s.discard()


def _fake_frame():
    from semiface.slide_groove import SlideFrame
    return SlideFrame(
        seed=1, D=np.array([1.0, 0.0, 0.0]), A=np.array([0.0, 1.0, 0.0]),
        B=np.array([0.0, 0.0, 1.0]), d_min=0.0, d_max=100.0, a_min=0.0,
        a_max=50.0, b_floor=-20.0, b_top=0.0, floor_faces=[1], wall_faces=[],
        end_wall_faces=[], axis_source="test", axis_evidence={}, confidence=1.0,
        width_margin=0.25, length_margin=0.5, top_margin=0.5,
        hole_opening_depth=2.0, mode="lateral", flags={})


class _FakeModel:
    def __init__(self, faces, links, edges=None):
        self.faces = faces
        self._adj = {i: [] for i in faces}
        self._edges = {}
        for a, b, length, etype in links:
            self._adj.setdefault(a, []).append(b)
            self._adj.setdefault(b, []).append(a)
            self._edges[(min(a, b), max(a, b))] = SimpleNamespace(
                length=length, etype=etype, bend_deg=0.0)
        for key, value in (edges or {}).items():
            self._edges[key] = value

    def neighbors(self, fid):
        return self._adj.get(fid, [])

    def edge(self, a, b):
        return self._edges[(min(a, b), max(a, b))]


def _fake_face(fid, box, *, normal=(0.0, 0.0, 1.0), area=1.0, stype="plane",
               outer=False, concave=False, fillet=False, axis_dir=None):
    x0, x1, y0, y1, z0, z1 = box
    tri = np.array([[[x0, y0, z0], [x1, y0, z0], [x0, y1, z1]],
                    [[x1, y0, z0], [x1, y1, z1], [x0, y1, z1]]], dtype=float)
    return SimpleNamespace(
        id=fid, stype=stype, area=area, normal=np.asarray(normal, dtype=float),
        centroid=np.array([(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]),
        tris=tri, samples=tri.reshape(-1, 3),
        sample_normals=np.tile(np.asarray(normal, dtype=float), (6, 1)),
        bbox_min=np.array([x0, y0, z0], dtype=float),
        bbox_max=np.array([x1, y1, z1], dtype=float),
        outer_wall=outer, concave=concave, fillet=fillet, axis_dir=axis_dir,
        zmin=z0, zmax=z1, nz=normal[2])


def test_boundary_chamfers_split_reliable_pending_and_exclude_hole(monkeypatch):
    from semiface import chamfer as chamfer_mod
    from semiface.slide_groove import collect_boundary_chamfers
    faces = {
        1: _fake_face(1, (0, 10, 0, 10, -20, -18), area=100.0),
        2: _fake_face(2, (10, 12, 0, 8, -12, -10), area=4.0, normal=(0.7, 0.0, 0.7)),
        3: _fake_face(3, (10, 12, 1, 2, -19.5, -18.5), area=1.0, stype="cone",
                      axis_dir=np.array([0.0, 0.0, 1.0])),
        4: _fake_face(4, (10, 11, 8, 9, -11, -10), area=2.0, normal=(0.5, 0.5, 0.7)),
        5: _fake_face(5, (10, 12, 2, 3, -9, -8), area=2.0, outer=True),
        6: _fake_face(6, (10, 80, 0, 45, -10, 0), area=500.0),
    }
    model = _FakeModel(faces, [(1, 2, 5.0, "convex"), (1, 3, 1.0, "convex"),
                               (1, 4, 1.0, "convex"), (1, 5, 2.0, "convex"),
                               (1, 6, 20.0, "convex")])

    def fake_measure(m, params, fid, *, cp_override=None, include_outer=True):
        if cp_override is None and fid == 2:
            return {"type": "斜倒角", "width": 1.2, "length": 8.0,
                    "fit_quality": 1.0, "width_cv": 0.0, "angles_deg": [45, 45],
                    "radius": None, "convex": True, "support_a": (1,),
                    "support_b": (20,)}
        if cp_override is not None and fid == 4:
            return {"type": "斜倒角", "width": 1.1, "length": 3.0,
                    "fit_quality": 0.8, "width_cv": 0.0, "angles_deg": [45, 45],
                    "radius": None, "convex": True, "support_a": (1,),
                    "support_b": (21,)}
        return None

    monkeypatch.setattr(chamfer_mod, "measure_chamfer_face", fake_measure)
    result = collect_boundary_chamfers(model, _fake_frame(), {1}, load_params(), {})
    assert result["reliable"] == [2]
    assert result["pending"] == [4]
    assert 3 not in result["reliable"] + result["pending"]   # 孔口倒角排除
    assert 5 not in result["reliable"] + result["pending"]   # 外壁停止
    assert 6 not in result["reliable"] + result["pending"]   # 大面积主体面停止
    assert result["details"]["2"]["category"] == "reliable"
    assert result["details"]["4"]["category"] == "pending"


def test_continuous_clearance_bfs_expands_transitions_and_stops(monkeypatch):
    from semiface import clearance as clearance_mod
    from semiface.clearance import ClearanceIndex
    from semiface.slide_groove import frame_to_dict, frame_from_dict, slide_link_config

    faces = {
        1: _fake_face(1, (0, 10, 0, 10, -20, -18), area=100.0),
        2: _fake_face(2, (10, 12, 10, 30, -10, -8), area=4.0, normal=(0, 1, 0)),
        3: _fake_face(3, (12, 14, 10, 30, -10, -8), area=4.0, normal=(0, 1, 0)),
        4: _fake_face(4, (14, 15, 10, 11, -10, -9), area=0.5, normal=(0, 1, 0)),
        5: _fake_face(5, (20, 22, 10, 30, -10, -8), area=4.0, normal=(0, 1, 0)),
        6: _fake_face(6, (12, 13, 30, 45, -10, 0), area=180.0, normal=(0, 1, 0)),
        7: _fake_face(7, (10, 12, 1, 2, -19.5, -18.5), area=1.0, stype="cone",
                      axis_dir=np.array([0.0, 0.0, 1.0])),
        8: _fake_face(8, (2, 3, 2, 3, -9, -8), area=1.0, normal=(0, 1, 0)),
        9: _fake_face(9, (30, 32, 10, 30, -10, -8), area=4.0, normal=(0, 1, 0)),
    }
    links = [
        (1, 2, 4.0, "concave"),
        (2, 3, 8.0, "tangent"),
        (3, 4, 2.0, "tangent"),
        (4, 5, 2.0, "tangent"),
        (3, 6, 10.0, "convex"),
        (2, 7, 1.0, "convex"),
        (2, 8, 1.0, "convex"),
    ]
    model = _FakeModel(faces, links)

    def fake_measure(m, params, fid, *, cp_override=None, include_outer=True):
        if fid in (2, 3, 5):
            width = {2: 1.5, 3: 1.7, 5: 1.8}[fid]
            return {"type": "斜倒角", "width": width, "length": 8.0,
                    "fit_quality": 1.0, "width_cv": 0.0, "angles_deg": [45, 45],
                    "radius": None, "convex": True, "support_a": (1,),
                    "support_b": (20,)}
        return None

    monkeypatch.setattr(clearance_mod, "measure_chamfer_face", fake_measure)
    frame = _fake_frame()
    frame = frame_from_dict(frame_to_dict(frame))
    idx = ClearanceIndex.__new__(ClearanceIndex)
    idx.model, idx.faces = model, faces
    idx.params = load_params()
    idx.cfg = idx.params["features"]["避空面"]
    idx.link_cfg = slide_link_config(idx.params)
    idx.tol = 0.01
    idx.labels = {}
    idx.removed_seeds = {8}
    idx._chamfer_cache = {}
    inst = {
        "slide_id": "SLIDE-1", "frame": frame, "body_faces": [1],
        "reliable_seeds": [2, 5], "pending_seeds": [9], "details": {},
    }
    result = idx._expand_slide_instance(inst, {1})
    assert result is not None
    assert set(result["network_faces"]) == {2, 3, 4, 5}
    assert result["basis"][2]["category"] == "reliable_seed"
    assert result["basis"][3]["category"] == "continuous_chamfer"
    assert result["basis"][4]["category"] == "connector"
    assert result["basis"][5]["category"] == "reliable_seed"
    assert 6 not in result["network_faces"]   # 大面积主体面
    assert 7 not in result["network_faces"]   # 孔口倒角
    assert 8 not in result["network_faces"]   # 人工删除的自动种子
    assert result["pending_seeds"] == [9]
    assert result["diagnostics"].get(6) == "LARGE_MAIN_FACE"
    assert result["diagnostics"].get(7) == "HOLE_CHAMFER"
    assert result["diagnostics"].get(8) == "MANUAL_REMOVED_SEED"


def test_round_chamfer_uses_relative_width_and_area_allowance(monkeypatch):
    from semiface import clearance as clearance_mod
    from semiface.clearance import ClearanceIndex
    from semiface.slide_groove import frame_to_dict, frame_from_dict, slide_link_config

    faces = {
        1: _fake_face(1, (0, 10, 0, 10, -20, -18), area=100.0),
        2: _fake_face(2, (10, 12, 10, 30, -10, -8), area=4.0, normal=(0, 1, 0)),
        3: _fake_face(3, (12, 14, 10, 30, -10, -8), area=4.0, normal=(0, 1, 0)),
        4: _fake_face(4, (14, 16, 10, 30, -10, -8), area=110.0, normal=(0, 1, 0)),
        5: _fake_face(5, (16, 18, 10, 30, -10, -8), area=4.0, normal=(0, 1, 0)),
    }
    links = [(1, 2, 4.0, "concave"), (2, 3, 8.0, "tangent"),
             (3, 4, 2.0, "tangent"), (4, 5, 2.0, "tangent")]
    model = _FakeModel(faces, links)

    def fake_measure(m, params, fid, *, cp_override=None, include_outer=True):
        if fid == 2:
            return {"type": "斜倒角", "width": 2.5, "length": 8.0,
                    "fit_quality": 1.0, "width_cv": 0.0, "angles_deg": [45, 45],
                    "radius": None, "convex": False, "support_a": (1,),
                    "support_b": (20,)}
        if fid in (3, 4):
            return {"type": "圆倒角", "width": 3.4, "length": 8.0,
                    "fit_quality": 1.0, "width_cv": 0.0, "angles_deg": None,
                    "radius": 3.0, "convex": False, "support_a": (2,),
                    "support_b": (20,)}
        if fid == 5:
            return {"type": "圆倒角", "width": 3.8, "length": 8.0,
                    "fit_quality": 1.0, "width_cv": 0.0, "angles_deg": None,
                    "radius": 3.0, "convex": False, "support_a": (4,),
                    "support_b": (20,)}
        return None

    monkeypatch.setattr(clearance_mod, "measure_chamfer_face", fake_measure)
    frame = frame_from_dict(frame_to_dict(_fake_frame()))
    idx = ClearanceIndex.__new__(ClearanceIndex)
    idx.model, idx.faces = model, faces
    idx.params = load_params()
    idx.cfg = idx.params["features"]["避空面"]
    idx.link_cfg = slide_link_config(idx.params)
    idx.tol = 0.01
    idx.labels = {}
    idx.removed_seeds = set()
    idx._chamfer_cache = {}
    inst = {"slide_id": "SLIDE-1", "frame": frame, "body_faces": [1],
            "reliable_seeds": [2], "pending_seeds": [], "details": {}}
    result = idx._expand_slide_instance(inst, {1})
    assert set(result["network_faces"]) == {2, 3, 4}
    assert result["basis"][3]["type"] == "圆倒角"
    assert result["basis"][4]["type"] == "圆倒角"
    assert 5 not in result["network_faces"]


def test_region_transition_expansion_handles_split_connectors_and_stops():
    from semiface.clearance import ClearanceIndex, Region
    normal_a = (0.0, 0.75, 0.66)
    normal_b = (0.5, 0.1, 0.8)
    faces = {
        1: _fake_face(1, (0, 10, 0, 10, -20, -18), area=100.0),
        2: _fake_face(2, (0, 10, 20, 30, 0, 1), normal=(0.0, 0.0, 1.0), area=10.0),
        3: _fake_face(3, (10, 12, 0, 4, 0, 2), normal=normal_a, area=4.0),
        4: _fake_face(4, (14, 16, 0, 4, 0, 2), normal=(0.0, 0.7, 0.7), area=4.0),
        5: _fake_face(5, (12, 22, 0, 1, 0, 1), normal=normal_a, area=8.0),
        6: _fake_face(6, (10, 11, 30, 40, 1, 2), normal=(0.0, 0.0, 1.0), area=5.0),
        7: _fake_face(7, (20, 30, 40, 41, 0, 1), normal=normal_b, area=8.0),
        8: _fake_face(8, (20, 30, 98, 99, 0, 1), normal=normal_b, area=8.0),
        9: _fake_face(9, (12, 13, 4, 5, 0, 1), normal=normal_b, area=1.0),
        10: _fake_face(10, (20, 40, 10, 11, 0, 1), normal=normal_b, area=10.0),
    }
    links = [
        (3, 5, 1.0, "tangent"),
        (2, 6, 1.0, "tangent"),
        (2, 7, 1.0, "tangent"),
        (2, 8, 1.0, "tangent"),
        (3, 9, 1.0, "convex"),
        (4, 9, 1.0, "convex"),
        (3, 10, 1.0, "convex"),
        (4, 10, 1.0, "convex"),
    ]
    model = _FakeModel(faces, links)
    model.bbox_min = np.array([-100.0, -100.0, 0.0])
    model.bbox_max = np.array([100.0, 100.0, 100.0])
    params = load_params()
    idx = ClearanceIndex.__new__(ClearanceIndex)
    idx.model, idx.faces = model, faces
    idx.cfg = params["features"]["避空面"]
    idx.tol = 0.01
    idx.short = 200.0
    r0 = Region("外围退让带", 1, {1: "body", 2: "wall", 3: "chamfer"}, 1.0)
    r1 = Region("外围退让带", 4, {4: "chamfer"}, 1.0)
    idx.regions = [r0, r1]
    idx._expand_region_transitions()

    assert r0.roles[5] == "chamfer"
    assert r0.basis[5]["category"] == "split_continuation"
    assert r0.roles[7] == "wall"
    assert r0.basis[7]["category"] == "tangent_transition"
    assert 6 not in r0.roles      # 水平面不延续
    assert 8 not in r0.roles      # 靠近模型 XY 外框的内部过渡不扩展
    assert r0.roles[9] == "chamfer" and r1.roles[9] == "chamfer"
    assert r0.basis[9]["category"] == "connector"
    assert 10 not in r0.roles and 10 not in r1.roles   # 细长面不做紧凑连接


def _tangent_arc_index(*, support_roles=(), relief_edges=None):
    from types import SimpleNamespace
    from semiface.clearance import ClearanceIndex, Region
    faces = {
        1: _fake_face(1, (0, 10, 0, 10, 0, 2), area=100.0),
        20: _fake_face(20, (20, 60, 10, 50, 0, 2), area=32.0,
                       normal=(0.5, 0.1, 0.8)),
        3: _fake_face(3, (20, 60, 50, 90, 0, 4), area=100.0,
                      normal=(0.0, 0.0, 1.0)),
        4: _fake_face(4, (20, 60, -30, 10, 0, 4), area=100.0,
                      normal=(0.0, 0.0, 1.0)),
        5: _fake_face(5, (60, 90, 10, 50, 0, 4), area=100.0,
                      normal=(0.0, 0.0, 1.0)),
        6: _fake_face(6, (60, 90, 50, 90, 0, 4), area=100.0,
                      normal=(0.0, 0.0, 1.0)),
    }
    links = [
        (1, 20, 2.0, "tangent"),   # 短边连接已识别区域
        (20, 3, 30.0, "tangent"),  # 长边 1 -> 主体面
        (20, 4, 30.0, "tangent"),  # 长边 2 -> 主体面
        (20, 5, 2.0, "tangent"),   # 另一短边
        (20, 6, 30.0, "tangent"),  # 被阻断面的后续邻面
    ]
    model = _FakeModel(faces, links, edges=relief_edges or {})
    model.bbox_min = np.array([-100.0, -100.0, 0.0])
    model.bbox_max = np.array([100.0, 100.0, 100.0])
    params = load_params()
    idx = ClearanceIndex.__new__(ClearanceIndex)
    idx.model, idx.faces = model, faces
    idx.cfg = params["features"]["避空面"]
    idx.tol = 0.01
    idx.short = 200.0
    roles = {1: "body"}
    roles.update({f: "chamfer" for f in support_roles})
    r0 = Region("行位槽连续倒角", 1, roles, 1.0)
    idx.regions = [r0]
    return idx, r0


def test_tangent_short_edge_fillet_needs_clearance_support_or_relief():
    from types import SimpleNamespace
    # 只通过短边接已识别区域，两条长边各接未归入避空的大主体面，且没有
    # 非相切折角：按分型圆角/过渡处理，不入避空且阻断后续面。
    idx, r0 = _tangent_arc_index()
    idx._expand_region_transitions()
    assert 20 not in r0.roles
    assert 6 not in r0.roles
    rejected = idx.transition_blocked[20]
    assert rejected["reason_code"] == "TANGENT_SHORT_EDGE_BRIDGE"
    assert rejected["review"] == "SHORT_EDGE_ONLY_BRIDGE"
    assert rejected["long_support_region_count"] == 0
    assert rejected["long_edge_ratio"] >= 0.5
    assert rejected["short_contact_ratio"] <= 0.35

    # 两条长边对应的支撑面已经在避空区域：允许纳入。
    idx_ok, r_ok = _tangent_arc_index(support_roles=(3, 4))
    idx_ok._expand_region_transitions()
    assert r_ok.roles[20] == "chamfer"
    item = r_ok.basis[20]
    assert item["category"] == "tangent_transition"
    assert item["tangent_review"]["review"] == "LONG_EDGE_CLEARANCE_SUPPORT"
    assert not idx_ok.transition_blocked

    # 长边存在明确折角（退让台阶/壁面证据）：允许纳入。
    relief = {(3, 20): SimpleNamespace(length=30.0, etype="concave", bend_deg=15.0)}
    idx_relief, r_relief = _tangent_arc_index(relief_edges=relief)
    idx_relief._expand_region_transitions()
    assert r_relief.roles[20] == "chamfer"
    review = r_relief.basis[20]["tangent_review"]
    assert review["review"] == "RELIEF_STRUCTURE_FOLD"
    assert review["max_fold_deg"] >= 10.0
