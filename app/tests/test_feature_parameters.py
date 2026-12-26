from types import SimpleNamespace as NS

from semiface.feature_parameters import feature_parameters


def _session():
    faces = {i: NS(zmin=z, zmax=z + 3, fillet=False, concave=False, radius=None)
             for i, z in enumerate((0, 0, 100, 100, 200, 200), 1)}
    m = NS(faces=faces, neighbors=lambda i: [i + 1 if i % 2 else i - 1],
           edge=lambda i, j: NS(etype="concave" if i == 1 else "tangent", bend_deg=90))
    return NS(m=m, params={"geometry": {"tangent_tol_deg": 3.0}},
              records={}, chamfer_records={}, slope={"平坦面": list(faces)})


def _rows(session):
    return {r["name"]: r for r in feature_parameters(session)}


def test_disjoint_spans_and_no_draft():
    s = _session()
    s.draft = NS(feature_type="流道")
    rows = _rows(s)
    assert list(rows) == ["平坦面"]
    assert rows["平坦面"]["max_depth"] == 3
    assert rows["平坦面"]["sharp"] and rows["平坦面"]["count"] == 3


def test_different_holes_keep_paired_constraints():
    s = _session()
    for seed, dia, depth in ((1, 10, 40), (3, 5, 8)):
        s.records[seed] = dict(feature_type="孔", paint_face_ids=[seed],
                               attributes=dict(diameter=dia, depth=depth))
    rows = _rows(s)
    hole = rows["孔"]
    assert hole["min_width"] == 5 and hole["max_depth"] == 40
    assert hole["min_r"] is None and not hole["sharp"]
    assert [(x["width"], x["depth"]) for x in hole["cuts"]] == [(10, 40), (5, 8)]
    assert not rows["平坦面"]["sharp"]


def test_split_chamfer_is_not_counted_twice():
    s = _session()
    s.records["seat"] = dict(feature_type="镶件位", paint_face_ids=[1, 2],
                             layer_face_ids=[1], chamfer_face_ids=[2],
                             attributes=dict(floor_width=12, depth=5))
    s.chamfer_records["round"] = dict(written_face_ids=[2], attributes={"dimensions": {"radius": .8}})
    rows = _rows(s)
    assert rows["镶件位"]["min_width"] == 12 and not rows["镶件位"]["sharp"]
    assert rows["倒角"]["min_r"] == .8 and rows["倒角"]["count"] == 1
    assert rows["平坦面"]["count"] == 2
    assert _rows(s) == rows
