"""流道侧分型面复核：按分型评分与竞争解释的相对高低决定是否自动入队。"""
from types import SimpleNamespace

from semiface import load_params
from semiface import parting_runner as pr


def _index():
    params = load_params()
    p = params["features"]["分型面"]
    runner = 1
    f2, f3, f4 = 2, 3, 4
    neighbors = {runner: [f2], f2: [runner, f4], f3: [runner], f4: [f2]}
    return SimpleNamespace(
        m=SimpleNamespace(neighbors=lambda i: neighbors.get(i, [])),
        f={runner: SimpleNamespace(), f2: SimpleNamespace(), f3: SimpleNamespace(), f4: SimpleNamespace()},
        p=p,
        params=params,
        labels={runner: "流道"},
        allowed={f2, f3, f4},
        patch={f2: 0, f3: 1, f4: 0},
        groups={0: [f2, f4], 1: [f3]},
        rows={
            0: {"width": 100 * p["channel_min_width_ratio"] * 0.258, "area": 2000.0,
                "count": 2, "contact": 0.0, "enclosed": False},
            1: {"width": 100 * p["channel_min_width_ratio"] * 0.258, "area": 1000.0,
                "count": 1, "contact": 0.0, "enclosed": False},
        },
        area={runner: 100.0, f2: 1000.0, f3: 1000.0, f4: 10.0},
        scale=100.0,
        slide_chamfer=set(),
    )


def _patch(monkeypatch, *, mechanical=None, sections=(16, 27, 0.25, 1.0), steps=((), ()), tangent_full=True):
    monkeypatch.setattr(pr, "_mechanical", lambda index, banks, cfg: mechanical or {})
    monkeypatch.setattr(pr, "_sections", lambda index, land, runner, cfg: sections)
    monkeypatch.setattr(pr, "_steps", lambda index, members, runners, cfg: steps)

    def tangent(index, lands, banks, barriers, cfg):
        span = (sum(index.area[i] for i in lands) ** 0.5) * cfg["tangent_span_ratio"]
        return (span if tangent_full else 0.0), sorted(lands)

    monkeypatch.setattr(pr, "_tangent_support", tangent)


def test_relative_score_wins_when_no_competing_interpretation(monkeypatch):
    """分型评分低于旧 75 分绝对门槛，但高于竞争项 0 分时仍自动纳入。"""
    _patch(monkeypatch)
    reviews, barriers = pr.review_banks(_index())
    review = reviews[0]
    assert review["parting"] < 75
    assert max(review["seat"], review["slide"], review["clearance"]) == 0
    assert review["supported"]
    assert 2 not in barriers


def test_higher_competing_score_blocks_parting_seed(monkeypatch):
    """镶件位竞争证据高于分型评分时，不把该组纳入分型面并保护竞争面。"""
    mechanical = {2: {"seat": 80.0, "slide": 0.0, "floors": [2],
                      "seal_count": 1, "fixing_count": 1}}
    _patch(monkeypatch, mechanical=mechanical)
    reviews, barriers = pr.review_banks(_index())
    review = reviews[0]
    assert review["parting"] < 80.0
    assert not review["supported"]
    assert 2 in barriers


def test_parting_winner_clears_prebarrier_when_score_is_higher(monkeypatch):
    """即使局部机械证据达到预保护门槛，分型评分更高时仍按相对竞争纳入。"""
    mechanical = {2: {"seat": 70.0, "slide": 0.0, "floors": [2],
                      "seal_count": 0, "fixing_count": 0}}
    _patch(monkeypatch, mechanical=mechanical, sections=(27, 27, 1.0, 1.0))
    reviews, barriers = pr.review_banks(_index())
    review = reviews[0]
    assert review["parting"] > 70.0
    assert review["supported"]
    assert 2 not in barriers
