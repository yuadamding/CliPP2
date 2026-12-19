"""Opt-in inference must preserve the corrected two-curve lower count."""
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from scipy.stats import binom

from CliPP2 import TumorData, _smf_near as near, smf


DESIGN = smf.SMFDesign(.6, 5, True)


def _data(alt, depth, major=1):
    n = len(alt)

    def col(x):
        return np.broadcast_to(x, n)[:, None]

    return TumorData("test", tuple(map(str, range(n))), ("r",), col(alt), col(depth),
                     col(.6), col(major), col(1))


def test_near_eligibility():
    for case in (_data([5]*800, 7), _data([12]*800+[1], [100]*800+[2049]),
                 _data([12]*800+[1], 100, [1]*800+[2]), _data([10]*800, 100),
                 _data([15]*800, 100, [1]*760+[2]*40)):
        assert smf.assess_smf_near(case, DESIGN) == smf.assess_smf(case, DESIGN)
    case = _data([12], 100)
    assert smf.assess_smf_near(case) == smf.assess_smf(case)


def test_near_interpolation():
    d = 1_000_000
    p = Fraction(1, 2)
    radius, _ = near._localize(475000, d, p)
    assert 2*(radius-1)**2 < 13*d <= 2*radius**2
    w = 2*radius
    knot = 475000//w*w
    for shift in [-1, 0, 1, radius]:
        _, nodes = near._localize(knot+shift, d, p)
        assert sum(weight for _, weight in nodes) == 1
        assert dict(nodes)[float(knot/(p*d))] == Fraction(w-abs(shift), w)
    assert near._localize(449999, d, p) is near._localize(492501, d, p) is None
    assert near._localize(450000, d, p) and near._localize(492500, d, p)
    assert near._localize(95, 200, p) is None  # A+R reaches the clonal floor


def test_near_budget_and_gate():
    delta, b, limit = near._budget(DESIGN)
    assert delta == Fraction(1, 100000) and b == Fraction(1, 600000)
    assert near._budget(replace(DESIGN, nuisance_alpha=.001)) is None
    assert near._budget(replace(DESIGN, alpha=.000009)) is None
    groups = [(np.ones((14, 1)), [800], np.ones(14), np.full(14, .5))]
    assert near._gate(groups, [np.ones((4, 14))], 800, 800, limit) == 761
    assert near._gate(groups, [np.full((4, 14), .9)], 800, 800, limit) == 1
    with pytest.raises(ArithmeticError):
        near._node([(4, np.array([False, True, False, True, False]), 10)], .3, .95, b)


def test_near_promotes_only_threshold():
    a = np.arange(5, 751)
    rng = np.random.default_rng(401)

    def sample(n, p):
        mass = binom.pmf(a, 1000, p)
        return rng.multinomial(n, mass/mass.sum())

    for promoted in (False, True):
        counts = sample(13860, .285) + sample(140, .30)
        data = _data(np.repeat(a, counts), 1000)
        base = smf.assess_smf(data, DESIGN)
        assert base["status"] == "indeterminate"
        result = smf.assess_smf_near(data, DESIGN)
        expected = (dict(base, lower_count=13301, lower_fraction=13301/14000,
                         status="high_supported") if promoted else base)
        assert result == expected


def test_near_failure_keeps_baseline(monkeypatch):
    data = _data(np.random.default_rng(401).binomial(100, .285, 14000), 100)
    base = smf.assess_smf(data, DESIGN)
    assert base["status"] == "indeterminate" and base["lower_count"] > 0
    calls = []

    def fail(*args):
        calls.append(True)
        raise ArithmeticError("uncertified")

    monkeypatch.setattr(near, "_node", fail)
    assert smf.assess_smf_near(data, DESIGN) == base
    assert calls == [True]
