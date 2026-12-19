"""Standalone read evidence, independent of clustering and selected capacity."""
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from CliPP2 import TumorData, smf
from CliPP2.smf import SMFDesign, _invert, _support, _tables, assess_smf


DESIGN = SMFDesign(purity_lower=.6, min_alt=1, independent_binomial=True,
                   alpha=.05, nuisance_alpha=0.)


def _data(alt, depth=100, major=1, **flags):
    a = np.asarray(alt)
    if a.ndim == 1:
        a = a[:, None]
    ones = np.ones_like(a)
    return TumorData("case", tuple(map(str, range(len(a)))), tuple(map(str, range(a.shape[1]))),
                     a, depth*ones, .6*ones, major*ones, ones, **flags)


def _withheld(result):
    assert result["status"] == "not_assessed" and result["reason"]
    assert result["lower_count"] is result["lower_fraction"] is None


def test_smf_retention_and_declared_ascertainment():
    # The CP gate drops ALT 0 and 76, not 75. Neither excluded nor missing reads count.
    data = _data([5, 75, 0, 76, 3, 0], depth=np.array([100]*5 + [0])[:, None],
                 input_excluded=np.array([False]*4 + [True, False])[:, None],
                 count_observed=np.array([True]*5 + [False])[:, None])
    result = assess_smf(data, replace(DESIGN, min_alt=5))
    assert result["retained_n"] == result["usable_n"] == 2
    assert result["status"] == "indeterminate"
    _withheld(assess_smf(data, replace(DESIGN, min_alt=6)))
    with pytest.raises(ValueError, match="unique"):
        replace(data, mutation_ids=("duplicate",)*6)


def test_smf_purity_and_denominator():
    alt = np.tile([9, 10, 11, 12], 200)
    data = _data(alt)
    result = assess_smf(data, DESIGN)
    assert result["status"] == "high_supported"
    assert result["lower_fraction"] == result["lower_count"]/800 > result["threshold"] == .95
    assert result == assess_smf(_data(alt[::-1]), DESIGN)
    assert assess_smf(data, replace(DESIGN, purity_lower=.1))["status"] == "indeterminate"
    # Even perfect evidence on 95% of retained IDs cannot prove strictly >95%.
    partial = _data(alt, major=np.repeat([1, 2], [760, 40])[:, None])
    bound = assess_smf(partial, DESIGN)
    assert (bound["retained_n"], bound["usable_n"]) == (800, 760)
    assert bound["lower_fraction"] == bound["lower_count"]/800 <= .95
    assert bound["status"] == "indeterminate"


def test_smf_unsupported_is_not_zero():
    data = _data([10, 20])
    _withheld(assess_smf(data))
    _withheld(assess_smf(data, replace(DESIGN, independent_binomial=False)))
    _withheld(assess_smf(_data([0, 76]), DESIGN))
    _withheld(assess_smf(_data([10, 20], major=2), DESIGN))
    joint = _data([[10, 0], [20, 20]], depth=np.array([[100, 0], [100, 100]]),
                  count_observed=np.array([[True, False], [True, True]]))
    assert joint.count_imputed[0, 1]
    _withheld(assess_smf(joint, DESIGN))


@pytest.mark.parametrize("bad", [
    dict(purity_lower=np.nan), dict(purity_lower=1.1), dict(min_alt=1.5),
    dict(alpha=0.), dict(nuisance_alpha=-.01), dict(nuisance_alpha=.05),
])
def test_smf_design_validation(bad):
    with pytest.raises(ValueError):
        replace(DESIGN, **bad)


def test_ascertainment_and_envelopes():
    from scipy.stats import binom

    a = np.arange(41)
    design = replace(DESIGN, min_alt=4)
    keep = _support(40, .72, design.min_alt)
    assert np.array_equal(a[keep], np.arange(4, 31))
    scores, b, c = _tables(40, .72, design)
    assert scores.shape == (14, 41) and (scores > 0).all()
    assert np.all((0 < c) & (c <= b))
    # Enumerate conditional probabilities independently on both sides of p0.
    p = np.r_[np.linspace(.001, .999, 201), .3]
    prob = binom.pmf(a[keep], 40, p[:, None])
    expected = (prob / prob.sum(axis=1, keepdims=True)) @ scores[:, keep].T
    assert np.all(expected <= b + 1e-13)
    assert np.all(expected[p >= .3] <= c + 1e-13)


def test_inversion_and_error_budget():
    def invert(n, design, ratio=.5):
        return _invert([(np.ones((14, 1)), [n], np.ones(14), np.full(14, ratio))],
                       n, n, design)

    # E(s) = 2**(n-s). A lower count of 76/80 does not establish >95%.
    assert invert(80, DESIGN) == 76
    assert invert(81, DESIGN) == 77
    assert invert(81, replace(DESIGN, nuisance_alpha=.03)) == 76
    narrow = replace(DESIGN, alpha=.050000001, nuisance_alpha=np.float32(.05))
    assert invert(80, narrow) == 49
    assert invert(80, DESIGN, 1.) == 0


def test_weakest_depth_and_neutral_loci():
    def group(count, ratio):
        return np.ones((14, 1)), [count], np.ones(14), np.full(14, ratio)

    # At 40 usable IDs the second weakest ratio caps the stronger 38.
    groups = [group(1, 1.), group(1, .5), group(38, .01)]
    assert _invert(groups, 40, 40, DESIGN) == 35
    # With two more unsupported IDs the weakest (neutral) contrast caps all.
    assert _invert(groups[::-1], 40, 42, DESIGN) == 0
    _withheld(assess_smf(_data([100, 200], depth=3000), DESIGN))


@pytest.mark.parametrize("lower, expected", [(13300, "indeterminate"), (13301, "high_supported")])
def test_strict_public_threshold(monkeypatch, lower, expected):
    monkeypatch.setattr("CliPP2.smf._invert", lambda *args: lower)
    result = assess_smf(_data(np.full(14000, 30)), DESIGN)
    assert result["lower_count"] == lower and result["status"] == expected


def test_purity_twins_and_deep_counts():
    # Same ALT law: 0.70 * 0.94 and 0.658 * 1. No internal peak anchors purity.
    a = np.array([312, 327, 345, 333, 321])
    with np.errstate(all="raise"):
        data = _data(a, depth=1000)
        design = replace(DESIGN, purity_lower=.658)
        result = assess_smf(replace(data, purity=np.full((len(a), 1), .70)), design)
        assert result == assess_smf(replace(data, purity=np.full((len(a), 1), .658)), design)
    assert result["status"] == "indeterminate"


def test_split_envelope_with_gaps():
    scores = np.array([[2., .1, 1., 1.5, .5], [.5, .2, .25, .9, 2.]])
    keep = np.array([True, False, True, False, True])
    left, right = smf._envelope(scores, keep, .25, split=True)
    assert np.array_equal(np.maximum(left, right), smf._envelope(scores, keep, .25))
    assert np.array_equal(right, smf._envelope(scores, keep, .25, right=True))
    # The retained binomial probabilities at the split are proportional to 81:54:1.
    mean = scores[:, keep] @ [81, 54, 1] / 136
    assert np.all(np.minimum(left, right) >= mean)


def test_depth_caps():
    a, b = Fraction(1, 5), Fraction(1, 2)
    assert smf._cap({a: 699, b: 13301}, 700) == (b, a)
    assert smf._cap({b: 13300, a: 700}, 700) == (a, b)
    assert smf._cap({Fraction(1, 100): 2, b: 98}, 5) == (b, Fraction(float(Fraction(15, 49))))
    for v in (a, Fraction(0)):
        assert smf._cap({v: 40}, 2) == (v, v)


def test_joint_calibration():
    groups = [(np.ones((14, 1)), [8], np.ones(14), np.full(14, .5))]
    caps = (Fraction(1, 2),)*14
    bands = [np.full((4, 14), .75)]

    def gain(h):
        return Fraction(smf._coefficient(groups, bands, caps, caps, h))

    assert gain(0) == 0
    assert Fraction(1, 3) - Fraction(1, 10**35) < gain(1) <= Fraction(1, 3)
    assert gain(3) == 1
    # No single interval contains both halves' worst-case probabilities.
    bands[0][:2, :7] = bands[0][2:, 7:] = 1
    assert smf._charge(groups, bands, caps, 1) == 7 + 7*.75
    bands[0][:] = 1
    assert gain(4) == 0


def test_uncertified_adjustment_keeps_baseline():
    groups = [(np.ones((14, 1)), [n], np.ones(14), np.full(14, r))
              for n, r in [(2, .9), (38, .5)]]
    old = _invert(groups, 40, 40, DESIGN)
    assert 0 < old < 40
    for value in (np.nan, 1.):
        bands = [np.full((4, 14), value)]*2
        assert _invert(groups, 40, 40, DESIGN, bands=bands) == old


def test_depth_crossing(monkeypatch):
    from scipy.stats import binom

    design = replace(DESIGN, min_alt=5)
    rng = np.random.default_rng(20261218)

    def sample(d, n):
        a = np.arange(5, 3*d//4+1)
        p = binom.pmf(a, d, .246)
        return rng.choice(a, n, p=p/p.sum())

    shared = np.r_[sample(100, 13300), sample(50, 699)]
    pair = [_data(np.r_[shared, x], np.repeat([100, 50, d], [13300, 699, 1])[:, None])
            for x, d in [(24, 100), (12, 50)]]
    revised = [assess_smf(data, design) for data in pair]
    assert all(r["status"] == "high_supported" for r in revised)
    lo, hi = [r["lower_count"] for r in revised]
    monkeypatch.setattr(smf, "_invert", lambda *args, **kw: _invert(*args))
    a, b = [assess_smf(data, design)["lower_count"] for data in pair]
    assert b-a > 400 and lo >= a and hi >= b and abs(lo-hi) <= 2


def test_mixed_depth_retained_denominator():
    a = np.tile([5, 6, 7, 8], 200)
    d = np.repeat([50, 100], 400)
    major = np.repeat([1, 2], [760, 40])
    results = [assess_smf(_data(a[::step], d[::step, None], major[::step, None]), DESIGN)
               for step in (1, -1)]
    assert results[0] == results[1]
    assert results[0]["status"] == "indeterminate"
    assert results[0]["lower_count"] <= results[0]["usable_n"] == 760
    assert results[0]["retained_n"] == 800
