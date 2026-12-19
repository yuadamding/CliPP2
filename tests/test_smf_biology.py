"""Synthetic checks for private sMF experiments, separate from public calls."""
from dataclasses import replace
from fractions import Fraction as F
from itertools import combinations, product
from math import comb, prod

import numpy as np
import pytest
from scipy.stats import binom

from CliPP2 import TumorData, _smf_biology as bio, smf
from CliPP2._smf_order import (
    OrderDesign, _flag_companion, _order_limits, _order_test,
    _raw_companion, _test_forced_subset,
)
from CliPP2.smf import SMFDesign, _support


def test_order_raw_vs_imputed_and_prespecified_counts():
    # B ALT=0 is genuine despite failing the joint CP screen. A missing
    # observation in B must count against the screen, never as a witness.
    one = np.ones((4, 2))
    data = TumorData("t", ("x", "y", "z", "b-only"), ("A", "B"),
                     [[12, 0], [12, 0], [12, 39], [0, 40]], [[100, 100], [100, 0], [100, 100], [0, 100]],
                     .6*one, one, one,
                     count_observed=np.array([[1, 1], [1, 0], [1, 1], [0, 1]], bool))
    order = OrderDesign(.13, {100: (12, 24)}, 0, True)
    view = bio._focal_view(data, "A")
    assert view.mutation_ids == ("x", "y", "z")
    assert data.informative[:, 0].sum() == 3 and view.informative.all()
    independent = _sample([12]*3)
    design = SMFDesign(.6, 5, True)
    result = bio.assess_biology(data, design, mode="order", focal="A", companion="B", order=order)
    assert result["baseline"] == smf.assess_smf(independent, design)
    assert result["diagnostic"]["Y"] == 2
    incompatible = replace(data, minor_cn=[[1, 1], [1, 1], [1, 0], [1, 1]])
    denied = bio.assess_biology(incompatible, design, mode="order", focal="A", companion="B", order=order)
    assert denied["baseline"] == result["baseline"] and denied["diagnostic"] is None
    assert "exception budget" in denied["reason"]
    with pytest.raises(ValueError):
        bio.assess_biology(data, design, mode="order", focal="A", companion="A", order=order)
    with pytest.raises(ValueError):
        replace(data, mutation_ids=("x", "x", "z", "w"))
    rows = _raw_companion(data, "B")
    assert data.count_imputed[1, 1] and "y" not in rows and rows["x"] == (0, 100)
    hits, flags, _ = _flag_companion(("x", "y", "z"), rows, order)
    assert (hits, flags) == (2, [2])
    with pytest.raises(ValueError):
        _flag_companion(("x",), rows, replace(order, purity=.6, min_alt=5))
    with pytest.raises(ValueError):
        _flag_companion(("x",), {"x": (1, 150)}, order)
    with pytest.raises(ValueError):
        replace(order, cutoffs={100: (11, 11)})


def test_order_heterogeneous_limits_exact_small():
    # Explicitly sum all Bernoulli outcomes for the worst three clonal sites
    # and all binomial false flags. No normal or common-depth approximation.
    odds = (((F(2, 3), F(1, 1000)), 2), ((F(4, 5), F(1, 800)), 39))
    risk = F(1, 25)
    y, k = _order_limits(odds, risk)
    for r in range(3):
        ps = [F(2, 3), F(2, 3), F(4, 5)][:3-r]
        mass = [F(1)]
        for p in ps:
            mass = [a*(1-p) + b*p for a, b in zip(mass+[0], [0]+mass)]
        assert sum(mass[:y[r]+1]) <= risk < sum(mass[:y[r]+2])

    def sf(i):
        return F(sum(comb(2, j)*999**(2-j)*comb(39, x)*799**(39-x)
                     for j, x in product(range(3), range(40)) if j+x > i), 1000**2*800**39)

    assert sf(k) <= risk < sf(k-1)


def test_order_worst_trimming():
    rows = [(5, 50), (11, 50), (14, 50), (20, 50)]
    supports = {d: _support(d, .6, 5) for d in (50, 51)}
    reject = _test_forced_subset(rows, {50: supports[50]}, F(3, 10), F(1, 8))
    g = binom.pmf(np.flatnonzero(supports[50]), 50, .3).sum()
    for s in range(1, 5):
        worst = max(sum(a for a, _ in group) for group in combinations(rows, s))
        assert reject(s) == (binom.cdf(worst, s*50, .3) <= .125*g**s)

    def conditional(a, d, p):
        return binom.pmf(a, d, p)/binom.pmf(np.flatnonzero(supports[d]), d, p).sum()

    mixed = [(5, 50), (6, 51), (9, 51), (16, 50)]
    factors = [conditional(a, d, .285)/conditional(a, d, .3) for a, d in mixed]
    for s, risk in product(range(1, 5), (F(1, 2), F(3, 4))):
        reject = _test_forced_subset(mixed, supports, F(3, 10), risk)
        assert reject(s) == (min(map(np.prod, combinations(factors, s)))*float(risk) >= 1)


def test_order_pilot_and_exception_budget():
    n = 14000
    ids = tuple(map(str, range(n)))
    one = np.ones((n, 1))
    data = TumorData("t", ids, ("A",), 28*one, 100*one, .6*one, one, one)
    reads = {name: (45 if i < 500 else 5, 150) for i, name in enumerate(ids)}
    order = OrderDesign(.13, {150: (15, 39)}, 0, True)

    def run(a=data, b=reads, **changes):
        return _order_test(a, SMFDesign(.6, 5, True), b, replace(order, **changes), F(1, 100000))

    result = run()
    assert (result["y_limit"], result["k"], result["flags"], result["s"]) == (583, 4, 500, 496)
    assert result["passed"] and result["max_exceptions"] == 96
    assert not run(exceptions=97)["passed"] and not run(exceptions=700)["passed"]
    assert not run(b={})["passed"] and not run(lossless_independent=False)["passed"]
    assert not run(a=replace(data, minor_cn=one-1))["passed"]
    assert not run(a=replace(data, alt_counts=one))["passed"]
    depth = np.resize([100, 101], (n, 1))
    mixed = {name: (45 if i < 500 else 5, 149+i%2) for i, name in enumerate(ids)}
    assert run(a=replace(data, total_counts=depth, alt_counts=12*one), b=mixed,
               cutoffs={149: (15, 39), 150: (15, 39)})["passed"]


def _sample(alt, depth=100, major=1, minor=1):
    n = len(alt)

    def col(x):
        return np.broadcast_to(x, n)[:, None]

    return TumorData("t", tuple(map(str, range(n))), ("A",), col(alt), col(depth),
                     col(.6), col(major), col(minor))


def test_exact_upper_envelopes_and_worst_placement():
    support = (1, 2, 4, 6, 7)
    scores = (3, 12, 99, 16, 1)
    floor = F(3, 10)
    b, c = bio._expectation_bounds(7, support, floor, scores)
    assert b >= c >= scores[-1] and b >= scores[0]
    for i in range(1, 100):
        weights = [comb(7, k)*i**k*(100-i)**(7-k) for k in support]
        assert sum(x*y for x, y in zip(scores, weights)) <= sum(weights)*(b if i < 30 else c)
    rows = [(2, 14, 7), (1, 21, 8), (2, 8, 4), (1, 9, 9)]
    sites = [(a, z) for count, a, z in rows for _ in range(count)]
    for m in range(len(sites)+1):
        expected = max(prod(z if i in subset else a for i, (a, z) in enumerate(sites))
                       for subset in combinations(range(len(sites)), m))
        assert bio._worst_case_product(rows, m) == expected
    with pytest.raises(ArithmeticError):
        bio._worst_case_product(rows, 7)


def test_support_and_external_loss_bound():
    design = SMFDesign(.6, 5, True)
    assert bio._retained_support(100, .6, 5, 1, 1) == tuple(range(5, 76))
    assert bio._retained_support(100, .6, 5, 1, 0) == tuple(range(5, 101))
    assert bio._dose_bounds(F(3, 5), None) == {1: F(3, 10)}
    assert bio._dose_bounds(F(3, 5), F(1, 10))[0] == F(30, 73)
    loss = _sample([34]*200, minor=0)
    assert bio.assess_biology(loss, design, mode="loss")["diagnostic"] is None
    result = bio.assess_biology(loss, design, mode="loss", loss_independent=True, hidden_diploid_upper=0.)
    assert result["diagnostic"]["usable_n"] == 200
    assert result["baseline"]["status"] == "not_assessed" and result["candidate_lower_count"] is None


def test_hidden_diploid_fraction_changes_standalone_loss_evidence():
    # Same expected histogram under .942410 carriers in pure loss and
    # all-clonal mutations with x hidden diploid cells.
    x = F(11, 9)*(1/F(".942410")-1)
    alt = np.arange(5, 101)
    hist = np.rint(14000*binom.pmf(alt, 100, float(F(9, 11)*F(".942410")))).astype(int)
    hist[77-5] += 14000-hist.sum()
    data = replace(_sample(np.repeat(alt, hist), minor=0), purity=np.full((14000, 1), .90))
    for upper, expected in [(0, True), (x, False)]:
        result = bio.assess_biology(data, SMFDesign(F(9, 10), 5, True), mode="loss",
                                    loss_independent=True, hidden_diploid_upper=upper)
        assert result["diagnostic"]["passed"] == expected
        assert not result["promoted"] and result["candidate_lower_count"] is None


def test_denominator_and_abstention():
    data = _sample([12]*100, [100]*95+[151, 49, 2049, 100, 100], [1]*98+[2, 1], [1]*99+[0])
    design = SMFDesign(.6, 5, True)
    check = bio.assess_biology(data, design, mode="mixture")
    assert check["baseline"]["retained_n"] == 100 and check["diagnostic"]["usable_n"] == 95
    assert not check["promoted"]
    conflict = replace(data, alt_counts=np.array([12]*99+[1])[:, None])
    for case, spec in ((conflict, design), (data, None), (data, replace(design, nuisance_alpha=.001))):
        result = bio.assess_biology(case, spec, mode="mixture")
        assert result["baseline"] == smf.assess_smf(case, spec)
        assert result["diagnostic"] is None and result["reason"]
    with pytest.raises(ValueError):
        bio.assess_biology(data, design, mode="mixture", companion="B")


def test_threshold_only_and_failed_certificate(monkeypatch):
    # Frozen pilot: ALT counts at 100x, 1% clonal, 4% near-clonal, 95% at .25.
    hist = [1648, 2081, 2350, 2180, 1803, 1289, 855, 518, 303, 143, 76, 32, 17, 9, 2, 8, 18,
            22, 27, 37, 61, 40, 40, 70, 58, 62, 60, 47, 40, 24, 14, 19, 14, 12, 14, 2, 0, 3, 2]
    data = _sample(np.repeat(np.arange(5, 5+len(hist)), hist))
    design = SMFDesign(.6, 5, True)
    baseline = smf.assess_smf(data, design)
    case = bio.assess_biology(data, design, mode="mixture")
    assert case["baseline"] == baseline and baseline["status"] == "indeterminate"
    assert case["promoted"] and case["gate"] == 1 and case["candidate_lower_count"] == 13301
    assert smf.assess_smf_shallow_limited(data, design)["lower_count"] <= 13300
    assert smf.assess_smf(data, design) == baseline

    def fail(*args):
        raise ArithmeticError("uncertified")

    monkeypatch.setattr(bio, "_coverage_gate", fail)
    failed = bio.assess_biology(data, design, mode="mixture")
    assert not failed["promoted"] and failed["candidate_lower_count"] == baseline["lower_count"]


def test_shallow_noncoverage_is_not_a_high_call():
    # Two archived failures of the separate shallow bound: 80% and t-1 truth.
    # Each histogram starts at retained ALT=5. Do not feed this bound to biology.
    s80 = [17, 36, 117, 252, 422, 756, 1077, 1406, 1634, 1725, 1735, 1477, 1219, 847, 564,
           339, 202, 96, 47, 19, 6, 5, 1, 1]
    shallow = [7, 24, 66, 106, 226, 380, 603, 717, 862, 843, 890, 708, 569, 426, 229, 172,
               96, 38, 24, 11, 0, 3]
    deep = [0]*19 + [1, 3, 2, 6, 20, 20, 35, 54, 83, 119, 177, 225, 265, 340, 381, 449, 473,
                     481, 545, 464, 483, 463, 422, 347, 293, 215, 179, 150, 97, 77, 49, 30,
                     21, 12, 9, 5, 3, 1, 0, 0, 1]
    for hist, truth, expected in [([s80], 11200, 12320), ([shallow, deep], 13299, 13300)]:
        alt = np.concatenate([np.repeat(np.arange(len(h))+5, h) for h in hist])
        depth = np.repeat([50, 150][:len(hist)], list(map(sum, hist)))
        data, design = _sample(alt, depth), SMFDesign(.6, 5, True)
        limited = smf.assess_smf_shallow_limited(data, design)
        result = bio.assess_biology(data, design, mode="mixture")
        assert truth < limited["lower_count"] == expected <= 13300
        assert result["candidate_lower_count"] == result["baseline"]["lower_count"] <= truth
