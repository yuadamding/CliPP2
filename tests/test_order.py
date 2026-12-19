"""Order-selection contracts independent of published labels."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import binom

from CliPP2.io.data import TumorData
from CliPP2.kernel import clonal_search as order
from CliPP2.kernel.clonal_mixture import ClonalModel, MixtureConvergenceError, weight_profile
from CliPP2.kernel.distance_set import dts_path


def _model(alt, endpoint=False, *, depth=100):
    counts = np.asarray(alt).reshape(len(alt), -1)
    ids = tuple(f"m{i:03}" for i in range(len(alt)))
    regions = tuple(f"r{i}" for i in range(counts.shape[1]))
    ones = np.ones(counts.shape)
    data = TumorData("test", ids, regions, counts, depth*ones, ones if endpoint else .6*ones,
                     ones, 0*ones if endpoint else ones)
    return ClonalModel(data, device="cpu")


def _select(model, cap=2):
    path = dts_path(model.raw_ccf, model.observed, cap)
    return order.select_order(model, cap, path.free_seed)


def test_joint_bic_every_candidate_and_strict_tie():
    alt = [(30, 30)]*3 + [(30, 9)]*5 + [(10, 30)]*4
    model = _model(alt)
    rows = order._search(model, 3, dts_path(model.raw_ccf, model.observed, 3).free_seed)
    for k, row in enumerate(rows, 1):
        fit = row.best
        centers = np.vstack((np.ones(2), fit.free_centers))
        # Shared membership across regions: first multiply, then mix.
        masses = binom.pmf(np.asarray(alt)[:, None], 100, .3*centers).prod(axis=2)
        ll = np.log(masses @ fit.weights).sum()
        df = (k-1)*3
        assert fit.score.df == df
        assert fit.score.log_likelihood == pytest.approx(ll, abs=1e-10)
        assert fit.score.bic == pytest.approx(-2*ll + df*np.log(len(alt)), abs=1e-10)
        assert fit.weights[0] >= 1/len(alt)
    assert order._winner(rows) is rows[2].best
    score = rows[1].best.score
    for bic, expected in ((score.bic, 2), (score.bic-1e-9, 3)):
        best = rows[2].best
        rows[2].best = replace(best, score=replace(best.score, bic=bic))
        assert order._winner(rows[::-1]).score.k == expected


def test_endpoints_and_missing_order():
    model = _model([100, 99, 10, 10, 10], endpoint=True)
    assert model.log_clonal[0] == 0
    assert np.isneginf(model.log_clonal[1:]).all()
    result = _select(model)
    assert result.k == 2
    failed, selected = result.rows
    assert failed["reason"] and not failed["qualified"] and failed["bic"] is None
    assert selected["qualified"]
    with pytest.raises(TypeError):
        selected["bic"] = 0
    with pytest.raises(order.SelectionUnresolved) as exc:
        _select(_model([99, 10, 10], endpoint=True))
    assert exc.value.summary["selection_status"] == "unresolved_no_fit"


def test_weight_floor_and_finite_support_matching():
    weights = weight_profile(np.tile([-10., 0.], (5, 1)), np.array([.5, .5]), .2)
    np.testing.assert_allclose(weights, [.2, .8], atol=1e-12, rtol=0)
    bad = -np.inf
    assert order._supported([[0., bad], [bad, 0.], [0., 0.]])
    assert not order._supported([[0., 0.], [bad, bad]])
    assert not order._supported([[0., 0., bad], [bad, bad, 0.], [bad, bad, 0.]])


@pytest.mark.parametrize("alt,cap,status", [
    ([30, 12], 1, "restricted_k1"),
    ([30]*8, 2, "k1_certified"),
    ([30]*8 + [20], 2, "k1_compared"),
])
def test_one_component_status(alt, cap, status):
    result = _select(_model(alt), cap)
    assert (result.k, result.status) == (1, status)


@pytest.mark.parametrize("depth,bic", [
    ([100]*14, 81.966995231),
    ([101] + [100]*13, 82.085080),
    (list(range(97, 104))*2, 82.213223),
])
def test_exact_scalar_certificate(depth, bic):
    model = _model([26]*7 + [35]*7, depth=np.array(depth)[:, None])
    assert order._saturated_bound(model) > np.log(model.n)
    result = _select(model)
    assert (result.k, result.status) == (1, "k1_certified")
    assert not result.rows[1]["qualified"]
    assert result.rows[0]["bic"] == pytest.approx(bic, abs=1e-6, rel=0)


def test_certificate_requires_identical_slopes():
    assert not order._bernstein_certificate(_model([10, 20]))
    assert not order._bernstein_certificate(_model([[35, 35]]*2))
    depth = np.array([[100], [101]])
    assert order._bernstein_certificate(_model([35, 35], depth=depth))
    assert not order._bernstein_certificate(_model([30, 30], depth=depth))  # H1 > N after elevation
    assert not order._bernstein_certificate(_model([10, 51], depth=depth))  # H1 < N but H2 > N
    assert not order._bernstein_certificate(_model([200, 200], depth=np.array([[500], [513]])))
    assert not order._bernstein_certificate(_model([100, 100], endpoint=True))
    # With both slopes 1/2 the first Bernstein inequality holds at equality.
    for minor, expected in (([1, 1], True), ([1, 2], False)):
        ones = np.ones((2, 1))
        data = TumorData("test", ("a", "b"), ("r",), 2*ones, 4*ones, ones,
                         np.array(minor)[:, None], ones)
        assert order._bernstein_certificate(ClonalModel(data)) is expected


def test_weighted_likelihood_start():
    # With just the unweighted pilots and geometric start, K4 wins at BIC 82.282916.
    alt = [[12, 114], [49, 131], [3, 61], [41, 124], [82, 13]]
    depth = np.array([[60, 600], [300, 600], [60, 300], [150, 600], [600, 60]])
    result = _select(_model(alt, depth=depth), 5)
    assert result.k == 3
    assert result.rows[2]["bic"] == pytest.approx(79.097585721, abs=1e-6)


def test_deviance_start_unequal_depths():
    # At cap 3, without the qualified K2 + worst-row seed, K2 wins at 82.231221.
    alt = [[7, 12], [56, 2], [154, 98], [76, 49], [102, 8]]
    depth = np.array([[40, 150], [300, 80], [600, 300], [300, 150], [600, 40]])
    result = _select(_model(alt, depth=depth), 3)
    assert result.k == 3
    assert result.rows[2]["bic"] == pytest.approx(80.239224291, abs=1e-6)


def test_deviance_start_imputed_reads():
    # Three imputed zeros are evidence. The earlier K4 score was 218.772246.
    a = np.array([[21, 7], [15, 0], [20, 30], [9, 6], [40, 22], [30, 34], [31, 0],
                  [27, 29], [24, 24], [7, 25], [21, 23], [7, 0], [23, 9]])
    ones = np.ones_like(a)
    data = TumorData("test", tuple(f"m{i:03}" for i in range(len(a))), ("r0", "r1"),
                     a, 100*(a > 0), .6*ones, ones, ones, count_observed=a > 0)
    result = _select(ClonalModel(data), 4)
    assert result.k == 4
    assert result.rows[3]["bic"] == pytest.approx(213.172113363, abs=1e-6)


@pytest.mark.parametrize("last,status", [(20, "unresolved_k1"), (10, "unresolved_dominated")])
def test_missing_k2_qualification(monkeypatch, last, status):
    original = order.fit_order

    def fail_k2(model, free, weights, **kwargs):
        if len(free):
            raise MixtureConvergenceError("Unavailable fit")
        return original(model, free, weights, **kwargs)

    monkeypatch.setattr(order, "fit_order", fail_k2)
    events = []
    with pytest.raises(order.SelectionUnresolved) as exc:
        order.select_order(_model([30]*8 + [last]), 2, lambda k: None, events.append)
    assert exc.value.summary["selection_status"] == status
    assert exc.value.summary["orders"][1]["reason"] == "Unavailable fit"
    assert events[-1]["selection_status"] == status and events[-1]["selected_k"] is None


def test_reduced_witness_retains_tiny_mass_and_rechecks_distinctness():
    model = _model([30]*4 + [12]*4)
    table = [order._Row(k) for k in range(1, 4)]
    order._attempt(model, table, np.empty((0, 1)), np.ones(1))

    def witness(last, mass):
        free = np.array([[.4], [last]])
        weights = np.array([.5, .5-mass, mass])
        cols = model.log_columns(free)
        ll = np.log(np.exp(cols) @ weights).sum()
        order._record_point(model, table, free, weights, cols, ll)
        np.testing.assert_array_equal(weights, [.5, .5-mass, mass])

    witness(.4, 1e-14)
    witness(np.nextafter(.4, 1.), 1e-14)
    assert table[2].point is None
    witness(.4, 0.)
    reduced = table[1].point
    assert reduced.score.bic < table[0].best.score.bic
    assert reduced.score.df == 2 and table[1].best is None
    witness(.75, 1e-14)
    assert table[2].point.weights[2] == 1e-14
    assert table[2].point.score.df == 4


def test_late_reduced_witness_reopens_earlier_order(monkeypatch):
    model = _model([30]*4 + [12]*4)
    original = order._attempt

    def attempt(model, table, centers, weights, *, retry=False):
        if len(weights) == 3:
            # An otherwise unsuccessful three-component fit exposes a K=2 face.
            free, w = np.array([[.5], [.7]]), np.array([.5, .5, 0.])
            cols = model.log_columns(free)
            order._record_point(model, table, free, w, cols, np.log(np.exp(cols) @ w).sum())
        elif retry or len(weights) == 1:
            original(model, table, centers, weights, retry=retry)

    monkeypatch.setattr(order, "_attempt", attempt)
    monkeypatch.setattr(order, "_GRID", ())
    table = order._search(model, 3, lambda k: None)
    assert order._winner(table) is table[1].best
    assert table[1].best.free_centers[0, 0] < .5  # reoptimized, not promoted as-is
    events = []
    result = order.select_order(model, 3, lambda k: None, events.append)
    assert len(events) == 4 and all(e["provisional"] for e in events[:-1])
    assert events[1]["bic"] is None and events[-1]["bic_curve"][1]["bic"] is not None
    assert events[-1] == dict(operation="bic_final", provisional=False, selection_status="selected",
                              selected_k=2, bic_curve=result.rows)
    events[-1]["bic_curve"][1].clear()
    assert result.rows[1]["qualified"]


def test_imputed_endpoint_start():
    # This order lost 16.68 BIC units without the zero-versus-measured pilot.
    a = [26, 0, 5, 21, 9, 0, 29, 15, 2, 0, 10, 8, 27, 0, 9, 25, 10, 0, 21, 19, 6]
    b = [25, 11, 12, 31, 17, 6, 28, 17, 11, 36, 10, 4, 26, 15, 10, 32, 21, 11, 29, 18, 6]
    counts = np.column_stack((a, b))
    ones = np.ones_like(counts)
    data = TumorData("case", tuple(map(str, range(len(a)))), ("r0", "r1"), counts,
                     100*(counts > 0), .6*ones, ones, ones, count_observed=counts > 0)
    order = _select(ClonalModel(data), 3)
    assert order.k == 3
    np.testing.assert_allclose([row["bic"] for row in order.rows],
                               [1093.5209751603, 369.5742504462, 323.2394738263], atol=1e-6, rtol=0)
