"""Order-selection contracts independent of published labels."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import binom

from CliPP2.io.data import TumorData, prepare_fit
from CliPP2.kernel import clonal_mixture, clonal_search as order, scoring
from CliPP2.kernel.clonal_mixture import ClonalModel, MixtureConvergenceError, weight_profile
from CliPP2.kernel.distance_set import dts_path


def _data(alt, endpoint=False, *, depth=100):
    counts = np.asarray(alt).reshape(len(alt), -1)
    ids = tuple(f"m{i:03}" for i in range(len(alt)))
    regions = tuple(f"r{i}" for i in range(counts.shape[1]))
    ones = np.ones(counts.shape)
    data = TumorData("test", ids, regions, counts, depth*ones, ones if endpoint else .6*ones,
                     ones, 0*ones if endpoint else ones)
    return prepare_fit(data)


def _model(*args, **kwargs):
    return ClonalModel(_data(*args, **kwargs), device="cpu")


def _select(data, cap=2, progress=None):
    path = dts_path(data.raw_ccf, data.informative, cap)
    return order.select_order(ClonalModel(data), cap, path.free_seed, progress)


def test_joint_bic_every_candidate_and_strict_tie():
    alt = [(30, 30)]*3 + [(30, 9)]*5 + [(10, 30)]*4
    data = _data(alt)
    model = ClonalModel(data)
    rows = order._search(model, 3, dts_path(data.raw_ccf, data.informative, 3).free_seed)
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
    data = _data([100, 99, 10, 10, 10], endpoint=True)
    model = ClonalModel(data)
    assert model.log_clonal[0] == 0
    assert np.isneginf(model.log_clonal[1:]).all()
    result = _select(data)
    assert result.k == 2
    failed, selected = result.rows
    assert failed["reason"] and not failed["qualified"] and failed["bic"] is None
    assert selected["qualified"]
    with pytest.raises(TypeError):
        selected["bic"] = 0
    assert _select(_data([99, 10, 10], endpoint=True)).k == 2


def test_impossible_reference_still_pays_weight_floor():
    data = _data([50]*3, endpoint=True)
    with pytest.raises(order.SelectionUnresolved) as exc:
        _select(data, 1)
    assert exc.value.summary["selection_status"] == "unresolved_no_fit"
    result = _select(data)
    assert result.k == 2 and not result.rows[0]["qualified"]
    assert result.rows[1]["bic"] == pytest.approx(19.815274, abs=1e-6, rel=0)
    part = dts_path(data.raw_ccf, data.informative, 2).partition(result.k)
    assert part.sse == 0. and list(part.counts) == [0, 3]


def test_weight_floor_and_finite_support_matching():
    weights = weight_profile(np.tile([-10., 0.], (5, 1)), np.array([.5, .5]), .2)
    np.testing.assert_allclose(weights, [.2, .8], atol=1e-12, rtol=0)
    bad = -np.inf
    assert order._supported([[0., bad], [bad, 0.], [0., 0.]])
    assert not order._supported([[0., 0.], [bad, bad]])
    assert not order._supported([[0., 0., bad], [bad, bad, 0.], [bad, bad, 0.]])
    assert order._supported([[bad, 0.], [bad, 0.]])
    assert not order._supported([[bad, 0., bad]]*3)
    assert not order._supported([[bad, 0., 0., bad]] + [[bad, bad, bad, 0.]]*3)


@pytest.mark.parametrize("alt,cap,status", [
    ([30, 12], 1, "restricted_k1"),
    ([30]*8, 2, "k1_certified"),
    ([30]*8 + [20], 2, "k1_compared"),
])
def test_one_component_status(alt, cap, status):
    result = _select(_data(alt), cap)
    assert (result.k, result.status) == (1, status)


@pytest.mark.parametrize("depth,bic", [
    ([100]*14, 81.966995231),
    ([101] + [100]*13, 82.085080),
    (list(range(97, 104))*2, 82.213223),
])
def test_exact_scalar_certificate(depth, bic):
    data = _data([26]*7 + [35]*7, depth=np.array(depth)[:, None])
    model = ClonalModel(data)
    assert order._saturated_bound(model) > np.log(model.n)
    result = _select(data)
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
        assert order._bernstein_certificate(ClonalModel(prepare_fit(data))) is expected


@pytest.mark.parametrize("step", [1, -1])
def test_neutral_region_certificate(step):
    alt = np.array([[26, 30]]*13 + [[35, 30]]*13)[:, ::step]
    data = _data(alt)
    result = _select(data)
    assert (result.k, result.status) == (1, "k1_certified")
    assert result.rows[0]["bic"] == pytest.approx(279.329817, abs=1e-6, rel=0)
    part = dts_path(data.raw_ccf, data.informative, 2).partition(result.k)
    assert part.sse == pytest.approx(533/900)


def test_neutral_region_requires_exact_endpoint():
    # Floating 0.1 is strictly above 10/100 even though 0.1 * 100 rounds to 10.
    ones = np.ones((2, 2))
    data = TumorData("test", ("a", "b"), ("x", "y"), np.array([[26, 10], [35, 10]]),
                     100*ones, ones*[.6, .2], ones, ones)
    assert not order._bernstein_certificate(ClonalModel(prepare_fit(data)))


@pytest.mark.parametrize("step", [1, -1])
def test_lower_order_retry(step):
    alt = np.array([[9, 17], [13, 18], [9, 19], [8, 55], [20, 12], [3, 11]])
    depth = np.array([[30, 40], [60, 180], [50, 180], [40, 300], [100, 40], [45, 40]])
    data = _data(alt[:, ::step], depth=depth[:, ::step])
    events = []
    result = _select(data, 6, events.append)
    assert result.k == events[-1]["selected_k"] == 3
    assert events[-1]["bic_curve"][2]["bic"] <= 84.762628
    part = dts_path(data.raw_ccf, data.informative, 6).partition(result.k)
    # Reversing the axes swaps the lexicographic free labels, not the groups.
    assert part.labels.tolist() == ([0, 1, 1, 1, 2, 2] if step == 1 else [0, 2, 2, 2, 1, 1])


def test_weighted_likelihood_start():
    # With just the unweighted pilots and geometric start, K4 wins at BIC 82.282916.
    alt = [[12, 114], [49, 131], [3, 61], [41, 124], [82, 13]]
    depth = np.array([[60, 600], [300, 600], [60, 300], [150, 600], [600, 60]])
    result = _select(_data(alt, depth=depth), 5)
    assert result.k == 3
    assert result.rows[2]["bic"] == pytest.approx(79.097585721, abs=1e-6)


def test_deviance_start_unequal_depths():
    # At cap 3, without the qualified K2 + worst-row seed, K2 wins at 82.231221.
    alt = [[7, 12], [56, 2], [154, 98], [76, 49], [102, 8]]
    depth = np.array([[40, 150], [300, 80], [600, 300], [300, 150], [600, 40]])
    result = _select(_data(alt, depth=depth), 3)
    assert result.k == 3
    assert result.rows[2]["bic"] == pytest.approx(80.239224291, abs=1e-6)


def test_deviance_start_imputed_reads():
    # Three imputed zeros are evidence. The earlier K4 score was 218.772246.
    a = np.array([[21, 7], [15, 0], [20, 30], [9, 6], [40, 22], [30, 34], [31, 0],
                  [27, 29], [24, 24], [7, 25], [21, 23], [7, 0], [23, 9]])
    ones = np.ones_like(a)
    data = TumorData("test", tuple(f"m{i:03}" for i in range(len(a))), ("r0", "r1"),
                     a, 100*(a > 0), .6*ones, ones, ones, count_observed=a > 0)
    result = _select(prepare_fit(data), 4)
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
    order = _select(prepare_fit(data), 3)
    assert order.k == 3
    np.testing.assert_allclose([row["bic"] for row in order.rows],
                               [1093.5209751603, 369.5742504462, 323.2394738263], atol=1e-6, rtol=0)


def test_endpoint_seed_omits_uninformative_rows(monkeypatch):
    counts = np.array([[0, 30], [30, 9], [0, 6], [20, 10]])
    ones = np.ones_like(counts)
    observed = np.ones_like(counts, dtype=bool)
    observed[0, 0] = False  # imputed endpoint; (2, 0) is measured zero depth
    data = TumorData("case", tuple("abcd"), ("a", "b"), counts, 100*(counts > 0),
                     .6*ones, ones, ones, count_observed=observed)
    model = ClonalModel(prepare_fit(data))
    starts = []

    def capture(model, table, free, weights):
        if len(free) == 2:
            starts.append(free[free[:, 0].argsort()])

    monkeypatch.setattr(order, "_attempt", capture)
    monkeypatch.setattr(order, "_GRID", ())
    order._search(model, 3, lambda k: None)
    assert any(np.allclose(start, [[0, 1], [25/30, 9.5/30]]) for start in starts)


@pytest.mark.parametrize("endpoint", [0., 1.])
def test_endpoint_gradient_against_binomial_identity(endpoint):
    # dP_n(a)/dp = n [P_{n-1}(a-1) - P_{n-1}(a)], including at p=0,1.
    model = _model([1, 9, 10], endpoint=True, depth=10)
    assert np.all(model.scaling == 1.)
    weights = np.array([.4, .3, .3])
    free = np.array([[.5], [endpoint]])
    state = clonal_mixture._evaluate(model, free, weights, optimize=False, floor=1/3, observe=None)
    a = model.alt[:, 0]
    masses = binom.pmf(a[:, None], 10, [1., .5, endpoint]) @ weights
    slope = 10 * (binom.pmf(a-1, 9, endpoint) - binom.pmf(a, 9, endpoint))
    assert state.log_likelihood == pytest.approx(np.log(masses).sum())
    gradient, _ = clonal_mixture.center_gradient(model, state)
    assert gradient[1, 0] == pytest.approx(weights[2] * (slope / masses).sum())


@pytest.mark.parametrize("step", [1, -1])
@pytest.mark.parametrize("position", [0, 13, 26])
def test_neutral_region_masked_active_coordinate(step, position):
    alt = np.insert(np.array([[26, 30]]*13 + [[35, 30]]*13), position, [0, 30], axis=0)
    alt = alt[:, ::step]
    data = _data(alt, depth=100*(alt > 0))
    result = _select(data, 3)
    assert (result.k, result.status) == (1, "k1_certified")
    assert result.rows[0]["bic"] == pytest.approx(284.2184861997247, abs=1e-7, rel=0)
    assert result.rows[1]["bic"] is None


def test_cached_emissions_and_gradient_with_masks():
    alt = np.array([[25, 0, 7], [20, 14, 9], [30, 14, 0]])
    model = _model(alt, depth=100*(alt > 0))
    centers = np.array([[.5, .7, .3], [.8, .2, .9], [0., 1., 0.]])
    weights = np.array([.4, .2, .2, .2])
    state = clonal_mixture._evaluate(model, centers, weights, optimize=False,
                                     floor=1./model.n, observe=None)
    np.testing.assert_array_equal(state.columns, order._cpu_columns(model, centers))
    np.testing.assert_allclose(state.posterior.sum(axis=1), 1.)
    # Independent interior score: sum posterior times the derivative of log mass.
    c = centers[:2, None, :]
    score = model.alt/c - model.ref*model.scaling/(1.-model.scaling*c)
    expected = (state.posterior[:, 1:3].T[:, :, None]*score).sum(axis=1)
    gradient, _ = clonal_mixture.center_gradient(model, state)
    np.testing.assert_allclose(gradient[:2], expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_array_equal(gradient[2], 0.)


def test_weight_transfer_from_nonstationary_start(monkeypatch):
    # Force the transfer loop to do the optimization instead of SLSQP.
    monkeypatch.setattr(scoring, "minimize", lambda _, w, **kw: SimpleNamespace(x=w))
    logs = np.array([[0., -np.inf], [-np.inf, 0.], [-np.inf, 0.]])
    weights = scoring.fit_mixture_weights(logs, [.5, .5])
    np.testing.assert_allclose(weights, [1/3, 2/3], atol=1e-12, rtol=0)
