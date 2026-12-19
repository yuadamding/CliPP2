"""Projection invariants independent of capacity selection or fitted weights."""
from itertools import product

import numpy as np
import pytest

from CliPP2.kernel import distance_set as dts


def check(y, mask, part):
    dts.validate_projection(y, mask, part)
    z, c = part.labels, part.centers
    costs = np.where(mask[:, None, :], y[:, None, :]-c, 0.)**2
    np.testing.assert_array_equal(z, costs.sum(axis=2).argmin(axis=1))
    assert part.sse == pytest.approx(costs.sum(axis=2).min(axis=1).sum())
    np.testing.assert_array_equal(part.counts, np.bincount(z, minlength=len(c)))
    for j, center in enumerate(c):
        np.testing.assert_array_equal(part.support[j], mask[z == j].sum(axis=0))
        for r in np.flatnonzero(part.support[j]):
            mean = y[(z == j) & mask[:, r], r].mean()
            assert center[r] == pytest.approx(min(mean, 1.) if j else 1.)


def test_scalar_against_all_assignments():
    for values in ([1.5, .3, .3, .7, 1., .1, 0.], [.7]*3, [1., 2.], [.1, .2, .3, .1]):
        x = np.array(values)
        path = dts.dts_path(x[:, None], np.ones((len(x), 1), bool), 4)
        for k in (1, 2, 3):
            losses = []
            for labels in product(range(k), repeat=len(x)):
                z = np.array(labels)
                loss = sum((x[z == 0]-1.)**2)
                for j in range(1, k):
                    group = x[z == j]
                    if group.size:
                        loss += sum((group-min(group.mean(), 1.))**2)
                losses.append(loss)
            part = path.partition(k)
            assert part.sse == pytest.approx(min(losses))
            check(x[:, None], np.ones((len(x), 1), bool), part)
        assert len(path.partition(4).centers) == min(4, 1+len(set(x[x < 1.])))


def test_overshoot_does_not_hide_exact_scalar_improvement():
    y = np.array([[.5], [np.nextafter(.5, 1.)], [2.]])
    path = dts.dts_path(y, np.ones_like(y, bool), 3)
    assert path.partition(2).sse == path.partition(3).sse == 1.
    assert path.partition(3).labels.tolist() == [2, 1, 0]


def test_midpoints_deduplication_and_seed_isolation():
    y = np.array([[.75], [.25], [.5], [1.4]])
    part = dts.project(y, np.ones_like(y, bool), [[.5], [1.], [0.], [.5]])
    assert part.labels.tolist() == [0, 1, 1, 0]  # Midpoints prefer higher CCF.
    assert part.centers[:, 0].tolist() == [1., .5]
    d = 2.**-53
    y = np.array([1.-4*d]*3 + [1.-2*d])[:, None]
    path = dts.dts_path(y, np.ones_like(y, bool), 2)
    path.free_seed(2)[:] = 0.
    assert path.partition(2).counts.tolist() == [1, 3]
    assert path.partition(2).sse == (2*d)**2
    with pytest.raises(ValueError):
        path.partition(2).centers[0] = .8


def test_masked_support_and_ties():
    y = np.array([[.1, np.nan], [.1, np.nan], [np.nan, 1.]])
    mask = np.isfinite(y)
    path = dts.dts_path(y, mask, 3)
    part = path.partition(2)
    check(y, mask, part)
    assert part.labels.tolist() == [1, 1, 0] and part.support.tolist() == [[0, 1], [2, 0]]
    assert path.free_seed(2) is None and path.free_seed(3) is None
    assert path.diagnostics[2]["reference_indistinguishable_rows"] == 1
    assert path.diagnostics[3]["reused"]


def test_masked_joint_exact_tie_and_one_ulp():
    # The residuals are permutations of (d, d, 2d), but their squared sums round differently.
    y = np.array([[29, 29, 28, np.nan]]*3)/30
    y[1, 0] = np.nextafter(y[1, 0], 0.)
    y[2, 0] = np.nextafter(y[2, 0], 1.)
    c = np.array([[28, 27, 27, 0], [30]*4])/30
    assert dts.project(y, np.isfinite(y), c).labels.tolist() == [0, 1, 0]


def test_large_zero_loss_group():
    y = np.full((400_000, 1), .64)
    part = dts.dts_path(y, np.ones_like(y, bool), 2).partition(2)
    assert part.sse == 0.
    dts.validate_projection(y, np.ones_like(y, bool), part)


def test_joint_unclipped_and_permuted():
    y = np.array([[1.5, .4], [.4, .4]])
    part = dts.dts_path(y, np.ones_like(y, bool), 2).partition(2)
    np.testing.assert_allclose(part.centers[1], [.95, .4])
    assert part.counts.tolist() == [0, 2]
    y = np.array([[1., 1.], [1., .4], [.4, 1.], [1., .4]])
    for order in (y, y[::-1], y[:, ::-1]):
        mask = np.ones_like(order, bool)
        path = dts.dts_path(order, mask, 3)
        assert np.all(np.diff([path.partition(k).sse for k in (1, 2, 3)]) <= 0.)
        part = path.partition(3)
        check(order, mask, part)
        np.testing.assert_allclose(part.centers[part.labels], order)


def test_joint_pooled_start():
    for blocks, loss in (([[21, 28], [28, 21]], 49/18),
                         ([[24, 29], [29, 24], [24, 30], [30, 24]], 41/24)):
        y = np.repeat(blocks, 100//len(blocks), axis=0)/30
        mask = np.ones_like(y, bool)
        path = dts.dts_path(y, mask, 2)
        part = path.partition(2)
        check(y, mask, part)
        assert part.counts.tolist() == [0, 100]
        assert part.sse == pytest.approx(loss)
        info = path.diagnostics[2]
        assert info["starts"] == 13 and not info["failed_starts"]
        assert info["duplicate_starts"] >= 12-len(blocks)


def test_sweep_monotonicity_and_failed_order(monkeypatch):
    y = np.random.default_rng(5467).random((30, 2))
    mask = np.ones_like(y, bool)
    losses, original = [], dts._project

    def track(*args):
        part = original(*args)
        losses.append(part.sse)
        return part

    monkeypatch.setattr(dts, "_project", track)
    dts._lloyd(y, mask, [[1., 1.], [.1, .3]])
    assert len(losses) > 1 and np.all(np.diff(losses) <= 1e-13)
    monkeypatch.setattr(dts, "_SWEEPS", 0)
    path = dts.dts_path(y, mask, 2)
    assert 2 in path.failures and path.free_seed(2) is None
    info = path.diagnostics[2]
    assert len(info["failed_starts"]) + info["duplicate_starts"] == info["starts"] == 13
    with pytest.raises(dts.ProjectionError):
        path.partition(2)


def test_stationary_lloyd_skips_only_identical_reprojection(monkeypatch):
    y = np.array([[1., 1.], [.5, .75], [.5, .75]])
    mask = np.ones_like(y, bool)
    original, calls = dts._project, []

    def track(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(dts, "_project", track)
    centers = y[:2].copy()
    assert dts._lloyd(y, mask, centers).sse == 0. and len(calls) == 1
    centers[1, 0] = np.nextafter(.5, 0.)
    calls.clear()
    assert dts._lloyd(y, mask, centers).sse == 0. and len(calls) == 2
