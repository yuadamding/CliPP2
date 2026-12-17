"""Occupied distance-to-set clustering with an immutable all-ones centroid."""
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import xlog1py, xlogy

from ..io.data import freeze_record, readonly_array
from .clonal_mixture import _equivalent, duplicate_centers, full_centers


class InfeasiblePartition(ValueError):
    """The requested assignment has insufficient support."""


class CollapsedPartition(InfeasiblePartition):
    """Distinct occupied groups have identical fully supported CCFs."""


class DistanceConvergenceError(RuntimeError):
    """A numerical start failed before completing the common schedule."""


# On [0, 1], each bisection moves the midpoint by an exact power of two.
_MIDPOINT_STEPS = tuple(.25 * .5**i for i in range(42))
_OUTER_STEPS = 28
_SWEEPS = 100
_TOLERANCE = 1e-12
_EXPONENTS = range(-2, 6)


@dataclass(frozen=True, slots=True)
class Partition:
    labels: np.ndarray
    free_centers: np.ndarray
    supported: np.ndarray
    counts: np.ndarray
    terminal_objective: float | None
    diagnostics: Mapping

    def __post_init__(self):
        for field in ("labels", "free_centers", "supported", "counts"):
            object.__setattr__(self, field, readonly_array(getattr(self, field)))
        object.__setattr__(self, "diagnostics", freeze_record(self.diagnostics))


def penalty_schedule(model):
    scale = np.median((model.depth * model.scaling)[model.observed])
    levels = tuple(float(scale * 4.**j) for j in _EXPONENTS)
    if not np.isfinite(levels).all() or min(levels) <= 0:
        raise ValueError("Continuation needs a finite positive effective depth scale")
    return levels


def squared_distances(model, x, centers):
    """Unnormalized distances; no pairwise mutation matrix or N x K x R tensor."""
    cost = np.empty((model.n, len(centers)))
    for j, center in enumerate(centers):
        delta = np.where(model.observed, x - center, 0.)
        cost[:, j] = np.einsum("ij,ij->i", delta, delta)
    cost[~np.isfinite(model.log_clonal), 0] = np.inf
    return cost


def _occupied(labels, n, k):
    return (labels.shape == (n,) and labels.dtype.kind in "iu" and
            np.all((labels >= 0) & (labels < k))
            and np.bincount(labels.astype(int, copy=False), minlength=k).all())


def assign_occupied(cost, incumbent=None):
    """Match distinct representatives at minimum excess over independent minima."""
    cost = np.asarray(cost, dtype=float)
    if cost.ndim != 2 or not all(cost.shape) or np.isnan(cost).any() or np.any(cost < 0):
        raise ValueError("Expected nonnegative distances in a nonempty N by K matrix")
    n, k = cost.shape
    base = cost.min(axis=1)
    if n < k or not np.isfinite(base).all():
        raise InfeasiblePartition("Not enough mutations or no feasible label for a mutation")
    labels = cost.argmin(axis=1)
    if not np.bincount(labels, minlength=k).all():
        try:
            rows, cols = linear_sum_assignment((cost - base[:, None]).T)
        except ValueError as exc:
            raise InfeasiblePartition("No distinct feasible representatives") from exc
        if len(rows) != k or not np.isfinite(cost[cols, rows]).all():
            raise InfeasiblePartition("No distinct feasible representatives")
        labels[cols] = rows
    if incumbent is not None:
        incumbent = np.asarray(incumbent)
        if not _occupied(incumbent, n, k):
            raise ValueError("Incumbent must occupy all labels")
        index = np.arange(n)
        old = cost[index, incumbent].sum()
        if np.isfinite(old) and old - cost[index, labels].sum() <= _TOLERANCE * max(1., old):
            return incumbent
    return labels


def _latent(a, f, s, target, penalty):
    # Endpoint derivatives must be tested before clearing x(1-sx).
    lower = (a == 0.) & (s * f >= penalty * target)
    with np.errstate(divide="ignore", invalid="ignore"):
        upper = -a + np.where(f == 0., 0., s * f / (1. - s)) + penalty * (1. - target) <= 0.
    x = upper.astype(float)
    interior = ~(lower | upper)
    if interior.any():
        a, f, s, target = (v[interior] for v in (a, f, s, target))
        mid = np.full(a.shape, .5)
        sd = s * (a + f)
        for step in _MIDPOINT_STEPS:
            negative = sd * mid - a + penalty * (mid - target) * mid * (1. - s * mid) < 0.
            mid += np.where(negative, step, -step)
        x[interior] = mid
    return x


def update_latent_ccf(model, targets, penalty):
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError("Expected a finite nonnegative penalty")
    if not penalty:
        return model.pilots.copy()
    mask = model.observed
    x = np.full(mask.shape, np.nan)
    x[mask] = _latent(model.alt[mask], model.ref[mask], model.scaling[mask],
                      np.asarray(targets)[mask], penalty)
    return x


def profiled_costs(model, centers, penalty):
    """Minimize each observed latent CCF anew for every proposed membership."""
    i, r = np.nonzero(model.observed)
    a, f, s = model.alt[i, r], model.ref[i, r], model.scaling[i, r]
    costs = np.empty((model.n, len(centers)))
    for j, center in enumerate(centers):
        target = center[r]
        x = _latent(a, f, s, target, penalty)
        p = s * x
        loss = .5 * penalty * (x - target)**2 - xlogy(a, p) - xlog1py(f, -p)
        costs[:, j] = np.bincount(i, weights=loss, minlength=model.n)
    costs[~np.isfinite(model.log_clonal), 0] = np.inf
    return costs


def _free_groups(model, labels, k):
    i, r = np.nonzero(model.observed & (labels[:, None] != 0))
    index = (labels[i] - 1) * model.r + r
    return i, r, index, np.bincount(index, minlength=(k - 1) * model.r)


def update_free_centers(model, x, labels, k, *, groups=None):
    i, r, index, counts = _free_groups(model, labels, k) if groups is None else groups
    sums = np.bincount(index, weights=x[i, r], minlength=len(counts))
    fallback = np.tile(model.pooled_pilots, k - 1)
    return np.divide(sums, counts, out=fallback, where=counts > 0).reshape(k - 1, model.r)


def solve_continuous_block(model, labels, k, penalty):
    """For each free group-region, bisect sum(t - x_i(t)), a monotone score."""
    groups = _free_groups(model, labels, k)
    i, r, group, counts = groups
    a, f, s = model.alt[i, r], model.ref[i, r], model.scaling[i, r]
    size = len(counts)
    lo, hi = np.zeros(size), np.ones(size)
    for _ in range(_OUTER_STEPS):
        t = .5 * (lo + hi)
        latent = _latent(a, f, s, t[group], penalty)
        score = np.bincount(group, weights=t[group] - latent, minlength=size)
        lo = np.where(score <= 0., t, lo)
        hi = np.where(score >= 0., t, hi)
    free = np.where(counts, .5 * (lo + hi), np.tile(model.pooled_pilots, k - 1))
    centers = full_centers(free.reshape(k - 1, model.r))
    targets = centers[labels]
    x = update_latent_ccf(model, targets, penalty)
    means = update_free_centers(model, x, labels, k, groups=groups)
    mask = model.observed & (x > 0.) & (x < 1.)
    p = model.scaling[mask] * x[mask]
    residual = (model.depth[mask] * p - model.alt[mask]
                + penalty * (x[mask] - targets[mask]) * x[mask] * (1. - p))
    return x, centers, dict(
        max_interior_polynomial_residual=float(np.max(np.abs(residual), initial=0.)),
        max_mean_residual=float(np.max(np.abs(centers[1:] - means), initial=0.)))


def _occupancy(cost, labels):
    nearest = cost.argmin(axis=1)
    rows = np.arange(len(labels))
    excess = cost[rows, labels] - cost[rows, nearest]
    # Matching can move the only nearest clonal row to another empty group.
    return dict(unconstrained_clonal=int(np.count_nonzero(nearest == 0)),
                forced_clonal=not np.any((labels == 0) & (nearest == 0)),
                forced_labels=int(np.count_nonzero(nearest != labels)),
                excess_cost=float(excess.sum()))


def fit_distance_set(model, initial_centers, levels=None, *, seen=None):
    """Solve all levels; only a converged final level can supply labels."""
    k = len(initial_centers)
    if (initial_centers.shape != (k, model.r) or k < 1 or not np.all(initial_centers[0] == 1.)
            or not np.isfinite(initial_centers).all() or np.any((initial_centers < 0.) | (initial_centers > 1.))):
        raise ValueError("Expected finite K by R CCFs with fixed clonal row zero")
    levels = penalty_schedule(model) if levels is None else tuple(levels)
    if not levels or not np.isfinite(levels).all() or min(levels) <= 0.:
        raise ValueError("Expected a nonempty positive finite penalty schedule")
    cost = squared_distances(model, model.pilots, initial_centers)
    labels = assign_occupied(cost)
    if seen is not None:
        # Ties depend on label order; identical labels can diverge across schedules.
        key = levels, labels.tobytes()
        if key in seen:
            return None
        seen.add(key)
    initial = _occupancy(cost, labels)
    sweeps = []
    profile_moves = 0
    mask = model.observed
    rows = np.arange(model.n)
    for level, penalty in enumerate(levels, 1):
        previous = None
        for sweep in range(1, _SWEEPS + 1):
            x, centers, residuals = solve_continuous_block(model, labels, k, penalty)
            p = model.scaling[mask] * x[mask]
            nll = -float((xlogy(model.alt[mask], p) + xlog1py(model.ref[mask], -p)).sum())
            cost = squared_distances(model, x, centers)
            objective = nll + .5 * penalty * float(cost[rows, labels].sum())
            if not np.isfinite(objective):
                raise DistanceConvergenceError("Nonfinite distance-to-set objective")
            if previous is not None and objective > previous + _TOLERANCE * max(1., previous):
                raise DistanceConvergenceError("Distance-to-set objective increased within a level")
            updated = assign_occupied(cost, labels)
            if level == len(levels) and np.array_equal(updated, labels):
                # At large penalties x is pinned to the incumbent. Compare
                # alternatives after optimizing x, not at its incumbent value.
                cost = profiled_costs(model, centers, penalty)
                updated = assign_occupied(cost, labels)
                previous = float(cost[rows, updated].sum())
                profile_moves += int(not np.array_equal(updated, labels))
            else:
                previous = nll + .5 * penalty * float(cost[rows, updated].sum())
            if np.array_equal(updated, labels):
                sweeps.append(sweep)
                break
            labels = updated
        else:
            raise DistanceConvergenceError(f"Label sweeps exhausted at penalty {penalty:g}")

    diagnostics = dict(initial=initial, sweeps=tuple(sweeps), profile_moves=profile_moves,
                       **residuals, **_occupancy(cost, labels),
                       max_deviation=float(np.max(np.abs(x[mask] - centers[labels][mask]))))
    return labels, objective, diagnostics


def refit_partition(model, labels, k, terminal_objective=None, diagnostics=None):
    """Fit unpenalized hard centers once. Unsupported coordinates seed scoring only."""
    labels = np.asarray(labels)
    if not _occupied(labels, model.n, k):
        raise InfeasiblePartition("Every cluster including the clonal group must be occupied")
    labels = labels.astype(int, copy=False)
    if not np.isfinite(model.log_clonal[labels == 0]).all():
        raise InfeasiblePartition("Impossible clonal emission")
    free = np.empty((k - 1, model.r))
    supported = np.empty_like(free, dtype=bool)
    for j in range(k - 1):
        group = labels == j + 1
        indicator = group.astype(float)
        supported[j] = model.observed[group].any(axis=0)
        for r in range(model.r):
            free[j, r] = model.coordinate_mle(r, indicator, model.pooled_pilots[r])
    centers = full_centers(np.where(supported, free, np.nan))

    def equivalent(i, j):
        # Only the conditional likelihood of group j changes if it joins i.
        group = labels == j
        return _equivalent(model.regional_columns(centers[j])[group].sum(),
                           model.regional_columns(centers[i])[group].sum())

    if duplicate_centers(centers, equivalent):
        raise CollapsedPartition("Duplicate fully supported conditional centers")
    return Partition(labels, free, supported, np.bincount(labels), terminal_objective, diagnostics or {})
