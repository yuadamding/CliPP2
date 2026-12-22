"""Private, fixed-dose likelihood search. Only the selected capacity crosses into DTS."""
from collections import Counter, defaultdict
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from math import comb

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.special import logsumexp, xlog1py, xlogy

from ..io.data import freeze_record
from .clonal_mixture import (
    MixtureConvergenceError, MixtureFit, canonical_seed, constrained_weights, fit_order,
    full_centers, mixture_duplicates, order_score, weight_profile,
)
from .scoring import WeightConvergenceError


class SelectionUnresolved(MixtureConvergenceError):
    def __init__(self, status, reason, **details):
        super().__init__(reason)
        self.summary = dict(selection_status=status, reason=reason, **details)


def _final(callback, status, rows=(), k=None):
    if callback is not None:
        callback(dict(operation="bic_final", provisional=False, selection_status=status,
                      selected_k=k, bic_curve=tuple(row.copy() for row in rows)))


def ensure_selectable(n, max_clusters, progress_callback=None):
    """Reject automatic singleton selection before allocating a likelihood backend."""
    if n == 1 and max_clusters > 1:
        _final(progress_callback, "insufficient_n")
        raise SelectionUnresolved("insufficient_n", "Automatic BIC needs at least two mutations", orders=())
    return min(n, max_clusters)


@dataclass(frozen=True, slots=True)
class Order:
    k: int
    status: str
    rows: tuple


@dataclass(slots=True)
class _Row:
    k: int
    best: MixtureFit | None = None
    point: MixtureFit | None = None
    reason: str = "No qualified likelihood fit"

    def summary(self):
        score = self.best.score if self.best else None
        return dict(k=self.k, log_likelihood=score.log_likelihood if score else None,
                    df=score.df if score else None, bic=score.bic if score else None,
                    qualified=bool(score), reason=None if score else self.reason)


def _pilot_centers(model, k, scale=1.):
    """Farthest first from the reference; scale affects only this likelihood start."""
    free = np.empty((k - 1, model.r))
    nearest = np.full(model.n, np.inf)
    order = model.seed_order
    center = np.ones(model.r)
    for j in range(k - 1):
        delta = np.where(model.observed, model.pilots - center, 0.)
        np.minimum(nearest, np.sum(scale * delta**2, axis=1), out=nearest)
        i = order[nearest[order].argmax()]
        free[j] = center = np.where(model.observed[i], model.pilots[i], model.pooled_pilots)
        nearest[i] = -np.inf
    free.setflags(write=False)
    return free


def _interior(centers):
    # Only pilot seeds are nudged, never the fixed clonal row or fitted CCFs.
    return np.clip(centers, 1e-4, 1.-1e-4)


class _PilotGeometry:
    def __init__(self, model):
        self.observed = model.observed[model.seed_order]
        pilots = model.pilots[model.seed_order]
        self.pooled = model.pooled_pilots
        if (pilots.shape != (model.n, model.r) or self.pooled.shape != (model.r,)
                or not np.array_equal(np.isfinite(pilots), self.observed)
                or not self.observed.any(axis=1).all() or not np.isfinite(self.pooled).all()):
            raise ValueError('Pilot geometry requires finite observed pilots and a finite pooled fallback')
        self.values = np.where(self.observed, pilots, 0.)
        self.counts = self.observed.sum(axis=1)
        self.first_ties = []

    def center(self, rows):
        count = self.observed[rows].sum(axis=0)
        return np.divide(self.values[rows].sum(axis=0), count,
                         out=self.pooled.copy(), where=count > 0)

    def distance(self, center, rows):
        return (np.where(self.observed[rows], (self.values[rows]-center)**2, 0.).sum(axis=1)
                / self.counts[rows])

    def split(self, rows, *, keep_ties=False):
        """Split on observed coordinates, assigning missing rows by other coordinates."""
        best, options = None, []
        for r in range(self.values.shape[1]):
            seen = rows[self.observed[rows, r]]
            if len(seen) < 2:
                continue
            ordered = seen[np.argsort(self.values[seen, r], kind='stable')]
            gaps = np.diff(self.values[ordered, r])
            cut = int(gaps.argmax()) + 1
            gap = float(gaps[cut - 1])
            if gap == 0.:
                continue
            key = (-gap, -min(cut, len(ordered)-cut))
            if best is None or key < best:
                best, options = key, []
            if key == best and (keep_ties or not options):
                options.append((ordered[:cut], ordered[cut:], r))
        if best is None:
            middle = len(rows)//2
            return rows[:middle], rows[middle:]
        # Retain equally ranked first splits for the two-free-center start.
        for option in options[1:]:
            pair = self._finish_split(rows, *option)
            self.first_ties.append(_interior([self.center(g) for g in pair]))
        return self._finish_split(rows, *options[0])

    def _finish_split(self, rows, left, right, r):
        missing = rows[~self.observed[rows, r]]
        da = self.distance(self.center(left), missing)
        db = self.distance(self.center(right), missing)
        choose_left = (da < db) | ((da == db) & (len(left) <= len(right)))
        return (np.sort(np.r_[left, missing[choose_left]]),
                np.sort(np.r_[right, missing[~choose_left]]))

    def seed_families(self, maximum):
        groups = [np.arange(len(self.values))]
        centers = [self.center(groups[0])]
        for k in range(1, maximum+1):
            if k > 1:
                j = min((i for i, g in enumerate(groups) if len(g) > 1), key=lambda i: (
                    -float(self.distance(centers[i], groups[i]).sum()), -len(groups[i]), int(groups[i][0])))
                left, right = self.split(groups[j], keep_ties=k == 2 and maximum >= 3)
                groups[j], centers[j] = left, self.center(left)
                groups.append(right)
                centers.append(self.center(right))
            yield _interior(centers)


def _tolerance(a, b):
    return max(1e-5, 64*np.finfo(float).eps*(1.+abs(a)+abs(b)))


def _supported(columns):
    """A matching certifies likelihood support; it never assigns DTS labels."""
    finite = np.isfinite(columns)
    n, k = finite.shape
    if k > n or not finite.any(axis=1).all():
        return False
    # An impossible reference still pays its weight floor, but cannot claim a row.
    if np.isneginf(np.asarray(columns)[:, 0]).all():
        finite = finite[:, 1:]
    return bool(finite.all() or (maximum_bipartite_matching(csr_matrix(finite.T), perm_type="column") >= 0).all())


def _cpu_rows(model, p):
    """Direct binomial mass, independent of the optimizer's packed basis."""
    return (model.constants + xlogy(model.alt, p) + xlog1py(model.ref, -p)).sum(axis=1)


def _cpu_columns(model, free):
    return np.column_stack([_cpu_rows(model, np.minimum(1., model.scaling * center))
                            for center in full_centers(free)])


def _replay(model, free, weights):
    """Replay an active contender with float64 CPU emissions, regardless of backend."""
    ll = logsumexp(_cpu_columns(model, free) + np.log(weights), axis=1).sum()
    return order_score(model, len(weights), ll).bic


def _record_point(model, table, free, weights, columns, ll, *, screen=False):
    """A feasible point can contradict the winner, never qualify itself."""
    if (not np.isfinite(ll) or weights[0] < 1./model.n or np.any(weights < 0.)
            or not abs(weights.sum()-1.) <= 1e-12):
        return np.inf
    if np.any(weights[1:] == 0.):
        # Re-evaluate the *lower* order without altering the ongoing optimizer.
        live = weights > 0.
        free, weights = free[live[1:]], weights[live]
        columns = _cpu_columns(model, free)
        ll = logsumexp(columns + np.log(weights), axis=1).sum()
        if not np.isfinite(ll):
            return np.inf
    k = len(weights)
    row = table[k-1]
    score = order_score(model, k, ll)
    improves = row.point is None or score.bic < row.point.score.bic
    if improves or screen:
        if not _supported(columns) or next(mixture_duplicates(
                model, full_centers(free), weights, columns, ll), None) is not None:
            return np.inf
        if improves:
            row.point = MixtureFit(free, weights, score)
    return score.bic


_GRID = (*[i/20 for i in range(1, 20)], .975, .99)


def _k2_screen(model, table, c, *, profile=False):
    free = np.full((1, model.r), c)
    columns = model.log_columns(free)
    b = 1./model.n

    def score(w):
        ll = np.logaddexp(columns[:, 0]+np.log(w[0]), columns[:, 1]+np.log(w[1])).sum()
        return _record_point(model, table, free, w, columns, ll, screen=True)

    best = min(score(np.array([q, 1.-q])) for q in dict.fromkeys((.5, b, .01, .1, .9, .99)) if q >= b)
    if profile and np.isfinite(best):
        try:
            w = weight_profile(columns, np.array([.5, .5]), b)
            if w[1] > 0.:
                best = min(best, score(w))
        except WeightConvergenceError:
            pass  # The feasible grid score remains a valid witness.
    return best


def _recovery_seeds(model, table, row):
    """Refine up to three scalar minima, then retry the strongest witnesses."""
    point = row.point
    if row.k == 2 and model.r == 1:
        grid = (0., *_GRID, 1.)
        value = partial(_k2_screen, model, table, profile=True)
        scores = [value(x) for x in grid]
        minima = [j for j, v in enumerate(scores[:-1]) if np.isfinite(v)
                  and (not j or v <= scores[j-1]) and v <= scores[j+1]]
        for j in sorted(minima, key=scores.__getitem__)[:3]:
            res = minimize_scalar(value, method="bounded", bounds=(grid[max(j-1, 0)], grid[j+1]),
                                  options={"xatol": 1e-12})
            if res.success and np.isfinite(res.fun):
                yield np.array([[res.x]]), np.full(2, .5)
    for trial in (point, row.point):
        centers, weights = trial.free_centers, trial.weights
        if row.k == 1:
            yield centers, weights
            return
        cols = model.log_columns(centers)
        # Joint retries always start with an EM step; only scalar retries
        # need a weight solve to decide whether to take that step.
        profiled = None
        if model.r == 1:
            with suppress(WeightConvergenceError):
                profiled = weight_profile(cols, weights, 1./model.n)
        if profiled is None or np.any(profiled[1:] == 0.):
            joint = cols + np.log(weights)
            tau = np.exp(joint - logsumexp(joint, axis=1, keepdims=True))
            centers = np.array([model.center_mle(p, c) for p, c in zip(tau[:, 1:].T, centers)])
            weights = constrained_weights(tau.mean(axis=0), 1./model.n)
        yield centers, weights
        if trial is row.point or row.k > 2:
            break


def _attempt(model, table, centers, weights, *, retry=False):
    row = table[len(weights)-1]
    observe = partial(_record_point, model, table)
    try:
        if row.k > 1:
            columns = model.log_columns(centers)
            starts = [weights]
            if row.k == 2 and not retry:
                starts.append(np.array([1./model.n, 1.-1./model.n]))
            for w in starts:
                with np.errstate(divide="ignore"):
                    observe(centers, w, columns, logsumexp(columns + np.log(w), axis=1).sum())
        fit = fit_order(model, centers, weights, gradient_tolerance=1e-7 if retry else 1e-5, observe=observe)
        if row.best is None or fit.score.log_likelihood > row.best.score.log_likelihood:
            if not _supported(model.log_columns(fit.free_centers)):
                raise MixtureConvergenceError("No matching covers every likelihood component")
            row.best = fit
    except (MixtureConvergenceError, WeightConvergenceError) as exc:
        row.reason = str(exc)


def _saturated_rows(model):
    """Maximum binomial log mass with a separate bounded CCF for every cell."""
    p = np.where(model.observed, model.scaling*np.nan_to_num(model.pilots), 0.)
    return _cpu_rows(model, p)


def _deviance_seed(model, fit, saturated):
    """Extend the previous qualified mixture at its least explained mutation."""
    joint = model.log_columns(fit.free_centers) + np.log(fit.weights)
    deficit = saturated - logsumexp(joint, axis=1)
    i = model.seed_order[deficit[model.seed_order].argmax()]
    extra = np.where(model.observed[i], model.pilots[i], model.pooled_pilots)
    return np.vstack((fit.free_centers, extra))


def _saturated_bound(model):
    """At most this much log likelihood can be gained over the all-clonal fit."""
    if not np.isfinite(model.log_clonal).all():
        return None
    gain = float((_saturated_rows(model) - model.log_clonal).sum())
    return max(0., gain) if np.isfinite(gain) else None


def _bernstein_certificate(model):
    """Bound K=1 improvement after factoring out regions maximized at C0."""
    region = 0
    if model.r > 1:
        # A >= D*s implies a likelihood ratio <= 1 for all bounded centers.
        # Compare the stored slope exactly; masked entries have A=D=0.
        def can_improve(r):
            for a, d, s in zip(model.alt[:, r], model.depth[:, r], model.scaling[:, r]):
                p, q = s.as_integer_ratio()
                if int(a)*q < int(d)*p:
                    return True
            return False

        active = [r for r in range(model.r) if can_improve(r)]
        if len(active) != 1:
            return False
        region, = active
    # Masked cells contribute the constant ratio 1 in the degree-zero group.
    # Test slope equality only where the likelihood uses this region.
    depth = model.depth[:, region]
    slopes = model.scaling[model.observed[:, region], region]
    if not slopes.size:
        return False
    slope = slopes[0]
    if (model.n < 2 or not 0. < slope < 1. or not np.all(slopes == slope)
            or depth.max() > 512):
        return False
    p, q = slope.as_integer_ratio()
    groups = defaultdict(Counter)
    for d, f in zip(depth, model.ref[:, region]):
        groups[int(d)][int(f)] += 1
    degree = max(groups)
    coeff = [0] * (degree + 1)
    # Elevate by u + (1-u) before adding depth d. Each coefficient of
    # u^(d-h) (1-u)^h is scaled by (q-p)^h, so all arithmetic is exact.
    for d in range(min(groups), degree + 1):
        for h in range(d, 0, -1):
            coeff[h] += (q-p) * coeff[h-1]
        if counts := groups.get(d):
            for h in range(max(counts) + 1):
                coeff[h] += q**h * sum(n * comb(f, h) for f, n in counts.items() if f >= h)
    # log(x) <= x-1: bounding the summed likelihood ratio by N suffices.
    return all(coeff[h] <= model.n * comb(degree, h) * (q-p)**h for h in range(1, degree + 1))


def _winner(table):
    return min((r.best for r in table if r.best), key=lambda fit: (fit.score.bic, fit.score.k), default=None)


def _search(model, cap, free_seed, progress_callback=None):
    table = [_Row(k) for k in range(1, cap+1)]
    farthest = _pilot_centers(model, cap)
    weighted = _pilot_centers(model, cap, model.depth * model.scaling)
    saturated = _saturated_rows(model) if cap >= 3 else None
    previous = None
    pilots = _PilotGeometry(model)
    for row, current in zip(table, pilots.seed_families(cap), strict=True):
        k = row.k
        if k == 1:
            _attempt(model, table, np.empty((0, model.r)), np.ones(1))
        else:
            nearest = np.argmin(np.sum((current-1.)**2, axis=1))
            starts = [farthest[:k-1], previous, np.delete(current, nearest, axis=0),
                      free_seed(k), weighted[:k-1]]
            if k == 2:
                starts.append(model.pooled_pilots[None])
                for c in _GRID:
                    _k2_screen(model, table, c)
            elif k == 3:
                starts.extend(pilots.first_ties)
                # An imputed zero is a likelihood endpoint. Ordinary Euclidean
                # splits can miss the face where only one free group has zero CCF.
                for seen, alt in zip(pilots.observed.T, model.alt[model.seed_order].T):
                    zero, positive = seen & (alt == 0), seen & (alt > 0)
                    if zero.any() and positive.any():
                        starts.append(np.stack((pilots.center(zero), pilots.center(positive))))
            if k >= 3 and table[k-2].best is not None:
                starts.append(_deviance_seed(model, table[k-2].best, saturated))
            seen = set()
            for free in starts:
                if free is not None:
                    seed, weights = canonical_seed(free, np.full(k, 1./k))
                    key = seed.tobytes()
                    if key not in seen:
                        seen.add(key)
                        _attempt(model, table, seed, weights)
        previous = current
        if progress_callback is not None:
            progress_callback(dict(operation="bic_order", provisional=True, **row.summary()))

    # Challenge the provisional winner at one adjacent order, with the usual gates.
    best = _winner(table)
    if best is not None and best.score.k == 2 and cap >= 3:
        free = np.vstack((best.free_centers, model.pooled_pilots))
        _attempt(model, table, free, np.full(3, 1./3.))
    elif best is not None and best.score.k >= 3:
        free, weights = best.free_centers, best.weights
        drop = min(range(len(free)), key=lambda j: (weights[j+1], *free[j]))
        w = np.delete(weights, drop + 1)
        _attempt(model, table, np.delete(free, drop, axis=0), w / w.sum())

    # A retry at K can expose new witnesses only at j <= K. Descending order
    # ensures even those in earlier, already visited rows receive their retry.
    for row in reversed(table):
        if row.point is None:
            continue
        best = _winner(table)
        bic = row.point.score.bic
        if best is None or best.score.bic - bic > _tolerance(best.score.bic, bic):
            for free, weights in _recovery_seeds(model, table, row):
                _attempt(model, table, free, weights, retry=True)
    return table


def select_order(model, cap, free_seed, progress_callback=None):
    """Search every permitted order. No likelihood parameters leave the selector."""
    if type(cap) is not int or not 1 <= cap <= model.n:
        raise ValueError("Require integer capacity from one to the number of mutations")
    table = _search(model, cap, free_seed, progress_callback)
    rows = tuple(r.summary() for r in table)

    def fail(status, reason):
        _final(progress_callback, status, rows)
        raise SelectionUnresolved(status, reason, orders=rows)

    def replay(candidate):
        try:
            score = _replay(model, candidate.free_centers, candidate.weights)
        except MixtureConvergenceError:
            fail("unresolved_dominated", "Nonfinite candidate BIC on replay")
        if abs(candidate.score.bic-score) > _tolerance(candidate.score.bic, score):
            fail("unresolved_dominated", "Candidate BIC did not replay")
        return score

    best = _winner(table)
    if best is None:
        fail("unresolved_no_fit", "No qualified likelihood fit")
    k, bic = best.score.k, replay(best)
    for row in table:
        for candidate in (row.best, row.point):
            if candidate is None or candidate is best:
                continue
            score = replay(candidate)
            if bic-score > _tolerance(bic, score):
                fail("unresolved_dominated", "Better feasible score remains after recovery")
    gain = _saturated_bound(model) if cap > 1 else None
    penalty = (model.r+1)*np.log(model.n)
    certified = gain is not None and penalty - 2*gain > _tolerance(bic, bic+penalty)
    if certified and k > 1:
        fail("unresolved_dominated", "Selected order contradicts K=1 certificate")
    if k > 1:
        status = "selected"
    elif cap == 1:
        status = "restricted_k1"
    elif certified or (table[1].best is None and _bernstein_certificate(model)):
        status = "k1_certified"
    elif table[1].best is not None:
        status = "k1_compared"
    else:
        fail("unresolved_k1", "No qualified K=2 competitor or K=1 certificate")
    _final(progress_callback, status, rows, k)
    return Order(k, status, freeze_record(rows))
