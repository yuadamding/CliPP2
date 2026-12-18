"""Propose starts, select a qualified mixture by BIC and decode it once."""
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from numbers import Integral

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, xlog1py, xlogy

from ..io.data import freeze_record
from .clonal_mixture import (
    CollapsedOrder, MixtureConvergenceError, MixtureFit, at_floor, boundary_check,
    canonical_seed, constrained_weights, fit_order, full_centers, order_score, weight_profile,
)
from .scoring import WeightConvergenceError
from .distance_set import (
    CollapsedPartition, DistanceConvergenceError, InfeasiblePartition, Partition,
    assign_occupied, fit_distance_set, occupancy_diagnostics, penalty_schedule, refit_partition,
)


class SelectionUnresolved(MixtureConvergenceError):
    """No publishable solution. Preserve the reason and the competing scores."""

    def __init__(self, status, reason, **details):
        super().__init__(reason)
        self.summary = dict(selection_status=status, reason_code=status, reason=reason,
                            smf_primary=None, **details)


@dataclass(frozen=True, slots=True)
class SearchResult:
    best: Partition
    mixture: MixtureFit
    diagnostics: Mapping

    @property
    def score(self):
        return self.mixture.score


def occupied_map(model, fit):
    """Minimize total lost log posterior, with a distinct representative for every label."""
    joint, k = fit.log_joint, fit.score.k
    if joint.shape != (model.n, k) or not np.isfinite(joint.max(axis=1)).all():
        raise MixtureConvergenceError("Invalid selected mixture log masses")
    cost = joint.max(axis=1, keepdims=True) - joint
    labels = assign_occupied(cost)
    support = np.zeros((k, model.r), dtype=bool)
    np.logical_or.at(support, labels, model.observed)
    return Partition(labels, fit.free_centers, support[1:], np.bincount(labels, minlength=k),
                     None, occupancy_diagnostics(cost, labels))


def _all_clonal(model):
    ll = float(model.log_clonal.sum())
    if not np.isfinite(-2. * ll):
        raise MixtureConvergenceError("Nonfinite all-clonal BIC")
    return MixtureFit(order_score(model, 1, ll, 1.), np.empty((0, model.r)),
                      np.ones(1), model.log_clonal[:, None])


def _pilot_centers(model, k, weight=1.):
    """Farthest first from the clonal center, over observed coordinates."""
    free = np.empty((k - 1, model.r))
    nearest = np.full(model.n, np.inf)
    order = getattr(model, "seed_order", np.arange(model.n))
    center = np.ones(model.r)
    for j in range(k - 1):
        delta = np.where(model.observed, model.pilots - center, 0.)
        np.minimum(nearest, np.sum(weight * delta**2, axis=1), out=nearest)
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

    def center(self, rows):
        count = self.observed[rows].sum(axis=0)
        return np.divide(self.values[rows].sum(axis=0), count,
                         out=self.pooled.copy(), where=count > 0)

    def distance(self, center, rows=slice(None)):
        return (np.where(self.observed[rows], (self.values[rows]-center)**2, 0.).sum(axis=1)
                / self.counts[rows])

    def split(self, rows):
        """Split on observed coordinates, assigning missing rows by other coordinates."""
        best = None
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
            key = (-gap, -min(cut, len(ordered)-cut), r)
            if best is None or key < best[0]:
                best = key, ordered[:cut], ordered[cut:], r
        if best is None:
            middle = len(rows)//2
            return rows[:middle], rows[middle:]
        _, left, right, r = best
        missing = rows[~self.observed[rows, r]]
        da = self.distance(self.center(left), missing)
        db = self.distance(self.center(right), missing)
        choose_left = (da < db) | ((da == db) & (len(left) <= len(right)))
        return (np.sort(np.r_[left, missing[choose_left]]),
                np.sort(np.r_[right, missing[~choose_left]]))

    def seed_families(self, maximum):
        """Increment the two families without an N by N distance matrix."""
        selected = []
        distances = np.full(len(self.values), np.inf)
        row = self.distance(self.pooled).argmin()
        groups = [np.arange(len(self.values))]
        group_centers = [self.center(groups[0])]
        for k in range(1, maximum+1):
            point = np.where(self.observed[row], self.values[row], self.pooled)
            selected.append(point)
            np.minimum(distances, self.distance(point), out=distances)
            distances[row] = -np.inf  # Selected rows stay ineligible even on exact ties.
            row = distances.argmax()
            if k > 1:
                j = min((i for i, group in enumerate(groups) if len(group) > 1), key=lambda i: (
                    -float(self.distance(group_centers[i], groups[i]).sum()), -len(groups[i]), int(groups[i][0])))
                left, right = self.split(groups[j])
                groups[j], group_centers[j] = left, self.center(left)
                groups.append(right)
                group_centers.append(self.center(right))
            yield _interior(selected), _interior(group_centers)


def _starts(previous, current, levels, weighted):
    for mode, pair in (("prepend", previous), ("replace", current)):
        for family, free in zip(("farthest", "split"), pair):
            if mode == "replace":
                nearest = np.argmin(np.sum((free - 1.)**2, axis=1))
                free = np.delete(free, nearest, axis=0)
            yield f"{mode}_{family}", full_centers(free), levels
    # Depth influences this seed only, not the distance objective or BIC pilot.
    yield "terminal_weighted", full_centers(weighted), levels[-1:]


def _canonical_labels(labels, k, order):
    # First evidence-ranked mutation per free group; label zero never moves.
    first = np.full(k, len(labels))
    np.minimum.at(first, labels[order], np.arange(len(labels)))
    inverse = np.zeros(k, dtype=int)
    inverse[1 + np.argsort(first[1:])] = np.arange(1, k)
    return inverse[labels]


def _partitions(model, k, starts, details):
    if k == 1:
        try:
            part = refit_partition(model, np.zeros(model.n, dtype=int), 1,
                                   diagnostics=dict(forced_clonal=False, sweeps=()))
        except InfeasiblePartition as exc:
            details.append(dict(start="analytic", status="infeasible", reason=str(exc)))
            return
        details.append(dict(start="analytic", status="completed"))
        yield "analytic", part
        return

    distinct, seen = {}, set()
    for name, centers, levels in starts:
        record = dict(start=name)
        details.append(record)
        try:
            solution = fit_distance_set(model, centers, levels, seen=seen)
        except (InfeasiblePartition, DistanceConvergenceError) as exc:
            record.update(status="infeasible" if isinstance(exc, InfeasiblePartition)
                          else "nonconverged", reason=str(exc))
            continue
        if solution is None:
            record.update(status="duplicate_path")
            continue
        labels, q, diagnostics = solution
        labels = _canonical_labels(labels, k, model.seed_order)
        record.update(status="completed", terminal_objective=q, **diagnostics)
        key = labels.tobytes()
        if key in distinct:
            old_q, _, _, old_record = distinct[key]
            if q >= old_q:
                record.update(status="duplicate", duplicate_of=old_record["start"])
                continue
            old_record.update(status="duplicate", duplicate_of=name)
        distinct[key] = q, labels, diagnostics, record

    for q, labels, diagnostics, record in distinct.values():
        try:
            part = refit_partition(model, labels, k, q, diagnostics)
        except CollapsedPartition as exc:
            record.update(status="collapsed", reason=str(exc))
        except InfeasiblePartition as exc:
            record.update(status="infeasible", reason=str(exc))
        else:
            yield record["start"], part


def _tolerance(a, b):
    return max(1e-5, 64*np.finfo(float).eps*(1.+abs(a)+abs(b)))


def _dominated(winner, point):
    if point is None:
        return False
    if winner is None:
        return True
    a, b = winner.score.bic, point["score"]
    return a-b > _tolerance(a, b)


def _record_point(model, row, record, free, weights, columns, ll):
    """A feasible point can disprove a winner but cannot qualify itself."""
    k = row["k"]
    if weights[0] == 0. and np.all(weights[1:] > 0.):
        weights = constrained_weights(weights, 1./model.n)
        ll = float(logsumexp(columns + np.log(weights), axis=1).sum())
    if not np.isfinite(ll) or np.any(weights <= 0.) or weights[0] < row["floor"]:
        return
    score = order_score(model, k, ll, weights[0]).bic
    if score >= record.get("best_feasible_score", np.inf):
        return
    centers = full_centers(free)
    if len({tuple(c) for c in centers}) != k:
        record["screen_rejection"] = "duplicate_center"
        return
    # Dense columns always have a matching. For partially supported columns,
    # checking each component in isolation is insufficient (Hall conflicts).
    if not np.isfinite(columns).all():
        try:
            assign_occupied(np.where(np.isfinite(columns), 0., np.inf))
        except InfeasiblePartition:
            record["screen_rejection"] = "infeasible_support"
            return
    record["best_feasible_score"] = score
    if score < row.get("best_feasible", {}).get("score", np.inf):
        row["best_feasible"] = dict(score=score, origin=record["start"], log_likelihood=float(ll),
                                    centers=free.tolist(), weights=weights.tolist())


def _point(model, row, record, centers, weights, columns):
    if len(weights) == 2:
        ll = np.logaddexp(columns[:, 0]+np.log(weights[0]), columns[:, 1]+np.log(weights[1])).sum()
    else:
        ll = logsumexp(columns+np.log(weights), axis=1).sum()
    _record_point(model, row, record, centers, weights, columns, ll)


_GRID = (*[i/20 for i in range(1, 20)], .975, .99)


def _k2_screen(model, row, c, *, profile=False):
    """Always score the original grid points before trying to optimize."""
    free = np.full((1, model.r), c)
    cols = model.log_columns(free)
    rec = dict(start=f"grid_{c:.17g}")
    b = 1./model.n
    for w in dict.fromkeys((.5, b, .01, .1, .9, .99)):
        if w >= row["floor"]:
            _point(model, row, rec, free, np.array([w, 1.-w]), cols)
    if profile and "best_feasible_score" in rec:
        try:
            w = weight_profile(cols, np.array([.5, .5]), row["floor"])
        except WeightConvergenceError:
            rec["failure_kind"] = "weight_solver"
        else:
            if 0 < w[0] < 1:
                _point(model, row, rec, free, w, cols)
    return rec


def _point_parameters(model, point):
    """Restore the (0, R) shape lost when an all-clonal witness is serialized."""
    weights = np.asarray(point["weights"])
    return np.asarray(point["centers"]).reshape(len(weights)-1, model.r), weights


def _recovery_seeds(model, row):
    """Refine up to three distinct profile minima, retaining even failed-search witnesses."""
    point = row["best_feasible"]
    if row["k"] == 2 and model.r == 1:
        grid = (0., *_GRID, 1.)
        def value(c):
            return _k2_screen(model, row, c, profile=True).get("best_feasible_score", np.inf)
        scores = [value(x) for x in grid]
        minima = [j for j, v in enumerate(scores) if np.isfinite(v)
                  and (not j or v <= scores[j-1]) and v <= scores[j+1]]
        for j in sorted(minima, key=scores.__getitem__)[:3]:
            lo, hi = grid[max(j-1, 0)], grid[j+1]
            res = minimize_scalar(value, method="bounded", bounds=(lo, hi),
                                  options={"xatol": 1e-12})
            if res.success and np.isfinite(res.fun):
                yield f"profile_{j}", np.array([[res.x]]), np.full(2, .5)
    for name, trial in (("recovery", point), ("profile_best", row["best_feasible"])):
        centers, weights = _point_parameters(model, trial)
        if row["k"] == 1:
            yield name, centers, weights  # _attempt uses the analytic fit.
            return
        cols = model.log_columns(centers)
        try:
            profiled = weight_profile(cols, weights, row["floor"])
        except WeightConvergenceError:
            profiled = None
        if profiled is None or np.any(profiled[1:] == 0.) or model.r > 1:
            joint = cols + np.log(weights)
            tau = np.exp(joint - logsumexp(joint, axis=1, keepdims=True))
            centers = np.array([model.center_mle(p, c) for p, c in zip(tau[:, 1:].T, centers)])
            weights = constrained_weights(tau.mean(axis=0), row["floor"])
        yield name, centers, weights
        if trial is row["best_feasible"] or row["k"] > 2:
            break


def _attempt(model, row, name, centers, weights, options, kind):
    k = row["k"]
    rec = dict(start=name, kind=kind)
    row["score_attempts"].append(rec)
    try:
        if k == 1:
            fit = _all_clonal(model)
        else:
            observe = partial(_record_point, model, row, rec)
            columns = model.log_columns(centers)
            if (weights > 0.).all():
                _point(model, row, rec, centers, weights, columns)
            rec["initial_score"] = rec.get("best_feasible_score")
            if k == 2 and kind == "direct":
                b = 1./model.n
                _point(model, row, rec, centers, np.array([b, 1.-b]), columns)
            del columns
            fit = fit_order(model, centers, weights, diagnostics=rec, observe=observe,
                            floor=row["floor"], **options)
    except MixtureConvergenceError as exc:
        rec.update(status="collapsed" if isinstance(exc, CollapsedOrder) else "nonconverged", reason=str(exc))
        return None
    score = fit.score
    row["valid_fits"] += 1
    rec.update(status="qualified", log_likelihood=score.log_likelihood)
    if row["bic"] is None or score.log_likelihood > row["log_likelihood"]:
        row.update(score_start=name, log_likelihood=score.log_likelihood, df=score.df,
                   bic=score.bic, clonal_weight=score.clonal_weight, unavailable_reason=None)
        return fit
    return None


def _evaluate_order(model, k, starts, options, pilots, *, floor=None):
    details = []
    parts = list(_partitions(model, k, starts, details))
    row = dict(k=k, starts=details, distinct_partitions=len(parts), valid_fits=0, selected=False,
               bic=None, unavailable_reason=None, score_attempts=[], floor=1./model.n if floor is None else floor,
               proposal_status="available" if parts else "no_proposal")
    if parts:
        name, proposal = min(parts, key=lambda p: (p[1].terminal_objective, p[1].labels.tobytes()))
        row.update(partition_start=name, terminal_objective=proposal.terminal_objective)
    if k == 2:
        row["grid"] = [_k2_screen(model, row, c) for c in _GRID]
        pilots = (*pilots, ("pooled_mle", model.pooled_pilots[None]))
    best, seen = None, {}
    for name, start in (*parts, *pilots):
        part = isinstance(start, Partition)
        centers, weights = ((start.free_centers, start.counts/model.n) if part else (start, np.full(k, 1./k)))
        if k > 1:
            key = tuple(a.tobytes() for a in canonical_seed(centers, weights))
            if key in seen:
                row["score_attempts"].append(dict(start=name, status="duplicate", duplicate_of=seen[key]))
                continue
            seen[key] = name
        fit = _attempt(model, row, name, centers, weights, options, "partition" if part else "direct")
        if fit is not None:
            best = fit
    if best is None:
        row["unavailable_reason"] = "No qualified fixed-C likelihood fit"
    return best, row


def _saturated_bound(model):
    """At most this much log likelihood can be gained over the all-clonal fit."""
    if not np.isfinite(model.log_clonal).all():
        return None
    p = np.where(model.observed, model.scaling*np.nan_to_num(model.pilots), 0.)
    saturated = model.constants + xlogy(model.alt, p) + xlog1py(model.ref, -p)
    gain = float((saturated.sum(axis=1) - model.log_clonal).sum())
    return max(0., gain) if np.isfinite(gain) else None


def _replay(model, free, weights):
    """Compare challengers and incumbents using the same CPU float64 arithmetic."""
    joint = []
    for center, weight in zip(full_centers(free), weights):
        p = np.minimum(1., model.scaling * center)
        ell = model.constants + xlogy(model.alt, p) + xlog1py(model.ref, -p)
        joint.append(ell.sum(axis=1) + np.log(weight))
    ll = logsumexp(joint, axis=0).sum()
    return order_score(model, len(weights), ll, weights[0]).bic


def _better(fit, best):
    return fit is not None and (best is None or (fit.score.bic, fit.score.k) < (best.score.bic, best.score.k))


def search(model, *, max_clusters, progress_callback=None, max_iterations=2000,
           gradient_tolerance=1e-5, _unbounded=False, _challenger=None):
    """Compare all qualified orders. Neither the starts nor BIC guarantee a global optimum."""
    if isinstance(max_clusters, bool) or not isinstance(max_clusters, Integral) or max_clusters < 1:
        raise ValueError("Search requires a positive cluster capacity")
    if progress_callback is not None and not callable(progress_callback):
        raise TypeError("progress_callback must be callable or None")
    if min(model.n, model.r) < 1 or not np.isfinite(model.log_clonal).any():
        raise InfeasiblePartition("No mutation has finite clonal evidence")
    capacity = min(model.n, int(max_clusters))
    floor = 0. if _unbounded or capacity == 1 else 1./model.n
    levels = penalty_schedule(model) if capacity > 1 else ()
    options = dict(max_iterations=max_iterations, gradient_tolerance=gradient_tolerance)
    families = _PilotGeometry(model).seed_families(capacity)
    # Each farthest-first sequence depends only on the points already selected.
    weighted = _pilot_centers(model, capacity, model.depth * model.scaling)
    pilot = _pilot_centers(model, capacity)
    previous = best = None
    orders = []
    for k, current in enumerate(families, 1):
        starts = _starts(previous, current, levels, weighted[:k-1])
        pilots = (("pilot", pilot[:k-1]), ("pooled_pilot", previous[0])) if k > 1 else ()
        fit, row = _evaluate_order(model, k, starts, options, pilots, floor=floor)
        previous = current
        orders.append(row)
        if _better(fit, best):
            best = fit  # Strict comparison favors smaller K on ties.
        del fit
        if progress_callback is not None:
            progress_callback(dict(operation="distance_set_order", k=k, bic=row["bic"],
                                   valid_fits=row["valid_fits"], unavailable_reason=row["unavailable_reason"],
                                   best_bic=None if best is None else best.score.bic))

    if _challenger is not None:
        # Re-enter ordinary recovery and CPU replay, never promote a diagnostic.
        free, weights = _point_parameters(model, _challenger)
        row = orders[len(weights)-1]
        _point(model, row, dict(start="profile"), free, weights, model.log_columns(free))
        row["profile_challenger"] = True

    for row in sorted((r for r in orders if "best_feasible" in r),
                      key=lambda r: r["best_feasible"]["score"]):
        if not _dominated(best, row["best_feasible"]):
            continue
        row["recovery"] = True
        retry = dict(options, gradient_tolerance=min(gradient_tolerance, 1e-7))
        for name, free, weights in _recovery_seeds(model, row):
            fit = _attempt(model, row, name, free, weights, retry, "recovery")
            if _better(fit, best):
                best = fit

    covered = [row["k"] for row in orders if row["valid_fits"]]
    attempts = [(row["k"], rec) for row in orders for rec in row["score_attempts"]]
    faces = (dict(k=k, start=rec["start"], log_likelihood=rec["zero_clonal_ll"], reason=rec["reason"])
             for k, rec in attempts if "zero_clonal_ll" in rec)
    diagnostics = dict(requested_capacity=int(max_clusters), biological_capacity=capacity,
                       best_zero_clonal=max(faces, key=lambda face: face["log_likelihood"], default=None),
                       unstable_clonal=any(rec.get("clonal_boundary_changed") or rec.get("retry_failed")
                                           for _, rec in attempts),
                       any_floor_active=any(rec.get("floor_active") for _, rec in attempts),
                       any_weak_clonal=any(rec.get("initial_weak_clonal") for _, rec in attempts),
                       penalties=levels, orders=orders, covered_counts=covered,
                       incomplete_counts=[row["k"] for row in orders if not row["valid_fits"]],
                       mandatory_clonal=True, forced_all_clonal=capacity > 1 and covered == [1],
                       clonal_floor=floor, global_optimality_claimed=False)
    if best is None:
        raise SelectionUnresolved("unresolved_no_fit", "No qualified occupied clonal order", search=diagnostics)

    k = best.score.k
    best = best.public_order()
    active = k > 1 and at_floor(best.score.clonal_weight, floor)
    ordinary = int(np.count_nonzero(best.log_joint.argmax(axis=1) == 0))
    diagnostics.update(selected_bic=best.score.bic, selected_biological_count=k, floor_active=active,
                       ordinary_clonal_count=ordinary, weak_clonal=k > 1 and (
                           active or model.n * best.score.clonal_weight <= 1. or not ordinary))
    orders[k-1]["selected"] = True
    if k > 1:
        diagnostics.update(boundary_check(model, best))

    incumbent = _replay(model, best.free_centers, best.weights)
    points = []
    for row in orders:
        if point := row.get("best_feasible"):
            score = _replay(model, *_point_parameters(model, point))
            point.update(replayed_score=score, gap=incumbent-score, tolerance=_tolerance(incumbent, score))
            points.append(point)
    strongest = min(points, key=lambda p: p["replayed_score"], default=None)
    gain = _saturated_bound(model) if capacity > 1 else None
    penalty = (model.r+1)*np.log(model.n)
    certified = gain is not None and penalty - 2*gain > _tolerance(incumbent, incumbent + penalty)
    diagnostics.update(replayed_bic=incumbent, k1_gain_bound=gain,
                       feasible_gap=strongest["gap"] if strongest else None)
    if certified and k > 1:
        raise SelectionUnresolved("unresolved_dominated", "Selected order contradicts K=1 certificate",
                                  search=diagnostics)
    if strongest and strongest["gap"] > strongest["tolerance"]:
        reason = "Better feasible penalized score remains after recovery"
        if certified:
            reason = "Numerical contradiction between K=1 certificate and alternative score"
        raise SelectionUnresolved("unresolved_dominated", reason, search=diagnostics)
    if k > 1:
        status = "selected"
    elif capacity == 1:
        status = "restricted_k1"
    elif certified:
        status = "k1_certified"
    elif 2 in covered:
        status = "k1_compared"
    else:
        raise SelectionUnresolved("unresolved_k1", "No qualified K=2 competitor or K=1 certificate",
                                  search=diagnostics)
    try:
        winner = occupied_map(model, best)
    except (InfeasiblePartition, MixtureConvergenceError) as exc:
        raise SelectionUnresolved("decode_failed", str(exc), search=diagnostics) from exc
    diagnostics["selection_status"] = status
    return SearchResult(winner, best, freeze_record(diagnostics))
