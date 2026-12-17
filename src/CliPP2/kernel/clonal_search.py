"""Propose starts, select a qualified mixture by BIC and decode it once."""
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from ..io.data import freeze_record
from .clonal_mixture import (
    CollapsedOrder, MixtureConvergenceError, MixtureFit, OrderScore, canonical_seed, fit_order, full_centers,
)
from .distance_set import (
    CollapsedPartition, DistanceConvergenceError, InfeasiblePartition, Partition,
    assign_occupied, fit_distance_set, occupancy_diagnostics, penalty_schedule, refit_partition,
)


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
    return MixtureFit(OrderScore(1, ll, 0, -2. * ll, 1.), np.empty((0, model.r)),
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


def _evaluate_order(model, k, starts, options, pilots):
    details = []
    parts = list(_partitions(model, k, starts, details))
    summary = dict(k=k, starts=details, distinct_partitions=len(parts), valid_fits=0,
                   selected=False, bic=None, unavailable_reason=None, score_attempts=[])
    if not parts:
        summary["unavailable_reason"] = "No valid occupied partition"
        return None, summary

    # The terminal objective describes the proposals, not the selected estimator.
    name, proposal = min(parts, key=lambda p: (p[1].terminal_objective, p[1].labels.tobytes()))
    summary.update(partition_start=name, terminal_objective=proposal.terminal_objective)
    best, seen = None, {}
    for name, start in (*parts, *pilots):
        record = dict(start=name)
        summary["score_attempts"].append(record)
        if k > 1:
            centers, weights = ((start.free_centers, start.counts/model.n)
                                if isinstance(start, Partition) else (start, np.full(k, 1./k)))
            key = tuple(a.tobytes() for a in canonical_seed(centers, weights))
            if key in seen:
                record.update(status="duplicate", duplicate_of=seen[key])
                continue
            seen[key] = name
        try:
            if k == 1:
                fit = _all_clonal(model)
            else:
                fit = fit_order(model, centers, weights, diagnostics=record, **options)
        except MixtureConvergenceError as exc:
            record.update(status="collapsed" if isinstance(exc, CollapsedOrder)
                          else "nonconverged", reason=str(exc))
            if "retry_tolerance" in record and "clonal_boundary_changed" not in record:
                record["retry_failed"] = True
            continue
        score = fit.score
        summary["valid_fits"] += 1
        record.update(status="qualified", log_likelihood=score.log_likelihood)
        if best is None or score.log_likelihood > best.score.log_likelihood:
            best = fit
            summary.update(score_start=name, log_likelihood=score.log_likelihood,
                           df=score.df, bic=score.bic, clonal_weight=score.clonal_weight)
    if best is None:
        summary["unavailable_reason"] = "No qualified fixed-C likelihood fit"
    return best, summary


def search(model, *, max_clusters, progress_callback=None, max_iterations=2000,
           gradient_tolerance=1e-5):
    """Compare all qualified orders. Neither the starts nor BIC guarantee a global optimum."""
    if isinstance(max_clusters, bool) or not isinstance(max_clusters, Integral) or max_clusters < 1:
        raise ValueError("Search requires a positive cluster capacity")
    if progress_callback is not None and not callable(progress_callback):
        raise TypeError("progress_callback must be callable or None")
    if min(model.n, model.r) < 1 or not np.isfinite(model.log_clonal).any():
        raise InfeasiblePartition("No mutation has finite clonal evidence")
    capacity = min(model.n, int(max_clusters))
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
        fit, row = _evaluate_order(model, k, starts, options, pilots)
        previous = current
        orders.append(row)
        if fit is not None and (best is None or fit.score.bic < best.score.bic):
            best = fit  # Strict comparison favors smaller K on ties.
        del fit
        if progress_callback is not None:
            progress_callback(dict(operation="distance_set_order", k=k, bic=row["bic"],
                                   valid_fits=row["valid_fits"], unavailable_reason=row["unavailable_reason"],
                                   best_bic=None if best is None else best.score.bic))

    if best is None:
        reasons = sorted({entry["reason"] for row in orders
                          for entry in row["starts"] + row["score_attempts"] if "reason" in entry})
        raise MixtureConvergenceError(f"No qualified occupied clonal order: {reasons}")
    best = best.public_order()
    winner = occupied_map(model, best)
    orders[best.score.k - 1]["selected"] = True
    covered = [row["k"] for row in orders if row["valid_fits"]]
    attempts = [(row["k"], rec) for row in orders for rec in row["score_attempts"]]
    faces = (dict(k=k, start=rec["start"], log_likelihood=rec["zero_clonal_ll"], reason=rec["reason"])
             for k, rec in attempts if "zero_clonal_ll" in rec)
    diagnostics = dict(requested_capacity=int(max_clusters), biological_capacity=capacity,
                       best_zero_clonal=max(faces, key=lambda face: face["log_likelihood"], default=None),
                       unstable_clonal=any(rec.get("clonal_boundary_changed") or rec.get("retry_failed")
                                           for _, rec in attempts),
                       weak_clonal=best.score.k > 1 and model.n * best.score.clonal_weight <= 1.,
                       penalties=levels, orders=orders, covered_counts=covered,
                       incomplete_counts=[row["k"] for row in orders if not row["valid_fits"]],
                       mandatory_clonal=True, forced_all_clonal=capacity > 1 and covered == [1],
                       selected_bic=best.score.bic, selected_biological_count=best.score.k,
                       global_optimality_claimed=False)
    return SearchResult(winner, best, freeze_record(diagnostics))
