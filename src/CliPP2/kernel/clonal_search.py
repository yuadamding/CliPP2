"""Enumerate occupied hard partitions and score each order independently."""
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from ..io.data import freeze_record
from .clonal_mixture import MixtureConvergenceError, fit_start
from .distance_set import (
    CollapsedPartition, DistanceConvergenceError, InfeasiblePartition, Partition,
    fit_distance_set, full_centers, penalty_schedule, refit_partition,
)


@dataclass(frozen=True, slots=True)
class OrderScore:
    """Scalar summary only: scoring parameters never enter hard assignments."""

    k: int
    log_likelihood: float
    df: int
    bic: float
    clonal_weight: float


@dataclass(frozen=True, slots=True)
class SearchResult:
    best: Partition
    score: OrderScore
    diagnostics: Mapping


class CollapsedOrder(MixtureConvergenceError):
    """The scored mixture no longer has the requested fixed-C order."""


def score_order(model, partition, **options):
    k = len(partition.counts)
    if k == 1:
        ll = float(model.log_clonal.sum())
        if not np.isfinite(-2. * ll):
            raise MixtureConvergenceError("Nonfinite all-clonal BIC")
        return OrderScore(1, ll, 0, -2. * ll, 1.)
    fit = fit_start(model, ("C",), partition.free_centers.copy(),
                    weights=partition.counts / model.n, **options)
    if not np.isfinite(fit.weights).all():
        raise MixtureConvergenceError("Nonfinite mixture weights")
    if fit.template != ("C",) or fit.weights[0] <= 0.:
        raise CollapsedOrder("Fixed clonal component lost its weight")
    if fit.biological_count != k or np.any(fit.weights <= 0.):
        raise CollapsedOrder("Duplicate center or zero-weight free component")
    df = (k - 1) * (model.r + 1)
    if fit.degrees_of_freedom != df:
        raise ValueError("Inconsistent fixed-C parameter count")
    if not np.isfinite(fit.bic):
        raise MixtureConvergenceError("Nonfinite mixture BIC")
    return OrderScore(k, float(fit.log_likelihood), df, float(fit.bic), float(fit.weights[0]))


def _interior(centers):
    # Only pilot seeds are nudged, never the fixed clonal row or fitted CCFs.
    return np.clip(centers, 1e-4, 1.-1e-4)


class _PilotGeometry:
    def __init__(self, model):
        self.observed = model.observed
        self.pooled = model.pooled_pilots
        if (model.pilots.shape != (model.n, model.r) or self.pooled.shape != (model.r,)
                or not np.array_equal(np.isfinite(model.pilots), self.observed)
                or not self.observed.any(axis=1).all() or not np.isfinite(self.pooled).all()):
            raise ValueError('Pilot geometry requires finite observed pilots and a finite pooled fallback')
        self.values = np.where(self.observed, model.pilots, 0.)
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


def _starts(previous, current):
    seen = set()
    for mode, pair in (("prepend", previous), ("replace", current)):
        for family, free in zip(("farthest", "split"), pair):
            if mode == "replace":
                nearest = np.argmin(np.sum((free - 1.)**2, axis=1))
                free = np.delete(free, nearest, axis=0)
            key = tuple(sorted(map(tuple, free)))
            if key not in seen:
                seen.add(key)
                yield f"{mode}_{family}", full_centers(free)


def _canonical_labels(labels, k):
    # First mutation ID per free group; label zero never moves.
    first = np.full(k, len(labels))
    np.minimum.at(first, labels, np.arange(len(labels)))
    inverse = np.zeros(k, dtype=int)
    inverse[1 + np.argsort(first[1:])] = np.arange(1, k)
    return inverse[labels]


def _partitions(model, k, starts, levels, details):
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

    distinct = {}
    for name, centers in starts:
        record = dict(start=name)
        details.append(record)
        try:
            labels, q, diagnostics = fit_distance_set(model, centers, levels)
        except (InfeasiblePartition, DistanceConvergenceError) as exc:
            record.update(status="infeasible" if isinstance(exc, InfeasiblePartition)
                          else "nonconverged", reason=str(exc))
            continue
        labels = _canonical_labels(labels, k)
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


def _evaluate_order(model, k, starts, levels, options):
    details = []
    parts = list(_partitions(model, k, starts, levels, details))
    summary = dict(k=k, starts=details, distinct_partitions=len(parts), valid_fits=0,
                   selected=False, bic=None, unavailable_reason=None, score_attempts=[])
    if not parts:
        summary["unavailable_reason"] = "No valid occupied partition"
        return None, None, summary

    # Choose the labels before scoring ANY start. The best likelihood can
    # originate from a different start, or this hard winner's score can collapse.
    name, output = min(parts, key=lambda p: (p[1].terminal_objective, p[1].labels.tobytes()))
    summary.update(partition_start=name, terminal_objective=output.terminal_objective,
                   clonal_size=int(output.counts[0]), **output.diagnostics)
    best = None
    for name, part in parts:
        record = dict(start=name)
        summary["score_attempts"].append(record)
        try:
            score = score_order(model, part, **options)
        except MixtureConvergenceError as exc:
            record.update(status="collapsed" if isinstance(exc, CollapsedOrder)
                          else "nonconverged", reason=str(exc))
            continue
        summary["valid_fits"] += 1
        record.update(status="qualified", log_likelihood=score.log_likelihood)
        if best is None or score.log_likelihood > best.log_likelihood:
            best = score
            summary.update(score_start=name, log_likelihood=score.log_likelihood,
                           df=score.df, bic=score.bic, clonal_weight=score.clonal_weight)
    if best is None:
        summary["unavailable_reason"] = "No qualified fixed-C likelihood fit"
    return output, best, summary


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
    previous = winner = best = None
    orders = []
    for k, current in enumerate(families, 1):
        starts = () if k == 1 else _starts(previous, current)
        part, score, row = _evaluate_order(model, k, starts, levels, options)
        previous = current
        orders.append(row)
        if score is not None and (best is None or score.bic < best.bic):
            winner, best = part, score  # Strict comparison favors smaller K on ties.
        if progress_callback is not None:
            progress_callback(dict(operation="distance_set_order", k=k, bic=row["bic"],
                                   valid_fits=row["valid_fits"], unavailable_reason=row["unavailable_reason"],
                                   best_bic=None if best is None else best.bic))

    if best is None:
        reasons = sorted({entry["reason"] for row in orders
                          for entry in row["starts"] + row["score_attempts"] if "reason" in entry})
        raise MixtureConvergenceError(f"No qualified occupied clonal order: {reasons}")
    orders[best.k - 1]["selected"] = True
    covered = [row["k"] for row in orders if row["valid_fits"]]
    diagnostics = dict(requested_capacity=int(max_clusters), biological_capacity=capacity,
                       penalties=levels, orders=orders, covered_counts=covered,
                       incomplete_counts=[row["k"] for row in orders if not row["valid_fits"]],
                       mandatory_clonal=True, forced_all_clonal=capacity > 1 and covered == [1],
                       selected_bic=best.bic, selected_biological_count=best.k,
                       global_optimality_claimed=False)
    return SearchResult(winner, best, freeze_record(diagnostics))
