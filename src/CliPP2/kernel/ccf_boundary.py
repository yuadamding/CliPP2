"""Ordered hard calls conditional on a fitted mixture, without changing the fit."""
from fractions import Fraction

import numpy as np

from .clonal_mixture import full_centers
from .distance_set import InfeasiblePartition, Partition


def ordered_labels(coordinate, log_joint, order):
    """Maximize occupied intervals, then joint log posterior. Equal positions never split.

    Each DP state ends at label j. Stay at j or start its interval from the
    best strictly earlier label. A running prefix minimum permits empty
    components without quadratic work. Row normalizers cancel in comparisons.
    """
    # Group by the ordering coordinate, not by ID, read depth or histogram bin.
    _, group = np.unique(coordinate, return_inverse=True)
    group = group.ravel()
    k = len(order)
    loss = np.zeros((group.max() + 1, k))
    np.add.at(loss, group, log_joint.max(axis=1, keepdims=True) - log_joint)
    parent = np.empty(loss.shape, dtype=np.intp)
    # Minimize (-occupied, posterior regret, predecessor index) in that order.
    impossible = (1, np.inf, -1)
    states = [impossible] * k
    for g, row in enumerate(loss[:, order]):
        advance = (-1, 0., -1) if g == 0 else impossible
        for j, delta in enumerate(row):
            stay = states[j]
            count, cost, parent[g, j] = min(advance, stay)
            if stay != impossible:
                advance = min(advance, (stay[0] - 1, stay[1], j))
            total = cost + delta
            states[j] = (count, total, j) if np.isfinite(total) else impossible
    _, _, j = min(states)
    if j < 0:
        raise InfeasiblePartition("No finite posterior assignment respects the CCF ordering")
    labels = np.empty(len(loss), dtype=np.intp)
    for g in reversed(range(len(loss))):
        labels[g] = order[j]
        j = parent[g, j]
    return labels[group]


def _coordinates(data, model):
    """Exact rank keys from the same decimal purities and fixed doses as preprocessing."""
    rows = {name: i for i, name in enumerate(data.mutation_ids)}
    regions = [data.region_ids.index(name) for name in model.region_ids]
    ratios = [Fraction(str(data.purity[0, r])).as_integer_ratio() for r in regions]
    total = data.total_cn
    keys = []
    for i, mutation in enumerate(model.mutation_ids):
        row = rows[mutation]
        distance = 0
        for r in np.flatnonzero(model.observed[i]):
            # Imputed ALT=0 has CCF zero; excluded coordinates do not contribute.
            p, q = ratios[r]
            alt = int(model.alt[i, r])
            dose = int(model.fixed_multiplicity[i, r]) if alt else 1
            cn = int(total[row, regions[r]])
            x = Fraction(alt * ((cn - 2) * p + 2 * q), int(model.depth[i, r]) * p * dose)
            if model.r == 1:
                keys.append(-x)  # descending uncapped CCF, including values above 1
            else:
                distance += (x - 1)**2
        if model.r > 1:
            # Squared L2; normalize partial vectors to the full regional dimension.
            keys.append(distance * model.r / int(model.observed[i].sum()))
    return np.asarray(keys)


def contiguous_map(data, model, selected):
    """Decode only the final selected fit; preserve its public component IDs."""
    fit = selected.mixture
    centers = full_centers(fit.free_centers)
    order = np.argsort(np.linalg.norm(centers - 1., axis=1), kind="stable")
    key = _coordinates(data, model)
    labels = ordered_labels(key, fit.log_joint, order)
    counts = np.bincount(labels, minlength=len(order))
    support = np.zeros_like(centers, dtype=bool)
    np.logical_or.at(support, labels, model.observed)
    values = np.asarray(key, dtype=float)
    values = -values if model.r == 1 else np.sqrt(values)
    ranges = {}
    for j in order:
        x = values[labels == j]
        if len(x):
            ranges[int(j)] = (float(x.min()), float(x.max()))
    diagnostics = dict(
        method="contiguous_posterior", order=order,
        coordinate="descending_uncapped_ccf" if model.r == 1 else "ascending_scaled_l2_to_one",
        ranges=ranges, empty_labels=np.flatnonzero(counts == 0),
        changed_from_occupied=int(np.count_nonzero(labels != selected.best.labels)),
        excess_cost=float((fit.log_joint.max(axis=1) - fit.log_joint[np.arange(model.n), labels]).sum()))
    return Partition(labels, fit.free_centers, support[1:], counts, None, diagnostics)
