"""Unweighted projection of uncapped CCFs. No mixture parameters enter this module."""
from dataclasses import dataclass, field
from fractions import Fraction
from math import fsum, ulp
from numbers import Integral

import numpy as np

from ..io.data import readonly_array


_STARTS, _SWEEPS, _SEED = 12, 300, 5467


class ProjectionError(RuntimeError):
    """No valid geometric solution for the selected capacity."""


@dataclass(frozen=True, slots=True)
class Partition:
    labels: np.ndarray
    centers: np.ndarray
    support: np.ndarray
    sse: float
    counts: np.ndarray = field(init=False)

    def __post_init__(self):
        for name in ("labels", "centers", "support"):
            object.__setattr__(self, name, readonly_array(getattr(self, name)))
        counts = np.bincount(self.labels, minlength=len(self.centers))
        object.__setattr__(self, "counts", readonly_array(counts))

    def restore_regions(self, inverse):
        """Restore the caller's coordinates without changing canonical labels."""
        if inverse is None:
            return self
        return Partition(self.labels, self.centers[:, inverse], self.support[:, inverse], self.sse)


def _inputs(y, mask):
    y, mask = np.asarray(y, float), np.asarray(mask)
    if (y.ndim != 2 or not all(y.shape) or y.shape != mask.shape or mask.dtype.kind != "b"
            or not mask.any(axis=1).all() or not np.isfinite(y[mask]).all() or (y[mask] < 0).any()):
        raise ValueError("Require finite nonnegative CCFs with at least one included coordinate per row")
    return np.ascontiguousarray(np.where(mask, y, 0.)), np.ascontiguousarray(mask)


def region_order(y, mask, *evidence):
    """Order marginal profiles, breaking ties by their joint observation context."""
    if y.shape[1] == 1:
        return np.array([0])

    values = np.where(mask, y, 0.).astype(">f8")
    values[values == 0.] = 0.  # Normalize signed zeros.
    keys = [(int(m.sum()), np.sort(v[m]).tobytes()) for v, m in zip(values.T, mask.T)]
    if len(set(keys)) < len(keys):
        # Read the most concordant profiles first. Sort within each profile
        # by the candidate region, never by the mutation's name.
        profiles = np.sort(np.where(mask, values, -1.), axis=1)
        contrast = profiles[:, -1] - profiles[:, 0]
        for j, (v, m) in enumerate(zip(values.T, mask.T)):
            extra = [a[:, j] for a in evidence]
            rows = np.lexsort((*reversed(extra), v, m, *profiles.T[::-1], contrast))
            keys[j] += (m[rows].tobytes(), v[rows].tobytes(),
                        *(a[rows].astype(">f8").tobytes() for a in extra))
    # Stable input region order resolves any remaining symmetry. Never use
    # the original row sequence: the loader sorts it by mutation ID.
    return np.array(sorted(range(len(keys)), key=keys.__getitem__, reverse=True))


def _columns(a, axes):
    """Return an independent contiguous array, including for an identity seed."""
    return a.copy() if axes is None else np.ascontiguousarray(a[:, axes])


def _distance(y, mask, center):
    return np.square(np.where(mask, y-center, 0.)).sum(axis=1)


def _closer(y, mask, candidate, incumbent):
    """Exact sign of the squared-distance difference on stored binary64 values."""
    difference = 0
    for x, u, v, seen in zip(y, candidate, incumbent, mask):
        if seen and u != v:
            a, b = Fraction(u), Fraction(v)
            difference += (a-b)*(a+b-2*Fraction(x))
    return difference < 0


def _project(y, mask, centers, *, priority=None):
    # Canonical descending lexicographic order. Reference always wins ties.
    if priority is None:
        c = np.unique(centers, axis=0)[::-1]
    else:
        # Keep the first supplied row only for indistinguishable priorities.
        _, first = np.unique(centers, axis=0, return_index=True)
        first.sort()
        c = centers[first[np.lexsort(-priority[first].T[::-1])]]
    if y.shape[1] == 1:
        # Round each cut *up* to the first binary64 observation in the upper
        # cell. Nearest rounding alone can change a one-ULP decision.
        cuts = []
        for high, low in zip(c[:-1, 0], c[1:, 0]):
            mid = (Fraction(high) + Fraction(low)) / 2
            x = float(mid)
            cuts.append(np.nextafter(x, np.inf) if x < mid else x)
        z = len(c)-1 - np.searchsorted(cuts[::-1], y[:, 0], side="right")
        loss = np.square(y[:, 0] - c[z, 0])
    else:
        z = np.zeros(len(y), dtype=np.intp)
        loss = _distance(y, mask, c[0])
        # Screen subtraction, squaring and summation roundoff, including underflow.
        factor = 4 * (y.shape[1]+3)
        for j, center in enumerate(c[1:], 1):
            cost = _distance(y, mask, center)
            better = cost < loss
            error = factor * (np.finfo(float).eps*np.maximum(cost, loss) + ulp(0.))
            close = np.flatnonzero(np.abs(cost-loss) <= error)
            if close.size:
                # Centers identical on the observed coordinates tie by construction.
                close = close[np.any(mask[close] & (center != c[z[close]]), axis=1)]
            for i in close:
                better[i] = _closer(y[i], mask[i], center, c[z[i]])
            z[better] = j
            loss[better] = cost[better]
    try:
        sse = fsum(memoryview(loss))  # Reordering rows for seeding must not perturb replay.
    except OverflowError as exc:
        raise ProjectionError("Nonfinite squared distance") from exc
    if not np.isfinite(sse):
        raise ProjectionError("Nonfinite squared distance")
    # Unused rows cannot change a nearest assignment. Keep C0 even if empty.
    keep = np.zeros(len(c), dtype=bool)
    keep[0] = keep[z] = True
    c, z = c[keep], keep.cumsum()[z] - 1
    support = np.empty(c.shape, dtype=np.intp)
    for r in range(c.shape[1]):
        support[:, r] = np.bincount(z[mask[:, r]], minlength=len(c))
    return Partition(z, c, support, sse)


def project(y, mask, centers):
    """Assign to supplied centers, merging duplicates and dropping empty free cells."""
    return _project_supplied(*_inputs(y, mask), centers)


def _project_supplied(y, mask, centers):
    c = np.asarray(centers, float)
    if (c.ndim != 2 or c.shape[1] != y.shape[1] or not np.all((c >= 0.) & (c <= 1.))
            or not (c == 1.).all(axis=1).any()):
        raise ProjectionError("Require bounded centers including the all-ones reference")
    if y.shape[1] == 1:
        return _project(y, mask, c)
    cols = region_order(y, mask)
    y, mask, c = (_columns(a, cols) for a in (y, mask, c))
    # Identical observation columns cannot orient externally supplied centers.
    # Rank each center by its own profile within those blocks, not the order
    # of the other centers: sorting/dropping centers must not change replay.
    same = ((y[:, 1:] == y[:, :-1]) & (mask[:, 1:] == mask[:, :-1])).all(axis=0)
    priority = None
    if same.any():
        priority = c.copy()
        for block in np.split(np.arange(len(cols)), np.flatnonzero(~same) + 1):
            if len(block) > 1:
                priority[:, block] = np.sort(c[:, block], axis=1)[:, ::-1]
    return _project(y, mask, c, priority=priority).restore_regions(np.argsort(cols))


def _means(y, part):
    # y is zero off-mask. Unsupported coordinates retain their working values.
    means = part.centers.copy()
    rows = y[np.argsort(part.labels, kind="stable")]
    groups = np.split(rows, part.counts.cumsum()[:-1])
    for j, group in enumerate(groups[1:], 1):
        for r in np.flatnonzero(part.support[j]):
            means[j, r] = fsum(memoryview(group[:, r])) / part.support[j, r]
    return np.minimum(means, 1.)


def validate_projection(y, mask, part):
    """Require canonical nearest labels, matching support, SSE and bounded means."""
    y, mask = _inputs(y, mask)
    replay = _project_supplied(y, mask, part.centers)
    if (not np.array_equal(replay.labels, part.labels)
            or not np.array_equal(replay.centers, part.centers)
            or not np.array_equal(replay.support, part.support)
            or replay.sse != part.sse
            or not np.allclose(_means(y, replay), replay.centers, rtol=1e-11, atol=1e-14)):
        raise ProjectionError("Inconsistent CCF projection")


def _extend(previous, w, s, scale, j):
    """One Monge DP row. Leftmost optimal cuts increase monotonically."""
    n = len(w) - 1
    costs, cuts = [0] * (n+1), [0] * (n+1)

    def solve(first, last, left, right):
        if first > last:
            return
        i = (first + last) // 2
        wi, si = w[i], s[i]
        lowest = None
        for h in range(left, min(i-1, right)+1):
            weight, total = wi-w[h], si-s[h]
            # Exact SSE change from assigning this block to the rounded
            # mean instead of C0. The sum of squared observations cancels.
            p, q = (total / (weight*scale)).as_integer_ratio()
            u = p << (scale.bit_length() - q.bit_length())
            loss = previous[h] + (u-scale)*(weight*(u+scale) - 2*total)
            if lowest is None or loss < lowest:
                lowest, best = loss, h
        costs[i], cuts[i] = lowest, best
        solve(first, i-1, left, best)
        solve(i+1, last, best, right)

    solve(j, n, j-1, n-1 if j > 1 else 0)
    return costs, cuts


def _scalar_centers(y, capacity):
    """One shared exact DP over distinct values below one; overshoot loss is constant."""
    v, mass = np.unique(y[y < 1.], return_counts=True)
    ratios = [x.as_integer_ratio() for x in v]
    # Scale to integer dyadics including enough bits for all binary64 block
    # means. A positive mean is >= the smallest quantum divided by N.
    bits = max((q.bit_length()-1 for _, q in ratios), default=0)
    scale = 1 << min(1074, bits + len(y).bit_length() + 52)
    w, s = [0], [0]
    for a, (p, q) in zip(mass.tolist(), ratios, strict=True):
        x = p * (scale//q)
        w.append(w[-1]+a)
        s.append(s[-1]+a*x)
    costs, cuts = [0], []
    best = (0, 0, 0)
    for j in range(capacity):
        if 0 < j <= len(v):
            costs, row = _extend(costs, w, s, scale, j)
            cuts.append(row)
            best = min(best, min((costs[i], j, i) for i in range(j, len(w))))
        _, used, i = best
        c = [1.]
        for h in reversed(range(used)):
            start = cuts[h][i]
            c.append((s[i]-s[start])/((w[i]-w[start])*scale))
            i = start
        yield np.array(c)[:, None]


def _seed(y, mask, candidates, k, rng, *, reducible=False):
    """Farthest first or D² sampling, retrying duplicate clipped candidates."""
    def distance(center):
        if not reducible:
            return _distance(y, mask, center)
        # Raw loss minus irreducible overshoot, avoiding subtraction of large squares.
        gain = (candidates-center)**2 + 2*np.maximum(y-1., 0.)*(1.-center)
        return np.where(mask, gain, 0.).sum(axis=1)

    seeds = [np.ones(y.shape[1])]
    seen = {tuple(seeds[0])}
    cost = distance(seeds[0])
    for _ in range(1, k):
        total = cost.sum()
        if not np.isfinite(total):
            raise ProjectionError("Nonfinite seeding distance")
        if not total:
            break
        i = cost.argmax() if rng is None else rng.choice(len(y), p=cost/total)
        if tuple(candidates[i]) in seen:
            i = next((j for j in np.argsort(-cost, kind="stable")
                      if tuple(candidates[j]) not in seen), None)
            if i is None:
                break
        seeds.append(candidates[i])
        seen.add(tuple(candidates[i]))
        if len(seeds) < k:
            np.minimum(cost, distance(candidates[i]), out=cost)
    return np.stack(seeds)


def _lloyd(y, mask, centers):
    part = _project(y, mask, centers)
    for _ in range(_SWEEPS):
        means = _means(y, part)
        if np.array_equal(means, part.centers):
            return part
        updated = _project(y, mask, means)
        if updated.sse > part.sse + 64*np.finfo(float).eps*(1.+part.sse):
            raise ProjectionError("Increasing Lloyd objective")
        if np.array_equal(updated.centers, part.centers):
            return updated
        part = updated
    raise ProjectionError("Lloyd sweep limit")


class _Path:
    """Retain only centers, support and loss; replay in working coordinates before restoring regions."""

    def __init__(self, y, mask, inverse):
        self._inverse = inverse
        self._y, self._mask = readonly_array(y), readonly_array(mask)
        self._sets, self.failures, self.diagnostics = {}, {}, {}

    def free_seed(self, k):
        if k in self._sets:
            centers, support, _ = self._sets[k]
            if len(centers) == k and (support[1:] > 0).all():
                return _columns(centers[1:], self._inverse)
        return None

    def partition(self, k):
        if k not in self._sets:
            raise ProjectionError(self.failures.get(k, "Unknown projection capacity"))
        centers, support, loss = self._sets[k]
        part = _project(self._y, self._mask, centers)
        if not np.array_equal(part.support, support) or part.sse != loss:
            raise ProjectionError("Stored projection did not replay")
        return part.restore_regions(self._inverse)


def dts_path(y, mask, capacity):
    """All capacities from the same raw observations. Joint optima are local."""
    if isinstance(capacity, bool) or not isinstance(capacity, Integral) or capacity < 1:
        raise ValueError("Require positive integer capacity")
    y, mask = _inputs(y, mask)
    cols = region_order(y, mask)
    inverse = None
    if not np.array_equal(cols, np.arange(y.shape[1])):
        y, mask = _columns(y, cols), _columns(mask, cols)
        inverse = np.argsort(cols)
    path = _Path(y, mask, inverse)
    scalar = y.shape[1] == 1
    if scalar:
        plans = _scalar_centers(y[:, 0], capacity)
    else:
        # Canonical data order makes reductions and RNG draws independent of IDs.
        order = np.lexsort(np.column_stack((mask, y)).T[::-1])
        y, mask = y[order], mask[order]
        pooled = y.sum(axis=0) / np.maximum(1, mask.sum(axis=0))
        candidates = np.minimum(np.where(mask, y, pooled), 1.)
        starts_joint = _STARTS + int((y > 1.).any())
    previous = None
    for k in range(1, int(capacity)+1):
        starts = 1 if scalar or k == 1 else starts_joint + (k == 2)
        info = path.diagnostics[k] = dict(solver="anchored_monge" if scalar else "masked_lloyd",
                                          starts=starts, duplicate_starts=0, failed_starts={}, reused=False)
        rng = np.random.default_rng(_SEED)
        seen = set()
        best = None
        for j in range(starts):
            try:
                if scalar:
                    part = _project(y, mask, next(plans))
                elif k == 1:
                    part = _project(y, mask, np.ones((1, y.shape[1])))
                else:
                    if j == starts_joint:  # K=2: crossed populations can defeat every row seed.
                        seeds = np.vstack((np.ones(y.shape[1]), np.minimum(pooled, 1.)))
                    else:
                        seeds = _seed(y, mask, candidates, k, rng if 0 < j < _STARTS else None,
                                      reducible=j == _STARTS)
                    # Projection sorts and merges centers. Deduplicate after drawing the seed.
                    key = frozenset(map(tuple, seeds))
                    if key in seen:
                        info["duplicate_starts"] += 1
                        continue
                    seen.add(key)
                    part = _lloyd(y, mask, seeds)
            except ProjectionError as error:
                info["failed_starts"][j] = str(error)
                continue
            # On an exact two-center tie, prefer the pooled start if it keeps
            # crossed, exchangeable profiles together without increasing loss.
            pooled_tie = (not scalar and k == 2 and j == starts_joint and best is not None
                          and part.sse == best.sse and len(part.centers) == len(best.centers)
                          and part.counts[0] == 0 and np.ptp(part.centers[1]) == 0.)
            if best is None or pooled_tie or (part.sse, len(part.centers)) < (best.sse, len(best.centers)):
                best = part
        if best is None:
            path.failures[k] = f"No converged DTS projection at K={k}"
            continue
        # Scalar DP compares exact costs: a rounded SSE tie can hide a strict improvement.
        if not scalar and previous is not None and (previous.sse, len(previous.centers)) <= (best.sse, len(best.centers)):
            best, info["reused"] = previous, True
        path._sets[k] = best.centers, best.support, best.sse
        ambiguous = np.zeros(len(y), dtype=bool)
        if not mask.all():
            for center in best.centers[1:]:
                ambiguous |= np.all(~mask | (center == 1.), axis=1)
        info.update(sse=best.sse, center_rows=len(best.centers),
                    reference_indistinguishable_rows=int(ambiguous.sum()),
                    occupied_k=int(np.count_nonzero(best.counts)))
        previous = best
    return path
