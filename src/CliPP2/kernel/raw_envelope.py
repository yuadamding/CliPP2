"""Research reference for independent raw binomial draws at one known slope.

The mixture has a clonal VAF a and a free VAF p in [0,a], with subclonal
mass s in [0,1]. All likelihoods below divide out the same strictly positive
all-clonal probability, including the binomial coefficients. No order selection,
occupancy requirement, CP conditioning, or fitted multiplicities enter here.
"""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.special import expit, logit, logsumexp, xlog1py, xlogy


_CELLS = 1200
_ALPHA = .025
_BISECTIONS = 38


def _log_ratio(x, depth, slope, p):
    """log Bin(x; D, p) / Bin(x; D, a), allowing p=0 including x=0."""
    return (xlogy(x, p) - x * math.log(slope)
            + xlog1py(depth - x, -p) - (depth - x) * math.log1p(-slope))


@lru_cache(maxsize=1)
def _quadrature():
    # Fixed before any reads, including the retained count. This defines a
    # discrete probability law, not a numerical approximation needed for validity.
    edges = np.array([0., .1, .25, .5, .75, .9, .975, .995, 1.])
    roots, weights = np.polynomial.legendre.leggauss(24)
    half = np.diff(edges)[:, None] / 2.
    nodes = (edges[:-1, None] + half * (roots + 1.)).ravel()
    weights = (half * weights).ravel()
    weights /= weights.sum()
    nodes.flags.writeable = weights.flags.writeable = False
    return nodes, weights


def _log_reference(x, counts, depth, slope):
    """log(m(X)/L_clonal(X)); mix whole experiments, not individual rows."""
    nodes, weights = _quadrature()
    log_s, log_q = np.log(nodes[:, None]), np.log1p(-nodes[:, None])
    ll = np.zeros((len(nodes), len(nodes)))
    # Repeated ALT counts share an emission. Bound node-pair scratch even
    # when the number of distinct counts (or the common depth) is large.
    for start in range(0, len(x), 32):
        part = slice(start, start + 32)
        ratio = _log_ratio(x[part], depth, slope, slope * nodes[:, None])
        terms = np.logaddexp(log_q, log_s + ratio[:, None, :])
        ll += (terms * counts[part]).sum(axis=-1)
    log_w = np.log(weights)
    other = logsumexp(ll + log_w[:, None] + log_w)
    return float(np.logaddexp(0., other) - math.log(2.))


def _mass_ranges(ratio, counts, cutoff, tol):
    """Outer intervals of s for the concave superlevel set at each fixed p."""
    # Scale each pair by its larger emission. Interior evaluations stay
    # finite even when the smaller exponential underflows to zero.
    peak = np.maximum(ratio, 0.)
    shift = (peak * counts).sum(axis=1)
    clonal, free = np.exp(-peak), np.exp(np.minimum(ratio, 0.))

    def evaluate(rows, s):
        mixture = (1. - s[:, None]) * clonal[rows] + s[:, None] * free[rows]
        return shift[rows] + (np.log(mixture) * counts).sum(axis=1), mixture

    lo, hi = np.zeros(len(ratio)), np.ones(len(ratio))
    witness = np.full(len(ratio), np.nan)
    active = np.arange(len(ratio))
    for _ in range(_BISECTIONS):
        if not len(active):
            break
        mid = (lo[active] + hi[active]) / 2.
        radius = (hi[active] - lo[active]) / 2.
        ll, mixture = evaluate(active, mid)
        derivative = (((free[active] - clonal[active]) / mixture) * counts).sum(axis=1)
        # The tangent bounds the entire remaining bracket. Its slope times
        # radius has per-observation magnitude <= 1. Only follow the sign
        # when its effect exceeds tol; otherwise keep a padded witness.
        gap = cutoff[active] - ll
        found = gap <= 2. * tol
        empty = ~found & (gap > np.abs(derivative) * radius + tol)
        witness[active[found]] = mid[found]
        lo[active[empty]], hi[active[empty]] = np.inf, -np.inf
        move = ~(found | empty)
        left = move & (derivative > 0.)
        right = move & ~left
        lo[active[left]], hi[active[right]] = mid[left], mid[right]
        active = active[move]

    # Unresolved maxima retain their last entire bracket. For a witness,
    # concavity protects every point between it and any compatible s, with
    # another two tolerances for evaluation at the witness and the probe.
    rows = np.flatnonzero(np.isfinite(witness))
    if len(rows):
        for outer in (lo, hi):
            inner = witness[rows]
            for _ in range(_BISECTIONS):
                mid = np.clip((outer[rows] + inner) / 2., 2.**-50, 1. - 2.**-50)
                ll, _ = evaluate(rows, mid)
                below = ll < cutoff[rows] - 4. * tol
                outer[rows] = np.where(below, mid, outer[rows])
                inner = np.where(below, inner, mid)
    return lo, hi


def _padding(grid, total_reads):
    # In logit(p) coordinates each log-mixture curvature is at least
    # -D*p*(1-p). Thus the endpoint chord plus M*width**2/8 is an upper
    # bound throughout each cell, also at s=0 or 1.
    left, right = grid[1:-1], grid[2:]
    width = np.log1p((right - left) / left) + np.log1p((right - left) / (1. - right))
    mode = np.clip(.5, left, right)
    # First cell: B(x;p) <= B(x;right)/(1-right)**D even at p=0.
    first = -math.log1p(-grid[1])
    return total_reads * np.r_[first, mode * (1. - mode) * width**2 / 8.]


@dataclass(frozen=True, slots=True)
class _Cells:
    depth: int
    slope: float
    left: np.ndarray
    right: np.ndarray
    low: np.ndarray
    high: np.ndarray
    tol: float

    def ratios(self, x, ix):
        # Binomial minimum at an endpoint, maximum at the clipped mode.
        left, right = self.left[ix, None], self.right[ix, None]
        low = np.minimum(_log_ratio(x, self.depth, self.slope, left),
                         _log_ratio(x, self.depth, self.slope, right))
        high = _log_ratio(x, self.depth, self.slope, np.clip(x / self.depth, left, right))
        return low, high


def _cells(depth, slope, grid, lo, hi, tol):
    # At least one endpoint of each compatible cell must pass the relaxed
    # threshold. Hull their s intervals, using only the right one at zero.
    lo = np.minimum(lo, np.r_[lo[0], lo[:-1]])
    hi = np.maximum(hi, np.r_[hi[0], hi[:-1]])
    cells = np.flatnonzero(lo <= hi)
    if not len(cells):
        raise ArithmeticError("Empty raw likelihood enclosure")
    return _Cells(depth, slope, grid[cells], grid[cells+1],
                  np.maximum(0., lo[cells] - 2.**-46), np.minimum(1., hi[cells] + 2.**-46), tol)


def _project(x, kept, cells, batch):
    tol = cells.tol
    lower, upper = np.ones(len(x)), np.zeros(len(x))
    mean_lo, mean_hi = 1., 0.
    for start in range(0, len(cells.low), batch):
        ix = slice(start, start + batch)
        r_min, r_max = cells.ratios(x, ix)
        low = expit(logit(cells.low[ix, None]) + r_min)
        high = expit(logit(cells.high[ix, None]) + r_max)
        if not (low <= high + tol).all():
            raise ArithmeticError("Invalid raw posterior enclosure")
        lower = np.minimum(lower, low.min(axis=0))
        upper = np.maximum(upper, high.max(axis=0))
        # Project jointly *within* each rectangle before taking extrema.
        mean_lo = min(mean_lo, (low * kept).sum(axis=1).min() / kept.sum())
        mean_hi = max(mean_hi, (high * kept).sum(axis=1).max() / kept.sum())
    interval = max(0., float(mean_lo - tol)), min(1., float(mean_hi + tol))
    return interval, np.maximum(0., lower - tol), np.minimum(1., upper + tol)


def raw_envelope(alt, depth, slope, retained, *, regions=1):
    """Enclose retained T and individual P(subclonal|X), in retained input order.

    Supply all raw counts, including CP rejects, and a nonempty boolean mask.
    For multiple regions also return compatible rectangles, partitioning
    the parameter error budget equally. Do not discard a weak region's
    rectangles: another region can restrict its compatible subclonal mass.
    These are outward-padded float64 calculations, not interval arithmetic.
    Invalid arguments raise ValueError; numerical failure raises ArithmeticError.
    """
    alt, retained = np.asarray(alt), np.asarray(retained)
    if (not isinstance(depth, (int, np.integer)) or isinstance(depth, bool)
            or not 0 < depth < 2**53):
        raise ValueError("Expected a positive, exactly representable integer depth")
    depth = int(depth)
    if (np.ndim(slope) != 0 or np.asarray(slope).dtype.kind not in "iuf"
            or not 0. < float(slope) < 1.):
        raise ValueError("Expected one known slope strictly between zero and one")
    slope = float(slope)
    if (alt.ndim != 1 or alt.dtype.kind not in "iuf" or not np.isfinite(alt).all()
            or np.any(alt < 0) or np.any(alt > depth) or np.any(alt != np.rint(alt))):
        raise ValueError("Expected a vector of integral raw ALT counts in [0, depth]")
    if retained.dtype.kind != "b" or retained.shape != alt.shape or not retained.any():
        raise ValueError("Expected a matching boolean mask retaining at least one row")

    x, inverse, counts = np.unique(alt.astype(float), return_inverse=True, return_counts=True)
    rows = inverse[retained]
    kept = np.bincount(rows, minlength=len(x))
    batch = max(1, 200_000 // len(x))
    with np.errstate(invalid="raise", over="raise", under="ignore", divide="ignore"):
        grid = slope * np.linspace(0., 1., _CELLS + 1)**2
        if not np.all(np.diff(grid) > 0.):
            raise ArithmeticError("Unresolvable raw VAF grid")
        # Outward allowance for log terms on the grid, quadrature and mode,
        # plus summation over distinct bins. The likelihood tolerance includes
        # errors on both sides of the comparison and in scaled tangents.
        scale = 1. + depth * (1. + math.log(depth) - math.log(grid[1]) - math.log1p(-slope))
        tol = np.finfo(float).eps * (128. + 4. * len(x)) * scale
        ll_tol = 4. * len(alt) * tol
        cutoff = _log_reference(x, counts, depth, slope) + math.log(_ALPHA / regions)
        if not math.isfinite(cutoff) or ll_tol >= 1.:
            raise ArithmeticError("Unresolved raw likelihood precision")
        if cutoff <= ll_tol and regions == 1:
            # At p=a the likelihood is clonal for every s and P(sub|X)=s.
            return (0., 1.), np.zeros(len(rows)), np.ones(len(rows))

        padding = _padding(grid, float(len(alt) * depth))
        # Solve each endpoint once, with the looser of its adjacent cutoffs.
        targets = cutoff - np.maximum(padding, np.r_[padding[1:], 0.])
        lo, hi = np.empty(_CELLS), np.empty(_CELLS)
        for start in range(0, _CELLS, batch):
            part = slice(start, start + batch)
            ratio = _log_ratio(x, depth, slope, grid[1:][part, None])
            if not np.isfinite(ratio).all():
                raise ArithmeticError("Nonfinite raw likelihood ratio")
            lo[part], hi[part] = _mass_ranges(ratio, counts, targets[part], ll_tol)
        cells = _cells(depth, slope, grid, lo, hi, tol)
        interval, lower, upper = _project(x, kept, cells, batch)
        if regions > 1:
            return interval, cells
    return interval, lower[rows], upper[rows]


class EmptySupport(ArithmeticError):
    """Regional confidence sets have no common target or parameter support."""


def _common_mass(regions):
    """Intersect unions of closed mass intervals, preserving isolated points."""
    edges = np.unique(np.concatenate([v for c in regions for v in (c.low, c.high)]))
    points = np.ones(len(edges), dtype=bool)
    spans = np.ones(len(edges)-1, dtype=bool)
    for c in regions:
        started = np.searchsorted(np.sort(c.low), edges, side="right")
        ended = np.searchsorted(np.sort(c.high), edges, side="left")
        points &= started > ended
        spans &= started[:-1] > ended[1:]
    if not points.any():
        raise EmptySupport("incompatible_regional_mass")
    return edges[points & ~np.r_[False, spans]], edges[points & ~np.r_[spans, False]]


def joint_bounds(alt, regions):
    """Enclose P(subclonal | all reads) with one common prior odds.

    Row 0 is the outer-box comparator. Rows 1: subdivide that same mass
    range, so a free VAF compatible only at small s cannot be combined
    with near-unit s. Take the union, not intersection, across strips.
    """
    starts, ends = _common_mass(regions)
    left, right = starts[0], ends[-1]
    grid = np.linspace(left, right, 65)
    lo, hi = np.r_[left, grid[:-1]], np.r_[right, grid[1:]]
    # A strip can straddle disjoint components. Drop empty strips and
    # take the outer endpoints of the remaining intersections.
    first = np.searchsorted(ends, lo)
    last = np.searchsorted(starts, hi, side="right") - 1
    valid = first <= last
    lo = np.maximum(lo[valid], starts[first[valid]])
    hi = np.minimum(hi[valid], ends[last[valid]])
    bins = []
    for c, col in zip(regions, alt.T, strict=True):
        x, inverse = np.unique(col, return_inverse=True)
        # The cell and strip must overlap the *same* connected component.
        first = np.maximum(np.searchsorted(ends, c.low), np.searchsorted(ends, lo[:, None]))
        last = np.minimum(np.searchsorted(starts, c.high, side="right"),
                          np.searchsorted(starts, hi[:, None], side="right"))
        mask = (first < last) & (c.low <= hi[:, None]) & (c.high >= lo[:, None])
        bins.append((c, x, inverse, mask))

    lower, upper = np.empty((2, len(alt))), np.empty((2, len(alt)))
    tol = sum(c.tol for c in regions)
    with np.errstate(invalid="raise", over="raise", under="ignore", divide="ignore"):
        for start in range(0, len(alt), 2048):
            ix = slice(start, start + 2048)
            low, high = logit(lo[:, None]), logit(hi[:, None])
            for c, x, inverse, mask in bins:
                unique, index = np.unique(inverse[ix], return_inverse=True)
                # Each retained row has positive ALT, so p=0 can produce
                # -inf in the lower ratio. A right endpoint is always >0.
                rmin, rmax = c.ratios(x[unique], slice(None))
                low = low + np.stack([rmin[m].min(axis=0) for m in mask])[:, index]
                high = high + np.stack([rmax[m].max(axis=0) for m in mask])[:, index]
            lower[0, ix], lower[1, ix] = low[0], low[1:].min(axis=0)
            upper[0, ix], upper[1, ix] = high[0], high[1:].max(axis=0)
        lower = np.maximum(0., expit(lower) - tol)
        upper = np.minimum(1., expit(upper) + tol)
    if not (lower <= upper).all():
        raise ArithmeticError("Invalid joint posterior enclosure")
    return lower[1], upper[1], lower[0], upper[0]
