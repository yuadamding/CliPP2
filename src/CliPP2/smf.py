"""One-sided evidence for a high retained subclonal fraction, independent of fitting."""
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, MAX_EMAX, MIN_EMIN, ROUND_FLOOR, localcontext
from fractions import Fraction
from math import isfinite
from numbers import Real

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, logsumexp

from .io.data import TumorData, _regional_calls

_TAILS = (.50, .10, .05, .01)
_ALTERNATIVES = (.45, .60, .70, .80, .85, .90, .92, .94, .96, .98)
_MAX_DEPTH = 2048  # Scope of the quadratic subdivision, not a filter on the fit.


def _exact(x):
    # Comparing mixed float types or subtracting display strings can inflate
    # the remaining read-test budget when the two error levels are close.
    return Fraction(int(x)) if isinstance(x, np.integer) else Fraction(*x.as_integer_ratio())


@dataclass(frozen=True, slots=True)
class SMFDesign:
    """Prespecified study assumptions, never estimated from the observed CCFs.

    min_alt must describe the upstream selection exactly (before the CP gate).
    independent_binomial affirms conditional independence and binomial sampling
    at measured diploid loci. Charge any simultaneous purity-bound error to
    nuisance_alpha, part of the total per-tumor error budget alpha.
    """
    purity_lower: float
    min_alt: int
    independent_binomial: bool
    alpha: float = .05
    nuisance_alpha: float = 0.

    def __post_init__(self):
        for x in (self.purity_lower, self.alpha, self.nuisance_alpha):
            if isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x):
                raise ValueError("Expected finite numeric design parameters")
        if not 0 < self.purity_lower <= 1 or not 0 <= _exact(self.nuisance_alpha) < _exact(self.alpha) < 1:
            raise ValueError("Require purity in (0,1] and 0 <= nuisance_alpha < alpha < 1")
        if type(self.min_alt) is not int or self.min_alt < 0 or type(self.independent_binomial) is not bool:
            raise ValueError("Require a nonnegative integer min_alt and boolean independent_binomial")


def _support(depth, purity, min_alt):
    a = np.arange(depth+1)
    ones = np.ones_like(a)
    _, failed, _ = _regional_calls(a, depth*ones, ones, ones, purity)
    return (a >= min_alt) & ~failed


def _envelope(scores, support, pivots, *, right=False):
    """Outward Bernstein bounds on the full interval or just [pivot, 1].

    Bound the actual floating score table, not an idealized KL optimizer.
    Positive corner cutting preserves upper numerator / lower denominator
    bounds. An underflowed denominator falls back to the largest score.
    """
    r = np.asarray(pivots, float).reshape(-1, 1)
    lo, hi = np.nextafter(1-r, 0.), np.nextafter(1-r, np.inf)
    u, v = scores*support, support.astype(float)[None, :]
    first, last = np.flatnonzero(support)[[0, -1]]
    ceiling = scores[:, support].max(axis=1)
    bound = np.zeros(len(scores))

    def edge(j):
        den = v[:, j]
        ratio = np.divide(u[:, j], den, out=ceiling.copy(), where=den > 0)
        np.maximum(bound, np.nextafter(ratio, np.inf), out=bound)

    # After t steps the left/right edges span [0,t] and [D-t,D].
    for t in range(len(support)):
        if not right and t >= first:
            edge(0)
        if len(support)-1-t <= last:
            edge(-1)
        if u.shape[1] > 1:
            u = np.nextafter(np.nextafter(hi*u[:, :-1], np.inf)
                             + np.nextafter(r*u[:, 1:], np.inf), np.inf)
            v = np.nextafter(np.nextafter(lo*v[:, :-1], 0.)
                             + np.nextafter(r*v[:, 1:], 0.), 0.)
    return np.minimum(bound, ceiling)


def _tables(depth, purity, design):
    """Four tail and ten shape contrasts; no observed ALT used in their design."""
    keep = _support(depth, purity, design.min_alt)
    a = np.flatnonzero(keep)
    p0 = np.nextafter(float(design.purity_lower)/2, 0.)
    if not len(a) or p0*.001 == 0:
        return None
    offset = -gammaln(a+1.) - gammaln(depth-a+1.)

    def law(ccf):
        p = p0*ccf
        mass = offset + a*(np.log(p)-np.log1p(-p))
        return mass-logsumexp(mass)

    clonal = law(1.)
    tail = np.cumsum(np.exp(clonal[::-1]))[::-1]
    scores = np.ones((len(_TAILS)+len(_ALTERNATIVES), depth+1))
    for row, t in zip(scores, _TAILS):
        row[a[tail >= t][-1]:] = .5
    pivots = []
    shape = scores[len(_TAILS):]
    for row, u in zip(shape, _ALTERNATIVES):
        target = law(u)
        mass = np.exp(target)

        def mixture(v):
            return np.logaddexp(np.log(.05)+clonal, np.log(.95)+law(v))

        opt = minimize_scalar(lambda v: -mass @ mixture(v), bounds=(.001, u),
                              method="bounded", options={"xatol": 1e-12})
        if not opt.success:
            return None
        pivots.append(p0*opt.x)
        row[a] = np.exp(np.clip(target-mixture(opt.x), -450., 450.))
    b = np.ones(len(scores))
    b[len(_TAILS):] = _envelope(shape, keep, pivots)
    c = np.minimum(b, _envelope(scores, keep, p0, right=True))
    return scores, b, c


def _lower(value):
    return Decimal(value.numerator) / Decimal(value.denominator)


def _invert(groups, n, total, design):
    """Invert a fixed average of e-values. Work with exp(-d)=C/B directly."""
    # Rational shrinkage and downward-rounded positive products avoid
    # overclaiming at a threshold or taking logs of underflowed products.
    with localcontext() as ctx:
        ctx.prec, ctx.rounding, ctx.Emax, ctx.Emin = 36, ROUND_FLOOR, MAX_EMAX, MIN_EMIN
        alpha = _lower(_exact(design.alpha)-_exact(design.nuisance_alpha))
        curves = []
        for j in range(len(_TAILS)+len(_ALTERNATIVES)):
            ranks = Counter()
            rows = []
            for values, counts, b, c in groups:
                bound = Fraction(float(b[j]))
                ratio = Fraction(float(c[j]))/bound
                ranks[ratio] += sum(counts)
                rows.append((ratio, bound, values[j], counts))
            # Weakest clonal evidence first; unsupported loci stay in total.
            rank = max(1, n-19*total//20)
            sizes, ratios = [0], []
            for ratio in sorted(ranks, reverse=True):
                sizes.append(sizes[-1]+ranks[ratio])
                ratios.append(ratio)
                if sizes[-1] >= rank:
                    break
            sizes[-1] = n  # all remaining penalties capped at this rank
            product = Decimal(1)
            for ratio, bound, values, counts in rows:
                if ratio == 1:
                    continue
                weight = (1-max(ratio, ratios[-1]))/(1-ratio)
                for value, count in zip(values, counts):
                    x = Fraction(float(value))/bound
                    product *= _lower(1-weight+weight*x)**count
            prefix = [product]
            factors = [_lower(1/r) for r in ratios]
            for i, factor in enumerate(factors):
                prefix.append(prefix[-1]*factor**(sizes[i+1]-sizes[i]))
            curves.append((sizes, prefix, factors))

        lo, hi = 0, n
        while lo < hi:
            s = (lo+hi)//2
            m = n-s
            evidence = Decimal(0)
            for sizes, prefix, factors in curves:
                i = bisect_left(sizes, m)-1
                evidence += prefix[i]*factors[i]**(m-sizes[i])
            if evidence*alpha >= len(curves):
                lo = s+1
            else:
                hi = s
        return lo


def assess_smf(data: TumorData, design: SMFDesign | None = None):
    """Lower confidence bound for the fraction of retained mutations with CCF < 1.

    Only measured 1/1 loci in a single region can contribute evidence. Other
    retained loci remain in N. No fit, labels, estimated weights or imputed
    reads enter the calculation. Indeterminate does not mean low.
    """
    if not isinstance(data, TumorData) or (design is not None and not isinstance(design, SMFDesign)):
        raise TypeError("Expected TumorData and an optional SMFDesign")
    retained = data.informative.any(axis=1)
    total = int(retained.sum())
    report = dict(retained_n=total, usable_n=0, threshold=.95, alpha=float(design.alpha) if design else None,
                  lower_count=None, lower_fraction=None, status="not_assessed")

    def unavailable(reason):
        return dict(report, reason=reason)

    if not total:
        return unavailable("No retained mutations")
    if len(data.region_ids) != 1:
        return unavailable("Only single-region assessment is supported")
    if design is None or not design.independent_binomial:
        return unavailable("Require an external purity floor, known calling rule and independent binomial reads")
    eligible = (retained & data.measured[:, 0] & (data.major_cn[:, 0] == 1)
                & (data.minor_cn[:, 0] == 1))
    if np.any(data.alt_counts[eligible, 0] < design.min_alt):
        return unavailable("Retained ALT conflicts with the declared minimum")
    # One table per depth, discarded after compressing to distinct observed
    # counts. No persistent cache and at most _MAX_DEPTH distinct designs.
    hist = defaultdict(Counter)
    for i in np.flatnonzero(eligible):
        depth = int(data.total_counts[i, 0])
        if depth <= _MAX_DEPTH:
            hist[depth][int(data.alt_counts[i, 0])] += 1
    groups = []
    for depth, counts in sorted(hist.items()):
        # Tiny probabilities and outward steps from zero can be subnormal.
        # Only the realized positive scores, not those masses, are calibrated.
        with np.errstate(under="ignore"):
            table = _tables(depth, data.purity[0, 0], design)
        if table is not None:
            scores, b, c = table
            alt = sorted(counts)
            groups.append((scores[:, alt], [counts[a] for a in alt], b, c))
    n = sum(sum(counts) for _, counts, _, _ in groups)
    if not n:
        return unavailable("No usable measured diploid design")
    lower = _invert(groups, n, total, design)
    return dict(report, usable_n=n, lower_count=lower, lower_fraction=lower/total,
                status="high_supported" if 20*lower > 19*total else "indeterminate",
                reason=None, purity_lower=float(design.purity_lower), min_alt=design.min_alt,
                nuisance_alpha=float(design.nuisance_alpha),
                assumptions="Independent conditional binomial reads; diploid unit dose; minimum ALT and CP selection")
