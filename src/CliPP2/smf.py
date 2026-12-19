"""One-sided evidence for a high retained subclonal fraction, independent of fitting."""
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, MAX_EMAX, MIN_EMIN, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
from math import isfinite
from numbers import Real

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, logsumexp

from .io.data import TumorData, _regional_calls

_TAILS = (.50, .10, .05, .01)
_ALTERNATIVES = (.45, .60, .70, .80, .85, .90, .92, .94, .96, .98)
_J = len(_TAILS) + len(_ALTERNATIVES)
_MAX_DEPTH = 2048  # Scope of the quadratic subdivision, not a filter on the fit.
_SPLITS = (.55, .75, .88)
_REFINED = (.35, .45, .50, .55, .60, .65, .70, .75, .80, .85, .88, .90, .92, .94, .96, .98, 1.)
_UNCAPPED = (Fraction(1),)*_J


def _exact(x):
    # Comparing mixed float types or subtracting display strings can inflate
    # the remaining read-test budget when the two error levels are close.
    return Fraction(int(x)) if isinstance(x, np.integer) else Fraction(*x.as_integer_ratio())


@dataclass(frozen=True, slots=True)
class SMFDesign:
    """Prespecified study assumptions, never estimated from the observed CCFs.

    min_alt is the caller minimum for every retained measurement, regardless of CN.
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


def _envelope(scores, support, pivots, *, right=False, split=False):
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
    left_bound, right_bound = np.zeros((2, len(scores)))

    def edge(j, bound):
        den = v[:, j]
        ratio = np.divide(u[:, j], den, out=ceiling.copy(), where=den > 0)
        np.maximum(bound, np.nextafter(ratio, np.inf), out=bound)

    # After t steps the left/right edges span [0,t] and [D-t,D].
    for t in range(len(support)):
        if (split or not right) and t >= first:
            edge(0, left_bound)
        if len(support)-1-t <= last:
            edge(-1, right_bound)
        if u.shape[1] > 1:
            u = np.nextafter(np.nextafter(hi*u[:, :-1], np.inf)
                             + np.nextafter(r*u[:, 1:], np.inf), np.inf)
            v = np.nextafter(np.nextafter(lo*v[:, :-1], 0.)
                             + np.nextafter(r*v[:, 1:], 0.), 0.)
    left = np.minimum(left_bound, ceiling)
    right_bound = np.minimum(right_bound, ceiling)
    return (left, right_bound) if split else np.maximum(left, right_bound)


def _bands(scores, support, b, p0, *, coarse=None):
    """Reuse the original half-bounds without changing the two-curve calibration."""
    if coarse is None:
        splits = _SPLITS
        bands = np.tile(b, (len(splits)+1, 1))
    else:
        splits = _REFINED
        bands = coarse[np.searchsorted(_SPLITS, (0., *splits), side="right")]
    for k, scale in enumerate(splits, 1):
        if coarse is not None and scale in _SPLITS:
            continue
        left, right = _envelope(scores, support, p0*scale, split=True)
        np.minimum(bands[:k], left, out=bands[:k])
        np.minimum(bands[k:], right, out=bands[k:])
    return bands


def _law(depth, a, p0):
    """Conditional log masses on the fixed retained support."""
    offset = -gammaln(a+1.) - gammaln(depth-a+1.)

    def law(ccf):
        p = p0*ccf
        mass = offset + a*(np.log(p)-np.log1p(-p))
        return mass-logsumexp(mass)

    return law


def _shape(law, clonal, u, *, minimum=.001):
    target = law(u)
    mass = np.exp(target)

    def mixture(v):
        return np.logaddexp(np.log(.05)+clonal, np.log(.95)+law(v))

    opt = minimize_scalar(lambda v: -mass @ mixture(v), bounds=(minimum, u),
                          method="bounded", options={"xatol": 1e-12})
    if opt.success:
        return target-mixture(opt.x), mass, opt.x


def _tables(depth, purity, design, *, keep=None):
    """Four tail and ten shape contrasts; no observed ALT used in their design."""
    if keep is None:
        keep = _support(depth, purity, design.min_alt)
    a = np.flatnonzero(keep)
    p0 = np.nextafter(float(design.purity_lower)/2, 0.)
    # A deterministic count has no information after conditioning on selection.
    if len(a) < 2 or p0*.001 == 0:
        return None
    law = _law(depth, a, p0)
    clonal = law(1.)
    tail = np.cumsum(np.exp(clonal[::-1]))[::-1]
    scores = np.ones((_J, depth+1))
    for row, t in zip(scores, _TAILS):
        row[a[tail >= t][-1]:] = .5
    pivots = []
    shape = scores[len(_TAILS):]
    for row, u in zip(shape, _ALTERNATIVES):
        result = _shape(law, clonal, u)
        if result is None:
            return None
        z, _, v = result
        pivots.append(p0*v)
        row[a] = np.exp(np.clip(z, -450., 450.))
    b = np.ones(len(scores))
    b[len(_TAILS):] = _envelope(shape, keep, pivots)
    c = np.minimum(b, _envelope(scores, keep, p0, right=True))
    return scores, b, c


def _lower(value):
    return Decimal(value.numerator) / Decimal(value.denominator)


def _cap(deficits, rank):
    """Original order statistic and a design-only alternative (both deficits)."""
    n = sum(deficits.values())
    knots = sorted(deficits)
    remaining = sum(count/v for v, count in deficits.items() if v)
    seen = 0
    left, proposal = Fraction(0), None
    for i, v in enumerate(knots):
        # The derivative between knots is rank-seen - (rank/n)*t*remaining.
        if v and proposal is None:
            root = (rank-seen)*n / (rank*remaining)
            if root <= v:
                # Keep exact knots; round only an interior proposal.
                proposal = left if root <= left else v
                if left < root < v:
                    proposal = min(v, max(left, Fraction(float(root))))
            remaining -= deficits[v]/v
        seen += deficits[v]
        if seen >= rank:
            if proposal is None or proposal == v:
                proposal = knots[min(i+1, len(knots)-1)]
            return v, proposal
        left = v


def _deficit(b, c):
    return 1 - Fraction(float(c))/Fraction(float(b))


def _plans(groups, n, total):
    """Choose both caps per contrast before inspecting any observed scores."""
    plans = []
    for j in range(_J):
        deficits = Counter()
        for _, counts, b, c in groups:
            deficits[_deficit(b[j], c[j])] += sum(counts)
        plans.append(_cap(deficits, max(1, n-19*total//20)))
    return tuple(zip(*plans))


def _curves(groups, caps):
    """Products and weakest-first inverse denominators for these specific caps."""
    curves = []
    for j, cap in enumerate(caps):
        ranks = Counter()
        product = Decimal(1)
        for values, counts, b, c in groups:
            v = _deficit(b[j], c[j])
            z = min(v, cap)
            ranks[1-z] += sum(counts)
            if not v:
                continue
            weight = z/v
            bound = Fraction(float(b[j]))
            for value, count in zip(values[j], counts):
                x = Fraction(float(value))/bound
                product *= _lower(1-weight+weight*x)**count
        sizes, prefix, factors = [0], [product], []
        for ratio in sorted(ranks, reverse=True):
            sizes.append(sizes[-1]+ranks[ratio])
            factors.append(_lower(1/ratio))
            prefix.append(prefix[-1]*factors[-1]**ranks[ratio])
        curves.append((sizes, prefix, factors))
    return curves


def _at(curve, m):
    sizes, prefix, factors = curve
    if not m:
        return prefix[0]
    i = bisect_left(sizes, m)-1
    return prefix[i]*factors[i]**(m-sizes[i])


def _charge(groups, bands, caps, h, *, upper=True):
    """Round the finite band charge up (evidence budget) or down (upper bound on eta)."""
    if not h:
        return Decimal(_J)
    with localcontext() as ctx:
        ctx.prec, ctx.rounding = 36, ROUND_CEILING if upper else ROUND_FLOOR
        ctx.Emax, ctx.Emin = MAX_EMAX, MIN_EMIN
        costs = []
        for (_, counts, b, c), intervals in zip(groups, bands, strict=True):
            if not len(intervals) or not np.isfinite(intervals).all() or (intervals < 0).any():
                raise ArithmeticError("Uncertified probability bands")
            sums = [Decimal(0)] * len(intervals)
            for j, cap in enumerate(caps):
                v = _deficit(b[j], c[j])
                w = min(v, cap)/v if v else 0
                for k, limit in enumerate(intervals[:, j]):
                    ratio = min(1, Fraction(float(limit))/Fraction(float(b[j])))
                    a = 1-w+w*ratio
                    sums[k] += (Decimal(a.numerator)/Decimal(a.denominator))**h
            # All contrasts share one ALT probability at this locus.
            costs.append((max(sums), sum(counts)))
        remaining, cost = h, Decimal(0)
        for value, count in sorted(costs, reverse=True):
            take = min(remaining, count)
            cost += take*value
            remaining -= take
            if not remaining:
                break
        return min(Decimal(_J), cost/h)


def _coefficient(groups, bands, old, extra, h):
    if not h:
        return Decimal(0)
    room = _J - Fraction(_charge(groups, bands, old, h))
    other = Fraction(_charge(groups, bands, extra, h))
    with localcontext() as ctx:
        ctx.prec, ctx.rounding = 36, ROUND_FLOOR
        return Decimal(1) if other <= room else _lower(room/other)


def _third_coefficient(groups, bands, refined, old, extra, lower, n):
    """Certify a single gain for every possible true count from L1 to n-1."""
    if not 0 < lower < n:
        return Decimal(0)
    gain = Fraction(1)
    blocks = min(8, n-lower)
    a = lower
    for i in range(1, blocks+1):
        b = lower + (n-lower)*i//blocks - 1
        v0, v1, v2 = (Fraction(_charge(groups, refined, caps, a))
                      for caps in (old, extra, _UNCAPPED))
        # Charges decrease. If even eta=1 fits, the whole remaining tail fits.
        if v0 + v1 + gain*v2 <= _J:
            break
        # The spare budget need not be monotone. Bound eta from ABOVE at b
        # using lower bounds on the original charges, not the observed gain.
        u0, u1 = (Fraction(_charge(groups, bands, caps, b, upper=False))
                  for caps in (old, extra))
        eta = min(1, (_J-u0)/u1) if u1 else 1
        if v2:
            gain = min(gain, (_J-v0-eta*v1)/v2)
            if gain <= 0:
                return Decimal(0)
        a = b+1
    with localcontext() as ctx:
        ctx.prec, ctx.rounding = 36, ROUND_FLOOR
        return _lower(gain)


def _search(curves, n, alpha, *branches, lo=0):
    hi = n
    while lo < hi:
        s = (lo+hi)//2
        m = n-s
        evidence = Decimal(0)
        for j, curve in enumerate(curves):
            value = _at(curve, m)
            for gain, extra in branches:
                value = max(value, gain*_at(extra[j], m))
            evidence += value
        if evidence*alpha >= _J:
            lo = s+1
        else:
            hi = s
    return lo


def _invert(groups, n, total, design, *, bands=None, refined=None, limited=False):
    """Retain the single-rank lower count as a floor for joint inversion."""
    with localcontext() as ctx:
        ctx.prec, ctx.rounding, ctx.Emax, ctx.Emin = 36, ROUND_FLOOR, MAX_EMAX, MIN_EMIN
        alpha = _lower(_exact(design.alpha)-_exact(design.nuisance_alpha))
        old, extra = _plans(groups, n, total)
        curves = _curves(groups, old)
        lower = _search(curves, n, alpha)
        if bands is None or old == extra or lower in (0, n):
            return lower
        # At true S, either the old curve already rejected S or lower <= S.
        # In the latter case this frozen gain is bounded by theoretical eta(S).
        branches = []
        try:
            gain = _coefficient(groups, bands, old, extra, lower)
            if gain:
                branches.append((gain, _curves(groups, extra)))
                lower = _search(curves, n, alpha, *branches, lo=lower)
            if refined is not None and lower < n:
                q = _third_coefficient(groups, bands, refined, old, extra, lower, n)
                if q:
                    branches.append((q, _curves(groups, _UNCAPPED)))
                    bound = _search(curves, n, alpha, *branches, lo=lower)
                    return max(lower, min(bound, 19*total//20)) if limited else bound
        except ArithmeticError:
            pass  # Keep the last certified lower count.
        return lower


def assess_smf(data: TumorData, design: SMFDesign | None = None):
    """Lower confidence bound for the fraction of retained mutations with CCF < 1.

    Only measured 1/1 loci in a single region can contribute evidence. Other
    retained loci remain in N. No fit, labels, estimated weights or imputed
    reads enter the calculation. Mixed depths use a jointly calibrated second
    cap without lowering the single-rank bound. Indeterminate does not mean low.
    """
    return _assess(data, design, research=False, limited=False)


def assess_smf_research(data: TumorData, design: SMFDesign | None = None, *, allow_new_high=False):
    """Experimental third curve; preserve default decisions unless explicitly expanded.

    Uses the same eligibility, denominator and result fields as assess_smf.
    The limited bound can improve a count without crossing the 95% threshold.
    Prespecify the mode; this is not a validated assay or a mutation classifier.
    """
    if type(allow_new_high) is not bool:
        raise TypeError("allow_new_high must be boolean")
    return _assess(data, design, research=True, limited=not allow_new_high)


def assess_smf_near(data: TumorData, design: SMFDesign | None = None):
    """Opt-in near-clonal test, independent of the third-curve experiment.

    May promote an indeterminate two-curve result only to the first count
    above 95%. Prespecify this test; do not pool decisions across procedures.
    """
    return _assess(data, design, research=False, limited=False, near=True)


def assess_smf_shallow_limited(data: TumorData, design: SMFDesign | None = None):
    """Opt-in count refinement for measured diploid depths entirely in 50–150.

    Can improve an indeterminate lower count, never the high decision.
    Prespecify this procedure instead of pooling it with other assessments.
    """
    return _assess(data, design, research=False, limited=False, shallow=True)


def _assess(data, design, *, research, limited, near=False, shallow=False):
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
    measured = retained & data.measured[:, 0]
    if np.any(data.alt_counts[measured, 0] < design.min_alt):
        return unavailable("Retained ALT conflicts with the declared minimum")
    eligible = measured & (data.major_cn[:, 0] == 1) & (data.minor_cn[:, 0] == 1)
    # One table per depth, discarded after compressing to distinct observed
    # counts. No persistent cache and at most _MAX_DEPTH distinct designs.
    hist = defaultdict(Counter)
    for i in np.flatnonzero(eligible):
        depth = int(data.total_counts[i, 0])
        if depth <= _MAX_DEPTH:
            hist[depth][int(data.alt_counts[i, 0])] += 1
    if shallow:
        depths = data.total_counts[eligible, 0]
        shallow = len(depths) > 19*total//20 and depths.min() >= 50 and depths.max() <= 150
    groups, sites = [], []
    bands = [] if len(hist) > 1 or near or shallow else None
    refined = [] if shallow or ((research or near) and len(hist) > 1) else None
    for depth, counts in sorted(hist.items()):
        # Tiny probabilities and outward steps from zero can be subnormal.
        # Only the realized positive scores, not those masses, are calibrated.
        with np.errstate(under="ignore"):
            support = _support(depth, data.purity[0, 0], design.min_alt)
            table = _tables(depth, data.purity[0, 0], design, keep=support)
        if table is not None:
            scores, b, c = table
            if bands is not None:
                try:
                    with np.errstate(under="ignore", invalid="raise", over="raise"):
                        args = scores, support, b, float(design.purity_lower)/2
                        bands.append(_bands(*args))
                except ArithmeticError:
                    bands = None
                if refined is not None and bands is not None:
                    try:
                        with np.errstate(under="ignore", invalid="raise", over="raise"):
                            refined.append(_bands(*args, coarse=bands[-1]))
                    except ArithmeticError:
                        refined = None
            alt = sorted(counts)
            groups.append((scores[:, alt], tuple(counts[a] for a in alt), b, c))
            if near or shallow:
                support.setflags(write=False)
                sites.append((depth, support, tuple(alt)))
    n = sum(sum(counts) for _, counts, _, _ in groups)
    if not n:
        return unavailable("No usable measured diploid design")
    args = groups, n, total, design
    # Near and shallow use refined bands only for their gates, never a third score.
    lower = (_invert(*args, bands=bands, refined=refined if research else None, limited=limited)
             if bands and len(hist) > 1 else _invert(*args))
    if near and bands and 0 < lower <= 19*total//20 < n:
        from ._smf_near import _promote
        lower = _promote(tuple(sites), tuple(groups), tuple(refined or bands), n, total, design, lower)
    if shallow and refined and n == len(depths) and 0 < lower < 19*total//20 < n:
        from ._smf_shallow import _refine
        lower = _refine(sites, groups, refined, n, total, design, lower)
    return dict(report, usable_n=n, lower_count=lower, lower_fraction=lower/total,
                status="high_supported" if 20*lower > 19*total else "indeterminate",
                reason=None, purity_lower=float(design.purity_lower), min_alt=design.min_alt,
                nuisance_alpha=float(design.nuisance_alpha),
                assumptions="Independent conditional binomial reads; diploid unit dose; minimum ALT and CP selection")
