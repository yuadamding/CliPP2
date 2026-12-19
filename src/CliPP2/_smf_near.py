"""Prespecified single-region near-clonal test. Never combined with the third curve."""
from decimal import MAX_EMAX, MIN_EMIN, ROUND_FLOOR, localcontext
from fractions import Fraction
from math import isqrt, log

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from . import smf


_DELTA = Fraction(1, 100_000)  # Additional false-high risk, including nuisance failure.
_BETA = Fraction(1, 200_000)  # Localization: 2 exp(-13) < beta.


def _budget(design):
    nuisance = smf._exact(design.nuisance_alpha)
    alpha = smf._exact(design.alpha) - nuisance
    delta = min(_DELTA - nuisance, alpha/2)
    if delta > _BETA:
        return delta, (delta-_BETA)/3, smf._J*(1-delta/alpha)


def _gate(groups, bands, n, total, limit):
    """First certified count h0, using only the design, not observed ALT."""
    plans = tuple(dict.fromkeys(smf._plans(groups, n, total)))
    lo, hi = 1, 19*total//20 + 1
    while lo < hi:
        h = (lo+hi)//2
        cost = sum(Fraction(smf._charge(groups, bands, caps, h)) for caps in plans)
        if cost <= limit:
            hi = h
        else:
            lo = h+1
    return lo


def _localize(alt, depth, floor):
    """Within R of the fixed mean, interpolation can reach at most three nodes."""
    radius = 1 + isqrt((13*depth-1)//2)
    center = depth*floor
    if not 180*center <= 200*alt <= 197*center or alt+radius >= center:
        return None
    width = 2*radius
    left, rem = divmod(alt, width)
    nodes = []
    for k, part in ((left, width-rem), (left+1, rem)):
        if part:
            u = min(.985, max(.90, float(k*width/center)))
            nodes.append((u, Fraction(part, width)))
    return radius, nodes


def _node(blocks, p0, u, allowance):
    """Build one fixed target from (depth, support, frequency), never observed counts."""
    shapes, variance = [], 0.
    for depth, support, count in blocks:
        a = np.flatnonzero(support)
        if len(a) < 2 or a[-1]-a[0]+1 != len(a):
            raise ArithmeticError("Localization requires contiguous retained support")
        law = smf._law(depth, a, p0)
        clonal = law(1.)
        shape = smf._shape(law, clonal, u)
        if shape is None:
            raise ArithmeticError("Near-clonal contrast did not converge")
        z, mass, _ = shape
        mean = mass @ z
        slope = mean - np.exp(clonal) @ z
        var = mass @ ((z-mean)**2)
        if not (0 < slope < np.inf and 0 < var < np.inf):
            raise ArithmeticError("Uninformative near-clonal contrast")
        variance += count*var/slope**2
        shapes.append((law, z, slope))

    scale = np.sqrt(2*log(1/float(allowance))/variance)
    if not 0 < scale < np.inf:
        raise ArithmeticError("Invalid score scale")
    tables = []
    for (depth, support, _), (law, z, slope) in zip(blocks, shapes, strict=True):
        tilt = np.clip(np.clip(scale/slope, .05, 50.)*z, -300., 300.)
        scores = np.ones((1, depth+1))
        scores[0, support] = np.exp(tilt)
        # A pivot sharpens the bound. Only the outward envelope certifies it.
        opt = minimize_scalar(lambda v: -logsumexp(law(v)+tilt), bounds=(.001, 1.),
                              method="bounded", options={"xatol": 1e-12})
        if not opt.success:
            raise ArithmeticError("Near-clonal pivot did not converge")
        b = smf._envelope(scores, support, p0*opt.x)
        c = np.minimum(b, smf._envelope(scores, support, p0, right=True))
        if not 0 < c[0] <= b[0] < np.inf:
            raise ArithmeticError("Invalid near-clonal bounds")
        tables.append((scores, b, c))
    return tables


def _scaled(tables, sites, counts, m, allowance):
    # Each node has its own m largest exact C/B ratios. Reuse the directed
    # product/prefix arithmetic with one uncapped contrast.
    rows = [(x[:, alt], count, b, c)
            for (x, b, c), (_, _, alt), count in zip(tables, sites, counts, strict=True)]
    curve, = smf._curves(rows, (Fraction(1),))
    return smf._lower(allowance)*smf._at(curve, m)


def _promote(sites, groups, bands, n, total, design, lower):
    """Keep L1 unless the reserved budget and the independent test both pass."""
    budget = _budget(design)
    t = 19*total//20
    if budget is None or not 0 < lower <= t < n:
        return lower
    _, allowance, limit = budget
    counts = tuple(g[1] for g in groups)
    blocks = tuple((d, s, sum(c)) for (d, s, _), c in zip(sites, counts, strict=True))
    depth = sum(d*k for d, _, k in blocks)
    alt = sum(a*k for (_, _, values), freq in zip(sites, counts, strict=True)
              for a, k in zip(values, freq, strict=True))
    location = _localize(alt, depth, smf._exact(design.purity_lower)/2)
    if location is None:
        return lower

    try:
        with localcontext() as ctx, np.errstate(under="ignore", invalid="raise", over="raise", divide="raise"):
            ctx.prec, ctx.rounding, ctx.Emax, ctx.Emin = 36, ROUND_FLOOR, MAX_EMAX, MIN_EMIN
            if lower < _gate(groups, bands, n, total, limit):
                return lower
            p0 = np.nextafter(float(design.purity_lower)/2, 0.)
            evidence = sum(smf._lower(w)*_scaled(_node(blocks, p0, u, allowance),
                                                  sites, counts, n-t, allowance)
                           for u, w in location[1])
            if evidence >= 1:
                return t+1
    except ArithmeticError:
        pass  # No certified promotion.
    return lower
