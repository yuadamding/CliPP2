"""Decision-preserving lower-count refinement for measured 50–150× designs."""
from decimal import Decimal, MAX_EMAX, MIN_EMIN, ROUND_CEILING, localcontext
from fractions import Fraction
from math import comb, isqrt, log, sqrt

import numpy as np
from scipy.optimize import minimize_scalar

from . import smf
from ._smf_near import _gate


_SCALE = 1 << 60
_TOP = 48


def _gaps(period):
    """Lower bounds for 2(1-cos(2πj/P)) on a 2^60 grid, by integer half angles."""
    if period < 2 or period & (period-1):
        raise ValueError("Expected power-of-two period")
    bounds = [(_SCALE, _SCALE), (-_SCALE, -_SCALE)]
    while len(bounds) <= period//2:
        half = [(isqrt((_SCALE+lo)*_SCALE//2), isqrt((_SCALE+hi)*_SCALE//2)+1)
                for lo, hi in bounds[:-1]]
        bounds = half + [(0, 0)] + [(-hi, -lo) for lo, hi in reversed(half)]
    return np.array([max(0, 2*(_SCALE-hi)) for _, hi in bounds], dtype=np.int64)


def _vertices(d, alt, scores, p, r, right):
    """Polynomial coefficient rows on either side of the odds at p."""
    width = int(alt[-1]-alt[0])
    num, den = p.numerator, p.denominator-p.numerator
    tilt = [r.numerator**y * r.denominator**(_TOP-y) for y in range(_TOP+1)]
    rows = [[0]*(_TOP+1) for _ in range(width+1)]
    for a, score in zip(alt, scores, strict=True):
        j = int(a-alt[0])
        mass = comb(d, int(a))*num**j*den**(width-j)
        degree = j if right else width-j
        for k in range(degree+1):
            rows[k][score] += comb(degree, k)*mass
    for row in rows:
        norm = sum(row)*tilt[-1]
        w = [v*t for v, t in zip(row, tilt)]
        upper = (sum(w)**2*_SCALE + norm**2-1)//norm**2
        yield [upper, *(x*(1 << 20)//norm for x in w)]


def _spectrum(depth, alt, scores, floor, r, period):
    """Upper squared moduli for unrestricted and clonal sites, in units of 2^-60."""
    if len(alt) < 2 or not np.all(np.diff(alt) == 1):
        raise ArithmeticError("Require contiguous nondeterministic support")
    # The pivot affects tightness, not validity. Certify the actual integer table.
    law = smf._law(depth, alt, 1.)
    tilt = np.exp((scores-_TOP)*log(float(r)))
    opt = minimize_scalar(lambda p: -np.exp(law(p)) @ tilt, bounds=(0., 1.), method="bounded",
                          options={"xatol": 1e-11})
    if not opt.success:
        raise ArithmeticError("Uncertified dispersion pivot")
    pivot = Fraction(max(1, min(10**9-1, round(opt.x*10**9))), 10**9)
    rows = np.array([row for p, right in ((pivot, False), (pivot, True), (floor, True))
                     for row in _vertices(depth, alt, scores, p, r, right)], dtype=np.int64)
    weights = rows[:, 1:]
    # |M|² = mass² - sum_lag autocorrelation * 2(1-cos). Round every
    # subtrahend down. Sum of cross-products <= 2^39; gaps <= 2^22.
    corr = np.stack([np.sum(weights[:, k:]*weights[:, :-k], axis=1)
                     for k in range(1, _TOP+1)], axis=1)
    lag = np.arange(1, _TOP+1)[:, None]*np.arange(period//2+1) % period
    gaps = _gaps(period)[np.minimum(lag, period-lag)] >> 40
    squared = rows[:, :1] - corr @ gaps
    b = squared[:-len(alt)].max(axis=0)
    c = np.minimum(b, squared[-len(alt):].max(axis=0))
    if np.any(c <= 0) or np.any(b > _SCALE):
        raise ArithmeticError("Invalid Fourier certificate")
    return b, c


def _cutoffs(spectra, counts, grid, allowance, r, period):
    """Upper bound the exact tail including wraparound; no normal approximation."""
    n, end = sum(counts), period//2
    gaps = _gaps(period)
    rn, rd = r.as_integer_ratio()
    with localcontext() as ctx:
        ctx.prec, ctx.rounding, ctx.Emax, ctx.Emin = 40, ROUND_CEILING, MAX_EMAX, MIN_EMIN
        factor = Decimal(rn)/rd
        sums = [Decimal(0)]*len(grid)
        j = 0
        while j <= end:
            stop = min(end+1, j+max(1, j//16))
            # Conjugate frequencies; group using the smallest denominator.
            copies = 2*(stop-j) - (j == 0) - (stop == end+1)
            den = (rn-rd)**2*_SCALE + rn*rd*int(gaps[j])
            base = Decimal((copies*rn)**2*_SCALE)/(period**2*den)
            ratios = []
            for (b, c), count in zip(spectra, counts, strict=True):
                top, clonal = int(b[j:stop].max()), int(c[j:stop].max())
                base *= (Decimal(top)/_SCALE)**count
                ratios.append((Fraction(clonal, top), count))
            ratios.sort(reverse=True)
            # The weakest possible clonal allocation can differ by frequency.
            for i, ell in enumerate(grid):
                left = n-ell+1
                term = base
                for ratio, count in ratios:
                    take = min(count, left)
                    term *= (Decimal(ratio.numerator)/ratio.denominator)**take
                    left -= take
                    if not left:
                        break
                # Decimal square roots round to nearest, so step outward.
                sums[i] += term.sqrt().next_plus()
            j = stop

        cutoffs = []
        k = 0
        for total in sums:
            # Search from the preceding cutoff: pass all earlier tests too.
            hi = _TOP*n+1
            while k < hi:
                mid = (k+hi)//2
                if total*factor**(_TOP*n-mid) <= allowance:
                    hi = mid
                else:
                    k = mid+1
            cutoffs.append(k)
        return cutoffs


def _scores(blocks, p0, u):
    """Scale the two fixed likelihood contrasts to integer scores on [0,48]."""
    shapes = []
    scale = 0.
    for d, alt, _ in blocks:
        law = smf._law(d, alt, p0)
        clonal = law(1.)
        fit = smf._shape(law, clonal, u, minimum=.60)
        if fit is None:
            raise ArithmeticError("Dispersion contrast did not converge")
        z, mass, _ = fit
        mean = mass @ z
        slope = mean - np.exp(clonal) @ z
        var = mass @ ((z-mean)**2)
        if not (0 < slope < np.inf and 0 < var < np.inf):
            raise ArithmeticError("Uninformative dispersion contrast")
        scale = max(scale, sqrt(var)/slope)
        shapes.append((z.max()-z, slope))
    if not 0 < scale < np.inf:
        raise ArithmeticError("Invalid dispersion scale")
    return [np.clip(_TOP-np.rint(5*loss/(scale*slope)), 0, _TOP).astype(np.int64)
            for loss, slope in shapes]


def _plan(blocks, grid, allowance, floor):
    """All calibration inputs are fixed before examining the observed ALT counts."""
    counts = [k for _, _, k in blocks]
    n = sum(counts)
    # Tilt for a score with SD about 5 per site. These choices affect power only.
    r = 1 + Fraction(max(1, round(500_000/sqrt(n))), 10**6)
    period = 1 << min(14, max(8, (32*isqrt(n)).bit_length()))
    plans = []
    for u in (.94, .96):
        scores = _scores(blocks, float(floor), u)
        bounds = [_spectrum(d, alt, y, floor, r, period)
                  for (d, alt, _), y in zip(blocks, scores, strict=True)]
        cuts = _cutoffs(bounds, counts, grid, allowance, r, period)
        plans.append((scores, cuts))
    return plans


def _refine(sites, groups, bands, n, total, design, lower):
    """Preserve the baseline and stop at 95%, even for an extreme score."""
    try:
        with np.errstate(under="ignore", invalid="raise", over="raise", divide="raise"):
            h0 = _gate(groups, bands, n, total, Fraction(4*smf._J, 5))
            grid = sorted({q*total//100 for q in range(1, 96) if q*total//100 > h0})
            if lower < h0 or not grid or lower >= grid[-1]:
                return lower
            floor = smf._exact(design.purity_lower)/2
            allowance = (smf._exact(design.alpha)-smf._exact(design.nuisance_alpha))/10
            blocks, observed = [], []
            for (d, keep, alt), (_, counts, _, _) in zip(sites, groups, strict=True):
                support = np.flatnonzero(keep)
                indices = np.searchsorted(support, alt)
                if not np.isin(alt, support).all():
                    return lower
                blocks.append((d, support, sum(counts)))
                observed.append((indices, counts))
            result = lower
            for scores, cuts in _plan(blocks, grid, allowance, floor):
                value = sum(int(y[idx] @ counts)
                            for y, (idx, counts) in zip(scores, observed, strict=True))
                for ell, k in zip(grid, cuts, strict=True):
                    if value < k:
                        break
                    result = max(result, ell)
            return result
    except ArithmeticError:
        return lower
