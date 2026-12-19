"""Experimental conditional two-class fit; never a replacement for the count bound."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

from ..io.data import _regional_calls


def _objective(designs, group, alt, purity, caller_min_alt):
    """Cache exact selection supports and clonal emissions by (depth, gain)."""
    depths, gains = designs.T
    starts = np.cumsum(depths + 1) - (depths + 1)
    index = np.repeat(np.arange(len(designs)), depths + 1)
    x = np.arange(len(index)) - starts[index]
    _, failed = _regional_calls(x, depths[index], 1 + gains[index], np.ones_like(x), purity)
    keep = (x >= caller_min_alt) & ~failed
    counts = np.bincount(starts[group] + alt, minlength=len(x))
    if counts[~keep].any():
        raise ValueError("Observed ALT outside the declared selection support")
    index, x, counts = index[keep], x[keep], counts[keep]
    begin = np.flatnonzero(np.r_[True, np.diff(index) != 0])
    weight = counts / len(alt)
    mass = np.add.reduceat(weight, begin)[index]
    gain = gains[index]
    depth = depths[index]
    ref = depth - x
    slope = purity / (2 + purity * gain)
    coefficient = gammaln(depth + 1.) - gammaln(x + 1.) - gammaln(ref + 1.)

    def emission(p):
        return coefficient + x * np.log(p) + ref * np.log1p(-p)

    one = emission(slope)
    # Identical columns on diploid rows remove eta from their likelihood.
    two = emission(slope * (1 + gain))

    def evaluate(params, *, posterior=False):
        q, eta, c = params
        free = emission(c * slope)
        with np.errstate(divide="ignore"):
            clonal = np.logaddexp(np.log1p(-eta) + one, np.log(eta) + two)
            sub = np.log1p(-q) + free
            h = np.logaddexp(np.log(q) + clonal, sub)
        if posterior:
            return float(weight @ np.exp(sub - h))
        # Condition the mixture, not each column separately.
        z = np.logaddexp.reduceat(h, begin)[index]

        def score(column):
            # Limit extreme entering derivatives at zero weight, never the likelihood.
            return weight * np.exp(np.minimum(column - h, 345.)) - mass * np.exp(np.minimum(column - z, 345.))

        ds = score(free)
        gradient = np.array([(score(clonal) - ds).sum(),
                             q * (score(two) - score(one)).sum(),
                             (1 - q) * (ds @ (x / c - ref * slope / (1 - c * slope)))])
        return float(weight @ (z - h)), -gradient

    return evaluate


def refit(data, retained, gain, caller_min_alt):
    """Fit q, clonal duplication probability eta, and free CCF c on ALL retained IDs.

    The caller must establish the gain history and threshold-only ascertainment
    independently. This is a local sensitivity fit, not a calibrated release.
    """
    def unsupported(reason):
        return dict(status="unsupported", reason=reason, smf=None)

    if len(data.region_ids) != 1:
        return unsupported("requires_single_region")
    rows, gain = np.asarray(retained), np.asarray(gain)
    if (rows.ndim != 1 or not len(rows) or rows.dtype.kind not in "iu"
            or not np.array_equal(np.sort(rows), np.flatnonzero(data.informative[:, 0]))
            or gain.dtype.kind != "b" or gain.shape != rows.shape):
        return unsupported("requires_complete_retained_population")
    if not data.measured[rows, 0].all():
        return unsupported("requires_measured_reads")
    if (not gain.any() or np.any(data.major_cn[rows, 0] != 1 + gain)
            or np.any(data.minor_cn[rows, 0] != 1)):
        return unsupported("requires_verified_2_1_gains_and_otherwise_diploid")
    if (type(caller_min_alt) is not int or caller_min_alt < 0
            or np.any(data.alt_counts[rows, 0] < caller_min_alt)):
        return unsupported("incompatible_caller_threshold")
    designs, group = np.unique(np.column_stack((data.total_counts[rows, 0], gain)),
                               axis=0, return_inverse=True)
    if designs[:, 0].sum() + len(designs) > 1_000_000:
        return unsupported("selection_grid_too_large")
    objective = _objective(designs.astype(int), group.ravel(), data.alt_counts[rows, 0].astype(int),
                           data.purity[0, 0], caller_min_alt)
    # c=0 has zero retained mass under positive-ALT selection; diagnose this
    # singular limit below rather than reporting an arbitrary conditional split.
    bounds = [(0., 1.), (0., 1.), (1e-12, 1.)]
    starts = ((.1, .9, .98), (.3, .5, .85), (.5, .8, .55),
              (.7, .2, .25), (.9, .6, .95), (.95, .8, .10))
    fits = [minimize(objective, start, jac=True, bounds=bounds, method="L-BFGS-B",
                     options=dict(ftol=1e-14, gtol=1e-9, maxls=50)) for start in starts]
    valid = []
    for fit in fits:
        residual = np.max(np.abs(fit.x - np.clip(fit.x - fit.jac, *np.transpose(bounds))))
        if fit.success and np.isfinite(fit.fun) and residual <= 1e-6:
            valid.append((fit, float(residual)))
    result = dict(status="unresolved", reason="optimization_failed", smf=None,
                  starts=len(starts), converged=len(valid))
    if not valid:
        return result
    best, residual = min(valid, key=lambda pair: pair[0].fun)
    if any(fit.fun < best.fun - 1e-10 for fit in fits):
        return result
    q, eta, c = map(float, best.x)
    result.update(q=q, eta=eta, c=c, log_likelihood=-float(best.fun) * len(rows),
                  iterations=int(best.nit), projected_gradient=residual)
    smf = objective(best.x, posterior=True)
    if (min(q, 1 - q, c, 1 - c) < 1e-8
            or any(fit.fun <= best.fun + 1e-10 and abs(objective(fit.x, posterior=True) - smf) > 1e-4
                   for fit, _ in valid)):
        return dict(result, reason="nonidentifiable_split")
    return dict(result, status="fitted", reason="experimental", smf=smf)
