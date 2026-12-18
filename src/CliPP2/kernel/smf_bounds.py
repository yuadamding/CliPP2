"""Conservative numerical sMF evidence over arbitrary single-region mixtures."""
from heapq import heappop, heappush
import math

import numpy as np
from scipy.special import gammaln, logsumexp, xlog1py, xlogy

from .scoring import WeightConvergenceError, fit_mixture_weights

_Q = .05
_WIDTH = 1e-5
_SPLITS = 256
_ROUNDS = 4  # Additional near-collinear atoms make dictionary refits expensive.


def _bernstein(alt, depth, slope, rows, degree):
    """Sum B_i(c)/g_i as a Bernstein polynomial, elevating heterogeneous depths."""
    # Conditional on J ~ Bin(D, c), ALT ~ Bin(J, slope). The Bernstein
    # coefficient at J is thus Bin(ALT; J, slope)/g, NOT B_i(J/D)/g.
    lf = gammaln(1. + np.arange(degree + 1))
    result = np.zeros(1)
    for d in range(degree + 1):
        if d:
            t = np.arange(d + 1) / d
            result = np.append(result, 0.) * (1.-t) + np.insert(result, 0, 0.) * t
        group = depth == d
        if not group.any():
            continue
        j = np.arange(d + 1)
        a, s = alt[group, None], slope[group, None]
        b = np.maximum(j-a, 0)
        logs = lf[j] - lf[a] - lf[b] + xlogy(a, s) + xlog1py(b, -s)
        result += np.exp(np.where(j >= a, logs-rows[group, None], -np.inf)).sum(axis=0)
    return result


def _peak(alt, depth, slope, rows, log_column, report):
    """Upper bound sup_c h(c); a sampled maximum only proposes new atoms."""
    degree = int(depth.max())
    use_poly = degree <= 384 and len(rows)*(degree+1) <= 4_000_000
    if use_poly:
        first = _bernstein(alt, depth, slope, rows, degree)
        # Midpoint de Casteljau subdivision as two triangular products.
        i, j = np.tril_indices(degree + 1)
        lf = gammaln(1. + np.arange(degree + 1))
        half = np.zeros((degree + 1, degree + 1))
        half[i, j] = np.exp(lf[i]-lf[j]-lf[i-j]-i*math.log(2.))
        half /= half.sum(axis=1, keepdims=True)
    else:
        first = None
        scale = depth*slope
        mode = np.divide(alt, scale, out=np.zeros_like(slope), where=scale > 0.)
    report["method"] = "bernstein" if use_poly else "interval"
    queue = []

    def h(c):
        report["evaluations"] += 1
        return float(np.exp(log_column(c)-rows).sum())

    def push(lo, hi, coeff):
        # The Bernstein basis is a partition of unity. Alternatively bound
        # each unimodal binomial term by its individual maximum in this box.
        bound = float(coeff.max()) if use_poly else h(np.clip(mode, lo, hi))
        heappush(queue, (-bound, lo, hi, coeff))

    atom = h(1.)
    best = max((atom, 1.), (h(0.), 0.))
    push(0., 1., first)
    for _ in range(_SPLITS):
        if -queue[0][0] <= best[0] + _WIDTH/8.:
            break
        _, lo, hi, coeff = heappop(queue)
        mid = (lo+hi)/2.
        best = max(best, (h(mid), mid))
        if use_poly:
            left = np.einsum("ij,j->i", half, coeff)
            right = np.einsum("ij,j->i", half, coeff[::-1])[::-1]
        else:
            left = right = None
        push(lo, mid, left)
        push(mid, hi, right)
    return atom, -queue[0][0], best


def evidence_bounds(model, selected_ll, centers, weights, *, cutoff=None):
    """Bracket 2[LL_selected - sup_null LL]_+ for a 5% atom plus any residual.

    The null permits arbitrarily many centers, including residual mass at one.
    These are float64 numerical bounds, not formal intervals or a calibration.
    """
    report = dict(status="not_assessed", reason="multiple_regions", evaluations=0,
                  lower=None, upper=None, null_ll_lower=None, null_ll_upper=None,
                  rounds=0, method=None)
    if model.r != 1:
        return report
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore", divide="ignore"):
            _tighten(model, float(selected_ll), centers, weights, cutoff, report)
    except (ArithmeticError, TypeError, ValueError, WeightConvergenceError) as exc:
        report.update(status="numerically_unresolved", reason=str(exc))
    return report


def _tighten(model, selected_ll, centers, weights, cutoff, report):
    c, w = np.asarray(centers, dtype=float), np.asarray(weights, dtype=float)
    if (not math.isfinite(selected_ll) or (cutoff is not None and (not math.isfinite(cutoff) or cutoff < 0.))
            or w.ndim != 1 or not len(w) or c.shape != (len(w), 1) or c[0, 0] != 1.
            or not np.all((c >= 0.) & (c <= 1.)) or not np.all(w >= 0.)
            or w[0] < _Q or abs(w.sum()-1.) > 1e-12):
        raise ValueError("invalid_null_point")
    alt, ref = model.alt[:, 0], model.ref[:, 0]
    depth = model.depth[:, 0]
    slope = model.scaling[:, 0]
    constants = model.constants[:, 0]

    def column(x):
        p = slope*x
        return constants + xlogy(alt, p) + xlog1py(ref, -p)

    clonal = column(1.) + math.log(_Q)

    def mixed(x):
        return np.logaddexp(clonal, math.log1p(-_Q) + column(x))

    grid = c[:, 0].tolist()
    columns = np.column_stack([mixed(x) for x in grid])
    seed = w.copy()
    seed[0] -= _Q
    seed /= seed.sum()
    lower, upper = -math.inf, math.inf
    # Small outward allowance for log-PMF, summation and degree elevation.
    eps = float(128.*np.finfo(float).eps*(1.+abs(selected_ll)+model.n+
                                         np.dot(depth, np.log1p(depth))))
    if not math.isfinite(eps):
        raise ArithmeticError("nonfinite_roundoff")
    for turn in range(_ROUNDS+1):
        report["rounds"] = turn
        if turn:
            seed = fit_mixture_weights(columns, seed)
        rows = logsumexp(columns + np.log(seed), axis=1)
        ll = float(rows.sum())
        if not math.isfinite(ll) or ll < lower - eps:
            raise ArithmeticError("invalid_dictionary_likelihood")
        lower = max(lower, ll-eps)
        # The absolute log likelihood of a discrete observation is at most zero.
        if cutoff is not None and 2.*(selected_ll-lower) <= cutoff:
            upper = min(upper, 0.)
            report.update(status="bounded", reason="cutoff_separated",
                          lower=2.*max(0., selected_ll-upper), upper=2.*max(0., selected_ll-lower),
                          null_ll_lower=lower, null_ll_upper=upper)
            return
        atom, peak, (seen, x) = _peak(alt.astype(int), depth.astype(int), slope, rows, column, report)
        # Maximize the concave log likelihood's tangent over all residual mixtures.
        gap = _Q*atom+(1.-_Q)*peak-model.n
        if not math.isfinite(gap) or gap < -eps or peak < seen-eps:
            raise ArithmeticError("invalid_tangent")
        upper = min(upper, ll+max(0., gap)+eps)
        if not math.isfinite(upper) or upper < lower:
            raise ArithmeticError("inconsistent_bracket")
        lo, hi = 2.*max(0., selected_ll-upper), 2.*max(0., selected_ll-lower)
        if not math.isfinite(hi):
            raise ArithmeticError("nonfinite_evidence")
        report.update(lower=lo, upper=hi, null_ll_lower=lower, null_ll_upper=upper)
        if cutoff is not None and lo > cutoff:
            report.update(status="bounded", reason="cutoff_separated")
            return
        if hi-lo <= _WIDTH or x in grid or turn == _ROUNDS:
            break
        grid.append(x)
        columns = np.column_stack((columns, mixed(x)))
        seed = np.append(seed, 0.)
    if cutoff is not None:
        report.update(status="numerically_unresolved", reason="cutoff_straddled")
    else:
        report.update(status="bounded", reason="precision" if hi-lo <= _WIDTH else "budget")
