"""Opt-in decisions for raw iid diploid experiments, independent of occupied MAP.

Raw modes assert complete pre-filter ascertainment, known purity, iid shared
labels, and conditionally independent binomial reads from a clonal atom and
at most one free vector. These assumptions cannot be inferred from a TSV. No clinical
calibration or validity conditional on selection or release is implied.
"""
from dataclasses import dataclass
from fractions import Fraction
import math

import numpy as np
from scipy.special import kl_div

from .kernel.raw_envelope import EmptySupport, joint_bounds, raw_envelope

SCHEMA = "clipp2.clonality.v1"
_BETA = .025
_PRECISION = Fraction(1, 20)
_ABSTAIN = .10


@dataclass(frozen=True, slots=True)
class ClonalityResult:
    mutation_ids: tuple[str, ...]
    raw_p_subclonal: tuple[float, ...]
    p_lower: tuple[float, ...] | None
    p_upper: tuple[float, ...] | None
    call: tuple[str, ...]
    reason: tuple[str, ...]
    conditional_mean_interval: tuple[float, float] | None
    smf_interval: tuple[float, float] | None
    smf_estimate: float | None
    estimate_reason: str
    clonal_map_impossible: bool | None
    method: str = "raw-diploid"
    calibration_scope: str = "research_only_iid_binomial_known_slope_one_free_center"
    point_method: str = "projected_retained_posterior"
    prediction_method: str = "bernoulli_kl"
    interval_midpoint: float | None = None
    posterior_anchor: float | None = None
    regional_intervals: tuple = ()

    def summary(self):
        high = None
        if self.smf_interval is not None:
            left, right = self.smf_interval
            high = "above" if left > .95 else "not_above" if right <= .95 else "undetermined"
        return dict(clonality_schema=SCHEMA, smf_primary=self.smf_estimate,
                    smf_estimate=self.smf_estimate, smf_interval=self.smf_interval,
                    estimate_reason=self.estimate_reason, retained_smf_vs_95=high,
                    call_counts={key: self.call.count(key) for key in ("clonal", "subclonal", "uncertain")})


def _scope_issue(data, method):
    if method == "raw-diploid" and len(data.region_ids) != 1:
        return "requires_single_region"
    if method == "raw-joint-diploid" and len(data.region_ids) < 2:
        return "requires_multiple_regions"
    if not data.measured.all() or data.count_imputed.any() or not data.mapping_genuine.all():
        return "requires_complete_measured_reads"
    if not np.all((data.major_cn == 1) & (data.minor_cn == 1)):
        return "requires_diploid_cn"
    if not np.all(data.total_counts == data.total_counts[:1]):
        return "requires_common_depth"
    if (np.any(data.total_counts >= 2**53) or np.any(data.purity / 2. == 0.)
            or not np.all(data.fixed_multiplicity == 1)):
        return "numerically_unresolved"
    return None


def _endpoint(mean, budget, upper):
    """Outward edge solving kl(x || mean) = budget on the specified tail."""
    if mean == 0. or mean == 1.:
        return mean
    outer, inner = float(upper), mean
    # Keep an outer bracket even if rounding obscures a near-zero divergence.
    target = budget + 16. * np.finfo(float).eps
    if target >= (-math.log(mean) if upper else -math.log1p(-mean)):
        return outer
    for _ in range(60):
        x = (inner + outer) / 2.
        if x == inner or x == outer:
            break
        divergence = kl_div(x, mean) + kl_div(1.-x, 1.-mean)
        if not math.isfinite(divergence):
            raise ArithmeticError("Invalid KL divergence")
        if divergence > target:
            outer = x
        else:
            inner = x
    return math.nextafter(outer, float(upper))


def _prediction(mean, n, regions=1):
    if n < 1 or regions < 1 or not 0. <= mean[0] <= mean[1] <= 1.:
        raise ArithmeticError("Invalid prediction target")
    budget = math.log(2. * regions / _BETA) / n
    return _endpoint(mean[0], budget, False), _endpoint(mean[1], budget, True)


def _release(interval, anchor):
    """Project onto the closed five-point precision set, including width 0.10."""
    if anchor is None or not 0. <= anchor <= 1. or not 0. <= interval[0] <= interval[1] <= 1.:
        return None
    # Use the displayed decimal endpoints, independent of the caller's
    # decimal context and e.g. 0.4 - 0.3 > 0.10 in binary arithmetic.
    left, right = (Fraction(str(x)) for x in interval)
    lo, hi = max(left, right - _PRECISION), min(right, left + _PRECISION)
    return min(float(hi), max(float(lo), anchor)) if lo <= hi else None


def _transport(regional, n):
    """Bound the retained count after discarding up to N_r - n positives."""
    if n < 1:
        raise EmptySupport("empty_joint_target")
    left, right = 0., 1.
    for _, size, (lo, hi) in regional:
        if size < n or not 0. <= lo <= hi <= 1.:
            raise ArithmeticError("Invalid regional interval")
        # Round outwards before subtracting the possibly large removed count.
        left = max(left, math.nextafter((math.nextafter(size*lo, -math.inf) - (size-n))/n, -math.inf))
        right = min(right, math.nextafter(math.nextafter(size*hi, math.inf)/n, math.inf))
    if left > right:
        raise EmptySupport("incompatible_regional_intervals")
    return left, right


@dataclass(frozen=True, slots=True)
class _Inference:
    interval: tuple
    lower: np.ndarray
    upper: np.ndarray
    mean: tuple | None = None
    regional: tuple = ()
    outer_lower: np.ndarray | None = None
    outer_upper: np.ndarray | None = None


def _infer(data):
    """Use all draws for regional evidence, local CP masks for prediction."""
    regions = len(data.region_ids)
    joint = ~data.empirical_cp_excluded
    n = int(joint.sum())
    if not n:
        raise EmptySupport("empty_joint_target")
    regional, boxes = [], []
    for r, key in enumerate(data.region_ids):
        x = data.alt_counts[:, r]
        depth, slope = int(data.total_counts[0, r]), float(data.purity[0, r])/2.
        if regions == 1:
            mean, lo, hi = raw_envelope(x, depth, slope, joint)
            return _Inference(_prediction(mean, n), lo, hi, mean)
        kept = ~data.empirical_cp_failed[:, r]
        size = int(kept.sum())
        mean, cells = raw_envelope(x, depth, slope, kept, regions=regions)
        regional.append((key, size, _prediction(mean, size, regions)))
        boxes.append(cells)
    interval = _transport(regional, n)
    lo, hi, outer_lo, outer_hi = joint_bounds(data.alt_counts[joint], boxes)
    return _Inference(interval, lo, hi, regional=tuple(regional), outer_lower=outer_lo, outer_upper=outer_hi)


def _impossible(fit, depth, slope):
    """Strict impossibility even with the most favorable CP-eligible count."""
    if fit.score.k != 2:
        return None
    c = float(fit.free_centers[0, 0])
    q = float(fit.weights[0])
    if not (0. < c < 1. and 0. < q < 1.):
        return None
    top = 3*depth//4
    # Clonal-to-free likelihood ratio increases with ALT. Ties favor label 0.
    log_ratio = -top*math.log(c)+(depth-top)*(math.log1p(-slope)-math.log1p(-slope*c))
    return log_ratio < math.log1p(-q)-math.log(q)-1e-10


def _calls(lower, upper):
    return tuple("clonal" if hi <= _ABSTAIN else "subclonal" if lo >= 1.-_ABSTAIN else "uncertain"
                 for lo, hi in zip(lower, upper, strict=True))


def decide(data, model, selected, method="raw-diploid"):
    """Use the fitted posterior only for the point, not to construct its bounds."""
    fit, ids = selected.mixture, model.mutation_ids
    raw = tuple(map(float, fit.posterior[:, 1:].sum(axis=1)))
    impossible = None

    def unavailable(why):
        return ClonalityResult(ids, raw, None, None, ("uncertain",)*model.n, (why,)*model.n,
                               None, None, None, why, impossible, method=method)

    if selected.diagnostics["selection_status"] == "restricted_k1":
        return unavailable("restricted_k1")
    if issue := _scope_issue(data, method):
        return unavailable(issue)
    if len(data.region_ids) == 1:
        impossible = _impossible(fit, int(data.total_counts[0, 0]), float(data.purity[0, 0])/2.)
    original = {m: j for j, m in enumerate(np.asarray(data.mutation_ids)[~data.empirical_cp_excluded])}
    if len(original) != model.n or set(original) != set(ids):
        return unavailable("retained_id_mismatch")
    order = [original[m] for m in ids]
    try:
        result = _infer(data)
        lo, hi = result.lower, result.upper
        if (lo.shape != (model.n,) or hi.shape != lo.shape
                or not np.all((lo >= 0.) & (lo <= hi) & (hi <= 1.))):
            raise ArithmeticError("Invalid posterior enclosure")
    except EmptySupport as exc:
        return unavailable(str(exc))
    except ArithmeticError:
        return unavailable("numerically_unresolved")
    lo, hi = tuple(map(float, lo[order])), tuple(map(float, hi[order]))
    calls = _calls(lo, hi)
    reasons = tuple("insufficient_separation" if x == "uncertain" else "probability_bound" for x in calls)
    anchor = float(np.mean(raw))
    if not 0. <= anchor <= 1.:
        return unavailable("invalid_posterior_anchor")
    point = _release(result.interval, anchor)
    return ClonalityResult(ids, raw, lo, hi, calls, reasons, result.mean, result.interval, point,
                           "interval_too_wide" if point is None else "precision_met", impossible,
                           method=method, interval_midpoint=sum(result.interval)/2,
                           posterior_anchor=anchor, regional_intervals=result.regional)
