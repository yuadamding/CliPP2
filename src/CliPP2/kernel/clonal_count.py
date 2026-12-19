"""One-sided clonal-count evidence, separate from the fitted mixture."""
from functools import lru_cache
from numbers import Integral, Real

import numpy as np
from scipy.stats import binom

from ..io.data import _regional_calls, readonly_array


def _integer(x):
    return isinstance(x, Integral) and not isinstance(x, bool)


def _probability(x):
    return isinstance(x, Real) and not isinstance(x, bool) and np.finfo(float).tiny <= x <= 1.


def tail_table(depth, major, minor, purity, purity_upper, caller_min_alt, *, fresh=False):
    """Inclusive single-copy null tails, NaN outside the observation support.

    Reused counts require a known minimum-ALT caller followed by the exact
    production CP filter. Independent fresh reads undergo neither selection.
    """
    if (not all(map(_integer, (depth, major, minor, caller_min_alt)))
            or not 1 <= depth <= 1_000_000 or not 1 <= major < 2**63
            or not 0 <= minor <= major or not 0 <= caller_min_alt <= depth
            or type(fresh) is not bool or (fresh and caller_min_alt)):
        raise ValueError("Invalid count design or unsupported tail-table depth (1–1000000).")
    if not (_probability(purity) and _probability(purity_upper) and purity <= purity_upper):
        raise ValueError("Require 0 < purity <= purity_upper <= 1.")
    # Cache ordinary sequencing depths only, not large temporary grids.
    compute = _tails if depth <= 4096 else _tails.__wrapped__
    return compute(int(depth), int(major), int(minor), float(purity), float(purity_upper),
                   int(caller_min_alt), fresh)


@lru_cache(maxsize=256)
def _tails(depth, major, minor, purity, upper, minimum, fresh):
    p = upper / (2. + upper * (major + minor - 2))
    if not 0. < p <= 1.:
        raise ValueError("Unrepresentable single-copy probability.")
    x = np.arange(depth + 1)
    if not fresh:
        _, failed = _regional_calls(x, np.array([depth]), np.array([major]), np.array([minor]), purity)
        x = x[(x >= minimum) & ~failed]
    result = np.full(depth + 1, np.nan)
    if x.size:
        # Normalize on the selected support, even if its entire probability
        # mass would underflow in ordinary arithmetic. Avoid 1 - CDF.
        log_mass = binom.logpmf(x, depth, p)
        with np.errstate(under="ignore"):
            tails = np.cumsum(np.exp(log_mass[::-1] - log_mass.max()))[::-1]
            result[x] = np.maximum(tails / tails[0], np.finfo(float).tiny)
    return readonly_array(result)


def lower_bound(pvalues, *, alpha, tau, exceptions, independent):
    """Subtract a simultaneous false-crossing budget and copy-history exceptions."""
    pv = np.asarray(pvalues)
    if pv.ndim != 1 or pv.dtype.kind not in "iuf" or not np.all((pv >= 0.) & (pv <= 1.)):
        raise ValueError("Expected a vector of finite probabilities.")
    m = len(pv)
    if type(independent) is not bool or not _integer(exceptions) or not 0 <= exceptions <= m:
        raise ValueError("Invalid independence flag or exception count.")
    if not (_probability(alpha) and alpha < 1.) or (
            (independent or tau is not None) and not (_probability(tau) and tau < 1.)):
        raise ValueError("Require 0 < alpha, tau < 1.")
    budget = 0
    cutoff = None
    if m:
        cutoff = float(tau) if independent else float(alpha) / m
        if independent:
            # Smallest b with P(Bin(m, tau) > b) <= alpha. Avoid 1 - alpha.
            hi = m
            while budget < hi:
                mid = (budget + hi) // 2
                if binom.sf(mid, m, cutoff) <= alpha:
                    hi = mid
                else:
                    budget = mid + 1
    crossings = int(np.count_nonzero(pv <= np.float64(cutoff))) if m else 0
    return dict(eligible_count=m, crossings=crossings, cutoff=cutoff, false_crossing_budget=budget,
                clonal_count_lower=max(0, crossings - budget - int(exceptions)))


def _gain_design(data, rows, doc):
    """Freeze the entire measured intersection with the predeclared segments."""
    if data.segment_ids is None:
        return None, "missing_segment_ids"
    segments = doc["segment_ids"]
    if not segments.issubset(s[0] for s in data.segment_ids):
        raise ValueError("Unknown gain segment")
    marked = np.array([s[0] in segments for s in data.segment_ids])
    if not np.all((data.major_cn[marked, 0] == 2) & (data.minor_cn[marked, 0] == 1)):
        return None, "requires_simple_2_1_gain"
    gain = marked[rows]
    if not gain.any():
        return None, "no_eligible_gain"
    if (doc["gain_history"] != "ancestral_gain_single_copy_subclones"
            or doc["independent_of_counts"] is not True or doc["prespecified"] is not True):
        return None, "unsupported_gain_history_or_selection"
    if doc["observation_model"] == "fresh_binomial":
        if doc["independent_reads"] is not True:
            return None, "requires_independent_reads"
    elif doc["observation_model"] != "alt_threshold_binomial":
        return None, "unsupported_observation_model"
    return gain, None


def _pvalues(data, eligible, doc):
    fresh = doc["observation_model"] == "fresh_binomial"
    minimum = doc.get("caller_min_alt", 0)
    if fresh:
        counts = doc["fresh_counts"]
        if not isinstance(counts, dict) or set(counts) != {data.mutation_ids[i] for i in eligible}:
            raise ValueError("Fresh counts must match eligible retained IDs exactly")
    purity = data.purity[0, 0]
    for i in eligible:
        if fresh:
            pair = counts[data.mutation_ids[i]]
            if (not isinstance(pair, list) or len(pair) != 2 or not all(_integer(x) for x in pair)
                    or not 0 <= pair[0] <= pair[1] or pair[1] <= 0):
                raise ValueError("Expected fresh [ALT, depth] integer pairs")
            x, depth = pair
        else:
            x, depth = int(data.alt_counts[i, 0]), int(data.total_counts[i, 0])
        table = tail_table(depth, 2, 1, purity, doc["purity_range"][1], minimum, fresh=fresh)
        if not np.isfinite(table[x]):
            raise ValueError("Measured count incompatible with declared caller or empirical CP filter")
        yield table[x]


def assess(data, ids, baseline, evidence=None, gain_research=None):
    """One-sided statistic on the original fitted IDs, never a replacement posterior.

    Only a deterministic certificate may change protected_smf. A statistical
    proposal is conditional on external biological and observation assumptions.
    """
    n = len(ids)
    out = dict(mode=gain_research or "strict", baseline_smf=baseline, n_retained=n,
               required_clonal_count=(n+19)//20, eligible_count=0, clonal_count_lower=0,
               smf_upper=1., proposed_value=baseline, protected_smf=baseline, risk_scope=None,
               evidence_source=None, reason="no_evidence")
    if baseline is None:
        return dict(out, reason="unqualified_selection")
    if len(data.region_ids) != 1:
        return dict(out, reason="requires_single_region")
    if evidence is None:
        return out
    doc = evidence
    out.update({k: doc[k] for k in ("manifest_sha256", "retained_sha256", "evidence_source")})
    if baseline <= .95:
        return dict(out, reason="not_high")
    index = {data.mutation_ids[i]: i for i in np.flatnonzero(data.informative[:, 0])}
    if n == 0 or len(index) != n or index.keys() != set(ids):
        raise ValueError("Original retained population mismatch")
    rows = np.array([index[key] for key in ids])
    if not np.all(data.measured[rows, 0] & ~data.count_imputed[rows, 0]):
        return dict(out, reason="requires_measured_evidence")
    if gain_research is None:
        if doc["mode"] != "strict" or doc["deterministic"] is not True:
            raise ValueError("Not a strict clonal certificate")
        out.update(eligible_count=doc["count_lower"] if "clonal_ids" in doc else n,
                   clonal_count_lower=doc["count_lower"], risk_scope="deterministic_if_certified")
    else:
        if doc["mode"] != "gain_research" or gain_research not in ("bound", "refit"):
            raise ValueError("Gain manifest and explicit research mode required")
        gain, reason = _gain_design(data, rows, doc)
        if reason:
            return dict(out, reason=reason)
        fresh = doc["observation_model"] == "fresh_binomial"
        pv = list(_pvalues(data, rows[gain], doc))
        bound = lower_bound(pv, alpha=doc["alpha"], tau=doc.get("tau"),
                            exceptions=doc["exceptions"], independent=doc["independent_loci"])
        out.update(bound, alpha=doc["alpha"], exceptions=doc["exceptions"],
                   observation_model=doc["observation_model"], purity_range=doc["purity_range"],
                   method="binomial" if doc["independent_loci"] else "bonferroni",
                   risk_scope="conditional_on_frozen_target" if fresh else "marginal_not_given_high")
    lower = out["clonal_count_lower"]
    out["smf_upper"] = (n-lower)/n
    if 20*lower < n:
        return dict(out, reason="insufficient_evidence")
    out.update(proposed_value=out["smf_upper"], reason="excludes_high")
    if gain_research is None:
        out["protected_smf"] = out["smf_upper"]
    elif gain_research == "refit":
        from .gain_refit import refit
        if (fresh or doc["exceptions"] or not doc["independent_loci"]
                or doc["purity_range"][0] != doc["purity_range"][1]):
            out["refit"] = dict(status="unsupported", reason="requires_exact_reused_design", smf=None)
        else:
            out["refit"] = refit(data, rows, gain, doc["caller_min_alt"])
    return out
