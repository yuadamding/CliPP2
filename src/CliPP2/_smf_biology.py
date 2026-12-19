"""Private, prespecified sMF experiments. Not an additional clustering decision."""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from math import prod

import numpy as np
from scipy.optimize import minimize

from . import smf
from ._smf_near import _DELTA, _gate
from .io.data import TumorData, _regional_calls


def _focal_view(data, region):
    """Restore only genuine focal reads before any cross-region CP exclusion."""
    if not isinstance(data, TumorData):
        raise TypeError("Expected TumorData")
    if region is None:
        if len(data.region_ids) != 1:
            raise ValueError("Prespecify one focal region")
        return data
    j = data.region_ids.index(region)
    mask = data.measured[:, j]
    ids = tuple(data.mutation_ids[i] for i in np.flatnonzero(mask))
    return TumorData(data.tumor_id, ids, (region,), *(a[mask, j:j+1] for a in (
        data.alt_counts, data.total_counts, data.purity, data.major_cn, data.minor_cn)))


def _retained_support(depth, purity, minimum, major, minor):
    a = np.arange(depth+1)
    _, failed, _ = _regional_calls(a, *[np.full_like(a, x) for x in (depth, major, minor)], purity)
    return tuple(map(int, np.flatnonzero(~failed & (a >= minimum))))


def _dose_bounds(rho, hidden):
    """Per-minor-CN clonal floors. A point CN call alone never certifies loss."""
    bounds = {1: rho/2}
    if hidden is not None:
        if isinstance(hidden, bool) or not 0 <= hidden <= 1:
            raise ValueError("Expected a certified hidden diploid fraction in [0,1]")
        p = rho/(2-rho*(1-smf._exact(hidden)))
        if p < 1:
            bounds[0] = p
    return bounds


def _split(row, a=1, b=2):
    """de Casteljau at a/b. Keep each child on a common integer scale."""
    left, right = [], []
    scale = b**(len(row)-1)
    while row:
        left.append(tuple(x*scale for x in row[0]))
        right.append(tuple(x*scale for x in row[-1]))
        scale //= b
        if b == 2:
            row = [(x+y, u+v) for (x, u), (y, v) in zip(row, row[1:])]
        else:
            row = [((b-a)*x+a*y, (b-a)*u+a*v) for (x, u), (y, v) in zip(row, row[1:])]
    return left, right[::-1]


def _bound(row, best=0, levels=10):
    # Only tightness, not safety, depends on where subdivision stops.
    ratios = [(x+y-1)//y for x, y in row if y]
    upper = max(ratios)
    best = max(best, ratios[0], ratios[-1])
    if levels == 0 or upper <= best + max(1, best >> 24):
        return max(upper, best)
    left, right = _split(row)
    return _bound(right, _bound(left, best, levels-1), levels-1)


def _expectation_bounds(depth, support, floor, scores):
    """Integer ceilings for unrestricted and clonal conditional expectations."""
    if not 0 < floor < 1 or len(support) < 2 or not all(type(y) is int and y > 0 for y in scores):
        raise ArithmeticError("Invalid evidence table")
    row = [(0, 0)]*(depth+1)
    for a, y in zip(support, scores, strict=True):
        row[a] = (y, 1)
    # Round the split down: a wider clonal domain is conservative.
    pivot = Fraction(int(floor*10**9), 10**9)
    if not pivot:
        raise ArithmeticError("Clonal floor too small to certify")
    left, right = _split(row, *pivot.as_integer_ratio())
    clonal = _bound(right)
    return _bound(left, clonal), clonal


def _integer_table(depth, support, floor, ratio):
    if not np.isfinite(ratio).all() or np.any(ratio < 0):
        raise ArithmeticError("Nonfinite likelihood ratio")
    scores = tuple(max(1, round(float(y)*(1 << 38))) for y in ratio)
    return scores, *_expectation_bounds(depth, support, floor, scores)


@lru_cache(256)
def _loss_scores(depth, support, floor, target):
    law = smf._law(depth, np.asarray(support), float(floor))
    fit = smf._shape(law, law(1.), target, minimum=.60)
    if fit is None:
        raise ArithmeticError("One-copy contrast failed")
    return _integer_table(depth, support, floor, np.exp(fit[0]))


@lru_cache(512)
def _mixture_scores(depth, support, floor, upper, low):
    """Fit Q to a fixed working distribution, never the observed histogram."""
    alt = np.asarray(support)
    p0 = float(floor)
    law = smf._law(depth, alt, p0)
    clonal = np.exp(law(1.))
    target = .01*clonal + (upper-.01)*np.exp(law(.94)) + (1-upper)*np.exp(law(low))

    def objective(params):
        x, v, w = params
        f, g = np.exp(law(v)), np.exp(law(w))
        q = .05*clonal + x*f + (.95-x)*g
        ratio = target/q
        dv = x*f*(alt-f@alt)/(v*(1-p0*v))
        dw = (.95-x)*g*(alt-g@alt)/(w*(1-p0*w))
        return -target @ np.log(q), -np.array([f-g, dv, dw]) @ ratio

    fits = [minimize(objective, (x, v, low), jac=True, method="L-BFGS-B",
                     bounds=((0., .95), (.001, 1.), (.001, 1.)),
                     options={"ftol": 1e-14, "gtol": 1e-10, "maxls": 60})
            for x, v in ((upper-.01, .94), (.01, .75))]
    fit = min((z for z in fits if z.success and np.isfinite(z.fun)),
              key=lambda z: z.fun, default=None)
    if fit is None:
        raise ArithmeticError("Working mixture did not converge")
    x, v, w = fit.x
    q = .05*clonal + x*np.exp(law(v)) + (.95-x)*np.exp(law(w))
    return _integer_table(depth, support, floor, target/q)


def _worst_case_product(blocks, m):
    """Maximize the denominator over all placements of m required clonal IDs."""
    result = 1
    for count, b, c in sorted(blocks, key=lambda row: Fraction(row[2], row[1]), reverse=True):
        if not 0 < c <= b or count < 0 or m < 0:
            raise ArithmeticError("Invalid clonal allocation")
        take = min(m, count)
        result *= c**take * b**(count-take)
        m -= take
    if m:
        raise ArithmeticError("Infeasible clonal allocation")
    return result


def _coverage_gate(data, design, base, delta):
    """Charge the actual baseline curves, never a shallow or third-curve gain."""
    alpha = smf._exact(design.alpha)-smf._exact(design.nuisance_alpha)
    n, total = base["usable_n"], base["retained_n"]
    t = 19*total//20
    if not 0 < delta < alpha or not n or not t:
        return None
    purity = data.purity[0, 0]
    usable = data.informative & data.measured & (data.major_cn == 1) & (data.minor_cn == 1)
    groups, bands = [], []
    for d, count in Counter(map(int, data.total_counts[usable])).items():
        if d > smf._MAX_DEPTH:
            continue
        keep = smf._support(d, purity, design.min_alt)
        table = smf._tables(d, purity, design, keep=keep)
        if table is not None:
            scores, b, c = table
            groups.append((scores, (count,), b, c))
            bands.append(smf._bands(scores, keep, b, float(design.purity_lower)/2))
    if sum(g[1][0] for g in groups) != n:
        raise ArithmeticError("Baseline design mismatch")
    h = _gate(groups, bands, n, total, smf._J*(1-delta/alpha))
    return h if h <= t else None


def _product_test(data, design, delta, hidden, loss):
    bounds = _dose_bounds(smf._exact(design.purity_lower), hidden)
    hist = defaultdict(Counter)
    retained = data.informative[:, 0]
    for i in np.flatnonzero(retained & data.measured[:, 0] & (data.major_cn[:, 0] == 1)):
        depth, minor = int(data.total_counts[i, 0]), int(data.minor_cn[i, 0])
        if 50 <= depth <= 150 and minor in bounds:
            hist[depth, minor][int(data.alt_counts[i, 0])] += 1
    groups = []
    for (d, minor), counts in sorted(hist.items()):
        a = _retained_support(d, data.purity[0, 0], design.min_alt, 1, minor)
        if not set(counts).issubset(a):
            raise ArithmeticError("Observation outside retained support")
        if len(a) > 1:
            groups.append((d, a, bounds[minor], counts))
    n = sum(sum(counts.values()) for _, _, _, counts in groups)
    m = n - 19*int(retained.sum())//20
    if m <= 0:
        return dict(passed=False, usable_n=n, reason="Insufficient usable loci")
    library = ((.94,), (.96,)) if loss else ((.05, .25), (.05, .45), (.07, .25), (.07, .45))
    table = _loss_scores if loss else _mixture_scores
    passed = []
    for shape in library:
        numerator, blocks = 1, []
        for d, a, floor, counts in groups:
            scores, b, c = table(d, a, floor, *shape)
            numerator *= prod(y**counts[k] for k, y in zip(a, scores, strict=True) if counts[k])
            blocks.append((sum(counts.values()), b, c))
        denominator = _worst_case_product(blocks, m)
        passed.append(numerator*delta.numerator >= denominator*len(library)*delta.denominator)
    return dict(passed=any(passed), contrasts=tuple(passed), usable_n=n, required_clonal=m, reason=None)


def assess_biology(data, design, *, mode, focal=None, hidden_diploid_upper=None,
                   loss_independent=False, companion=None, order=None):
    """Compare ONE prespecified test with ordinary A-only assessment.

    No automatic promotion, pooling across tests, or use of imputed reads.
    'loss' requires independent binomial sampling also for deletion sites,
    with a simultaneous external upper bound on the hidden diploid fraction.
    'order' requires OrderDesign and either a companion region name (raw
    counts) or a mapping of genuine comparable IDs to measured (ALT, depth).
    Include simultaneous quantified assumption risk in nuisance_alpha.
    Unverified assumptions permit synthetic sensitivity scenarios only.
    """
    if mode not in ("mixture", "loss", "order"):
        raise ValueError("Prespecify one of mixture, loss or order")
    if mode != "order" and (companion is not None or order is not None):
        raise ValueError("Companion information is only for the order test")
    if mode != "loss" and (loss_independent or hidden_diploid_upper is not None):
        raise ValueError("Deletion assumptions are only for the loss test")
    view = _focal_view(data, focal)
    base = smf.assess_smf(view, design)
    lower = base["lower_count"]
    assumptions = dict(focal=view.region_ids[0], incremental_budget=float(_DELTA))
    result = dict(mode=mode, baseline=base, candidate_lower_count=lower, assumptions=assumptions,
                  promoted=False, gate=None, diagnostic=None, reason=None)
    if lower is None and base["reason"] != "No usable measured diploid design":
        return dict(result, reason=base["reason"])
    delta = _DELTA-smf._exact(design.nuisance_alpha)
    if delta <= 0 or smf._exact(design.alpha) <= _DELTA:
        return dict(result, reason="Insufficient incremental or total risk budget")
    result["read_risk"] = float(delta)
    try:
        with np.errstate(under="ignore", invalid="raise", over="raise", divide="raise"):
            if mode == "order":
                from ._smf_order import OrderDesign, _order_test, _raw_companion
                if not isinstance(order, OrderDesign) or companion is None:
                    raise ValueError("Require a prespecified OrderDesign and companion")
                assumptions.update(companion=companion if isinstance(companion, str) else "external counts",
                                   lossless_independent=order.lossless_independent, exceptions=order.exceptions,
                                   tau=float(order.tau), cutoffs=dict(order.cutoffs), min_alt=order.min_alt,
                                   purity=order.purity)
                if isinstance(companion, str):
                    if companion == view.region_ids[0] or order.min_alt is not None:
                        raise ValueError("Specify a distinct raw companion region")
                    i, j = data.region_ids.index(focal), data.region_ids.index(companion)
                    # Known noncomparable sites must fit within the exception
                    # budget, even though they cannot serve as witnesses.
                    retained = data.measured[:, i] & ~data.empirical_cp_failed[:, i]
                    diploid = (data.major_cn[:, j] == 1) & (data.minor_cn[:, j] == 1)
                    if np.count_nonzero(retained & ~diploid) > order.exceptions:
                        return dict(result, reason="Noncomparable companion CN exceeds exception budget")
                    companion = _raw_companion(data, companion)
                test = _order_test(view, design, companion, order, delta)
            else:
                if mode == "loss" and (loss_independent is not True or hidden_diploid_upper is None):
                    return dict(result, reason="Require independent loss reads and a certified CN bound")
                test = _product_test(view, design, delta, hidden_diploid_upper, mode == "loss")
                if mode == "loss":
                    assumptions.update(hidden_diploid_upper=float(hidden_diploid_upper), loss_independent=True)
            result["diagnostic"] = test
            if test["reason"]:
                return dict(result, reason=test["reason"])
            if lower is None:
                return dict(result, reason="Standalone diagnostic only: no baseline evidence")
            gate = _coverage_gate(view, design, base, delta)
    except ArithmeticError as error:
        return dict(result, reason=f"Uncertified arithmetic: {error}")
    result["gate"] = gate
    if gate is None or lower < gate:
        return dict(result, reason="Baseline coverage gate not reached")
    threshold = 19*base["retained_n"]//20
    if test["passed"] and lower <= threshold:
        result.update(promoted=True, candidate_lower_count=threshold+1)
    return result
