"""Private two-region order experiment. Never infer ancestry from input or fits."""
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import MAX_EMAX, MIN_EMIN, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
from functools import lru_cache
from itertools import accumulate
from math import comb
from numbers import Integral
from types import MappingProxyType

import numpy as np

from .smf import _exact, _lower, _support


@dataclass(frozen=True, slots=True)
class OrderDesign:
    """Prespecify one A/B pair, a B probability threshold and B ALT cutoffs per depth.

    lossless_independent affirms single origin without loss or recurrence except
    for up to 'exceptions' IDs fixed independently of reads; comparable diploid
    unit doses, common B scale, fixed depths, independent binomial B counts and
    independence of all B information from good focal reads, given truth/design.
    min_alt=None means *raw* B at A-defined loci. Otherwise B follows its own
    minimum ALT and CP selection at the original B purity.
    """
    tau: float
    cutoffs: Mapping[int, tuple[int, int]]
    exceptions: int
    lossless_independent: bool
    min_alt: int | None = None
    purity: float | None = None

    def __post_init__(self):
        if not 0 < self.tau < 1 or type(self.exceptions) is not int or self.exceptions < 0:
            raise ValueError("Require 0 < tau < 1 and a nonnegative integer exception count")
        if (self.min_alt is None) != (self.purity is None) or self.min_alt is not None and (
                type(self.min_alt) is not int or self.min_alt < 0 or not 0 < self.purity <= 1):
            raise ValueError("Provide both minimum ALT and purity only for conditional B")
        if type(self.lossless_independent) is not bool:
            raise TypeError("Require a boolean inheritance attestation")
        cuts = {}
        for d, (a, b) in self.cutoffs.items():
            if not all(type(i) is int for i in (d, a, b)) or not (50 <= d <= 150 and 0 < a < b <= d):
                raise ValueError("Expected 50–150× depth and integer cutoffs 0 < a < b <= depth")
            cuts[d] = a, b
        if not cuts:
            raise ValueError("Specify companion depth cutoffs")
        object.__setattr__(self, "cutoffs", MappingProxyType(cuts))


def _raw_companion(data, region):
    """Raw measured diploid B reads only; joint CP exclusions do not select them."""
    j = data.region_ids.index(region)
    eligible = data.measured[:, j] & (data.major_cn[:, j] == 1) & (data.minor_cn[:, j] == 1)
    return {data.mutation_ids[i]: (int(data.alt_counts[i, j]), int(data.total_counts[i, j]))
            for i in np.flatnonzero(eligible)}


def _mass(d, support, p):
    a, b = p.numerator, p.denominator
    return [comb(d, k)*a**k*(b-a)**(d-k) if ok else 0 for k, ok in enumerate(support)]


def _flag_companion(ids, companion, order):
    """Unknown B counts count against the screen and cannot supply a witness."""
    bounds, supports = {}, {}
    for d, (a, b) in order.cutoffs.items():
        support = ([True]*(d+1) if order.min_alt is None
                   else _support(d, order.purity, order.min_alt))
        if sum(support) < 2:
            raise ValueError("Degenerate B support")
        supports[d] = support
        weights = _mass(d, support, _exact(order.tau))
        bounds[d] = tuple(Fraction(sum(weights[c:]), sum(weights)) for c in (a, b))
    # Unknown missingness can depend on the B counts. Do not recalibrate on
    # the selected rows: bound both tails against the full prespecified design.
    unknown = min(x for x, _ in bounds.values()), max(y for _, y in bounds.values())
    hits, flags, counts = 0, [], Counter()
    for i, name in enumerate(ids):
        row = companion.get(name)
        if row is None:
            counts[unknown] += 1
            hits += 1
            continue
        alt, d = row
        if (not all(isinstance(v, Integral) and not isinstance(v, bool) for v in row)
                or d not in bounds or not 0 <= alt <= d or not supports[d][alt]):
            raise ValueError("Unplanned B depth or count outside companion support")
        counts[bounds[d]] += 1
        a, b = order.cutoffs[d]
        hits += int(alt >= a)
        if alt >= b:
            flags.append(i)
    return hits, flags, tuple(sorted(counts.items()))


@lru_cache(maxsize=32)
def _order_limits(counts, risk):
    """Upper bounds on Poisson-binomial tails. Smallest hit probabilities
    first protect every possible allocation of M-r B-high IDs.
    """
    n = sum(c for _, c in counts)
    m = n-19*n//20
    limit = np.nextafter(float(risk), 0.)

    def tails(left, size):
        # f[k+1] = P(X <= k) on the left or P(X > k) on the right.
        f = np.full(size+1, float(left))
        f[0] = 1.-left
        steps = 0
        for probs, count in counts:
            p = probs[0 if left else 1]
            a, b = np.nextafter([float(p), float(1-p)], np.inf)
            for _ in range(count):
                f[1:] = np.nextafter(np.nextafter(a*f[:-1], np.inf) +
                                     np.nextafter(b*f[1:], np.inf), np.inf)
                if left:
                    yield int(np.searchsorted(f[1:], limit, side="right"))-1
                    steps += 1
                    if steps == m:
                        return
        if not left:
            yield int(np.searchsorted(-f[1:], -limit))

    with np.errstate(under="ignore", invalid="raise", over="raise"):
        y = tuple(tails(True, m))[::-1]
        size = 16
        while (k := next(tails(False, size))) == size and size < m:
            size *= 2
    # No valid witnesses if k >= m: |H| <= Y <= y < m.
    return y, k if k < size else n


def _test_forced_subset(rows, supports, p, risk):
    """Build conservative tests for any s forced clonals among B witnesses."""
    if len(supports) == 1:
        d, = supports
        g = Fraction(sum(_mass(d, supports[d], p)), p.denominator**d)
        sums = tuple(accumulate(sorted((a for a, _ in rows), reverse=True), initial=0))

        def reject(s):
            # Largest s ALT sum: the subset most favorable to the null.
            with localcontext() as ctx:
                ctx.prec, ctx.Emin, ctx.Emax = 42, MIN_EMIN, MAX_EMAX
                ctx.rounding = ROUND_FLOOR
                bound = _lower(risk)*_lower(g)**s
                ctx.rounding = ROUND_CEILING
                odds = _lower(p/(1-p))
                term = tail = _lower(1-p)**(s*d)
                for j in range(sums[s]):
                    term = term*(s*d-j)*odds/(j+1)
                    tail += term
                    if tail > bound:
                        return False
                return tail <= bound
        return reject

    scores = {}
    for d, support in supports.items():
        m, q = (_mass(d, support, prob) for prob in (p, p*Fraction(19, 20)))
        z = Fraction(sum(m), sum(q))
        for a, w in enumerate(m):
            if w:
                scores[a, d] = z*Fraction(q[a], w)
    # Each decreasing conditional LR has clonal expectation <= 1.
    # Lower-bound the product of any s such factors by the s smallest.
    with localcontext() as ctx:
        ctx.prec, ctx.rounding, ctx.Emin, ctx.Emax = 42, ROUND_FLOOR, MIN_EMIN, MAX_EMAX
        product = _lower(risk)
        passed = [False]
        for factor in sorted(scores[row] for row in rows):
            product *= _lower(factor)
            passed.append(product >= 1)
    return passed.__getitem__


def _order_test(data, design, companion, order, delta):
    """A-only TumorData; B maps ID to measured diploid (ALT, depth) or None."""
    if not isinstance(companion, Mapping):
        raise TypeError("Companion must map unique mutation IDs to measured read counts")
    if not order.lossless_independent or not design.independent_binomial:
        return dict(passed=False, reason="Require explicit independent lossless order assumptions")
    if len(data.region_ids) != 1 or not 0 < delta < 1:
        raise ValueError("Expected focal-only input and 0 < delta < 1")
    delta = _exact(delta)
    idx = np.flatnonzero(data.informative[:, 0])
    focal = data.measured[:, 0] & (data.major_cn[:, 0] == 1) & (data.minor_cn[:, 0] == 1)
    if not len(idx) or not focal[idx].all() or not ((50 <= data.total_counts[idx, 0]) &
                                                   (data.total_counts[idx, 0] <= 150)).all():
        return dict(passed=False, reason="Require every retained focal site measured diploid at 50–150×")
    depths = data.total_counts[idx, 0].astype(int)
    supports = {int(d): _support(int(d), data.purity[0, 0], design.min_alt) for d in set(depths)}
    if np.any(data.alt_counts[idx, 0] < design.min_alt) or any(s.sum() < 2 for s in supports.values()):
        return dict(passed=False, reason="Invalid or degenerate focal support")
    hits, flags, counts = _flag_companion((data.mutation_ids[i] for i in idx), companion, order)
    y, k = _order_limits(counts, 3*delta/10)
    r = order.exceptions
    result = dict(passed=False, Y=hits, y_limit=y[r] if r < len(y) else -1, k=k, flags=len(flags),
                  s=len(flags)-k-r, max_exceptions=None, reason="Insufficient companion evidence")
    if hits > y[0] or len(flags) <= k:
        return result
    rows = [(int(data.alt_counts[idx[j], 0]), int(depths[j])) for j in flags]
    reject = _test_forced_subset(rows, supports, _exact(design.purity_lower)/2, 4*delta/10)
    # The diagnostic sweep never chooses the exception count for the decision.
    candidates = [j for j in range(min(len(y), len(flags)-k)) if hits <= y[j]]
    if r in candidates:
        result.update(passed=reject(result["s"]), reason=None)
    result["max_exceptions"] = next((j for j in reversed(candidates) if reject(len(flags)-k-j)), None)
    return result
