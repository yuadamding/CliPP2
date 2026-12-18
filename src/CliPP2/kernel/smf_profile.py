"""Evidence for extreme retained-mixture mass, separate from BIC and MAP.

All likelihoods use the original retained rows and fixed doses. The working
profile is not a confidence interval. No calibration has been approved.
"""
import math

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, xlog1py, xlogy

from .clonal_mixture import (
    MixtureConvergenceError, clonal_slope, constrained_weights, full_centers, mixture_duplicates,
    order_score, refine_profile,
)
from .clonal_search import _pilot_centers, _record_point, _tolerance
from .smf_bounds import evidence_bounds

_TARGET = .05
_BASIC = (.05, .10, .20, .30, 1.)
_EXTRA = (.001, .005, .01, .025, .075, .15, .25, .3228, .4, .5, .6, .75, .9, .975)
_NUMERICAL = (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError)


class ProfileChallenger(Exception):
    """Only a feasible physical contradiction at its positive order may request recovery."""

    def __init__(self, point):
        self.point = point
        super().__init__("A feasible profile point beats the selected BIC")


def _replay(model, centers, weights):
    """CPU float64 evaluation, including zero-mass faces, independent of device."""
    full = full_centers(centers)
    if (not np.isfinite(full).all() or np.any((full < 0) | (full > 1))
            or not np.isfinite(weights).all() or np.any(weights < 0)
            or abs(weights.sum()-1.) > 1e-12):
        raise MixtureConvergenceError("Invalid diagnostic parameters")
    def emission(c):
        p = np.minimum(1., model.scaling*c)
        return (model.constants+xlogy(model.alt, p)+xlog1py(model.ref, -p)).sum(axis=1)
    columns = np.column_stack([emission(c) for c in full])
    with np.errstate(divide="ignore"):
        joint = columns + np.log(weights)
    rows = logsumexp(joint, axis=1)
    if not np.isfinite(rows).all():
        raise MixtureConvergenceError("Impossible active support")
    return float(rows.sum()), columns, np.exp(joint-rows[:, None])


def _mass(weights, q):
    free = weights[1:]
    v = free/free.sum() if free.sum() else np.full_like(free, 1./len(free))
    return np.r_[q, (1.-q)*v]


def _donors(free, weights, q):
    """Transfer mass without changing the mean; never clip an invalid donor."""
    delta = q-weights[0]
    j = np.linalg.norm(1.-free, axis=1).argmin()
    for i in dict.fromkeys((int(weights[1:].argmax()), int(j))):
        remaining = weights[i+1]-delta
        if remaining <= 0:
            continue
        center = (weights[i+1]*free[i]-delta)/remaining
        if np.all((center >= 0.) & (center <= 1.)):
            f, w = free.copy(), weights.copy()
            f[i], w[0], w[i+1] = center, q, remaining
            yield f"mean_preserving_{i+1}", f, w


class _ScalarScan:
    """Independent K=2, R=1 check. Group only exactly identical observations."""

    def __init__(self, model):
        rows, self.count = np.unique(
            np.column_stack((model.alt, model.ref, model.scaling)), axis=0, return_counts=True)
        self.alt, self.ref, self.scale = rows.T
        self.clonal = self.column(1.)
        self.evaluations = 0
        self.grid = np.linspace(0., 1., 101)

    def column(self, c):
        p = np.minimum(1., self.scale*c)
        return xlogy(self.alt, p)+xlog1py(self.ref, -p)

    def peaks(self, q):
        if not 0. < q < 1.:
            return
        base = math.log(q)+self.clonal

        def value(c):
            self.evaluations += 1
            return -float(self.count @ np.logaddexp(base, math.log1p(-q)+self.column(c)))

        y = [value(c) for c in self.grid]
        candidates = [0., 1.]
        for j, v in enumerate(y):
            if (j and v > y[j-1]) or (j+1 < len(y) and v > y[j+1]):
                continue
            if j and j+1 < len(y) and v == y[j-1] == y[j+1]:
                continue
            lo, hi = self.grid[max(0, j-1)], self.grid[min(j+1, len(y)-1)]
            opt = minimize_scalar(value, bounds=(lo, hi), method="bounded", options={"xatol": 1e-13})
            if not opt.success:
                raise MixtureConvergenceError("Scalar profile bracket did not converge")
            candidates.append(opt.x if opt.fun <= v else self.grid[j])
        for c in sorted(set(candidates), key=value):
            if np.isfinite(value(c)):
                yield "scalar_peak", np.array([[c]]), np.array([q, 1.-q])


class _Point:
    """Track the best feasible value even when a later optimizer step fails."""

    def __init__(self, model, fit, fixed_q):
        self.model, self.fit, self.q = model, fit, fixed_q
        self.floor = max(1./model.n, _TARGET) if fixed_q is None else None
        self.best = self.qualified = None
        self.challenger = None
        self.attempts = self.evaluations = 0
        self.failures = []
        self.seen = set()

    def observe(self, free, weights, columns, ll):
        self.evaluations += 1
        if (not math.isfinite(ll) or (weights[0] < self.floor if self.q is None
                                       else weights[0] != self.q)):
            raise MixtureConvergenceError("Infeasible profile iterate")
        if self.best is None or ll > self.best[0]:
            self.best = ll, free.copy(), weights.copy(), self.name
        # The profile maximizes likelihood, but a lower-order witness can
        # contradict selection even with a worse likelihood. Never change the
        # optimizer's support: zero-weight components may still re-enter.
        if weights[0] < 1./self.model.n:
            return
        k = int(np.count_nonzero(weights))
        score = order_score(self.model, k, ll, weights[0]).bic
        if self.fit.score.bic-score <= _tolerance(score, self.fit.score.bic):
            return
        point = _admissible_challenger(self.model, self.fit, free, weights, self.name)
        if point and (self.challenger is None or point["score"] < self.challenger["score"]):
            self.challenger = point

    def start(self, name, free, weights):
        if self.q is None:
            weights = constrained_weights(weights, self.floor)
        elif weights[0] != self.q:
            weights = _mass(weights, self.q)
        key = free.tobytes(), weights.tobytes()
        if key in self.seen:
            return
        self.seen.add(key)
        self.name = name
        self.attempts += 1
        audit = {}
        try:
            try:
                ll, columns, _ = _replay(self.model, free, weights)
            except MixtureConvergenceError:
                # Let the full weight solve revive zero-mass terms first.
                pass
            else:
                self.observe(free, weights, columns, ll)
            state = refine_profile(self.model, free, weights, fixed_q=self.q,
                                   floor=self.floor, diagnostics=audit, observe=self.observe)
            if self.qualified is None or state.log_likelihood > self.qualified[0]:
                self.qualified = (state.log_likelihood, state.centers.copy(), state.weights.copy(), name, audit)
        except _NUMERICAL as exc:
            self.failures.append(dict(start=name, reason=str(exc)))

    def solve(self, seeds):
        for start in seeds:
            self.start(*start)
        # Drop zero masses and combine redundant free components
        # only AFTER the full weight solve has allowed zero terms to re-enter.
        while self.qualified is not None:
            _, free, weights, _, _ = self.qualified
            ll, cols, post = _replay(self.model, free, weights)
            mass = weights.copy()
            for i, j in mixture_duplicates(self.model, full_centers(free), weights, cols, ll, post):
                if i and mass[i] > 0.:
                    mass[i] += mass[j]
                    mass[j] = 0.
            live = mass[1:] > 0.
            if not live.any() or live.sum() == len(free):
                break
            old = self.qualified
            self.start("reduced_support", free[live], np.r_[weights[0], mass[1:][live]])
            if self.qualified is old:
                break

    def record(self):
        if self.challenger is not None:
            raise ProfileChallenger(self.challenger)
        info = dict(attempts=self.attempts, failures=self.failures, evaluations=self.evaluations)
        if self.best is None:
            return dict(info, q=self.q, status="failed", reason="no_feasible_point", log_likelihood=None)
        best = self.best
        residuals = {}
        info["best_feasible_ll"] = best[0]
        if self.qualified is not None and self.qualified[0] >= best[0]-1e-9:
            audit = self.qualified[-1]
            residuals = {k: audit.get(k) for k in ("center_residual", "weight_gap", "active_gap")}
            # Prefer the qualified state on a numerical tie.
            best = self.qualified[:4]
        return _record(self.model, self.fit, *best, **info, **residuals)


def _admissible_challenger(model, fit, free, weights, name):
    if weights[0] < 1./model.n:
        return None
    # Remove only exact zeros. Recheck distinctness and occupied support on
    # the surviving columns, never borrowing a representative from a dead one.
    live = weights != 0.
    free, weights = free[live[1:]], weights[live]
    if len(weights) > min(fit.score.k, model.n):
        return None
    ll, cols, post = _replay(model, free, weights)
    pairs = mixture_duplicates(model, full_centers(free), weights, cols, ll, post)
    if next(pairs, None) is not None:
        return None
    row = dict(k=len(weights), floor=1./model.n)
    _record_point(model, row, dict(start=name), free, weights, cols, ll)
    point = row.get("best_feasible")
    if point and fit.score.bic-point["score"] > _tolerance(point["score"], fit.score.bic):
        return point
    return None


def _record(model, fit, ll, free, weights, name, **info):
    replay, columns, post = _replay(model, free, weights)
    if abs(replay-ll) > 1e-8+2e-12*abs(ll):
        raise MixtureConvergenceError("CPU profile replay mismatch")
    q = float(weights[0])
    support = (post.T @ model.observed) > 0.
    full = full_centers(free)
    active = weights > 0.
    ambiguous = False
    for i, j in mixture_duplicates(model, full, weights, columns, replay, post):
        if i == 0 and active[j]:
            ambiguous = True
        if active[i]:
            active[j] = False
    effective = int(active.sum())
    loss = fit.score.log_likelihood-replay
    mean = weights @ full
    expected = post.sum(axis=0)
    with np.errstate(divide="ignore"):
        rows = logsumexp(columns + np.log(weights), axis=1)
    derivative = clonal_slope(q, columns[:, 0], rows)
    reason = None if derivative is not None else ("no_free_mass" if q == 1. else "nonfinite_derivative")
    return dict(info, q=q, status="converged" if "center_residual" in info else "feasible_only",
                log_likelihood=replay, loss=loss, start=name, effective_k=effective,
                ambiguous_clonal_mass=ambiguous, weights=weights.tolist(), centers=full.tolist(),
                expected_counts=expected.tolist(), supported=support.tolist(),
                mean_ccf=mean.tolist(), mean_ccf_change=(mean-fit.weights@full_centers(fit.free_centers)).tolist(),
                smf_weight=1.-q, smf_posterior=float(post[:, 1:].sum(axis=1).mean()),
                q_derivative=derivative, derivative_reason=reason)


def _seed(record):
    return np.array(record["centers"][1:]), np.array(record["weights"])


def _starts(model, fit, q, scan):
    free, weights = fit.free_centers, fit.weights
    yield "selected", free, _mass(weights, q) if weights[0] != q else weights
    if scan is not None:
        yield from scan.peaks(q)
    yield from _donors(free, weights, q)
    independent = _pilot_centers(model, len(weights)).copy()
    independent[0] = model.pooled_pilots
    yield "pooled_split", independent, _mass(np.ones_like(weights), q)
    if len(weights) > 2:
        yield "pooled_limit", model.pooled_pilots[None], np.array([q, 1.-q])


def _profile(model, fit, research):
    qhat, b = fit.score.clonal_weight, 1./model.n
    threshold = max(_TARGET, b)
    scan = _ScalarScan(model) if model.r == 1 and fit.score.k == 2 else None
    jobs, solved = {}, {}

    def solve(q):
        job = jobs.setdefault(q, _Point(model, fit, q))
        if q == 1. and not np.isfinite(model.log_clonal).all():
            solved[q] = dict(q=q, log_likelihood=None, status="impossible", reason="clonal_endpoint_impossible")
            return
        if not job.attempts:
            job.solve(_starts(model, fit, q, scan) if q < 1. else
                      [("all_clonal", fit.free_centers, _mass(fit.weights, q))])
        solved[q] = job.record()

    def sweep(keys):
        for direction in (sorted(keys), sorted(keys, reverse=True)):
            prev = None
            for q in direction:
                if prev is not None and q < 1.:
                    job = jobs[q]
                    free, w = _seed(prev)
                    job.solve([("adjacent", free, _mass(w, q))])
                    solved[q] = job.record()
                if q < 1. and solved[q]["log_likelihood"] is not None:
                    prev = solved[q]

    grid = {q for q in (*_BASIC, *(_EXTRA if research else ()), b, qhat) if q >= b}
    for q in sorted(grid | {0.}):
        solve(q)
    sweep(grid | {0.})
    # Midpoints near changes in support, local peaks or a sensitivity-level
    # crossing. These are sampled likelihood sets, not confidence intervals.
    level = 4.
    for _ in range(3 if research else 1):
        keys = sorted(grid)
        additions = set()
        for j, (x, y) in enumerate(zip(keys, keys[1:])):
            left, right = solved[x], solved[y]
            if y-x < 1e-4 or not all("loss" in r for r in (left, right)):
                continue
            if (left["effective_k"] != right["effective_k"]
                    or (2*left["loss"]-level)*(2*right["loss"]-level) < 0):
                additions.add((x+y)/2)
            if j and "loss" in solved[keys[j-1]] and left["loss"] < min(
                    right["loss"], solved[keys[j-1]]["loss"]):
                additions.update(((x+y)/2, (keys[j-1]+x)/2))
        if not additions:
            break
        for q in sorted(additions):
            solve(q)
        grid.update(additions)
        sweep(grid)

    points = [solved[q] for q in sorted(grid)]
    eligible = [p for p in points if p["q"] >= threshold and "loss" in p]
    if not eligible or "loss" not in solved[qhat] or solved[qhat]["loss"] > 1e-7:
        raise MixtureConvergenceError("Profile did not preserve the incumbent or a feasible null")
    null = _Point(model, fit, None)
    null.solve((f"q={p['q']}", *_seed(p)) for p in sorted(eligible, key=lambda p: p["loss"]))
    best = null.record()
    if "loss" not in best or best["loss"] > min(p["loss"] for p in eligible)+1e-7:
        raise MixtureConvergenceError("Constrained optimization lost a feasible null")
    evidence = evidence_bounds(model, fit.score.log_likelihood, np.array(best["centers"]),
                               np.array(best["weights"]))
    zero = solved[0.]
    unresolved = [p["q"] for p in [zero, *points, best] if p["status"] in ("failed", "feasible_only")]
    tolerance = _tolerance(fit.score.bic, fit.score.bic)
    negative = any(2.*p.get("loss", 0.) < -tolerance for p in (*points, best))
    contrast = 0. if qhat >= threshold else max(0., 2.*best["loss"])
    diagnostic = dict(points=points, best_null=best, null_floor=threshold, zero_face=zero,
                      zero_face_gap=zero.get("loss"), bounds=evidence,
                      d_selected=None if negative or unresolved else contrast,
                      sensitivity_level=level, sensitivity_grid_sets=_sets(points, level),
                      unresolved_weights=unresolved, negative_gap=negative,
                      evaluations=sum(p.evaluations for p in (*jobs.values(), null)) +
                      (scan.evaluations if scan else 0))
    return diagnostic


def _sets(points, level):
    groups, group = [], []
    for p in points:
        if p["status"] == "converged" and 2*p["loss"] <= level:
            if not group:
                groups.append(group)
            group.append(p["q"])
        else:
            group = []
    return groups


def profile_smf(model, selected, mode="high", *, research=False, retrospective=False):
    """Audit a selected fit while its prepared model is live. Never decode a profile."""
    fit, search = selected.mixture, selected.diagnostics
    if mode not in ("off", "high", "all"):
        raise ValueError("Invalid sMF profile mode")
    q, k = fit.score.clonal_weight, fit.score.k
    post = fit.posterior
    expected = post.sum(axis=0)
    posterior = float(post[:, 1:].sum(axis=1).mean())
    mass = float(fit.weights[1:].sum())
    phigh, whigh = posterior > .95, mass > .95
    dominant = int(fit.weights[1:].argmax()) if k > 1 else None
    record = dict(mode=mode, n=model.n, k=k, q_hat=q, floor=search["clonal_floor"],
                  floor_active=search["floor_active"], expected_clonal=float(expected[0]),
                  ordinary_clonal=search["ordinary_clonal_count"], occupied_clonal=int(selected.best.counts[0]),
                  smf_weight=mass, smf_posterior=posterior, calibration_version=None,
                  target="retained_mixture_mass", threshold=.95, bounds=None,
                  dominant_free_center=None if k == 1 else fit.free_centers[dominant].tolist(),
                  mean_ccf=(fit.weights @ full_centers(fit.free_centers)).tolist(),
                  region_ids=model.region_ids, free_support=selected.best.supported.tolist(),
                  sensitivity_flags=[], observation_sensitivity="not_evaluated",
                  status="not_assessed")

    def done(reason, status="not_assessed"):
        return dict(record, status=status, reason=reason)

    if mode == "off":
        return done("disabled")
    if search["selection_status"] not in ("selected", "k1_certified", "k1_compared"):
        return done(search["selection_status"])
    if k == 1:
        return done("selected_all_clonal", "not_high_estimate")
    if mode == "high" and not (phigh or whigh or search["weak_clonal"]):
        return done("below_trigger", "not_high_estimate")
    if search["weak_clonal"]:
        record["sensitivity_flags"].append("weak_clonal")
    if phigh != whigh:
        record["sensitivity_flags"].append("threshold_disagreement")
    try:
        ll, _, _ = _replay(model, fit.free_centers, fit.weights)
        if abs(ll-fit.score.log_likelihood) > 1e-8+abs(ll)*2e-12:
            raise MixtureConvergenceError("Selected likelihood replay mismatch")
        record.update(_profile(model, fit, research))
    except ProfileChallenger as exc:
        if not retrospective:
            raise
        record["challenger"] = exc.point
        return done("requires_selection_replay", "numerically_unresolved")
    except _NUMERICAL as exc:
        record["failure"] = str(exc)
        return done("profile_failure", "numerically_unresolved")
    if record["zero_face_gap"] is not None and record["zero_face_gap"] <= 0.:
        record["sensitivity_flags"].append("zero_face_matches_or_improves")
    if record["best_null"]["ambiguous_clonal_mass"]:
        record["sensitivity_flags"].append("ambiguous_null_mass")
    if model.n <= 20 and (phigh or whigh):
        return done("floor_precludes_target")
    if record["unresolved_weights"] or record["negative_gap"] or record["bounds"]["status"] == "numerically_unresolved":
        return done("incomplete_numerical_evidence", "numerically_unresolved")
    if phigh != whigh:
        return done("threshold_disagreement", "indeterminate")
    if not phigh:
        return done("below_threshold", "not_high_estimate")
    if model.r != 1:
        return done("regional_calibration_unavailable")
    # Release 1: neither a descriptive loss nor a large lower bound is a
    # calibrated positive result. Only an equally good null settles ambiguity.
    if record["d_selected"] == 0.:
        return done("null_matches_selected", "indeterminate")
    if record["bounds"]["upper"] == 0.:
        return done("expanded_null_matches_selected", "indeterminate")
    return done("no_approved_calibration", "uncalibrated")
