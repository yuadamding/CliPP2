"""Joint CCF mixture conditional on fixed mutation–region multiplicities."""
from contextlib import nullcontext, suppress
from dataclasses import dataclass
from functools import partial
import math

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import gammaln, logsumexp, xlog1py, xlogy

from ..config import DEFAULT_DEVICE, validate_device
from ..io.data import TumorData, readonly_array
from .scoring import WeightConvergenceError, fit_mixture_weights

_CCF_EPS = 4. * np.finfo(float).eps
# Two independently bracketed roots can round in opposite directions.
# This only screens pairs for a likelihood test, not for snapping to a bound.
_PAIR_EPS = 8. * np.finfo(float).eps
_BOUNDARY_TOL = 1e-7
_PLATEAU = 1e-10


class MixtureConvergenceError(RuntimeError):
    """A candidate could not be qualified for the fitted criterion."""


class CollapsedOrder(MixtureConvergenceError):
    """The scored mixture no longer has the requested fixed-C order."""


@dataclass(frozen=True, slots=True)
class OrderScore:
    """Likelihood and model-selection statistics for a qualified mixture."""

    k: int
    log_likelihood: float
    df: int
    bic: float
    clonal_weight: float


def order_score(model, k, ll, clonal_weight):
    """Use the same nominal penalty at feasible points and qualified fits."""
    df = (k - 1) * (model.r + 1)
    bic = -2.*ll + df*np.log(model.n)
    if not np.isfinite(bic):
        raise MixtureConvergenceError("Nonfinite mixture BIC")
    return OrderScore(k, float(ll), df, float(bic), float(clonal_weight))


@dataclass(frozen=True, slots=True)
class MixtureFit:
    """Qualified parameters and log masses, independent of the model's lifetime."""

    score: OrderScore
    free_centers: np.ndarray
    weights: np.ndarray
    log_joint: np.ndarray

    def __post_init__(self):
        for field in ("free_centers", "weights", "log_joint"):
            object.__setattr__(self, field, readonly_array(getattr(self, field)))

    @property
    def posterior(self):
        return np.exp(self.log_joint - logsumexp(self.log_joint, axis=1, keepdims=True))

    def public_order(self):
        free = np.argsort(-np.linalg.norm(self.free_centers, axis=1), kind="stable")
        order = np.r_[0, 1 + free]
        return MixtureFit(self.score, self.free_centers[free], self.weights[order], self.log_joint[:, order])


def negligible_change(before, change):
    return (math.isfinite(before) and math.isfinite(change)
            and abs(change) <= 16. * np.finfo(float).eps * (1. + abs(before)))


def full_centers(free):
    return np.vstack((np.ones((1, free.shape[1])), free))


def duplicate_centers(centers, equivalent):
    """Check machine-close pairs only; a missing coordinate cannot establish equality."""
    return next(_duplicates(centers, equivalent), None) is not None


def _duplicates(centers, equivalent):
    for j in range(1, len(centers)):
        near = (np.abs(centers[:j] - centers[j]) <= _PAIR_EPS).all(axis=1)
        for i in np.flatnonzero(near):
            # Either free center can come first. Never replace fixed center 0.
            if np.array_equal(centers[i], centers[j]) or (equivalent(i, j) and (i == 0 or equivalent(j, i))):
                yield i, j


def _fixed_multiplicity_coordinate(alt_mass, slopes, ref_mass):
    """Exact scalar optimum by the bracketed monotone binomial score."""
    if not alt_mass:
        return 0.
    active = ref_mass > 0
    slopes, ref_mass = slopes[active], ref_mass[active]
    if not len(slopes):
        return 1.
    if len(slopes) == 1:
        c = min(1., float((alt_mass / (alt_mass + ref_mass[0])) / slopes[0]))
    else:
        coefficients = slopes * ref_mass

        def score(center):
            denom = 1. - slopes * center
            if np.any(denom <= 0):
                return -np.inf
            return alt_mass - center * float(np.sum(coefficients / denom))

        if score(1.) >= 0:
            return 1.
        c = float(brentq(score, 0., 1., xtol=np.finfo(float).eps / 4.))
    # A true unit optimum can round just inside the box. Check its conditional
    # likelihood, not biological proximity; positive ALT already rules out zero.
    if c >= 1. - _CCF_EPS and np.any(slopes == 1.):
        return min(c, math.nextafter(1., 0.))
    if 1. - _CCF_EPS <= c < 1.:
        ll = alt_mass * math.log(c) + ref_mass @ np.log1p(-slopes * c)
        if negligible_change(ll, ref_mass @ np.log1p(-slopes) - ll):
            return 1.
    return c


class ClonalModel:
    """Prepare shared fixed-dose likelihood slopes, clonal emissions and CCF pilots."""

    def __init__(self, data, *, device=DEFAULT_DEVICE):
        if not isinstance(data, TumorData):
            raise TypeError("ClonalModel requires validated TumorData")
        validate_device(device)
        mask = data.informative
        ids, regions = data.mutation_ids, data.region_ids
        rows = sorted(np.flatnonzero(mask.any(axis=1)), key=ids.__getitem__)
        cols = sorted(range(len(regions)), key=regions.__getitem__)
        if not rows:
            raise ValueError("No informative positive-depth mutation remains after empirical CP filtering")
        ix = np.ix_(rows, cols)
        self.mutation_ids = tuple(ids[i] for i in rows)
        self.region_ids = tuple(regions[j] for j in cols)
        self.observed = readonly_array(mask[ix])
        self.excluded = readonly_array(data.input_excluded[ix])
        self.n, self.r = self.observed.shape
        if not self.observed.any(axis=0).all():
            absent = [r for j, r in enumerate(self.region_ids) if not self.observed[:, j].any()]
            raise ValueError(f"Regions have no informative observations: {absent}")
        self.alt = readonly_array(np.where(self.observed, data.alt_counts[ix], 0.))
        self.depth = readonly_array(np.where(self.observed, data.total_counts[ix], 0.))
        self.ref = readonly_array(self.depth - self.alt)
        self.fixed_multiplicity = readonly_array(data.fixed_multiplicity[ix])
        purity = data.purity[ix]
        denominator = purity*data.total_cn[ix] + 2.*(1.-purity)
        # Imputed zero ALT is fitting evidence at internal dose one, never a
        # public multiplicity call. All other uninformative entries are inert.
        dose = np.where(data.measured[ix], self.fixed_multiplicity, data.count_imputed[ix])
        self.scaling = readonly_array(purity*dose / denominator)
        self.constants = readonly_array(
            gammaln(self.depth + 1.) - gammaln(self.alt + 1.) - gammaln(self.ref + 1.))
        self._slopes = tuple(np.unique(self.scaling[:, r], return_inverse=True) for r in range(self.r))
        self._device = device
        self._cuda_emissions = None
        if device == "cuda":
            from .cuda import CudaEmissions

            self._cuda_emissions = CudaEmissions(self.scaling, self.constants, self.alt, self.ref, self._slopes)
        try:
            self.log_clonal = readonly_array(self.regional_columns(np.ones(self.r)).sum(axis=1))
            pilots = np.full_like(self.alt, np.nan)
            np.divide(self.alt, self.depth * self.scaling, out=pilots, where=self.observed)
            self.pilots = readonly_array(np.clip(pilots, 0., 1.))
            self.pooled_pilots = readonly_array(self.center_mle(np.ones(self.n), np.full(self.r, .5)))
            # Public arrays stay ID-sorted. Break initialization ties by the
            # data, using that stable ID order only for identical evidence.
            keys = np.column_stack((self.pilots, self.observed, data.measured[ix],
                                    self.alt, self.depth, self.scaling))
            self.seed_order = readonly_array(np.lexsort(keys.T[::-1]))
        except BaseException:
            with suppress(Exception):
                self.close()
            raise

    def close(self):
        if self._cuda_emissions is not None:
            emissions, self._cuda_emissions = self._cuda_emissions, None
            emissions.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        with suppress(Exception) if exc_type is not None else nullcontext():
            self.close()

    def center_mle(self, weights, fallback):
        return [self.coordinate_mle(r, weights, fallback[r]) for r in range(self.r)]

    def coordinate_mle(self, region, posterior, fallback):
        slopes, inverse = self._slopes[region]
        alt = float(np.dot(posterior, self.alt[:, region]))
        ref_mass = np.bincount(inverse, weights=posterior*self.ref[:, region], minlength=len(slopes))
        if not alt and not np.any(ref_mass):
            return float(fallback)
        return _fixed_multiplicity_coordinate(alt, slopes, ref_mass)

    def regional_columns(self, center):
        if self._device == "cuda":
            if self._cuda_emissions is None:
                raise RuntimeError("CUDA model is closed.")
            return self._cuda_emissions.regional_columns(center)
        p = np.minimum(1., self.scaling * center)
        return self.constants + xlogy(self.alt, p) + xlog1py(self.ref, -p)

    def log_columns(self, centers):
        columns = [self.log_clonal]
        columns.extend(self.regional_columns(center).sum(axis=1) for center in centers)
        return np.column_stack(columns)

    def log_ratio(self, old, new, rows=slice(None)):
        """Per-mutation change, cancelling binomial constants before rounding."""
        s, a, f = self.scaling[rows], self.alt[rows], self.ref[rows]
        p = np.minimum(1., s * old)
        d = np.minimum(1., s * new) - p
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            alt = np.where((a > 0) & (d != 0), a * np.log1p(d / p), 0.)
            ref = np.where((f > 0) & (d != 0), f * np.log1p(-d / (1. - p)), 0.)
            return (alt + ref).sum(axis=1)


@dataclass
class _Evaluation:
    centers: np.ndarray
    columns: np.ndarray
    weights: np.ndarray
    log_likelihood: float
    rows: np.ndarray
    posterior: np.ndarray
    optimized: bool


def at_floor(weight, floor):
    return bool(weight <= floor + _PAIR_EPS) if floor else bool(weight == 0.)


def constrained_weights(initial, floor=None, *, fixed_q=None):
    """EM weight M-step (also projects an initial vector), preserving free ratios."""
    weights = np.asarray(initial, dtype=float)
    total = weights.sum()
    if (weights.ndim != 1 or not np.isfinite(total)
            or total <= 0. or np.any(weights < 0.)):
        raise ValueError("Invalid clonal bound or initial mixture weights")
    if fixed_q is not None:
        if floor is not None or not 0. <= fixed_q <= 1. or len(weights) < 2:
            raise ValueError("fixed_q must be in [0,1] with free components and no floor")
        free = weights[1:]
        mass = free.sum()
        v = free / mass if mass else np.full(len(free), 1. / len(free))
        return np.r_[fixed_q, (1. - fixed_q) * v]
    if floor is None:
        floor = 0.
    if not 0. <= floor < 1.:
        raise ValueError("Invalid clonal bound")
    weights = weights / total
    if weights[0] < floor:
        weights[0] = floor
        weights[1:] *= (1. - floor) / weights[1:].sum()
    return weights


def weight_profile(columns, initial, floor=None, *, fixed_q=None, diagnostics=None):
    """Optimize physical weights under a clonal lower bound OR an equality."""
    if fixed_q is not None:
        seed = constrained_weights(initial, fixed_q=fixed_q, floor=floor)
        if columns.shape[1] != len(seed):
            raise ValueError("One initial weight is required per column")
        if diagnostics is not None:
            diagnostics.update(weight_gap=0., active_gap=0.)
        if fixed_q == 1.:
            if not np.isfinite(columns[:, 0]).all():
                raise MixtureConvergenceError("Clonal endpoint cannot explain every mutation")
            return seed
        # No residual clonal column: unlike a floor, q cannot grow. Only
        # the simplex sees the transformed columns, never the responsibilities.
        transformed = columns[:, 1:]
        if fixed_q:
            transformed = np.logaddexp(math.log(fixed_q) + columns[:, :1],
                                       math.log1p(-fixed_q) + transformed)
        if not np.isfinite(transformed).any(axis=1).all():
            raise MixtureConvergenceError("Fixed clonal mass leaves a mutation unexplained")
        v = fit_mixture_weights(transformed, seed[1:], diagnostics=diagnostics)
        return np.r_[fixed_q, (1. - fixed_q) * v]
    if not floor:
        return fit_mixture_weights(columns, initial, diagnostics=diagnostics)
    seed = constrained_weights(initial, floor)
    seed[0] -= floor
    seed /= 1. - floor
    transformed = np.logaddexp(math.log(floor) + columns[:, :1], math.log1p(-floor) + columns)
    transformed[:, 0] = columns[:, 0]
    q = fit_mixture_weights(transformed, seed, diagnostics=diagnostics)
    weights = (1. - floor) * q
    weights[0] += floor
    return weights


def _evaluate(model, centers, weights, *, optimize=True, columns=None, floor=None, fixed_q=None,
              observe=None, diagnostics=None):
    if fixed_q is not None and (floor is not None or not 0. <= fixed_q <= 1.):
        raise ValueError("fixed_q must be in [0,1] and cannot be combined with floor")
    if not optimize:
        weights = np.asarray(weights, dtype=float)
    if columns is None:
        columns = model.log_columns(centers)
    if not np.isfinite(columns).any(axis=1).all():
        raise MixtureConvergenceError("Mixture cannot explain every informative mutation")
    if optimize:
        weights = weight_profile(columns, weights, floor, fixed_q=fixed_q, diagnostics=diagnostics)
    elif floor is None and fixed_q is None:  # Unbounded oracles may pass relative masses.
        weights = constrained_weights(weights, 0.)
    elif ((weights[0] != fixed_q if fixed_q is not None else weights[0] < floor)
          or np.any(weights < 0.) or not abs(weights.sum() - 1.) <= 1e-12):
        raise MixtureConvergenceError("Infeasible physical mixture weights")
    with np.errstate(divide="ignore"):
        joint = columns + np.log(weights)
    rows = logsumexp(joint, axis=1)
    if not np.isfinite(rows).all():
        raise MixtureConvergenceError("Active mixture terms leave a mutation unexplained")
    ll = float(rows.sum())
    if observe is not None:
        observe(centers, weights, columns, ll)
    if diagnostics is not None:
        diagnostics.update(last_ll=ll, clonal_weight=float(weights[0]), min_free_weight=float(weights[1:].min()),
                           floor_active=fixed_q is None and at_floor(weights[0], floor), weights_profiled=optimize)
    return _Evaluation(centers, columns, weights, ll, rows, np.exp(joint - rows[:, None]), optimize)


def center_gradient(model, state):
    """Signed raw binomial derivatives, including finite one-sided derivatives at 0/1."""
    grad = np.zeros_like(state.centers)
    alt, ref, a = model.alt, model.ref, model.scaling
    for k, center in enumerate(state.centers):
        weight = state.weights[1+k]
        if not weight:
            continue
        p = np.minimum(1., a*center)
        regional = model.regional_columns(center)
        cavity = np.zeros_like(regional)
        cavity[:, 1:] = np.cumsum(regional[:, :-1], axis=1)
        cavity[:, :-1] += np.cumsum(regional[:, :0:-1], axis=1)[:, ::-1]
        factor = model.constants + cavity + math.log(weight) - state.rows[:, None]
        with np.errstate(divide="ignore"):
            up = factor + np.log(a*alt) + xlogy(np.maximum(0., alt-1.), p) + xlog1py(ref, -p)
            down = factor + np.log(a*ref) + xlogy(alt, p) + xlog1py(np.maximum(0., ref-1.), -p)
        # Saturation is only a safeguarded step/entering-direction signal; an
        # enormous derivative cannot qualify the optimizer as stationary.
        grad[k] = np.sum(np.exp(np.minimum(up, 345.)) - np.exp(np.minimum(down, 345.)), axis=0)
    if not np.isfinite(grad).all():
        raise MixtureConvergenceError("Nonfinite free-center mixture derivative")
    projected = np.where(((state.centers == 0.) & (grad < 0.)) |
                         ((state.centers == 1.) & (grad > 0.)), 0., grad)
    return grad, float(np.max(np.abs(projected), initial=0.) / (1. + model.n))


def _em(model, state):
    centers = []
    for k, center in enumerate(state.centers, 1):
        resp = state.posterior[:, k]
        if state.weights[k] and not resp.any():
            # A common positive scale cancels from the conditional center MLE.
            relative = state.columns[:, k] - state.rows
            if np.isfinite(relative).any():
                resp = np.exp(relative - relative.max())
        centers.append(model.center_mle(resp, center))
    return np.asarray(centers)


def _rescue(model, state, iterations, tolerance, evaluate):
    """Bounded ascent of the actual center likelihood, then a full weight solve."""
    best = state
    shape = state.centers.shape

    def objective(vector):
        nonlocal best
        try:
            trial = evaluate(model, vector.reshape(shape), state.weights, optimize=False)
        except MixtureConvergenceError:
            return np.inf, np.zeros_like(vector)
        if trial.log_likelihood >= best.log_likelihood:
            best = trial
        return -trial.log_likelihood / (1.+model.n), -center_gradient(model, trial)[0].ravel() / (1.+model.n)

    minimize(objective, state.centers.ravel(), jac=True, method="L-BFGS-B",
             bounds=[(0., 1.)]*state.centers.size,
             options={"maxiter": iterations, "ftol": 1e-15, "gtol": tolerance, "maxls": 32})
    return evaluate(model, best.centers, state.weights, columns=best.columns)


def _refine(model, state, maximum, tolerance, *, evaluate=None, floor=None, fixed_q=None, diagnostics=None):
    evaluate = evaluate or partial(_evaluate, floor=floor, fixed_q=fixed_q, diagnostics=diagnostics)
    record = diagnostics if diagnostics is not None else {}
    for iteration in range(maximum + 1):
        gradient, residual = center_gradient(model, state)
        record.update(iterations=iteration, center_residual=residual)
        # A coordinate infinitesimally inside its active face may have an
        # outward derivative while the objective is already rounded to its
        # boundary value. Evaluate that exact face, not a relaxed KKT gate.
        epsilon = _CCF_EPS
        near_lower = (state.centers > 0.) & (state.centers <= epsilon) & (gradient < 0.)
        near_upper = (state.centers < 1.) & (state.centers >= 1.-epsilon) & (gradient > 0.)
        if near_lower.any() or near_upper.any():
            centers = np.where(near_lower, 0., np.where(near_upper, 1., state.centers))
            trial = evaluate(model, centers, state.weights, optimize=state.optimized)
            roundoff = epsilon * (1. + abs(state.log_likelihood))
            if trial.log_likelihood >= state.log_likelihood - roundoff:
                state = trial
                _, residual = center_gradient(model, state)
                record["center_residual"] = residual
        if residual <= tolerance:
            if not state.optimized:
                state = evaluate(model, state.centers, state.weights, columns=state.columns)
                _, residual = center_gradient(model, state)
                record["center_residual"] = residual
            if residual <= tolerance:
                return state
        if iteration == maximum:
            break
        new = None
        if iteration % 8 != 7:
            centers = _em(model, state)
            masses = state.posterior.mean(axis=0)
            if np.any(masses[1:] == 0.):
                # Reprofile on the full emission matrix so lost terms may re-enter.
                new = evaluate(model, centers, state.weights)
            else:
                weights = constrained_weights(masses, floor, fixed_q=fixed_q)
                new = evaluate(model, centers, weights, optimize=False)
            # A rounded likelihood tie can hide an improvement in stationarity.
            if abs(new.log_likelihood - state.log_likelihood) <= _PLATEAU:
                with suppress(WeightConvergenceError, MixtureConvergenceError):
                    trial = evaluate(model, centers, new.weights, columns=new.columns)
                    if state.log_likelihood - trial.log_likelihood <= _PLATEAU:
                        trial_residual = center_gradient(model, trial)[1]
                        if (fixed_q is not None or np.all(trial.weights > 0.)) and trial_residual <= tolerance:
                            record["center_residual"] = trial_residual
                            return trial
                        # Strict boundary checks can still make progress on a
                        # rounded plateau where line search returns the same point.
                        if tolerance <= _BOUNDARY_TOL and trial_residual < residual:
                            state = trial
                            continue
        if new is None or new.log_likelihood <= state.log_likelihood + _PLATEAU:
            new = _rescue(model, state, min(32, maximum-iteration), tolerance, evaluate)
        if new.log_likelihood >= state.log_likelihood:
            state = new
    raise MixtureConvergenceError(f"Free centers failed projected stationarity: residual={residual:.3g}")


def mixture_duplicates(model, centers, weights, columns, ll, posterior):
    """Same likelihood-preserving duplicate test for selection and profile closure."""
    def equivalent(i, j):
        delta = model.log_ratio(centers[j], centers[i])
        if np.all(np.abs(delta) < .5):
            change = np.log1p(posterior[:, j] * np.expm1(delta)).sum()
        else:
            # A boundary component can gain support even when its posterior was zero.
            with np.errstate(divide="ignore"):
                logs = np.log(weights)
            joint = columns + logs
            joint[:, j] = columns[:, i] + logs[j]
            change = logsumexp(joint, axis=1).sum() - ll
        return negligible_change(ll, change)

    return _duplicates(centers, equivalent)


def _check_distinct(model, state):
    pairs = mixture_duplicates(model, full_centers(state.centers), state.weights,
                               state.columns, state.log_likelihood, state.posterior)
    if next(pairs, None) is not None:
        raise CollapsedOrder("Duplicate free or fixed clonal center")


def _boundary_check(model, columns, ll):
    """Compare against a zero-clonal face; a diagnostic only, never an eligible fit."""
    if columns.shape[1] == 2:
        # With one free component the face has an exact pooled binomial MLE.
        rows = model.regional_columns(model.pooled_pilots).sum(axis=1)
        name = "pooled_face_ll"
    else:
        # Hold free centers fixed. This is not the optimum over all K-1 centers.
        columns = columns[:, 1:]
        if not np.isfinite(columns).any(axis=1).all():
            return dict(face_unavailable="Free components cannot explain all mutations")
        try:
            weights = fit_mixture_weights(columns)
        except WeightConvergenceError as exc:
            return dict(face_unavailable=str(exc))
        with np.errstate(divide="ignore"):
            rows = logsumexp(columns + np.log(weights), axis=1)
        name = "fixed_centers_face_ll"
    face = float(rows.sum())
    if not np.isfinite(face):
        return dict(face_unavailable="Nonfinite free-only likelihood")
    return {name: face, "boundary_gap": ll - face}


def boundary_check(model, fit):
    """Signed log-likelihood difference (selected K>1 fit minus free-only face)."""
    return _boundary_check(model, fit.log_joint - np.log(fit.weights), fit.score.log_likelihood)


def canonical_seed(centers, weights):
    """Keep a free component and its initial weight together under permutations."""
    order = np.lexsort((weights[1:], *centers.T[::-1]))
    weights = weights[np.r_[0, 1 + order]]
    return centers[order], weights / weights.sum()


def _start(model, free_centers, initial_weights, floor, fixed_q, audit, observe):
    """Shared constrained seed and numerical optimizer; no model-selection gates."""
    centers = np.asarray(free_centers, dtype=float)
    if (centers.ndim != 2 or not len(centers) or centers.shape[1] != model.r
            or not np.isfinite(centers).all() or np.any((centers < 0.) | (centers > 1.))):
        raise ValueError("Initial free centers must be finite (K-1) by R CCFs in [0, 1]")
    weights = np.asarray(initial_weights, dtype=float)
    if (weights.shape != (1+len(centers),) or not np.isfinite(weights).all() or np.any(weights < 0.)
            or not np.isclose(weights.sum(), 1., atol=1e-12, rtol=0.)):
        raise ValueError("Initial mixture weights must lie on the probability simplex")
    centers, weights = canonical_seed(centers, constrained_weights(weights, floor, fixed_q=fixed_q))
    audit.update(floor=floor, iterations=0)
    evaluate = partial(_evaluate, floor=floor, fixed_q=fixed_q, observe=observe, diagnostics=audit)
    refine = partial(_refine, evaluate=evaluate, floor=floor, fixed_q=fixed_q, diagnostics=audit)
    try:
        seed = evaluate(model, centers, weights)
    except MixtureConvergenceError:
        if fixed_q == 1.:
            raise
        # An infeasible seed is not a restriction on free CCFs.
        seed = evaluate(model, (centers+.5)/2., weights)
    return seed, refine


def _check_direction(state, floor, audit):
    # Scaled directional derivative for increasing pi0. At its lower bound
    # the score may be negative, even though the reserved mass is positive.
    c0 = float(state.weights[0])
    direction = float(state.posterior[:, 0].mean() / c0 - 1.)
    audit["clonal_direction"] = direction
    if (direction if at_floor(c0, floor) else abs(direction)) > 1e-8 + _PAIR_EPS * np.abs(state.rows).max():
        raise MixtureConvergenceError("Clonal weight violates directional stationarity")


def clonal_slope(q, clonal, rows):
    """Partial derivative at fixed conditional proportions, including the zero face."""
    if q < 1.:
        with np.errstate(over="ignore"):
            value = float(np.expm1(clonal-rows).sum()/(1.-q))
        if math.isfinite(value):
            return value
    return None


def refine_profile(model, centers, weights, *, fixed_q=None, floor=None, diagnostics=None, observe=None):
    """Refit all nuisance parameters on the diagnostic closure, not for publication."""
    if (fixed_q is None) == (floor is None):
        raise ValueError("Supply either fixed_q or floor")
    audit = diagnostics if diagnostics is not None else {}
    audit.update(fixed_q=fixed_q, evaluations=0)
    audit.pop("clonal_direction", None)

    def record(*args):
        audit["evaluations"] += 1
        if observe is not None:
            observe(*args)

    seed, refine = _start(model, centers, weights, floor, fixed_q, audit, record)
    state = refine(model, seed, 2000, _BOUNDARY_TOL)
    q = float(state.weights[0])
    if fixed_q is None and q > 0.:
        _check_direction(state, floor, audit)
    # Equality profiles have a free slope in q, not a stationarity gate.
    # At q=1 the normalized free weights (and hence that slope) are undefined.
    audit["q_derivative"] = clonal_slope(q, state.columns[:, 0], state.rows)
    return state


def fit_order(model, free_centers, initial_weights, *, max_iterations=2000,
              gradient_tolerance=1e-5, diagnostics=None, floor=None, observe=None):
    """Fit and qualify one fixed-clonal K>1 start."""
    if (type(max_iterations) is not int or max_iterations < 1
            or not np.isfinite(gradient_tolerance) or gradient_tolerance <= 0.):
        raise ValueError("Positive mixture iteration limit and gradient tolerance required")
    floor = 1. / model.n if floor is None else float(floor)
    audit = diagnostics if diagnostics is not None else {}
    failure = "infeasible_support"
    try:
        seed, refine = _start(model, free_centers, initial_weights, floor, None, audit, observe)
        failure = "center_solver"
        state = refine(model, seed, max_iterations, gradient_tolerance)
        # Log masses, not a potentially underflowed posterior, decide ordinary MAP.
        with np.errstate(divide="ignore"):
            joint = state.columns + np.log(state.weights)
        initial = float(state.weights[0])
        active = at_floor(initial, floor)
        weak = active or model.n * initial <= 1. or not np.any(joint.argmax(axis=1) == 0)
        audit.update(initial_floor_active=active, initial_weak_clonal=weak, initial_clonal_weight=initial,
                     initial_ll=state.log_likelihood)
        if weak and np.all(state.weights > 0.) and gradient_tolerance > _BOUNDARY_TOL:
            audit.update(retry_tolerance=_BOUNDARY_TOL, initial_iterations=audit["iterations"],
                         initial_center_residual=audit["center_residual"])
            state = refine(model, seed, max_iterations, _BOUNDARY_TOL)
            audit["clonal_boundary_changed"] = active != at_floor(state.weights[0], floor)

        # Zero weights may reenter until the final weight MLE.
        c0 = float(state.weights[0])
        active = at_floor(c0, floor)
        audit.update(last_ll=state.log_likelihood, clonal_weight=c0, floor_active=active,
                     min_free_weight=float(state.weights[1:].min()))
        failure = "weight_solver"
        if not np.isfinite(state.weights).all() or c0 < floor:
            raise MixtureConvergenceError("Invalid constrained mixture weights")
        if c0 == 0.:
            failure = "zero_clonal_weight"
            audit["zero_clonal_ll"] = state.log_likelihood
            raise CollapsedOrder("Fixed clonal component lost its weight")
        if np.any(state.weights[1:] <= 0.):
            failure = "zero_free_weight"
            raise CollapsedOrder("Zero-weight free component")
        _check_direction(state, floor, audit)
        failure = "duplicate_center"
        _check_distinct(model, state)
        if weak and diagnostics is not None:
            audit.update(_boundary_check(model, state.columns, state.log_likelihood))
        score = order_score(model, len(state.weights), state.log_likelihood, c0)
    except (WeightConvergenceError, MixtureConvergenceError) as exc:
        audit["failure_kind"] = failure if isinstance(exc, MixtureConvergenceError) else "weight_solver"
        if "retry_tolerance" in audit:
            audit["retry_failed"] = True
        if isinstance(exc, WeightConvergenceError):
            raise MixtureConvergenceError(str(exc)) from exc
        raise
    return MixtureFit(score, state.centers, state.weights, state.columns + np.log(state.weights))
