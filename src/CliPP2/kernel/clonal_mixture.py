"""Private fixed-dose binomial optimizer for auxiliary BIC order selection."""
from contextlib import nullcontext, suppress
from dataclasses import dataclass
from functools import partial
import math

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import gammaln, logsumexp, xlog1py, xlogy

from ..config import DEFAULT_DEVICE, validate_device
from ..io.data import _FitData, readonly_array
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


def order_score(model, k, ll):
    """Use the same nominal penalty at feasible points and qualified fits."""
    df = (k - 1) * (model.r + 1)
    bic = -2.*ll + df*np.log(model.n)
    if not np.isfinite(bic):
        raise MixtureConvergenceError("Nonfinite mixture BIC")
    return OrderScore(k, float(ll), df, float(bic))


@dataclass(frozen=True, slots=True)
class MixtureFit:
    """Only the parameters required for recovery and float64 replay."""

    free_centers: np.ndarray
    weights: np.ndarray
    score: OrderScore

    def __post_init__(self):
        for field in ("free_centers", "weights"):
            object.__setattr__(self, field, readonly_array(getattr(self, field)))


def negligible_change(before, change):
    return (math.isfinite(before) and math.isfinite(change)
            and abs(change) <= 16. * np.finfo(float).eps * (1. + abs(before)))


def full_centers(free):
    return np.vstack((np.ones((1, free.shape[1])), free))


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

    def __init__(self, data: _FitData, *, device=DEFAULT_DEVICE):
        validate_device(device)
        self.observed = data.informative
        self.n, self.r = self.observed.shape
        self.alt, self.depth, self.scaling = data.alt, data.depth, data.scaling
        self.ref = readonly_array(self.depth - self.alt)
        self._device = device
        self._cuda_emissions = None
        self.constants = readonly_array(
            gammaln(self.depth + 1.) - gammaln(self.alt + 1.) - gammaln(self.ref + 1.))
        self._slopes = tuple(np.unique(self.scaling[:, r], return_inverse=True) for r in range(self.r))

        # Fixed counts and slopes. Preserve the original derivative's product order.
        with np.errstate(divide="ignore"):
            self._log_alt = np.log(self.scaling * self.alt)
            self._log_ref = np.log(self.scaling * self.ref)

        # CPU derivatives and both emission backends share one packed slope basis.
        sizes = [len(v) for v, _ in self._slopes]
        self._basis = np.concatenate([values for values, _ in self._slopes])
        self._regions = np.repeat(np.arange(self.r), sizes)
        offsets = np.cumsum([0] + sizes[:-1])
        self._index = np.column_stack([i + j for (_, i), j in zip(self._slopes, offsets)])

        if device == "cuda":
            from .cuda import CudaEmissions

            self._cuda_emissions = CudaEmissions(self._index, len(self._basis), self.alt, self.ref, self.constants)
        try:
            self.log_clonal = readonly_array(self.regional_columns(np.ones(self.r)).sum(axis=1))
            # Preserve the pinned pilot rounding, independently of raw DTS values.
            pilots = np.full_like(self.alt, np.nan)
            np.divide(self.alt, self.depth * self.scaling, out=pilots, where=self.observed)
            self.pilots = readonly_array(np.clip(pilots, 0., 1.))
            self.pooled_pilots = readonly_array(self.center_mle(np.ones(self.n), np.full(self.r, .5)))
            # Public arrays stay ID-sorted. Break initialization ties by the
            # data, using that stable ID order only for identical evidence.
            keys = np.column_stack((self.pilots, self.observed, data.measured,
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

    def regional_columns(self, center, *, gradient=False):
        """Assemble regional log masses and, when needed, their endpoint-safe gradient terms."""
        center = np.asarray(center)
        if center.shape != (self.r,):
            center = np.broadcast_to(center, (self.r,))
        p = np.minimum(1., self._basis * center[self._regions])
        # Use SciPy on both devices: libdevice log/log1p can round differently.
        log_p, log_ref = xlogy(1., p), xlog1py(1., -p)
        regional = None
        if self._device == "cuda":
            if self._cuda_emissions is None:
                raise RuntimeError("CUDA model is closed.")
            regional = self._cuda_emissions.assemble(log_p, log_ref)
            if not gradient:
                return regional

        def expand(logs, count):
            values = logs[self._index]
            finite = np.isfinite(logs).all()

            def product(x):
                if finite:
                    return x * values
                # At an endpoint a zero count still contributes zero.
                return np.multiply(x, values, out=np.zeros_like(x), where=x != 0.)

            return product(count), product(np.maximum(0., count - 1.)) if gradient else None

        a, da = expand(log_p, self.alt)
        f, df = expand(log_ref, self.ref)
        if regional is None:
            regional = self.constants + a + f
        return (regional, a, f, da, df) if gradient else regional

    def log_columns(self, centers):
        columns = [self.log_clonal]
        columns.extend(self.regional_columns(center).sum(axis=1) for center in centers)
        return np.column_stack(columns)

    def log_ratio(self, old, new):
        """Per-mutation change, cancelling binomial constants before rounding."""
        s, a, f = self.scaling, self.alt, self.ref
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


def constrained_weights(initial, floor):
    """EM weight M-step, preserving free ratios when enforcing the C0 floor."""
    weights = np.asarray(initial, dtype=float)
    total = weights.sum()
    if (weights.ndim != 1 or not np.isfinite(total) or total <= 0.
            or np.any(weights < 0.) or not 0. <= floor < 1.):
        raise ValueError("Invalid clonal bound or initial mixture weights")
    weights = weights / total
    if weights[0] < floor:
        weights[0] = floor
        weights[1:] *= (1. - floor) / weights[1:].sum()
    return weights


def weight_profile(columns, initial, floor):
    """Solve on transformed columns, then restore physical mixture weights."""
    seed = constrained_weights(initial, floor)
    seed[0] -= floor
    seed /= 1. - floor
    transformed = np.logaddexp(math.log(floor) + columns[:, :1], math.log1p(-floor) + columns)
    transformed[:, 0] = columns[:, 0]
    weights = (1. - floor) * fit_mixture_weights(transformed, seed)
    weights[0] += floor
    return weights


def _evaluate(model, centers, weights, *, optimize=True, columns=None, floor, observe):
    if columns is None:
        columns = model.log_columns(centers)
    if not np.isfinite(columns).any(axis=1).all():
        raise MixtureConvergenceError("Mixture cannot explain every informative mutation")
    if optimize:
        weights = weight_profile(columns, weights, floor)
    elif weights[0] < floor or np.any(weights < 0.) or not abs(weights.sum() - 1.) <= 1e-12:
        raise MixtureConvergenceError("Infeasible physical mixture weights")
    with np.errstate(divide="ignore"):
        joint = columns + np.log(weights)
    rows = logsumexp(joint, axis=1)
    if not np.isfinite(rows).all():
        raise MixtureConvergenceError("Active mixture terms leave a mutation unexplained")
    ll = float(rows.sum())
    if observe is not None:
        observe(centers, weights, columns, ll)
    joint -= rows[:, None]
    np.exp(joint, out=joint)
    return _Evaluation(centers, columns, weights, ll, rows, joint, optimize)


def center_gradient(model, state):
    """Signed raw binomial derivatives, including finite one-sided derivatives at 0/1."""
    grad = np.zeros_like(state.centers)

    def component(center, weight):
        regional, a, f, da, df = model.regional_columns(center, gradient=True)
        # Match the original left and right prefix sums, vectorizing over rows.
        cavity = np.zeros_like(regional)
        for j in range(1, model.r):
            cavity[:, j] = cavity[:, j-1] + regional[:, j-1]
        tail = 0.
        for j in range(model.r-2, -1, -1):
            tail = tail + regional[:, j+1]
            cavity[:, j] += tail
        factor = model.constants + cavity + math.log(weight) - state.rows[:, None]
        up = factor + model._log_alt + da + f
        down = factor + model._log_ref + a + df
        # Saturation is only a safeguarded step/entering-direction signal; an
        # enormous derivative cannot qualify the optimizer as stationary.
        for term in (up, down):
            np.minimum(term, 345., out=term)
            np.exp(term, out=term)
        up -= down
        return up.sum(axis=0)

    for k, center in enumerate(state.centers):
        if state.weights[k+1]:
            grad[k] = component(center, state.weights[k+1])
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


def _refine(model, state, maximum, tolerance, evaluate, floor):
    for iteration in range(maximum + 1):
        gradient, residual = center_gradient(model, state)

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

        if residual <= tolerance:
            if not state.optimized:
                state = evaluate(model, state.centers, state.weights, columns=state.columns)
                _, residual = center_gradient(model, state)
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
                weights = constrained_weights(masses, floor)
                new = evaluate(model, centers, weights, optimize=False)
            # A rounded likelihood tie can hide an improvement in stationarity.
            if abs(new.log_likelihood - state.log_likelihood) <= _PLATEAU:
                with suppress(WeightConvergenceError, MixtureConvergenceError):
                    trial = evaluate(model, centers, new.weights, columns=new.columns)
                    if state.log_likelihood - trial.log_likelihood <= _PLATEAU:
                        trial_residual = center_gradient(model, trial)[1]
                        if np.all(trial.weights > 0.) and trial_residual <= tolerance:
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


def mixture_duplicates(model, centers, weights, columns, ll, posterior=None):
    """Reject exact or likelihood-equivalent machine-close component pairs."""
    def equivalent(i, j):
        nonlocal posterior
        delta = model.log_ratio(centers[j], centers[i])
        if np.all(np.abs(delta) < .5):
            if posterior is None:
                joint = columns + np.log(weights)
                posterior = np.exp(joint - logsumexp(joint, axis=1, keepdims=True))
            change = np.log1p(posterior[:, j] * np.expm1(delta)).sum()
        else:
            # A boundary component can gain support even when its posterior was zero.
            with np.errstate(divide="ignore"):
                logs = np.log(weights)
            joint = columns + logs
            joint[:, j] = columns[:, i] + logs[j]
            change = logsumexp(joint, axis=1).sum() - ll
        return negligible_change(ll, change)

    for j in range(1, len(centers)):
        near = (np.abs(centers[:j] - centers[j]) <= _PAIR_EPS).all(axis=1)
        for i in np.flatnonzero(near):
            # Either free center can come first. Never replace fixed center 0.
            if np.array_equal(centers[i], centers[j]) or (equivalent(i, j) and (i == 0 or equivalent(j, i))):
                yield i, j


def canonical_seed(centers, weights):
    """Keep a free component and its initial weight together under permutations."""
    order = np.lexsort((weights[1:], *centers.T[::-1]))
    weights = weights[np.r_[0, 1 + order]]
    return centers[order], weights / weights.sum()


def fit_order(model, free_centers, initial_weights, *, max_iterations=2000,
              gradient_tolerance=1e-5, observe=None):
    """Fit and qualify a single start. No component labels leave the optimizer."""
    if (type(max_iterations) is not int or max_iterations < 1
            or not np.isfinite(gradient_tolerance) or gradient_tolerance <= 0.):
        raise ValueError("Positive mixture iteration limit and gradient tolerance required")
    centers = np.asarray(free_centers, dtype=float)
    if (centers.ndim != 2 or centers.shape[1] != model.r
            or not np.isfinite(centers).all() or np.any((centers < 0.) | (centers > 1.))):
        raise ValueError("Initial free centers must be finite (K-1) by R CCFs in [0, 1]")
    weights = np.asarray(initial_weights, dtype=float)
    if (weights.shape != (1+len(centers),) or not np.isfinite(weights).all() or np.any(weights < 0.)
            or not np.isclose(weights.sum(), 1., atol=1e-12, rtol=0.)):
        raise ValueError("Initial mixture weights must lie on the probability simplex")
    if not len(centers):
        if not np.isfinite(model.log_clonal).all():
            raise MixtureConvergenceError("Clonal endpoint cannot explain every mutation")
        return MixtureFit(centers, np.ones(1), order_score(model, 1, model.log_clonal.sum()))

    floor = 1. / model.n
    centers, weights = canonical_seed(centers, constrained_weights(weights, floor))
    evaluate = partial(_evaluate, floor=floor, observe=observe)
    try:
        try:
            seed = evaluate(model, centers, weights)
        except MixtureConvergenceError:
            # An infeasible seed is not a restriction on free CCFs.
            seed = evaluate(model, (centers+.5)/2., weights)
        state = _refine(model, seed, max_iterations, gradient_tolerance, evaluate, floor)
        if np.all(state.weights > 0.) and gradient_tolerance > _BOUNDARY_TOL:
            # Check for any C0 maximum in log space, including ties.
            initial = state.weights[0]
            weak = initial <= floor + _PAIR_EPS or model.n * initial <= 1.
            if weak or not np.any((state.columns + np.log(state.weights)).argmax(axis=1) == 0):
                state = _refine(model, seed, max_iterations, _BOUNDARY_TOL, evaluate, floor)
    except WeightConvergenceError as exc:
        raise MixtureConvergenceError(str(exc)) from exc

    # A zero free weight may reenter until the final weight MLE.
    c0 = float(state.weights[0])
    if not np.isfinite(state.weights).all() or c0 < floor:
        raise MixtureConvergenceError("Invalid constrained mixture weights")
    if np.any(state.weights[1:] <= 0.):
        raise CollapsedOrder("Zero-weight free component")
    # A negative derivative is admissible only at the C0 lower bound.
    direction = float(state.posterior[:, 0].mean() / c0 - 1.)
    residual = direction if c0 <= floor + _PAIR_EPS else abs(direction)
    if residual > 1e-8 + _PAIR_EPS * np.abs(state.rows).max():
        raise MixtureConvergenceError("Clonal weight violates directional stationarity")
    pairs = mixture_duplicates(model, full_centers(state.centers), state.weights,
                               state.columns, state.log_likelihood, state.posterior)
    if next(pairs, None) is not None:
        raise CollapsedOrder("Duplicate free or fixed clonal center")
    score = order_score(model, len(state.weights), state.log_likelihood)
    return MixtureFit(state.centers, state.weights, score)
