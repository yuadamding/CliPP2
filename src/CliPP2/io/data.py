"""Validated mutation–region evidence and its distinct read masks."""

from collections.abc import Mapping
from dataclasses import InitVar, dataclass, field
from decimal import Decimal
from types import MappingProxyType
from warnings import warn

import numpy as np

from ..config import DEFAULT_MISSING_COUNTS, validate_missing_counts
from . import _identifier, _safe_tumor_id


def readonly_array(value, *, dtype=None):
    """Detach arrays into immutable bytes-backed storage."""
    array = np.asarray(value, dtype=dtype, order="C")
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def freeze_record(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: freeze_record(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(map(freeze_record, value))
    return readonly_array(value) if isinstance(value, np.ndarray) else value


def _regional_calls(alt, depth, major, minor, purity):
    """Exact ties-to-even calls and CP eligibility for observed positive depths."""
    # Use the region's canonical decimal purity p/q, not its binary approximation.
    p, q = Decimal(str(purity)).as_integer_ratio()
    # Bound every product before using int64; fall back to Python integers.
    bound = 6 * q * int(depth.max()) * int(major.max())
    integer = np.int64 if bound < 2**63 else np.frompyfunc(int, 1, 1)
    alt, depth, major, minor = map(integer, (alt, depth, major, minor))
    total = major + minor
    numerator = alt * ((total - 2) * p + 2 * q)
    denominator = depth * p
    whole = numerator // denominator
    twice = 2 * (numerator % denominator)
    up = (twice > denominator) | ((twice == denominator) & (whole % 2 == 1))
    calls = np.clip(whole + up, 1, major)
    # For ALT > 0, 0 < CP <= 1.5 iff (3 * total_CN - 2) * ALT <= 3 * m * depth.
    return calls, (alt == 0) | ((3 * total - 2) * alt > 3 * calls * depth)


@dataclass(frozen=True, slots=True)
class TumorData:
    """Full input population; original CN and distinct measured/imputed masks."""

    tumor_id: str
    mutation_ids: tuple[str, ...]
    region_ids: tuple[str, ...]
    alt_counts: np.ndarray
    total_counts: np.ndarray
    purity: np.ndarray
    major_cn: np.ndarray
    minor_cn: np.ndarray
    normal_cn: np.ndarray | None = None
    count_observed: np.ndarray | None = None
    input_excluded: np.ndarray | None = None
    mapping_genuine: np.ndarray | None = None
    count_imputed: np.ndarray | None = None
    read_count_report: Mapping = field(default_factory=dict)
    missing_counts: InitVar[str] = DEFAULT_MISSING_COUNTS
    segment_ids: tuple[tuple[str, ...], ...] | None = field(default=None, repr=False)
    fixed_multiplicity: np.ndarray = field(init=False, repr=False)
    empirical_cp_failed: np.ndarray = field(init=False, repr=False)
    empirical_cp_excluded: np.ndarray = field(init=False, repr=False)

    def __post_init__(self, missing_counts):
        validate_missing_counts(missing_counts)
        object.__setattr__(self, "tumor_id", _safe_tumor_id(self.tumor_id))
        for name in ("mutation_ids", "region_ids"):
            ids = tuple(getattr(self, name))
            if any(not isinstance(value, str) for value in ids) or len(set(ids)) != len(ids):
                raise ValueError(f"{name} must contain unique nonempty strings")
            for value in ids:
                _identifier(value, name=name)
            object.__setattr__(self, name, ids)
        shape = len(self.mutation_ids), len(self.region_ids)
        if self.segment_ids is not None:
            if not isinstance(self.segment_ids, (list, tuple)) or any(
                    not isinstance(row, (list, tuple)) for row in self.segment_ids):
                raise ValueError("segment_ids must be a mutation-by-region grid")
            segments = tuple(tuple(row) for row in self.segment_ids)
            if (len(segments) != shape[0] or any(len(row) != shape[1] for row in segments)
                    or any(not isinstance(s, str) for row in segments for s in row)):
                raise ValueError("segment_ids must be aligned strings")
            for segment in {s for row in segments for s in row}:
                _identifier(segment, name="segment_id")
            object.__setattr__(self, "segment_ids", segments)
        for name in ("alt_counts", "total_counts", "purity", "major_cn", "minor_cn"):
            values = np.asarray(getattr(self, name))
            if values.shape != shape or values.dtype.kind not in "iuf" or not np.isfinite(values).all():
                raise ValueError(f"{name} must be finite aligned numerical arrays")
            values = readonly_array(values, dtype=float)
            if name != "purity" and (np.any(values < 0) or np.any(values != np.rint(values))):
                raise ValueError(f"{name} must contain nonnegative integers")
            object.__setattr__(self, name, values)
        if np.any(self.alt_counts > self.total_counts):
            raise ValueError("Alternate counts cannot exceed total counts")
        if np.any(self.major_cn < 1) or np.any(self.major_cn >= 2**63) or np.any(self.minor_cn > self.major_cn):
            raise ValueError("Single-state tumor CN requires integer 1 <= major and 0 <= minor <= major")
        if np.any(self.purity <= 0) or np.any(self.purity > 1) or not np.all(self.purity == self.purity[:1]):
            raise ValueError("Purity must be canonical within regions and lie in (0,1]")
        if self.normal_cn is not None:
            normal = np.asarray(self.normal_cn)
            if normal.shape not in ((), shape) or normal.dtype.kind not in "iuf" or np.any(normal != 2):
                raise ValueError("normal_cn is fixed at 2")
        object.__setattr__(self, "normal_cn", np.broadcast_to(readonly_array(2.), shape))
        for name, default in (("count_observed", True), ("count_imputed", False),
                              ("input_excluded", False), ("mapping_genuine", True)):
            value = getattr(self, name)
            value = np.full(shape, default) if value is None else np.asarray(value)
            if value.shape != shape or value.dtype.kind != "b":
                raise ValueError(f"{name} must contain aligned boolean flags")
            object.__setattr__(self, name, readonly_array(value))
        if np.any(self.count_imputed & (self.count_observed | self.input_excluded |
                                        (self.alt_counts != 0) | (self.total_counts == 0))):
            raise ValueError("Imputation requires an eligible missing observation with zero ALT and positive depth")
        measured = self.measured
        if np.any((measured | self.count_imputed) & ~self.mapping_genuine):
            raise ValueError("Scientific observations require genuine, unambiguous single-state CN mapping")
        # Preprocessing availability is independent of eligibility and imputation.
        available = self.count_observed & self.mapping_genuine & (self.total_counts > 0)
        calls = np.full(shape, np.nan)
        failed = np.zeros(shape, dtype=bool)
        for j in np.flatnonzero(available.any(axis=0)):
            idx = available[:, j], j
            calls[idx], failed[idx] = _regional_calls(
                self.alt_counts[idx], self.total_counts[idx], self.major_cn[idx],
                self.minor_cn[idx], self.purity[0, j])
        object.__setattr__(self, "fixed_multiplicity", readonly_array(calls))
        failed &= ~self.input_excluded
        object.__setattr__(self, "empirical_cp_failed", readonly_array(failed))
        excluded = failed.any(axis=1)
        object.__setattr__(self, "empirical_cp_excluded", readonly_array(excluded))
        has_measurement = measured.any(axis=1)
        ignored = int(np.count_nonzero(~self.count_observed & ~self.count_imputed & (self.total_counts > 0)))
        if ignored:
            warn(f"{self.tumor_id}: ignoring positive read counts for {ignored} mutation-region "
                 "pairs marked count_observed=0; these are missing reads.", stacklevel=2)
        report = dict(self.read_count_report, unmeasured_mutations=int((~has_measurement).sum()),
                      ignored_count_pairs=ignored,
                      empirical_cp_excluded_mutations=int(excluded.sum()),
                      empirical_cp_failed_pairs=int(failed.sum()))
        # Recompute even for previously imputed arrays: donors may have changed.
        missing = ~self.count_observed & ~self.input_excluded & (has_measurement & ~excluded)[:, None]
        medians = {}
        if missing.any():
            if np.any(missing & ~self.mapping_genuine):
                raise ValueError("Imputation requires genuine, unambiguous single-state CN mapping")
            depth, medians = self._imputed_depths(missing)
            object.__setattr__(self, "total_counts", readonly_array(depth))
            object.__setattr__(self, "alt_counts", readonly_array(np.where(missing, 0., self.alt_counts)))
        object.__setattr__(self, "count_imputed", readonly_array(missing))
        report.update(policy=missing_counts, imputed_pairs=int(missing.sum()), regional_medians=medians)
        object.__setattr__(self, "read_count_report", freeze_record(report))

    def _imputed_depths(self, missing):
        """Use retained measured depths only; round a half-integer median up."""
        depth = self.total_counts.copy()
        measured = self.measured & ~self.empirical_cp_excluded[:, None]
        medians = {}
        for j in np.flatnonzero(missing.any(axis=0)):
            region = self.region_ids[j]
            values = np.sort(depth[measured[:, j], j])
            n = len(values)
            if not n:
                raise ValueError(f"No regional median is available for {region!r} after empirical CP filtering.")
            medians[region] = (int(values[(n-1)//2]) + int(values[n//2]) + 1)//2
            depth[missing[:, j], j] = medians[region]
        return depth, medians

    @property
    def total_cn(self):
        return self.major_cn + self.minor_cn

    @property
    def informative(self):
        measured = self.measured
        eligible = measured.any(axis=1) & ~self.empirical_cp_excluded
        return (measured | self.count_imputed) & eligible[:, None]

    @property
    def measured(self):
        return ~self.input_excluded & self.count_observed & (self.total_counts > 0)
