"""Use a private binomial mixture to choose only the capacity of a CCF projection."""

from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import asdict, dataclass, fields, replace
import json
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits

from . import __version__
from .config import FitConfig
from .io.clonal_reporting import OUTPUT_SCHEMA, write_results
from .io.data import freeze_record, prepare_fit, readonly_array
from .io.tumor_txt import load_tumor_txt
from .kernel.clonal_mixture import ClonalModel
from .kernel.clonal_search import Order, ensure_selectable, select_order
from .kernel.distance_set import Partition, ProjectionError, dts_path, region_order, validate_projection


def _json_value(value):
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


@dataclass(frozen=True, slots=True)
class FitResult:
    """One retained population, one order decision and one published projection."""

    tumor_id: str
    config: FitConfig
    input_mutations: int
    mutation_ids: tuple
    region_ids: tuple
    fixed_multiplicity: np.ndarray
    input_excluded: np.ndarray
    informative: np.ndarray
    order: Order
    partition: Partition
    diagnostics: Mapping

    @property
    def summary(self):
        counts = self.partition.counts
        n = len(self.mutation_ids)
        return dict(selection_status=self.order.status, selected_k=self.order.k,
                    center_rows=len(counts), occupied_k=int(np.count_nonzero(counts)),
                    hard_counts=counts, retained_mutations=n, dts_sse=self.partition.sse,
                    fraction_outside_reference=(n - int(counts[0])) / n)

    def diagnostics_json(self):
        return json.dumps(dict(
            schema=OUTPUT_SCHEMA, version=__version__,
            config=asdict(self.config), tumor_id=self.tumor_id, input_mutations=self.input_mutations,
            region_ids=self.region_ids, bic_curve=self.order.rows,
            **self.summary, **self.diagnostics),
            default=_json_value, allow_nan=False)


def _disconnected_regions(x, part, measured):
    """Report unlinked measured regions within each public free cluster."""
    disconnected = {}
    if len(x.region_ids) < 2:
        return disconnected
    for label, counts in enumerate(measured[1:], 1):
        regions = np.flatnonzero(counts)
        if len(regions) < 2:
            continue
        group = x.measured[np.ix_(part.labels == label, regions)]
        if group.all(axis=1).any():
            continue
        count, membership = connected_components(group.T @ group, directed=False)
        if count > 1:
            disconnected[label] = tuple(tuple(x.region_ids[r] for r in regions[membership == i])
                                        for i in range(count))
    return disconnected


def _working_fit(x):
    axes = region_order(x.raw_ccf, x.informative, x.measured, x.alt, x.depth, x.scaling)
    # Use the same reduction order for identical evidence, regardless of IDs.
    keys = (x.informative, x.raw_ccf, x.measured, x.alt, x.depth, x.scaling)
    rows = np.lexsort(tuple(a[:, j] for a in keys for j in axes)[::-1])
    ix = np.ix_(rows, axes)
    arrays = {f.name: readonly_array(a[ix]) for f in fields(x)
              if isinstance(a := getattr(x, f.name), np.ndarray)}
    work = replace(x, mutation_ids=tuple(x.mutation_ids[i] for i in rows),
                   region_ids=tuple(x.region_ids[j] for j in axes), **arrays)
    return work, axes


def run_workflow(input_path, outdir, config=FitConfig(), *, progress_callback=None):
    """Fit once. No likelihood centers, weights or labels enter publication."""
    if not isinstance(config, FitConfig):
        raise TypeError("config must be a FitConfig.")
    if progress_callback is not None and not callable(progress_callback):
        raise TypeError("progress_callback must be callable or None")
    output = Path(outdir)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists; choose a new directory: {output}")
    data = load_tumor_txt(input_path)
    x = prepare_fit(data)
    limits = nullcontext() if config.cpu_threads is None else threadpool_limits(config.cpu_threads, user_api="blas")
    with limits:
        cap = ensure_selectable(len(x.mutation_ids), config.max_clusters, progress_callback)
        work, axes = _working_fit(x)
        # Geometry uses only CCFs and masks. Map its seeds into likelihood
        # coordinates, leaving the published partition in public order.
        geometry = dts_path(x.raw_ccf, x.informative, cap)

        def free_seed(k):
            seed = geometry.free_seed(k)
            return None if seed is None else seed[:, axes]

        with ClonalModel(work, device=config.device) as model:
            order = select_order(model, cap, free_seed, progress_callback)
        try:
            part = geometry.partition(order.k)
            validate_projection(x.raw_ccf, x.informative, part)
        except ProjectionError as error:
            error.summary = dict(selection_status=order.status, selected_k=order.k, bic_curve=order.rows,
                                 projection_status="failed", reason=str(error))
            raise
        measured = np.zeros_like(part.support)
        np.add.at(measured, part.labels, x.measured)
        diagnostics = freeze_record(dict(
            reads=data.read_count_report, measured_support=measured, imputed_support=part.support - measured,
            disconnected_regions=_disconnected_regions(x, part, measured),
            projections=geometry.diagnostics, projection_failures=geometry.failures))
        result = FitResult(data.tumor_id, config, len(data.mutation_ids), x.mutation_ids,
                           x.region_ids, x.fixed_multiplicity, x.input_excluded, x.informative,
                           order, part, diagnostics)
    write_results(result, output)
    return result
