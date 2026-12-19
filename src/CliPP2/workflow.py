"""Use a private binomial mixture to choose only the capacity of a CCF projection."""

from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits

from . import __version__
from .config import FitConfig
from .io.clonal_reporting import OUTPUT_SCHEMA, write_results
from .io.data import freeze_record
from .io.tumor_txt import load_tumor_txt
from .kernel.clonal_mixture import ClonalModel
from .kernel.clonal_search import Order, select_order
from .kernel.distance_set import Partition, ProjectionError, dts_path, validate_projection


def _package_sha256():
    package = Path(__file__).parent
    source = hashlib.sha256()
    for path in sorted(package.rglob("*")):
        if path.suffix in (".py", ".cu") and path.is_file():
            source.update(str(path.relative_to(package)).encode() + b"\0")
            source.update(hashlib.sha256(path.read_bytes()).digest())
    return source.hexdigest()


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
            schema=OUTPUT_SCHEMA, version=__version__, package_sha256=_package_sha256(),
            config=asdict(self.config), tumor_id=self.tumor_id, input_mutations=self.input_mutations,
            region_ids=self.region_ids, bic_curve=self.order.rows,
            working_centers=self.partition.centers, **self.summary, **self.diagnostics),
            default=_json_value, allow_nan=False)


def _disconnected_regions(model, part):
    """Report unlinked measured regions within each public free cluster."""
    disconnected = {}
    if model.r < 2:
        return disconnected
    for label in range(1, len(part.centers)):
        group = model.measured[part.labels == label]
        regions = np.flatnonzero(group.any(axis=0))
        group = group[:, regions]
        if len(regions) < 2 or group.all(axis=1).any():
            continue
        count, membership = connected_components(group.T @ group, directed=False)
        if count > 1:
            disconnected[label] = tuple(tuple(model.region_ids[r] for r in regions[membership == i])
                                        for i in range(count))
    return disconnected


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
    limits = nullcontext() if config.cpu_threads is None else threadpool_limits(config.cpu_threads, user_api="blas")
    with limits, ClonalModel(data, device=config.device) as model:
        cap = min(model.n, config.max_clusters)
        geometry = dts_path(model.raw_ccf, model.observed, cap)
        order = select_order(model, cap, geometry.free_seed, progress_callback)
        try:
            part = geometry.partition(order.k)
            validate_projection(model.raw_ccf, model.observed, part)
        except ProjectionError as error:
            error.summary = dict(selection_status=order.status, selected_k=order.k, bic_curve=order.rows,
                                 projection_status="failed", reason=str(error))
            raise
        measured = np.zeros_like(part.support)
        np.add.at(measured, part.labels, model.measured)
        diagnostics = freeze_record(dict(
            reads=data.read_count_report, measured_support=measured, imputed_support=part.support - measured,
            disconnected_regions=_disconnected_regions(model, part),
            projections=geometry.diagnostics, projection_failures=geometry.failures))
        result = FitResult(data.tumor_id, config, len(data.mutation_ids), model.mutation_ids,
                           model.region_ids, model.fixed_multiplicity, model.input_excluded,
                           order, part, diagnostics)
    write_results(result.tumor_id, result, output)
    return result
