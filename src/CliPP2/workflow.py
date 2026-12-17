"""Freeze preprocessing multiplicities, fit CCFs, and publish assignments."""

from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits

from .config import FitConfig
from .io.clonal_reporting import BiologicalAssignment, assign_biological, write_results
from .io.tumor_txt import load_tumor_txt
from .kernel.clonal_mixture import ClonalModel, MixtureFit
from .kernel.clonal_search import search
from .kernel.distance_set import Partition


@dataclass(frozen=True, slots=True)
class FitResult:
    """Selected fit and publication details, kept in memory."""

    tumor_id: str
    config: FitConfig
    input_mutations: int
    read_counts: Mapping
    partition: Partition
    mixture: MixtureFit
    assignment: BiologicalAssignment
    search_diagnostics: Mapping
    output_paths: dict[str, Path]

    @property
    def score(self):
        return self.mixture.score


def _disconnected_regions(model, assignment):
    """Report unlinked measured regions within each public free cluster."""
    disconnected = {}
    if model.r < 2:
        return disconnected
    # Eligible measured cells have calls; imputed zeros and excluded calls cannot link regions.
    measured = model.observed & np.isfinite(assignment.multiplicities)
    for label in range(1, len(assignment.centers)):
        group = measured[assignment.labels == label]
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
    """Publish occupied MAP labels and the centers of the BIC-selected mixture."""
    if not isinstance(config, FitConfig):
        raise TypeError("config must be a FitConfig.")
    output = Path(outdir)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists; choose a new directory: {output}")

    data = load_tumor_txt(input_path, missing_counts=config.missing_counts)
    limits = nullcontext() if config.cpu_threads is None else threadpool_limits(config.cpu_threads, user_api="blas")
    with limits:
        with ClonalModel(data, device=config.device) as model:
            selected = search(model, max_clusters=config.max_clusters,
                              progress_callback=progress_callback)
            assignment = assign_biological(model, selected.best)
            links = MappingProxyType(_disconnected_regions(model, assignment))
            diagnostics = MappingProxyType(dict(selected.diagnostics, disconnected_regions=links))
        paths = write_results(data.tumor_id, assignment, output)
    return FitResult(data.tumor_id, config, len(data.mutation_ids), data.read_count_report,
                     selected.best, selected.mixture, assignment, diagnostics, paths)
