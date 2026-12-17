"""Freeze preprocessing multiplicities, fit CCFs, and publish assignments."""

from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from types import MappingProxyType

import numpy as np
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits

from . import __version__
from .config import FitConfig
from .io.clonal_reporting import BiologicalAssignment, assign_biological, write_results
from .io.data import freeze_record
from .io.tumor_txt import load_tumor_txt
from .kernel.clonal_mixture import ClonalModel, MixtureFit, full_centers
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

    def diagnostics_json(self):
        """Serialize the fitted state without adding any files to the output directory."""
        def convert(value):
            if isinstance(value, Mapping):
                return dict(value)
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, np.generic):
                return value.item()
            raise TypeError(type(value).__name__)

        package = Path(__file__).parent
        source = hashlib.sha256()
        for path in sorted(package.rglob("*")):
            if path.suffix in (".py", ".cu") and path.is_file():
                source.update(str(path.relative_to(package)).encode() + b"\0")
                source.update(hashlib.sha256(path.read_bytes()).digest())
        joint = self.mixture.log_joint
        rows = np.arange(len(joint))
        ordinary, labels = joint.argmax(axis=1), self.assignment.labels
        posterior = self.mixture.posterior
        return json.dumps(dict(
            version=__version__, package_sha256=source.hexdigest(), config=asdict(self.config),
            tumor_id=self.tumor_id, input_mutations=self.input_mutations, reads=self.read_counts,
            region_ids=self.assignment.region_ids, score=asdict(self.score), search=self.search_diagnostics,
            centers=full_centers(self.mixture.free_centers), weights=self.mixture.weights,
            hard_counts=self.partition.counts, occupancy=self.partition.diagnostics,
            assignments=dict(mutation_ids=self.assignment.mutation_ids, ordinary_map=ordinary,
                             published=labels, assigned_posterior=posterior[rows, labels],
                             log_loss=joint[rows, ordinary] - joint[rows, labels])),
            default=convert, allow_nan=False)


def _support(model, assignment, posterior):
    """Separate evidence under hard assignments from responsibility-weighted support."""
    measured = model.observed & np.isfinite(assignment.multiplicities)
    imputed = model.observed & ~measured
    hard = np.zeros((*assignment.centers.shape, 2), dtype=int)
    np.add.at(hard, assignment.labels, np.stack((measured, imputed), axis=-1))
    return freeze_record(dict(measured=hard[:, :, 0], imputed=hard[:, :, 1],
                              soft_measured=posterior.T @ measured, soft_imputed=posterior.T @ imputed))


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
            support = _support(model, assignment, selected.mixture.posterior)
            purity = dict(zip(data.region_ids, data.purity[0]))
            diagnostics = MappingProxyType(dict(selected.diagnostics, disconnected_regions=links,
                                                support=support, purity=MappingProxyType(purity)))
        paths = write_results(data.tumor_id, assignment, output)
    return FitResult(data.tumor_id, config, len(data.mutation_ids), data.read_count_report,
                     selected.best, selected.mixture, assignment, diagnostics, paths)
