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
from .clonality import SCHEMA, ClonalityResult, decide
from .config import FitConfig
from .io.clonal_reporting import BiologicalAssignment, assign_biological, write_results
from .io.data import freeze_record
from .io.tumor_txt import load_tumor_txt
from .kernel.clonal_mixture import ClonalModel, MixtureFit, full_centers
from .kernel.clonal_search import SelectionUnresolved, search
from .kernel.distance_set import InfeasiblePartition, Partition
from .kernel.smf_profile import ProfileChallenger, profile_smf


def _smf_summary(posterior, weights, ordinary, labels, search_info):
    """Estimate joint retained-SNV sMF before converting probabilities to hard labels."""
    status = search_info["selection_status"]
    p = float(posterior[:, 1:].sum(axis=1).mean())
    w = float(weights[1:].sum())
    m = float(np.mean(ordinary != 0))
    h = float(np.mean(labels != 0))
    return dict(selection_status=status, floor_active=bool(search_info["floor_active"]),
                smf_primary=p if status in ("selected", "k1_compared", "k1_certified") else None,
                smf_posterior=p, smf_weight=w, smf_map=m, smf_hard=h,
                hard_minus_map=h-m, map_minus_posterior=m-p, posterior_minus_weight=p-w,
                expected_counts=posterior.sum(axis=0).tolist())


def _package_sha256():
    package = Path(__file__).parent
    source = hashlib.sha256()
    for path in sorted(package.rglob("*")):
        if path.suffix in (".py", ".cu") and path.is_file():
            source.update(str(path.relative_to(package)).encode() + b"\0")
            source.update(hashlib.sha256(path.read_bytes()).digest())
    return source.hexdigest()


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
    smf_profile: Mapping
    binary_clonality: ClonalityResult | None = None

    @property
    def score(self):
        return self.mixture.score

    @property
    def summary(self):
        """Legacy posterior or opt-in selective primary, plus raw comparators."""
        result = _smf_summary(self.mixture.posterior, self.mixture.weights,
                              self.mixture.log_joint.argmax(axis=1), self.assignment.labels,
                              self.search_diagnostics)
        result["smf_high_status"] = self.smf_profile["status"]
        if self.binary_clonality is not None:
            result.update(self.binary_clonality.summary())
        return result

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

        joint = self.mixture.log_joint
        rows = np.arange(len(joint))
        ordinary, labels = joint.argmax(axis=1), self.assignment.labels
        posterior = self.mixture.posterior
        config = asdict(self.config)
        extra = {}
        if self.binary_clonality is None:
            config.pop("clonality")
        else:
            extra["binary_clonality"] = asdict(self.binary_clonality)
        return json.dumps(dict(
            version=__version__, package_sha256=_package_sha256(), config=config, **extra,
            **self.summary, smf_profile=self.smf_profile,
            tumor_id=self.tumor_id, input_mutations=self.input_mutations, reads=self.read_counts,
            region_ids=self.assignment.region_ids, score=asdict(self.score), search=self.search_diagnostics,
            centers=full_centers(self.mixture.free_centers), weights=self.mixture.weights,
            hard_counts=self.partition.counts, occupancy=self.partition.diagnostics,
            assignments=dict(mutation_ids=self.assignment.mutation_ids, ordinary_map=ordinary,
                             p_clonal=posterior[:, 0], max_posterior=posterior[rows, ordinary],
                             occupancy_changed=ordinary != labels,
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
            try:
                selected = search(model, max_clusters=config.max_clusters,
                                  progress_callback=progress_callback)
                try:
                    profile = profile_smf(model, selected, config.smf_profile)
                except ProfileChallenger as challenger:
                    selected = search(model, max_clusters=config.max_clusters,
                                      _challenger=challenger.point)
                    try:
                        profile = profile_smf(model, selected, config.smf_profile)
                    except ProfileChallenger as again:
                        raise SelectionUnresolved(
                            "unresolved_dominated", str(again), search=selected.diagnostics,
                            challenger=again.point) from again
                    profile["selection_recovered"] = True
            except (SelectionUnresolved, InfeasiblePartition) as error:
                if isinstance(error, InfeasiblePartition):
                    error.summary = dict(selection_status="unresolved_no_fit",
                                         reason_code="no_clonal_support", reason=str(error))
                error.summary.update(tumor_id=data.tumor_id, input_mutations=len(data.mutation_ids),
                                     retained_mutations=model.n, config=asdict(config),
                                     version=__version__, package_sha256=_package_sha256(),
                                     smf_primary=None, smf_posterior=None, smf_weight=None,
                                     smf_high_status="not_assessed",
                                     smf_profile=dict(status="not_assessed", reason="unqualified_selection"),
                                     smf_hard=None, smf_map=None)
                if config.clonality == "legacy":
                    error.summary["config"].pop("clonality")
                else:
                    error.summary.update(clonality_schema=SCHEMA, smf_estimate=None, smf_interval=None,
                                         estimate_reason="unqualified_selection", binary_clonality=None)
                raise
            decisions = (None if config.clonality == "legacy"
                         else decide(data, model, selected, config.clonality))
            assignment = assign_biological(model, selected.best)
            links = MappingProxyType(_disconnected_regions(model, assignment))
            support = _support(model, assignment, selected.mixture.posterior)
            purity = dict(zip(data.region_ids, data.purity[0]))
            diagnostics = MappingProxyType(dict(selected.diagnostics, disconnected_regions=links,
                                                support=support, purity=MappingProxyType(purity)))
        paths = write_results(data.tumor_id, assignment, output)
    return FitResult(data.tumor_id, config, len(data.mutation_ids), data.read_count_report,
                     selected.best, selected.mixture, assignment, diagnostics, paths, freeze_record(profile),
                     decisions)
