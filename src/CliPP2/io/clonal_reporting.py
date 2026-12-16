"""Frozen occupied assignments and three-table publication."""
from contextlib import suppress
import csv
from dataclasses import dataclass, fields
from math import isnan
import os
from pathlib import Path
import tempfile

import numpy as np

from ..kernel.distance_set import full_centers
from . import _safe_tumor_id
from .data import readonly_array


OUTPUT_SCHEMA = 19
OUTPUT_SUFFIXES = ("mutation_clusters.tsv", "cluster_centers.tsv",
                   "mutation_region_multiplicity.tsv")


@dataclass(frozen=True)
class BiologicalAssignment:
    """Biological labels and centers with unchanged preprocessing estimates."""

    mutation_ids: tuple
    region_ids: tuple
    component_labels: np.ndarray
    labels: np.ndarray
    centers: np.ndarray
    proportions: np.ndarray
    ccf: np.ndarray
    multiplicities: np.ndarray

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, np.ndarray):
                object.__setattr__(self, field.name, readonly_array(value))


def assign_biological(model, partition):
    """Permute occupied hard groups only; the auxiliary scorer has no role here."""
    free, supported = partition.free_centers, partition.supported
    z, counts = partition.labels, partition.counts
    k = len(counts)
    if (k < 1 or free.shape != (k - 1, model.r) or supported.shape != free.shape
            or not np.isfinite(free).all() or np.any((free < 0.) | (free > 1.))
            or z.shape != (model.n,) or np.any(counts <= 0)
            or not np.array_equal(np.bincount(z), counts)):
        raise ValueError("Invalid occupied hard partition")
    if not np.isfinite(model.log_clonal[z == 0]).all():
        raise ValueError("Clonal label has no finite clonal evidence")

    order = np.r_[0, 1 + np.argsort(-np.linalg.norm(free, axis=1), kind="stable")]
    labels = np.argsort(order)[z]
    centers = full_centers(np.where(supported, free, np.nan))[order]
    ccf = centers[labels]
    ccf[model.excluded] = np.nan
    return BiologicalAssignment(model.mutation_ids, model.region_ids, np.arange(k), labels,
                                centers, counts[order] / model.n, ccf, model.fixed_multiplicity)


def _rows(tumor, a, suffix):
    phi = tuple("phi_" + r for r in a.region_ids)
    if suffix == OUTPUT_SUFFIXES[0]:
        yield "tumor_id", "mutation_id", "cluster_label", *phi
        for mutation, label, ccf in zip(a.mutation_ids, a.labels, a.ccf, strict=True):
            yield tumor, mutation, label, *ccf
    elif suffix == OUTPUT_SUFFIXES[1]:
        yield "tumor_id", "cluster_label", "cluster_size", *phi
        counts = np.bincount(a.labels, minlength=len(a.component_labels))
        for label, size, center in zip(a.component_labels, counts, a.centers, strict=True):
            yield tumor, label, size, *center
    else:
        yield "tumor_id", "mutation_id", "region_id", "phi", "multiplicity_call"
        for i, mutation in enumerate(a.mutation_ids):
            for j, region in enumerate(a.region_ids):
                yield tumor, mutation, region, a.ccf[i, j], a.multiplicities[i, j]


def _write_verified(path, tumor, assignment, suffix):
    """Stream both passes; compare parsed numbers to the original values."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        for row in _rows(tumor, assignment, suffix):
            writer.writerow(("NA" if isnan(v) else format(v, ".17g")) if isinstance(v, (float, np.floating)) else v
                            for v in row)
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t", strict=True)
        for cells, row in zip(reader, _rows(tumor, assignment, suffix), strict=True):
            for cell, value in zip(cells, row, strict=True):
                if isinstance(value, (float, np.floating)):
                    matches = cell == "NA" if isnan(value) else float(cell) == value
                else:
                    matches = cell == str(value) and "\0" not in cell
                if not matches:
                    raise ValueError(f"Failed to verify {suffix} at line {reader.line_num}")


def write_results(tumor_id, assignment, output_dir):
    """Stage and verify three TSVs, rolling back our own links on failure."""
    if not isinstance(tumor_id, str) or "\0" in tumor_id:
        raise ValueError("Tumor ID must be a nonempty safe path component")
    _safe_tumor_id(tumor_id)
    outdir = Path(output_dir)
    paths = {suffix: outdir/(tumor_id+"_"+suffix) for suffix in OUTPUT_SUFFIXES}
    outdir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".clipp2-publication-", dir=outdir.parent) as tmp:
        staged = Path(tmp)
        for suffix, path in paths.items():
            _write_verified(staged / path.name, tumor_id, assignment, suffix)
        outdir.mkdir(exist_ok=False)
        owner = outdir.lstat()
        try:
            for path in paths.values():
                os.link(staged / path.name, path)
        except BaseException:
            # Never remove an existing destination or any unrelated file.
            with suppress(FileNotFoundError):
                if os.path.samestat(owner, outdir.lstat()):
                    for path in paths.values():
                        with suppress(FileNotFoundError):
                            if os.path.samestat((staged / path.name).lstat(), path.lstat()):
                                path.unlink()
                    outdir.rmdir()
            raise
    return paths
