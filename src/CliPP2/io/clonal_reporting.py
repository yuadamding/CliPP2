"""Publish only the validated geometric partition."""
from contextlib import ExitStack, suppress
import csv
from math import isnan
import os
from pathlib import Path
import tempfile

from . import _safe_tumor_id


OUTPUT_SCHEMA = 21
OUTPUT_SUFFIXES = ("mutation_clusters.tsv", "cluster_centers.tsv",
                   "mutation_region_multiplicity.tsv")


def _estimate(value):
    return "NA" if isnan(value) else format(value, ".17g")


def _write_tables(tumor, result, targets):
    """Format each mutation's CCFs once for both the wide and regional tables."""
    part = result.partition
    centers = [[_estimate(v) if j == 0 or n else "NA" for v, n in zip(row, part.support[j])]
               for j, row in enumerate(part.centers)]
    phi = tuple("phi_" + r for r in result.region_ids)
    with ExitStack() as stack:
        wide, groups, regional = (
            csv.writer(stack.enter_context(path.open("w", encoding="utf-8", newline="")),
                       delimiter="\t", lineterminator="\n") for path in targets)
        wide.writerow(("tumor_id", "mutation_id", "cluster_label", *phi))
        groups.writerow(("tumor_id", "cluster_label", "cluster_size", *phi))
        regional.writerow(("tumor_id", "mutation_id", "region_id", "phi", "multiplicity_call"))
        for label, size in enumerate(part.counts):
            groups.writerow((tumor, label, size, *centers[label]))
        for i, mutation in enumerate(result.mutation_ids):
            label = part.labels[i]
            mask = result.informative[i]
            ccf = [v if use else "NA" for v, use in zip(centers[label], mask)]
            wide.writerow((tumor, mutation, label, *ccf))
            for j, region in enumerate(result.region_ids):
                call = _estimate(result.fixed_multiplicity[i, j]) if mask[j] else "NA"
                regional.writerow((tumor, mutation, region, ccf[j], call))


def write_results(tumor_id, result, output_dir):
    """Stage three TSVs once, rolling back only our own links on failure."""
    if not isinstance(tumor_id, str):
        raise ValueError("Tumor ID must be a nonempty safe path component")
    _safe_tumor_id(tumor_id)
    outdir = Path(output_dir)
    paths = {suffix: outdir/(tumor_id+"_"+suffix) for suffix in OUTPUT_SUFFIXES}
    outdir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".clipp2-publication-", dir=outdir.parent) as tmp:
        staged = Path(tmp)
        _write_tables(tumor_id, result, (staged / path.name for path in paths.values()))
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
                    # Concurrent unrelated files may keep the directory nonempty.
                    with suppress(OSError):
                        outdir.rmdir()
            raise
    return paths
