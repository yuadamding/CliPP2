"""Publish only the validated geometric partition."""
from contextlib import suppress
import csv
from math import isnan
import os
from pathlib import Path
import tempfile

import numpy as np

from . import _safe_tumor_id


OUTPUT_SCHEMA = 21
OUTPUT_SUFFIXES = ("mutation_clusters.tsv", "cluster_centers.tsv",
                   "mutation_region_multiplicity.tsv")


def _rows(tumor, result, suffix):
    part = result.partition
    centers = part.centers.copy()
    centers[1:][part.support[1:] == 0] = np.nan
    phi = tuple("phi_" + r for r in result.region_ids)
    if suffix == OUTPUT_SUFFIXES[1]:
        yield "tumor_id", "cluster_label", "cluster_size", *phi
        for label, size in enumerate(part.counts):
            yield tumor, label, size, *centers[label]
        return
    wide = suffix == OUTPUT_SUFFIXES[0]
    if wide:
        yield "tumor_id", "mutation_id", "cluster_label", *phi
    else:
        yield "tumor_id", "mutation_id", "region_id", "phi", "multiplicity_call"
    for i, mutation in enumerate(result.mutation_ids):
        label = part.labels[i]
        ccf = np.where(result.informative[i], centers[label], np.nan)
        if wide:
            yield tumor, mutation, label, *ccf
        else:
            for j, region in enumerate(result.region_ids):
                call = result.fixed_multiplicity[i, j] if result.informative[i, j] else np.nan
                yield tumor, mutation, region, ccf[j], call


def _write_table(path, tumor, result, suffix):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        for row in _rows(tumor, result, suffix):
            writer.writerow(("NA" if isnan(v) else format(v, ".17g")) if isinstance(v, (float, np.floating)) else v
                            for v in row)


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
        for suffix, path in paths.items():
            _write_table(staged / path.name, tumor_id, result, suffix)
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
