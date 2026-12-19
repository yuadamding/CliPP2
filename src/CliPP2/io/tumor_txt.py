"""Load one validated tumor from canonical TSV or regional files."""

import csv
import gzip
from collections import deque
from itertools import islice, product
from pathlib import Path

import numpy as np

from . import TumorTxtError, _finite_float, _identifier, _safe_tumor_id
from .data import TumorData

TUMOR_TXT_SCHEMA = "clipp2.tumor.long.v1"
SCHEMA_COLUMNS = (
    "mutation_id", "sample_id", "alt_count", "ref_count", "count_observed",
    "purity", "segment_id", "cn_state_id", "cn_state_fraction", "allele_a_cn", "allele_b_cn",
)
_READ_FIELDS = {"count_observed", "input_excluded", "alt_count", "ref_count"}
_CN_FIELDS = {"mapping_genuine", "_mapping_genuine", "normal_cn", "cn_state_id", "cn_state_fraction",
              "major_cn", "minor_cn", "total_cn", "allele_a_cn", "allele_b_cn"}
_CONTROLS = _READ_FIELDS | _CN_FIELDS | {"tumor_id", "sample_id", "purity", "segment_cn_states"}


def _canonical_id(metadata, path):
    """Validate optional identity metadata, retaining only the tumor ID."""
    for key, expected in (("schema", TUMOR_TXT_SCHEMA), ("coordinate_system", "1-based-inclusive"),
                          ("missing_value", ".")):
        if key in metadata and metadata[key] != expected:
            raise TumorTxtError(f"{path} {key} must be {expected!r}, not {metadata[key]!r}.")
    for key in ("genome_build", "mutation_key_convention"):
        if key in metadata:
            _identifier(metadata[key], name=key)
    name = path.name
    for suffix in (".gz", ".tsv", ".txt", ".clipp2"):
        if name.lower().endswith(suffix):
            name = name[:-len(suffix)]
    return _safe_tumor_id(metadata.get("tumor_id", name))


def _read_text_table(path, *, columns=SCHEMA_COLUMNS, canonical=True, allow_empty=False, forbidden=()):
    metadata, header, rows = {}, None, deque()
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        for number, raw_line in enumerate(handle, 1):
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            if line.startswith("##"):
                if not canonical or header is not None:
                    raise TumorTxtError(f"{path}:{number}: metadata must precede the canonical header.")
                key, _, value = line[2:].partition("=")
                if not key or key != key.strip() or not value or any(c in line for c in "\t\r\n"):
                    raise TumorTxtError(f"{path}:{number}: metadata must use nonempty ##key=value fields without tabs.")
                if key.lower() == "tumor_id" and key != "tumor_id":
                    raise TumorTxtError(f"{path}:{number}: use ##tumor_id, not ##{key}.")
                if key in metadata:
                    raise TumorTxtError(f"{path}:{number}: duplicate metadata key {key!r}.")
                metadata[key] = value
                continue
            if line.startswith("#"):
                continue
            values = next(csv.reader([line], delimiter="\t", strict=True))
            if header is None:
                if not values or len(set(values)) != len(values) or any(not v or v != v.strip() for v in values):
                    raise TumorTxtError(f"{path}:{number}: invalid, blank or duplicate header columns.")
                header = values
                for name in header:
                    if name.lower() in _CONTROLS and name != name.lower():
                        raise TumorTxtError(f"{path}:{number}: use {name.lower()!r}, not {name!r}; "
                                            "control column names are case-sensitive.")
                misplaced = sorted(set(forbidden).intersection(header))
                if misplaced:
                    raise TumorTxtError(f"{path}: misplaced columns: {misplaced}.")
                if "segment_cn_states" in header:
                    raise TumorTxtError(f"{path}: segment_cn_states is retired; supply one CN state per segment.")
                missing = sorted(set(columns).difference(header))
                if missing:
                    raise TumorTxtError(f"{path} is missing required columns: {missing}.")
                continue
            if values == header:
                raise TumorTxtError(f"{path}:{number}: a second table header was found.")
            if len(values) != len(header):
                raise TumorTxtError(f"{path}:{number}: expected {len(header)} tab-delimited fields, observed {len(values)}.")
            if "" in values:
                raise TumorTxtError(f"{path}:{number}: missing values must be represented by '.'.")
            rows.append(values)
    if header is None:
        raise TumorTxtError(f"{path} does not contain a table header.")
    if not rows and not allow_empty:
        raise TumorTxtError(f"{path} does not contain any tumor rows.")

    if canonical and "tumor_id" in header:
        index = header.index("tumor_id")
        for row in rows:
            tumor = _safe_tumor_id(row[index])
            if metadata.setdefault("tumor_id", tumor) != tumor:
                raise TumorTxtError(f"{path}: conflicting tumor_id values.")

    def records():
        while rows:
            yield dict(zip(header, rows.popleft()))

    return _canonical_id(metadata, path) if canonical else None, header, records()


def _nonnegative_integer(value, *, name):
    numeric = _finite_float(value, name=name)
    integer = round(numeric)
    if numeric < 0.0 or abs(numeric - integer) > 1e-8:
        raise TumorTxtError(f"{name} must be a nonnegative integer.")
    return integer


def _check_normal_cn(row, context):
    if "normal_cn" in row and _finite_float(row["normal_cn"], name=f"{context} normal_cn") != 2:
        raise TumorTxtError(f"{context} normal_cn is fixed at 2.")


def _check_cn_aliases(row, context, major, minor, *, canonical):
    other = (("major_cn", major), ("minor_cn", minor), ("total_cn", major+minor)) if canonical else (
        ("allele_a_cn", major), ("allele_b_cn", minor))
    for name, value in other:
        if name in row and _nonnegative_integer(row[name], name=name) != value:
            raise TumorTxtError(f"{context}: conflicting {name}.")


def _check_single_state(row, context):
    _identifier(row["cn_state_id"], name=f"{context} cn_state_id")
    if _finite_float(row["cn_state_fraction"], name=f"{context} cn_state_fraction") != 1.:
        raise TumorTxtError(f"{context} requires one CN state with cn_state_fraction=1; "
                            "mixed and zero-fraction states are not supported.")


def _purity(value, context):
    purity = _finite_float(value, name=f"{context} purity")
    if not 0. < purity <= 1.:
        raise TumorTxtError(f"{context} purity must lie in (0, 1].")
    return purity


def _flag(row, *names, default=True):
    values = {row[key] for key in names if key in row}
    if not values <= {"0", "1"}:
        raise TumorTxtError(f"{names[0]} must be an explicit 0 or 1.")
    if len(values) > 1:
        raise TumorTxtError("Genuine-mapping provenance columns disagree.")
    return "1" in values if values else default


def _read_counts(row, context, integer):
    observed = _flag(row, "count_observed")
    alt, ref = (0 if not observed and row[key] == "." else integer(row[key], name=f"{context} {key}")
                for key in ("alt_count", "ref_count"))
    return alt, alt + ref, observed, _flag(row, "input_excluded", default=False)


def _check_alleles(row, seen, mutation, context):
    """Check each supplied REF/ALT alias; a dot supplies no identity evidence."""
    for column, value in row.items():
        field = column.upper()
        if field in ("REF", "ALT") and value != ".":
            base = value.upper()
            if "," in base or base != base.strip():
                raise TumorTxtError(f"{context}: expected a single {field} allele at {mutation}.")
            if seen.setdefault((mutation, field), base) != base:
                raise TumorTxtError(f"{context}: conflicting {field} at {mutation}; "
                                    "use distinct canonical mutation IDs for different alleles.")
            other = "REF" if field == "ALT" else "ALT"
            if seen.get((mutation, other)) == base:
                raise TumorTxtError(f"{context}: REF and ALT must differ at {mutation}.")


def _normalize_row(row, alleles, *, row_number):
    context = f"row {row_number}"
    mutation_id = _identifier(row["mutation_id"], name=f"{context} mutation_id")
    _check_alleles(row, alleles, mutation_id, context)
    sample_id = _identifier(row["sample_id"], name=f"{context} sample_id")
    counts = _read_counts(row, context, _nonnegative_integer)
    purity = _purity(row["purity"], context)
    _check_normal_cn(row, context)
    _check_single_state(row, context)
    allele_a, allele_b = (_nonnegative_integer(row[key], name=f"{context} {key}")
                          for key in ("allele_a_cn", "allele_b_cn"))
    if allele_a < 1 or allele_a >= 2**63 or allele_a < allele_b:
        raise TumorTxtError(f"{context} requires representable integer 1 <= allele_a_cn < 2**63 and allele_a_cn >= allele_b_cn.")
    _check_cn_aliases(row, context, allele_a, allele_b, canonical=True)
    segment_id = _identifier(row["segment_id"], name=f"{context} segment_id")
    genuine = _flag(row, "mapping_genuine", "_mapping_genuine")
    return mutation_id, sample_id, purity, segment_id, (row["cn_state_id"], allele_a, allele_b), counts, genuine


def _prepare(tumor_id, parsed):
    rows, segments, purities = {}, {}, {}
    for mutation, region, purity, segment_id, state, counts, genuine in parsed:
        unit = mutation, region
        if unit in rows:
            raise TumorTxtError(f"One canonical observation is required per mutation/sample pair: {unit!r}.")
        segment = region, segment_id
        if segments.setdefault(segment, state) != state:
            raise TumorTxtError(f"CN state is inconsistent within region/segment {segment!r}.")
        if purities.setdefault(region, purity) != purity:
            raise TumorTxtError(f"purity must be constant across sample {region!r}.")
        rows[unit] = (*counts, *state[1:], genuine)

    mutations = tuple(sorted({mutation for mutation, _ in rows}))
    regions = tuple(sorted(purities))
    if len(rows) != len(mutations) * len(regions):
        absent = (pair for pair in product(mutations, regions) if pair not in rows)
        missing = list(islice(absent, 5))
        raise TumorTxtError(f"Every mutation/sample pair must be represented; missing examples: {missing}.")

    dtype = [("alt_counts", float), ("total_counts", float), ("count_observed", bool),
             ("input_excluded", bool), ("major_cn", float), ("minor_cn", float), ("mapping_genuine", bool)]
    cells = (rows.pop(key) for key in product(mutations, regions))
    grid = np.fromiter(cells, dtype=dtype, count=len(rows)).reshape(len(mutations), len(regions))
    del rows, cells, segments
    return TumorData(tumor_id, mutations, regions, purity=np.broadcast_to([purities[r] for r in regions], grid.shape),
                     **{name: grid[name] for name in grid.dtype.names})


def load_tumor_txt(path: str | Path) -> TumorData:
    """Validate the full input, filter measured empirical CP, then resolve missing reads."""
    path = Path(path).resolve()
    if path.is_dir():
        from .region_files import read_region_directory
        tumor_id, rows = read_region_directory(path)
    else:
        tumor_id, _, source = _read_text_table(path)
        alleles = {}
        rows = (_normalize_row(row, alleles, row_number=n) for n, row in enumerate(source, 1))
    return _prepare(tumor_id, rows)
