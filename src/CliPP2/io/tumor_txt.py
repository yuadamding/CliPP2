"""Load one validated tumor from canonical TSV or regional files."""

from bisect import bisect_right
import csv
import gzip
from contextlib import closing
from itertools import islice, pairwise, product
from operator import itemgetter
from pathlib import Path

import numpy as np

from . import TumorTxtError, _finite_float, _identifier, _safe_tumor_id
from .data import TumorData

TUMOR_TXT_SCHEMA = "clipp2.tumor.long.v1"
SCHEMA_COLUMNS = (
    "mutation_id", "sample_id", "alt_count", "ref_count", "count_observed",
    "purity", "segment_id", "cn_state_id", "cn_state_fraction", "allele_a_cn", "allele_b_cn",
)
_FILES = ("snv.txt", "cna.txt", "purity.txt")
_SNV_COLUMNS = ("chromosome_index", "position", "alt_count", "ref_count")
_CNA_COLUMNS = ("chromosome_index", "start_position", "end_position",
                "major_cn", "minor_cn", "total_cn")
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


def _records(path, columns, *, metadata=None, forbidden=(), allow_empty=False):
    """Stream one record per line. Canonical rows update the shared identity metadata."""
    header, seen = None, False
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        for number, raw_line in enumerate(handle, 1):
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            if header is None and "\ufeff" in line:
                raise TumorTxtError(f"{path}:{number}: a UTF-8 BOM is only allowed once, at file start.")
            if line.startswith("##"):
                if metadata is None or header is not None:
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
            try:
                values = next(csv.reader([line], delimiter="\t", strict=True))
            except csv.Error as exc:
                raise TumorTxtError(f"{path}:{number}: {exc}") from exc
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
                if columns == _CNA_COLUMNS and ("cn_state_id" in header) != ("cn_state_fraction" in header):
                    raise TumorTxtError(f"{path}: CNA states require both cn_state_id and cn_state_fraction.")
                continue
            if values == header:
                raise TumorTxtError(f"{path}:{number}: a second table header was found.")
            if len(values) != len(header):
                raise TumorTxtError(f"{path}:{number}: expected {len(header)} tab-delimited fields, observed {len(values)}.")
            if "" in values:
                raise TumorTxtError(f"{path}:{number}: missing values must be represented by '.'.")
            row = dict(zip(header, values))
            if metadata is not None and "tumor_id" in row:
                tumor = _safe_tumor_id(row["tumor_id"])
                if metadata.setdefault("tumor_id", tumor) != tumor:
                    raise TumorTxtError(f"{path}: conflicting tumor_id values.")
            seen = True
            yield row
    if header is None:
        raise TumorTxtError(f"{path} does not contain a table header.")
    if not seen and not allow_empty:
        raise TumorTxtError(f"{path} does not contain any tumor rows.")


def _nonnegative_integer(value, *, name):
    numeric = _finite_float(value, name=name)
    integer = round(numeric)
    if numeric < 0.0 or abs(numeric - integer) > 1e-8:
        raise TumorTxtError(f"{name} must be a nonnegative integer.")
    return integer


def _cn_state(row, context, *, canonical):
    """Parse the primary CN names for this format and check any aliases."""
    if canonical:
        major, minor = (_nonnegative_integer(row[k], name=f"{context} {k}") for k in ("allele_a_cn", "allele_b_cn"))
        aliases = ("major_cn", major), ("minor_cn", minor), ("total_cn", major+minor)
    else:
        major, minor = (_integer(row[k], name=f"{context} {k}") for k in ("major_cn", "minor_cn"))
        if _integer(row["total_cn"], name=f"{context} total_cn") != major + minor:
            raise TumorTxtError(f"{context}: require total_cn = major_cn + minor_cn.")
        aliases = ("allele_a_cn", major), ("allele_b_cn", minor)
    if not 1 <= major < 2**63 or major < minor:
        raise TumorTxtError(f"{context}: require positive major_cn < 2**63 and major_cn >= minor_cn.")
    if "normal_cn" in row and _finite_float(row["normal_cn"], name=f"{context} normal_cn") != 2:
        raise TumorTxtError(f"{context} normal_cn is fixed at 2.")
    for name, value in aliases:
        if name in row and _nonnegative_integer(row[name], name=name) != value:
            raise TumorTxtError(f"{context}: conflicting {name}.")
    if "cn_state_id" in row:
        _identifier(row["cn_state_id"], name=f"{context} cn_state_id")
        if _finite_float(row["cn_state_fraction"], name=f"{context} cn_state_fraction") != 1.:
            raise TumorTxtError(f"{context} requires one CN state with cn_state_fraction=1.")
    return (row.get("cn_state_id"), major, minor), _flag(row, "mapping_genuine", "_mapping_genuine")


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
    state, genuine = _cn_state(row, context, canonical=True)
    segment_id = _identifier(row["segment_id"], name=f"{context} segment_id")
    return mutation_id, sample_id, purity, segment_id, state, counts, genuine


def _regions(path: Path) -> tuple[Path, ...]:
    """One complete root bundle or immediate regional bundles; never recurse."""
    def has_files(folder):
        return any((folder / name).exists() for name in _FILES)

    direct = has_files(path)
    children = tuple(sorted(p for p in path.iterdir() if p.is_dir() and has_files(p)))
    if direct and children:
        raise TumorTxtError(f"{path}: ambiguous mixture of root and regional input files.")
    regions = (path,) if direct else children
    if not regions:
        raise TumorTxtError(f"{path}: expected snv.txt, cna.txt and purity.txt, or regional subfolders.")
    read_sources = {}
    for region in regions:
        missing = [name for name in _FILES if not (region / name).is_file()]
        if missing:
            raise TumorTxtError(f"{region}: missing regional input files: {missing}.")
        _identifier(region.name, name="sample_id")
        # Follow directory and file aliases. CN and purity files may be shared.
        snv = region / "snv.txt"
        info = snv.stat()
        key = (info.st_dev, info.st_ino) if info.st_ino else snv.resolve(strict=True)
        if key in read_sources:
            raise TumorTxtError(f"{path}: regions {read_sources[key]!r} and {region.name!r} "
                                "refer to the same snv.txt; supply independent regional reads.")
        read_sources[key] = region.name
    return regions


def _integer(value: str, *, name: str, minimum: int = 0) -> int:
    if value == ".":
        raise TumorTxtError(f"{name} may not be missing.")
    if not value.isascii() or not value.isdecimal() or (number := int(value)) < minimum:
        raise TumorTxtError(f"{name} must be an integer >= {minimum}.")
    return number


def _read_region(path, alleles, tumor_id):
    tokens = (path / "purity.txt").read_text(encoding="utf-8-sig").split()
    if len(tokens) != 1:
        raise TumorTxtError(f"{path}/purity.txt must contain exactly one number.")
    purity = _purity(tokens[0], path)

    def check_metadata(row):
        for key, expected in (("tumor_id", tumor_id), ("sample_id", path.name)):
            if key in row and row[key] != expected:
                raise TumorTxtError(f"{path}: conflicting {key}.")
        if "purity" in row and _purity(row["purity"], path) != purity:
            raise TumorTxtError(f"{path}: conflicting purity.")

    observations = {}
    with closing(_records(path / "snv.txt", _SNV_COLUMNS, forbidden=_CN_FIELDS)) as source:
        for row in source:
            check_metadata(row)
            locus = (_identifier(row["chromosome_index"], name=f"{path} chromosome_index"),
                     _integer(row["position"], name=f"{path} position", minimum=1))
            if locus in observations:
                raise TumorTxtError(f"{path}: duplicate SNV locus {locus!r}.")
            _check_alleles(row, alleles, f"{locus[0]}:{locus[1]}", path)
            observations[locus] = _read_counts(row, path, _integer)

    intervals = {}
    with closing(_records(path / "cna.txt", _CNA_COLUMNS, allow_empty=True, forbidden=_READ_FIELDS)) as source:
        for row in source:
            check_metadata(row)
            chrom = _identifier(row["chromosome_index"], name=f"{path} chromosome_index")
            start, end = (_integer(row[name], name=f"{path} {name}", minimum=1)
                          for name in ("start_position", "end_position"))
            segment = f"{chrom}:{start}-{end}"
            if start > end:
                raise TumorTxtError(f"{path}: invalid CNA interval {segment}, require start <= end.")
            state, genuine = _cn_state(row, f"{path}: {segment}", canonical=False)
            intervals.setdefault(chrom, []).append((start, end, segment, state, genuine))

    for chrom, segments in intervals.items():
        segments.sort()
        if any(right[0] <= left[1] for left, right in pairwise(segments)):
            raise TumorTxtError(f"{path}: overlapping CNA intervals on chromosome {chrom!r}; "
                                "require one CN state per segment.")
    return purity, observations, intervals


def _region_rows(path, alleles):
    """Join harmonized loci across regions; check REF and ALT where supplied."""
    regions = {region.name: _read_region(region, alleles, path.name) for region in _regions(path)}
    loci = sorted({locus for _, observations, _ in regions.values() for locus in observations})

    for sample, (purity, observations, intervals) in regions.items():
        for chrom, position in loci:
            segments = intervals.get(chrom, ())
            idx = bisect_right(segments, position, key=itemgetter(0)) - 1
            if idx < 0 or position > segments[idx][1]:
                raise TumorTxtError(f"{path}: input_missing CN segment for mutation {chrom}:{position} "
                                    f"in sample {sample!r}; supply an inclusive covering CNA interval.")
            _, _, segment, state, genuine = segments[idx]
            counts = observations.pop((chrom, position), (0, 0, False, False))
            yield f"{chrom}:{position}", sample, purity, segment, state, counts, genuine


def load_tumor_txt(path: str | Path) -> TumorData:
    """Validate a canonical TSV or regional bundle and align its observation grid."""
    path = Path(path).resolve()
    alleles, metadata = {}, {}
    bundle = path.is_dir()
    source = _region_rows(path, alleles) if bundle else _records(path, SCHEMA_COLUMNS, metadata=metadata)
    rows, segments, purities = {}, {}, {}
    with closing(source):
        parsed = source if bundle else (_normalize_row(row, alleles, row_number=n) for n, row in enumerate(source, 1))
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

    tumor_id = _safe_tumor_id(path.name) if bundle else _canonical_id(metadata, path)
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
