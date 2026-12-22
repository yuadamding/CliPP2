"""Adapt regional SNV/CNA/purity bundles to validated observation rows."""

from bisect import bisect_right
from itertools import pairwise
from operator import itemgetter
from pathlib import Path

from . import TumorTxtError, _identifier, _safe_tumor_id
from .tumor_txt import (_CN_FIELDS, _READ_FIELDS, _check_alleles, _check_cn_aliases, _check_normal_cn,
                        _check_single_state, _flag, _purity, _read_counts, _read_text_table)

_FILES = ("snv.txt", "cna.txt", "purity.txt")
_SNV_COLUMNS = ("chromosome_index", "position", "alt_count", "ref_count")
_CNA_COLUMNS = ("chromosome_index", "start_position", "end_position",
                "major_cn", "minor_cn", "total_cn")


def _regions(path: Path) -> tuple[Path, ...]:
    """One complete root bundle or immediate regional bundles; never recurse."""
    if not path.is_dir():
        raise FileNotFoundError(f"Tumor input directory does not exist: {path}")
    def has_files(folder):
        return any((folder / name).exists() for name in _FILES)

    direct = has_files(path)
    children = tuple(sorted(p for p in path.iterdir() if p.is_dir() and has_files(p)))
    if direct and children:
        raise TumorTxtError(f"{path}: ambiguous mixture of root and regional input files.")
    regions = (path,) if direct else children
    if not regions:
        raise TumorTxtError(f"{path}: expected snv.txt, cna.txt and purity.txt, or regional subfolders.")
    for region in regions:
        missing = [name for name in _FILES if not (region / name).is_file()]
        if missing:
            raise TumorTxtError(f"{region}: missing regional input files: {missing}.")
        _identifier(region.name, name="sample_id")
    return regions


def _integer(value: str, *, name: str, minimum: int = 0) -> int:
    if value == ".":
        raise TumorTxtError(f"{name} may not be missing.")
    if not value.isascii() or not value.isdecimal() or (number := int(value)) < minimum:
        raise TumorTxtError(f"{name} must be an integer >= {minimum}.")
    return number


def _read_region(path, alleles, tumor_id):
    tokens = (path / "purity.txt").read_text(encoding="utf-8").split()
    if len(tokens) != 1:
        raise TumorTxtError(f"{path}/purity.txt must contain exactly one number.")
    purity = _purity(tokens[0], path)

    def check_metadata(row):
        for key, expected in (("tumor_id", tumor_id), ("sample_id", path.name)):
            if key in row and row[key] != expected:
                raise TumorTxtError(f"{path}: conflicting {key}.")
        if "purity" in row and _purity(row["purity"], path) != purity:
            raise TumorTxtError(f"{path}: conflicting purity.")

    _, _, rows = _read_text_table(path / "snv.txt", columns=_SNV_COLUMNS, canonical=False,
                                  forbidden=_CN_FIELDS)
    observations = {}
    for row in rows:
        check_metadata(row)
        locus = (_identifier(row["chromosome_index"], name=f"{path} chromosome_index"),
                 _integer(row["position"], name=f"{path} position", minimum=1))
        if locus in observations:
            raise TumorTxtError(f"{path}: duplicate SNV locus {locus!r}.")
        _check_alleles(row, alleles, f"{locus[0]}:{locus[1]}", path)
        observations[locus] = _read_counts(row, path, _integer)

    _, columns, rows = _read_text_table(path / "cna.txt", columns=_CNA_COLUMNS, canonical=False,
                                        allow_empty=True, forbidden=_READ_FIELDS)
    state_columns = {"cn_state_id", "cn_state_fraction"}
    explicit = state_columns.issubset(columns)
    if not explicit and state_columns.intersection(columns):
        raise TumorTxtError(f"{path}: CNA states require both cn_state_id and cn_state_fraction.")
    intervals = {}
    for row in rows:
        check_metadata(row)
        chrom = _identifier(row["chromosome_index"], name=f"{path} chromosome_index")
        start, end = (_integer(row[name], name=f"{path} {name}", minimum=1)
                      for name in ("start_position", "end_position"))
        major, minor, total = (_integer(row[name], name=f"{path} {name}") for name in ("major_cn", "minor_cn", "total_cn"))
        _check_normal_cn(row, path)
        _check_cn_aliases(row, path, major, minor, canonical=False)
        if start > end or not 1 <= major < 2**63 or major < minor or total != major + minor:
            raise TumorTxtError(f"{path}: invalid CNA interval {chrom}:{start}-{end}; require "
                                "start <= end, positive major_cn >= minor_cn and total_cn = major_cn + minor_cn.")
        segment = f"{chrom}:{start}-{end}"
        if explicit:
            _check_single_state(row, f"{path}: {segment}")
        genuine = _flag(row, "mapping_genuine", "_mapping_genuine")
        intervals.setdefault(chrom, []).append((start, end, segment, (row.get("cn_state_id"), major, minor), genuine))

    for chrom, segments in intervals.items():
        segments.sort()
        if any(right[0] <= left[1] for left, right in pairwise(segments)):
            raise TumorTxtError(f"{path}: overlapping CNA intervals on chromosome {chrom!r}; "
                                "require one CN state per segment.")
    return purity, observations, intervals


def read_region_directory(path: Path):
    """Join harmonized loci across regions; check REF and ALT where supplied."""
    alleles = {}
    regions = {region.name: _read_region(region, alleles, path.name) for region in _regions(path)}
    loci = sorted({locus for _, observations, _ in regions.values() for locus in observations})

    def rows():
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

    return _safe_tumor_id(path.name), rows()
