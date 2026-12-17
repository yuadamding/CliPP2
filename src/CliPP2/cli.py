"""One command for fixed-multiplicity clustering."""
import argparse
from pathlib import Path

from . import __version__
from .config import DEVICES, MISSING_POLICIES, FitConfig


def build_parser():
    parser = argparse.ArgumentParser(prog="clipp2", allow_abbrev=False,
        description="Estimate multiplicities from reads, then cluster mutations at fixed multiplicity.")
    parser.add_argument("--version", action="version", version=__version__)
    fit = parser.add_subparsers(dest="command", required=True).add_parser(
        "fit", allow_abbrev=False, help="Run one tumor fit.",
        description="Keep SNVs with 0 < empirical CP <= 1.5 in every eligible measured region, then fit jointly.",
        epilog="Both formats reserve optional REF/ALT columns for alleles. Names and alleles are "
               "case-insensitive; conflicting alleles are rejected. A dot denotes an unknown allele. "
               "Distance-to-set and direct starts compete by mixture BIC at fixed multiplicities. "
               "Report the fitted centers and occupied MAP assignments, counting assigned mutations "
               "for cluster sizes. Cluster 0 has CCF 1 in every region.")
    inputs = fit.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input-dir", type=Path,
                        help="Regional files: harmonize one allele per locus across regions. "
                             "Every locus needs single-state CN "
                             "with major CN >= 1 in every region, even when reads are missing.")
    inputs.add_argument("--input-file", type=Path, help="Canonical tumor TSV, optionally gzip-compressed.")
    fit.add_argument("--output-dir", type=Path, required=True, help="New directory for results.")
    defaults = FitConfig()
    fit.add_argument("--device", choices=DEVICES, default=defaults.device,
                     help="Emission backend (default: %(default)s).")
    fit.add_argument("--max-clusters", type=int, default=defaults.max_clusters,
                     help="Maximum clusters including occupied clonal label 0 (default: %(default)s).")
    fit.add_argument("--cpu-threads", type=int, help="Optional BLAS thread limit.")
    fit.add_argument("--missing-counts", choices=MISSING_POLICIES, default=defaults.missing_counts,
                     help="Policy for missing counts (default: %(default)s). zero_alt imputes zero ALT "
                          "at the regional median depth, favoring low CCF. Use unobserved to omit "
                          "unavailable reads from the likelihood.")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.input_dir is not None and not args.input_dir.is_dir():
        parser.error(f"--input-dir must name an existing directory: {args.input_dir}")
    if args.input_file is not None and not args.input_file.is_file():
        parser.error(f"--input-file must name an existing file: {args.input_file}")
    try:
        config = FitConfig(max_clusters=args.max_clusters, cpu_threads=args.cpu_threads,
                           missing_counts=args.missing_counts, device=args.device)
    except ValueError as error:
        parser.error(str(error))
    from .workflow import run_workflow
    result = run_workflow(args.input_dir or args.input_file, args.output_dir, config)
    print(f"{result.tumor_id}: fitted {len(result.assignment.mutation_ids)}/{result.input_mutations} mutations; "
          f"{result.read_counts['unmeasured_mutations']} without measured reads; "
          f"{result.read_counts['empirical_cp_excluded_mutations']} excluded by empirical CP; "
          f"{result.score.k} clusters selected among qualified orders; BIC {result.score.bic:.6g}; "
          f"{result.read_counts['imputed_pairs']} input pairs imputed.")
    for row in result.search_diagnostics["orders"]:
        if row["selected"] and row["score_start"] in ("pilot", "pooled_pilot"):
            print(f"K={row['k']} selected from direct start {row['score_start']}.")
        elif reason := row["unavailable_reason"]:
            failures = sorted({entry["reason"] for entry in (*row["starts"], *row["score_attempts"])
                               if "reason" in entry})
            print(f"K={row['k']} unavailable: {reason} ({'; '.join(failures)}).")
    if result.search_diagnostics["biological_capacity"] == 1:
        print("WARNING: Only K=1 was allowed. Clonality is imposed by the model.")
    elif result.search_diagnostics["forced_all_clonal"]:
        print("WARNING: No K>1 qualified. All-clonal output is forced, not evidence against subclones.")
    occupancy = result.partition.diagnostics
    if occupancy["forced_labels"]:
        print(f"WARNING: Occupancy changed {occupancy['forced_labels']} MAP labels "
              f"(forced clonal: {occupancy['forced_clonal']}; log posterior loss: {occupancy['excess_cost']:.6g}).")
    for label, components in result.search_diagnostics["disconnected_regions"].items():
        groups = " | ".join(", ".join(regions) for regions in components)
        print(f"WARNING: Cluster {label} has disconnected measured support ({groups}). "
              "Cross-region CCF pairing may be ambiguous.")


if __name__ == "__main__":
    main()
