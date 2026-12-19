"""One command for fixed-multiplicity clustering."""
import argparse
import csv
import json
from pathlib import Path
import sys

from . import __version__
from .config import CLONALITY_MODES, DEVICES, SMF_MODES, FitConfig


def build_parser():
    parser = argparse.ArgumentParser(prog="clipp2", allow_abbrev=False,
        description="Estimate multiplicities from reads, then cluster mutations at fixed multiplicity.")
    parser.add_argument("--version", action="version", version=__version__)
    fit = parser.add_subparsers(dest="command", required=True).add_parser(
        "fit", allow_abbrev=False, help="Run one tumor fit.",
        description="Keep SNVs with 0 < empirical CP <= 1.5 in every eligible measured region, then fit jointly.",
        epilog="Only REF/ALT column names and allele values are case-insensitive. Supply one "
               "consistent allele per field, REF different from ALT, or . for unknown. "
               "Control columns such as count_observed and input_excluded require exact case. "
               "Measured ALT=0 at positive depth fails CP for the whole mutation; missing reads "
               "and observed zero-depth pairs do not undergo this filter. "
               "Distance-to-set and direct starts compete by mixture BIC at fixed multiplicities. "
               "Publish contiguous labels in decreasing uncapped CCF (one region) or increasing "
               "distance from all ones (joint; squared distance scaled by total/informative regions). "
               "Equal positions stay together. Maximize occupied intervals, then joint log posterior, "
               "without restricting cuts to centers. Empty intervals retain their fitted centers. "
               "Cluster 0 has CCF 1 in every region. Legacy primary sMF averages "
               "subclonal posterior probabilities, not hard labels. Unresolved selection "
               "exits with code 3 without writing result tables.")
    inputs = fit.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input-dir", type=Path,
                        help="Regional files: harmonize one allele per locus across regions. "
                             "Every locus needs single-state CN "
                             "with major CN >= 1 in every region, even when reads are missing.")
    inputs.add_argument("--input-file", type=Path, help="Canonical tumor TSV, optionally gzip-compressed.")
    fit.add_argument("--output-dir", type=Path, required=True, help="New directory for results.")
    report = fit.add_mutually_exclusive_group()
    report.add_argument("--diagnostics-json", action="store_true",
                        help="Print fit, support and assignment diagnostics as JSON on stdout instead of text.")
    report.add_argument("--clonality-tsv", action="store_true",
                        help="Print selective SNV calls to stdout instead of text. Requires a raw clonality mode.")
    defaults = FitConfig()
    fit.add_argument("--clonality", choices=CLONALITY_MODES, default=defaults.clonality,
                     help="Default: legacy. Use raw-diploid for one region or raw-joint-diploid for multiple "
                          "predeclared regions. Both assert complete measured pre-CP counts (no prior variant "
                          "selection), CN 1/1, known purity and common depth within each region, iid shared "
                          "binary labels and conditionally independent binomial reads with one free CCF vector. "
                          "Research only: KL prediction, projected posterior; primary sMF is null if unavailable or imprecise. "
                          "Use --diagnostics-json for bounds and calls. Cluster TSVs stay contiguous.")
    fit.add_argument("--smf-profile", choices=SMF_MODES, default=defaults.smf_profile,
                     help="Profile clonal mixture weight in high or weak-clonal fits, all fits, "
                          "or none (default: %(default)s). Evidence is not calibrated. "
                          "Use --diagnostics-json for likelihoods and alternative estimates.")
    fit.add_argument("--clonal-evidence", type=Path,
                     help="Single-region clipp2.clonal-count.v1 JSON. A deterministic retained-count "
                          "certificate can bound posterior sMF >95%%; never rewrites the fit or TSVs.")
    fit.add_argument("--gain-research", choices=("bound", "refit"),
                     help="Explicit experimental mode for an independent gain manifest. Report a "
                          "statistical bound and optionally a restricted point refit, not primary sMF.")
    fit.add_argument("--device", choices=DEVICES, default=defaults.device,
                     help="Emission backend (default: %(default)s).")
    fit.add_argument("--max-clusters", type=int, default=defaults.max_clusters,
                     help="Maximum clusters including occupied clonal label 0 (default: %(default)s).")
    fit.add_argument("--cpu-threads", type=int, help="Optional BLAS thread limit.")
    fit.add_argument("--missing-counts", choices=(defaults.missing_counts,), default=defaults.missing_counts,
                     help="Eligible missing reads always receive zero ALT at the regional median depth. "
                          "This assumes absence and favors low CCF.")
    return parser


def _print_calls(result):
    binary = result.binary_clonality
    table = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    table.writerow(("tumor_id", "mutation_id", "raw_p_subclonal", "p_lower", "p_upper", "call", "reason"))
    for i, key in enumerate(binary.mutation_ids):
        table.writerow((result.tumor_id, key, binary.raw_p_subclonal[i],
                        "NA" if binary.p_lower is None else binary.p_lower[i],
                        "NA" if binary.p_upper is None else binary.p_upper[i], binary.call[i], binary.reason[i]))


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.clonality_tsv and args.clonality == "legacy":
        parser.error("--clonality-tsv requires a raw clonality mode")
    if args.gain_research and not args.clonal_evidence:
        parser.error("--gain-research requires --clonal-evidence")
    if args.clonal_evidence and (args.clonality_tsv or not args.clonal_evidence.is_file()):
        parser.error("--clonal-evidence requires a JSON file and text or JSON diagnostics")
    if args.input_dir is not None and not args.input_dir.is_dir():
        parser.error(f"--input-dir must name an existing directory: {args.input_dir}")
    if args.input_file is not None and not args.input_file.is_file():
        parser.error(f"--input-file must name an existing file: {args.input_file}")
    try:
        config = FitConfig(max_clusters=args.max_clusters, cpu_threads=args.cpu_threads,
                           missing_counts=args.missing_counts, device=args.device, smf_profile=args.smf_profile,
                           clonality=args.clonality)
    except ValueError as error:
        parser.error(str(error))
    from .workflow import InfeasiblePartition, SelectionUnresolved, run_workflow
    try:
        result = run_workflow(args.input_dir or args.input_file, args.output_dir, config,
                              clonal_evidence=args.clonal_evidence, gain_research=args.gain_research)
    except (SelectionUnresolved, InfeasiblePartition) as error:
        if args.diagnostics_json:
            print(json.dumps(error.summary, allow_nan=False, default=dict))
        else:
            print(f"{error.summary['selection_status']}: {error}; sMF unavailable. "
                  "No results published.", file=sys.stderr)
        return 3
    if args.diagnostics_json:
        print(result.diagnostics_json())
        return
    if args.clonality_tsv:
        return _print_calls(result)
    print(f"{result.tumor_id}: fitted {len(result.assignment.mutation_ids)}/{result.input_mutations} mutations; "
          f"{result.read_counts['unmeasured_mutations']} without measured reads; "
          f"{result.read_counts['empirical_cp_excluded_mutations']} excluded by empirical CP; "
          f"{result.score.k} clusters selected among qualified orders; BIC {result.score.bic:.6g}; "
          f"{result.read_counts['imputed_pairs']} input pairs imputed.")
    summary, boundary = result.summary, result.partition.diagnostics
    primary = summary["smf_primary"]
    title = "raw primary sMF (posterior)"
    if binary := result.binary_clonality:
        title = "selective sMF (research)"
        print(f"Clonality v1: {binary.estimate_reason}; retained sMF interval: {binary.smf_interval}; "
              f"raw posterior sMF: {summary['smf_posterior']:.8g}; calls: {summary['call_counts']}.")
        if binary.clonal_map_impossible:
            print("No CP-eligible count can win clonal MAP under the fitted weights and centers.")
    print(f"Selection: {summary['selection_status']}; {title}: "
          f"{'NA' if primary is None else format(primary, '.8g')}; "
          f"hard: {summary['smf_hard']:.8g}; weight: {summary['smf_weight']:.8g}; "
          f"clonal floor active: {summary['floor_active']}.")
    print(f"Contiguous posterior labels ({boundary['coordinate']}): "
          f"{boundary['changed_from_occupied']} changes from occupied MAP; "
          f"empty fitted labels: {boundary['empty_labels'].tolist()}.")
    profile = result.smf_profile
    print(f"Evidence for subclonal mixture mass >95%: {profile['status']} ({profile['reason']}).")
    if profile.get("d_selected") is not None:
        print(f"Selected-order likelihood contrast D: {profile['d_selected']:.6g}; "
              f"best null clonal weight: {profile['best_null']['q']:.6g}.")
    if count := result.clonal_count:
        print(f"Clonal count ({count['mode']}): {count['reason']}; "
              f"lower bound: {count['clonal_count_lower']}/{count['n_retained']}; "
              f"proposed value (not a posterior): {count['proposed_value']}.")
        if trial := count.get("refit"):
            print(f"Experimental gain refit: {trial['reason']}; sMF: {trial['smf']}.")
    for row in result.search_diagnostics["orders"]:
        if row["selected"] and row["score_start"] in ("pilot", "pooled_pilot"):
            print(f"K={row['k']} selected from direct start {row['score_start']}.")
        elif reason := row["unavailable_reason"]:
            failures = sorted({entry["reason"] for entry in (*row["starts"], *row["score_attempts"])
                               if "reason" in entry})
            print(f"K={row['k']} unavailable: {reason} ({'; '.join(failures)}).")
    if summary["selection_status"] == "restricted_k1":
        print("WARNING: Only K=1 was allowed. Clonality is imposed by the model.")
    if result.search_diagnostics["unstable_clonal"]:
        print("WARNING: At least one clonal-weight boundary check changed qualification or did not converge.")
    if result.search_diagnostics["weak_clonal"]:
        print("WARNING: C0 is at its weight floor, has at most one expected draw, "
              "or wins no ordinary MAP assignments.")
    conflict = result.search_diagnostics["clonal_conflict"]
    if conflict["reference_outside_clonal_interval"]:
        print("WARNING: The ordered clonal interval excludes the all-ones reference. "
              "The fixed center does not guarantee clonal membership.")
    if conflict["lost_in_publication"]:
        print(f"Of {conflict['likelihood_prefers_clonal']} SNVs favoring C0 by read likelihood, "
              f"{conflict['lost_to_weights']} favor another label after weighting; "
              f"{conflict['lost_in_publication']} are published outside C0.")
    if face := result.search_diagnostics["best_zero_clonal"]:
        print(f"Strongest discarded zero-clonal fit: K={face['k']}, log likelihood "
              f"{face['log_likelihood']:.9g}. Not eligible for selection.")
    support = result.search_diagnostics["support"]
    imputed_only = ((support["measured"] == 0) & (support["imputed"] > 0)).sum()
    if imputed_only:
        print(f"WARNING: {imputed_only} cluster-region coordinates have only imputed reads "
              "among assigned mutations. These are not measured observations.")
    if boundary["excess_cost"] > 0:
        print(f"Contiguous assignment log posterior loss vs ordinary MAP: {boundary['excess_cost']:.6g}.")
    for label, components in result.search_diagnostics["disconnected_regions"].items():
        groups = " | ".join(", ".join(regions) for regions in components)
        print(f"WARNING: Cluster {label} has disconnected measured support ({groups}). "
              "Cross-region CCF pairing may be ambiguous.")


if __name__ == "__main__":
    raise SystemExit(main())
