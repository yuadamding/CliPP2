"""One fit command, with optional diagnostics on stdout."""
import argparse
import json
from pathlib import Path
import sys

from . import __version__
from .config import DEVICES, FitConfig


def build_parser():
    parser = argparse.ArgumentParser(prog="clipp2", allow_abbrev=False)
    parser.add_argument("--version", action="version", version=__version__)
    fit = parser.add_subparsers(dest="command", required=True).add_parser(
        "fit", allow_abbrev=False, help="Fit one tumor.",
        description="BIC selects capacity. Project uncapped CCFs onto bounded centers including C0=1.",
        epilog="A failed empirical CP test (including measured ALT=0 at positive depth) removes "
               "the entire mutation. Eligible missing reads use ALT=0 at regional median depth. "
               "C0 may be empty. The fraction outside C0 is not biological sMF. "
               "Unresolved fits exit with code 3 without publishing tables.")
    inputs = fit.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input-dir", type=Path, help="One tumor with one or more regional inputs.")
    inputs.add_argument("--input-file", type=Path, help="Canonical tumor TSV, optionally gzip-compressed.")
    fit.add_argument("--output-dir", type=Path, required=True, help="New directory for three TSVs.")
    defaults = FitConfig()
    fit.add_argument("--max-clusters", type=int, default=defaults.max_clusters,
                     help="Capacity limit including C0 (default: %(default)s).")
    fit.add_argument("--cpu-threads", type=int, help="Optional BLAS thread limit.")
    fit.add_argument("--device", choices=DEVICES, default=defaults.device,
                     help="Likelihood emissions only; geometry uses NumPy (default: %(default)s).")
    fit.add_argument("--diagnostics-json", action="store_true", help="Print diagnostics as JSON on stdout.")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.input_dir is not None and not args.input_dir.is_dir():
        parser.error(f"--input-dir must name an existing directory: {args.input_dir}")
    if args.input_file is not None and not args.input_file.is_file():
        parser.error(f"--input-file must name an existing file: {args.input_file}")
    from . import ProjectionError, SelectionUnresolved
    from .workflow import _json_value, run_workflow
    try:
        config = FitConfig(max_clusters=args.max_clusters, cpu_threads=args.cpu_threads, device=args.device)
        result = run_workflow(args.input_dir or args.input_file, args.output_dir, config)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
    except (SelectionUnresolved, ProjectionError) as error:
        if args.diagnostics_json:
            details = getattr(error, "summary", dict(projection_status="failed", reason=str(error)))
            print(json.dumps(details, allow_nan=False, default=_json_value))
        else:
            print(f"{error}. No results published.", file=sys.stderr)
        return 3
    if args.diagnostics_json:
        print(result.diagnostics_json())
    else:
        s = result.summary
        print(f"{result.tumor_id}: {s['retained_mutations']}/{result.input_mutations} SNVs; "
              f"K={s['selected_k']} ({s['selection_status']}); {s['center_rows']} centers, "
              f"{s['occupied_k']} occupied; SSE={s['dts_sse']:.8g}.")
        print(f"Fraction outside C0: {s['fraction_outside_reference']:.8g}. Biological sMF not inferred.")
    return 0
