# CliPP2

CliPP2 clusters mutations across one or more tumor regions by projecting their
uncapped cancer cell fractions (CCFs) onto a set of bounded centers.

## Install

Requires Python 3.10+. From the repository root:

```bash
python -m pip install .
```

CPU (default) needs no compiler or PyTorch. Optional CUDA accelerates binomial
emissions only; geometry runs in NumPy on either device. With an NVIDIA GPU
and compatible toolkit, build for your GPU (example: RTX 3080), then add
`--device cuda` to the command below:

```bash
nvcc -O3 --fmad=false -std=c++17 -arch=sm_86 -Xcompiler -fPIC --shared \
  src/CliPP2/kernel/fixed_emissions.cu -o fixed.so
export CLIPP2_CUDA_LIBRARY="$PWD/fixed.so"
```

## Run

```bash
clipp2 fit --input-dir tumor/ --device cpu --output-dir results/
```

Use a new output directory. `--cpu-threads` limits BLAS threads. Add
`--diagnostics-json` for scores, counts and support on stdout. Unresolved fits
exit with code 3 and publish no tables.

## Input

### Directory

One directory represents one tumor; its region subfolders are fitted jointly:

```text
tumor/
├── region1/
│   ├── snv.txt
│   ├── cna.txt
│   └── purity.txt
└── region2/          # same three files
```

For a single region the three files can also be placed directly in `tumor/`.
Folder names define tumor/region IDs. See the [runnable example](examples/README.md).
Each region requires:

| File | Required contents |
| --- | --- |
| `snv.txt` | `chromosome_index`, `position`, `ref_count`, `alt_count` |
| `cna.txt` | `chromosome_index`, `start_position`, `end_position`, `major_cn`, `minor_cn`, `total_cn` |
| `purity.txt` | One number in `(0, 1]`, without a header |

Use one nonoverlapping, 1-based inclusive CN state per segment. Cover every
locus in every region, including missing reads. Major CN must be positive and
at least minor CN; total CN is their sum. Normal CN is two.

### Alternative: `--input-file tumor.tsv[.gz]`

Supply one row per mutation–region pair with `mutation_id`, `sample_id`,
`alt_count`, `ref_count`, `count_observed` (0/1), `purity`, `segment_id`,
`cn_state_id`, `cn_state_fraction` (1), `allele_a_cn` (major), `allele_b_cn` (minor).
Optional REF/ALT alleles must agree across regions; use exact case for control columns.

## Model

At depth D, ALT count A, purity p and total CN C, compute
`h = A(C − 2 + 2/p)/D`. Multiplicity m is h rounded to nearest (ties to even),
clamped to [1, major CN]. Drop a mutation if any eligible positive-depth
measurement has A = 0 or (3C − 2)A > 3mD. Retain mutations with measured support.
Eligible missing reads (absent locus or `count_observed=0`) contribute zero ALT
at the retained regional median depth, assuming absence. Observed zero depth
and `input_excluded=1` do not contribute.

A separate binomial mixture selects only capacity K, including the fixed
all-ones reference C0. Minimize `−2 log L + (K−1)(R+1) log N` over qualified
orders up to `min(N, --max-clusters)` (default limit 20), using N retained
mutations and R regions. This BIC does not score the reported partition.

Assign each raw vector (h/m, or zero for imputed reads) to its nearest center
by unweighted squared distance on informative coordinates. One region uses
exact dynamic programming; joint fits use multistart masked Lloyd updates,
not a guaranteed global optimum. Centers are bounded to [0,1]; ties favor C0,
then descending lexicographic order.

## Output

`--output-dir` contains exactly these three TSVs, with no subdirectories:

| File | Columns |
| --- | --- |
| `{tumor_id}_mutation_clusters.tsv` | `tumor_id`, `mutation_id`, `cluster_label`, `phi_<region>` for each region |
| `{tumor_id}_cluster_centers.tsv` | `tumor_id`, `cluster_label`, `cluster_size`, `phi_<region>` for each region |
| `{tumor_id}_mutation_region_multiplicity.tsv` | `tumor_id`, `mutation_id`, `region_id`, `phi`, `multiplicity_call` |

C0 is always reported and may be empty. Unused free centers are dropped, so
selected capacity, reported centers and occupied groups can differ. Unsupported
free coordinates and excluded mutation–region CCFs are `NA`. Imputed reads have
no multiplicity call; a valid measured call can survive an input exclusion.

**`fraction_outside_reference` is not biological sMF.** It counts retained
mutations outside C0. In one region all raw CCFs ≥1 go to C0, so the fraction
can underestimate a genuinely high subclonal fraction.

### Optional single-region sMF bound

Use measured counts separately from clustering. Example **only** if purity is
independently known to be at least 0.60, the caller selects exactly ALT ≥5
before CliPP2 filtering, and independent binomial sampling is justified:

```python
from CliPP2 import load_tumor_txt
from CliPP2.smf import SMFDesign, assess_smf

design = SMFDesign(purity_lower=.60, min_alt=5, independent_binomial=True)
evidence = assess_smf(load_tumor_txt("tumor/"), design)
```

The ALT minimum applies to all retained measurements, regardless of CN.
Only measured CN 1/1 loci at depth ≤2,048 with at least two possible ALT
counts after selection and CP filtering contribute evidence. All retained
mutations count in the denominator. With the default per-tumor error budget
of 0.05, `high_supported` requires a one-sided lower bound strictly above
95%. Allocate any purity-bound error within this budget via `nuisance_alpha`.
`indeterminate` does not mean low. Without a justified design, omit it:
`not_assessed` returns no bound. This API neither assigns labels nor writes files.

For research only, `CliPP2.smf.assess_smf_research(data, design)` adds a
jointly calibrated third depth curve. It preserves the default decision
unless `allow_new_high=True` is explicitly chosen before analysis. Expansion
can add false highs. Neither method accounts for unmodeled selection or read bias.

An independent research option, `CliPP2.smf.assess_smf_near(data, design)`,
tests for a narrow near-clonal population. It can raise an indeterminate bound
only to the first count above 95%. Its additional error budget is 0.00001,
including purity uncertainty. Prespecify one method; do not combine results.

For measured diploid depths entirely within 50–150×, the separate research
option `CliPP2.smf.assess_smf_shallow_limited(data, design)` can tighten an
indeterminate lower bound on a 1% grid, capped at 95%. It preserves every
default decision. It does not estimate individual mutation labels.

### Migration to 1.1.0 (diagnostic schema 20)

Version numbering reset from 2.0.0 to 1.1.0. Install this checkout explicitly
with `python -m pip install .`, preferably in a fresh environment.
Python progress callbacks emit provisional `bic_order` scores, then a
`bic_final` event with the post-recovery BIC curve and selection status.

| Earlier interface | Now |
| --- | --- |
| Posterior/MAP sMF, profiles and selective calls | Geometric counts and fraction only; do not pool endpoints |
| `--clonality`, `--clonality-tsv`, `--smf-profile`, `--clonal-evidence`, `--gain-research` | Removed, including corresponding Python settings, evidence arguments and `ClonalityResult` |
| `--missing-counts` / `missing_counts` | Removed; zero ALT is the only imputation policy |
| Multiple assignment objects | `FitResult.partition` for geometry, `FitResult.order` for BIC |

Use [5467a83](https://github.com/yuadamding/CliPP2/commit/5467a830199a9e628bb98bf257fdc8ade5f474f1)
to reproduce legacy outputs.

## Contact

Submit an issue or email yding4@mdanderson.org.
