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
at least minor CN; total CN is their sum. Normal CN is two. Read controls
(`count_observed`, `input_excluded`) belong in `snv.txt`; CN controls
(`normal_cn`, `mapping_genuine`, paired `cn_state_id` and `cn_state_fraction`)
belong in `cna.txt`.
Optional `tumor_id`, `sample_id` and `purity` in either table must match the
tumor folder, region folder and `purity.txt`. For a direct single-region
bundle both IDs are the input folder name.

### Alternative: `--input-file tumor.tsv[.gz]`

Supply one row per mutation–region pair with `mutation_id`, `sample_id`,
`alt_count`, `ref_count`, `count_observed` (0/1), `purity`, `segment_id`,
`cn_state_id`, `cn_state_fraction` (1), `allele_a_cn` (major), `allele_b_cn` (minor).
Each region–segment must have one consistent state ID and CN pair. Optional
`tumor_id` must be constant and agree with `##tumor_id`; otherwise the filename
provides the default. In either format, supplied REF/ALT alleles must agree
across regions. Use exact case for control columns. If both CN conventions
are supplied, `allele_a_cn` must match `major_cn`, `allele_b_cn` must match
`minor_cn`, and `total_cn` must equal their sum.

## Model

At depth D, ALT count A, purity p and total CN C, compute
`h = A(C − 2 + 2/p)/D`. Multiplicity m is h rounded to nearest (ties to even),
clamped to [1, major CN]. Drop a mutation if any eligible positive-depth
measurement has A = 0 or (3C − 2)A > 3mD. Retain mutations with measured support.

The only missing-read policy is `zero_alt`. Eligible missing reads (absent
locus in a regional bundle or `count_observed=0`) contribute zero ALT at the
retained regional median depth, with internal dose one. Unlike measured zeros,
they do not trigger the CP filter. Observed zero depth and `input_excluded=1`
do not contribute.

A separate binomial mixture selects only capacity K, including the fixed
all-ones reference C0. Minimize `−2 log L + (K−1)(R+1) log N` over qualified
orders up to `min(N, --max-clusters)` (default limit 20), using N retained
mutations and R regions. This local likelihood search does not score the
reported partition. A single retained mutation returns `insufficient_n`
unless `--max-clusters 1` explicitly restricts the fit to the reference.

Assign each raw vector (h/m, or zero for imputed reads) to its nearest center
by unweighted squared distance on informative coordinates. One region uses
exact dynamic programming. Joint fits use multistart masked Lloyd updates in a
fixed internal region order derived from the informative masks and raw CCFs.
Centers are bounded to [0,1]. Ties favor C0, then descending lexicographic
center order in those internal coordinates. Results return to public region
order with their canonical free labels. The mixture uses the same geometry
order with observation data resolving identical columns.

With mutation IDs and the numerical environment fixed, renaming regions
does not change cluster labels or selected K. The joint solver still finds
local solutions. Compare older results by membership, not free-cluster IDs.

## Output

`--output-dir` contains exactly these three TSVs, with no subdirectories:

| File | Columns |
| --- | --- |
| `{tumor_id}_mutation_clusters.tsv` | `tumor_id`, `mutation_id`, `cluster_label`, `phi_<region>` for each region |
| `{tumor_id}_cluster_centers.tsv` | `tumor_id`, `cluster_label`, `cluster_size`, `phi_<region>` for each region |
| `{tumor_id}_mutation_region_multiplicity.tsv` | `tumor_id`, `mutation_id`, `region_id`, `phi`, `multiplicity_call` |

C0 is always reported and may be empty. Unused free centers are dropped, so
selected capacity, reported centers and occupied groups can differ. Unsupported
free coordinates are `NA`. Excluded or observed zero-depth pairs have `NA`
for both estimates. Imputed pairs have a fitted CCF but no multiplicity call.
`fraction_outside_reference` counts the fraction assigned outside C0, not
a biological estimate.

Version 1.1.1 uses diagnostic schema 21. For the retired independent sMF
research APIs, see [a21ee9c](https://github.com/yuadamding/CliPP2/commit/a21ee9cf52bac49e5dc409e7ca84db901be70b10).

## Contact

Submit an issue or email yding4@mdanderson.org.
