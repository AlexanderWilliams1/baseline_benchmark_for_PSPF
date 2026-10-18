# Wu_2021 baseline benchmark 1.3.3

This repository reproduces the Wu_2021 baseline benchmark used with PSPF v1.6.29.
It runs GENELink, GRNBoost2 (Arboreto), and PMF-GRN for seeds `17`, `42`, and
`101` (nine method-seed runs total) and compares them with the audited PSPF
v1.6.29 repeated Joint comparator.

**Version transition:** v1.6.29 is the required comparator identity, not a relabeling of the historical v1.6.28 run. Obtain the genuine, read-only v1.6.29 frozen release, source ZIP, and independently verified repeated Joint artifacts for seeds 17/42/101 before exporting or running preflight. This repository does not ship those materials or claim that v1.6.29 metrics have been reproduced. Missing or incompatible artifacts must fail closed.

Development evaluation selects epochs; the sealed test set is never used for
selection or tuning. The repository preserves the GENELink evaluation-mode fix,
fractional treatment of ties at the precision@100 boundary, and the registered
AUPRC/AUROC definitions.

## Project structure

```text
baseline_benchmark_for_PSPF/
│
├── README.md                         # setup and complete reproduction runbook
├── requirements.txt                  # validated clean reproduction environment
├── run_wu_baselines.ps1              # main PowerShell entry point
│
├── config/
│   └── baseline_config.example.json  # template for local machine paths
│
├── grn_baselines/
│   ├── cli.py                        # Python CLI: preflight, smoke, methods, all
│   ├── runner.py                     # complete benchmark orchestration
│   ├── config.py                     # config loading and hard path contracts
│   ├── contracts.py                  # reproducibility and integrity checks
│   ├── frozen_contract.py            # compact PSPF comparator contract loader
│   ├── pspf_bridge.py                # PSPF comparator bridge
│   ├── pspf_repeated.py              # repeated-seed comparator verification
│   ├── raw_counts.py                 # Wu raw-count loading/alignment
│   ├── wu_expression.py              # Wu expression input handling
│   ├── evaluation/                   # shared metric implementation
│   └── methods/
│       ├── genelink_adapter.py
│       ├── grnboost2_adapter.py
│       └── pmf_grn_adapter.py
│
├── third_party/                      # vendored method source used by adapters
│   ├── arboreto/
│   ├── genelink/
│   └── pmf_grn/
│
├── tools/
│   ├── export_frozen_contract.py     # build/verify compact PSPF v1.6.29 contract
│   ├── recalculate_pspf_evaluation.py# recompute PSPF comparison metrics
│   ├── build_release_results.py
│   └── verify_v1_3_3_delivery.py
│
├── tests/                            # unit and reproducibility-contract tests
└── docs/
    ├── CONTRACT.md                   # detailed comparator-contract documentation
    ├── REPRODUCTION.md               # compact reproduction notes
    └── RELEASE.md
```

# Run and reproduce

Run the steps below from the repository root.

## 1. Get the project

```powershell
git clone https://github.com/AlexanderWilliams1/baseline_benchmark_for_PSPF.git
cd .\baseline_benchmark_for_PSPF
Copy-Item .\config\baseline_config.example.json .\config\baseline_config.local.json
```

For an existing checkout:

```powershell
git pull --ff-only origin main
```

Do not commit `baseline_config.local.json`, raw inputs, generated results,
model files, caches, or machine-specific paths.

## 2. Prepare the software environment

This repository is Python-only. The validated clean reproduction environment is
recorded in `requirements.txt`.

Create a new Conda environment:

```powershell
conda create -n general python=3.13.9 pip -y
conda activate general
python -m pip install -r requirements.txt
python -m pip check
```

The requirements file already declares the PyTorch CPU wheel index and pins:

```text
torch==2.10.0+cpu
torch-geometric==2.7.0
pyro-ppl==1.9.1
```

Verify the main benchmark imports:

```powershell
python -c "import anndata, numpy, pandas, scipy, sklearn, torch, torch_geometric, pyro, dask, distributed; print('baseline environment import check: PASS')"
```

Run the self-contained unit tests:

```powershell
python -m pytest -m "not external" -q
```

The repository intentionally contains no frozen scientific-input payload. The
external frozen-contract tests are excluded from this command.

### External frozen-contract tests

Obtain the immutable, versioned Wu_2021 PSPF v1.6.23 frozen-input archive from
the project Zenodo record, verify its published checksum, and extract the
complete archive outside this checkout. The extracted directory must contain
`manifest.json`, `contract_arrays.npz`, and the five contract TSV files.

```powershell
$env:WU_BASELINE_TEST_FROZEN_ROOT = "C:/path/to/wu_2021_pspf_v1.6.23"
python -m pytest -m external -q
```

The loader verifies every payload-file hash against `manifest.json`; do not
copy the frozen-input payload into this Git repository.

## 3. Configure the local inputs

The benchmark does not contain scientific inputs. Keep all external data and PSPF
artifacts read-only and provide their locations through environment variables.

Edit `config/baseline_config.local.json` only for local paths.

The tracked template expects:

```text
WU_BASELINE_COGAPS_H5AD
WU_BASELINE_WU_PREPROCESSING_ROOT
WU_BASELINE_RAW_UMI_ROOT
WU_BASELINE_CELL_METADATA_CSV
WU_BASELINE_TF_CSV
WU_BASELINE_OUTPUT_DIR
WU_BASELINE_PYTHON

WU_BASELINE_PSPF_FROZEN_ROOT
WU_BASELINE_PSPF_REPEATED_METRICS
WU_BASELINE_PSPF_SOURCE_ZIP
WU_BASELINE_HISTORICAL_RESULTS_DIR
```

Set the corresponding PowerShell environment variables before running. Example:

```powershell
$env:WU_BASELINE_PYTHON = (Get-Command python).Source

$env:WU_BASELINE_COGAPS_H5AD = "C:/path/to/Wu2021/cogaps_input.h5ad"
$env:WU_BASELINE_WU_PREPROCESSING_ROOT = "C:/path/to/preprocessing/Wu2021"
$env:WU_BASELINE_RAW_UMI_ROOT = "C:/path/to/Wu_2021/data"
$env:WU_BASELINE_CELL_METADATA_CSV = "C:/path/to/Wu_2021/data/Cells.csv"
$env:WU_BASELINE_TF_CSV = "C:/path/to/independent_tf_census.csv"

$env:WU_BASELINE_PSPF_FROZEN_ROOT = "C:/path/to/PSPF/v1_6_29"
$env:WU_BASELINE_PSPF_REPEATED_METRICS = "C:/path/to/repeated_seed_metrics.tsv"
$env:WU_BASELINE_PSPF_SOURCE_ZIP = "C:/path/to/PSPF_v1.6.29_source.zip"
$env:WU_BASELINE_HISTORICAL_RESULTS_DIR = "C:/path/to/historical_baseline_results"
$env:WU_BASELINE_OUTPUT_DIR = (Join-Path (Get-Location) "output")
```

Use forward slashes in JSON paths. The benchmark rejects undefined variables,
wrong cohort/version contracts, legacy PSPF comparator versions, duplicate seeds,
and output paths that escape this project directory.

## 4. Export the compact PSPF v1.6.29 contract

This step reads the frozen PSPF release but writes only a compact verified
snapshot inside this checkout.

```powershell
& $env:WU_BASELINE_PYTHON tools/export_frozen_contract.py `
  --frozen-root $env:WU_BASELINE_PSPF_FROZEN_ROOT `
  --repeated-seed-metrics $env:WU_BASELINE_PSPF_REPEATED_METRICS `
  --source-zip $env:WU_BASELINE_PSPF_SOURCE_ZIP `
  --output frozen_contracts/wu_2021_pspf_v1.6.29
```

The source PSPF files remain read-only.

If the compact snapshot already exists, verify it instead of overwriting it:

```powershell
& $env:WU_BASELINE_PYTHON tools/export_frozen_contract.py `
  --verify `
  --frozen-root $env:WU_BASELINE_PSPF_FROZEN_ROOT `
  --repeated-seed-metrics $env:WU_BASELINE_PSPF_REPEATED_METRICS `
  --source-zip $env:WU_BASELINE_PSPF_SOURCE_ZIP `
  --output frozen_contracts/wu_2021_pspf_v1.6.29
```

Detailed contract logic is documented in `docs/CONTRACT.md`.

## 5. Recalculate the PSPF evaluation revision

Create a local evaluation revision from the frozen PSPF predictions and labels:

```powershell
& $env:WU_BASELINE_PYTHON tools/recalculate_pspf_evaluation.py `
  --frozen-root $env:WU_BASELINE_PSPF_FROZEN_ROOT `
  --snapshot frozen_contracts/wu_2021_pspf_v1.6.29 `
  --output pspf_v1.6.29_evaluation_revision
```

This recalculates AUPRC/AUROC and tie-aware precision/recall without modifying
the original PSPF metric files.

## 6. Run preflight

Run:

```powershell
.\run_wu_baselines.ps1 -Preflight
```

A valid configuration must finish with:

```text
PREFLIGHT_PASS
```

and exit code `0`.

Preflight verifies the Wu input alignment, adapter integrity, PSPF v1.6.29
snapshot, repeated Joint comparator, ordered evaluation population, and required
hash identities before training starts.

## 7. Run the complete benchmark

The complete reproduction is:

```powershell
.\run_wu_baselines.ps1 -Method all
```

Do not run individual methods when the goal is complete reproduction.

The `all` entry point runs:

```text
GENELink   × seeds 17, 42, 101
GRNBoost2  × seeds 17, 42, 101
PMF-GRN    × seeds 17, 42, 101
```

for nine method-seed runs total, then verifies the PSPF repeated comparator,
selection/final-refit consistency, fairness checks, and output allowlist.

A complete run finishes with:

```text
execution_status=COMPLETE
```

## 8. Expected outputs

The configured output root contains the formal benchmark outputs, including:

```text
comparison/
└── baseline_performance.tsv

audit/
├── baseline_seed_metrics.tsv
├── sealed_test_scores.tsv.gz
├── baseline_metric_differences.tsv
├── baseline_fairness_audit.json
└── run_manifest.json
```

Interpretation:

- `baseline_performance.tsv`: PSPF plus the three baseline summary rows.
- `baseline_seed_metrics.tsv`: all nine method-seed results.
- `sealed_test_scores.tsv.gz`: ordered sealed-test predictions.
- `baseline_metric_differences.tsv`: new minus historical reference metrics.
- `baseline_fairness_audit.json`: fairness/isolation audit.
- `run_manifest.json`: input hashes, code/config identity, selection epochs,
  final-fit epochs, and execution status.

## 9. Acceptance criteria

A complete reproduction requires all of the following:

```text
environment installation succeeds
unit tests pass
PSPF compact contract verifies
PSPF evaluation revision completes
PREFLIGHT_PASS
9 method-seed runs complete
fairness/output audits pass
execution_status=COMPLETE
```

The registered benchmark seeds are exactly:

```text
17, 42, 101
```

The PSPF comparison uses its audited repeated Joint runs for those same three
seeds. The PSPF primary seed `4217` is not included in that repeated-seed
comparison.

## Reproducibility boundary

The benchmark is intentionally isolated from external mutable state:

- scientific inputs remain read-only;
- PSPF source/results remain read-only;
- generated snapshots, evaluation revisions, runtime caches, and benchmark
  outputs stay inside this checkout;
- no raw inputs or machine-specific local configuration belong in GitHub;
- the test set is never used for model selection;
- source code, model settings, seeds, and evaluation definitions are not changed
  during reproduction.

For contract internals, see `docs/CONTRACT.md`. For release-specific notes, see
`docs/RELEASE.md`.
