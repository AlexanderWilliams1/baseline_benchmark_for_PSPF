# Wu 2021 baseline benchmark for PSPF

This repository benchmarks **GENELink**, **GRNBoost2**, and **PMF-GRN** for directed TF–target ranking in the Wu 2021 malignant-cell cohort. It uses the frozen PSPF candidate, split, information-visibility and sealed-test evaluation contract, and reports baseline performance alongside the **PSPF v1.6.29 Joint (P+C), 20-seed comparator**.

The formal benchmark protocol is **v1.4.0**. It compares predictive rankings; it does not independently validate regulatory interactions or measure PSPF's edge-level support-source assignments.

## Reproduce the benchmark

1. **[Set up the environment](docs/REPRODUCTION.md#environment).** Use a verified Singularity/Apptainer image, archived Conda environment, or the pinned Python dependency fallback. Check the actual interpreter and bind mounts before running.
2. **[Prepare and verify the Wu/PSPF inputs](docs/DATA_PREPARATION.md).** Obtain Wu malignant-cell expression, raw UMI counts, human TF census, matching PSPF v1.6.29 source/prepared inputs, and completed 20-seed Joint results. **Reuse verified frozen prepared inputs when available**; regeneration is optional and must reproduce their identities.
3. **[Configure and run](docs/REPRODUCTION.md#execute-the-formal-benchmark).** Copy the baseline JSON example to an ignored local config, enter absolute input/output paths, then execute `--preflight`, `--hpo` and `--method all` in order.
4. **[Check the formal output](docs/REPRODUCTION.md#evidence-fairness-reporting).** Require 105 HPO fits, 60 final method–seed runs, a complete manifest, and passed fairness/output audits. Source-only CI is not a substitute for a full Wu reproduction.

The repository contains **code and configuration templates**, not the Wu datasets or completed PSPF model artifacts. Start at step 2 only if the environment is already validated; skip upstream input *rebuilding* if you already have the matching frozen prepared inputs, but do not skip baseline preflight.

## Repository structure

```text
baseline_benchmark_for_PSPF/
├── README.md
├── requirements.txt                   # Baseline environment dependencies
├── config/
│   └── baseline_config.example.json   # Formal 20-seed configuration template
├── grn_baselines/
│   ├── cli.py                          # CLI: preflight, HPO, final, diagnostics
│   ├── config.py                       # Config validation / local paths
│   ├── runner.py                       # Formal execution and acceptance audits
│   ├── formal_v4.py                    # PSPF formal-v4 input/comparator checks
│   ├── pspf_bridge.py                  # Frozen PSPF contract interface
│   ├── hpo_runner.py                   # GENELink + PMF-GRN formal development HPO
│   ├── hpo_pilot.py                    # Optional, nonformal diagnostic HPO
│   ├── pmf_random10.py                # Formal PMF worker and optional Random20 diagnostic
│   ├── hpo_contract.py                 # Frozen HPO/PMF checkpoint policies
│   ├── parallel_runs.py                # Process-isolated formal seed jobs
│   ├── wu_expression.py                # Wu expression alignment
│   ├── raw_counts.py                   # Raw UMI reconstruction and QC
│   ├── methods/                        # GENELink, GRNBoost2, PMF-GRN adapters
│   ├── evaluation/                     # Common sealed-test metrics
│   └── reporting.py                    # Per-seed scores and comparison tables
├── third_party/                        # Pinned upstream method implementations
├── tests/                              # Source/contract/regression tests
├── tools/                              # Maintenance and explicitly isolated historical utilities
│   └── legacy_v1_3_3/                 # Historical result-build/verify/summary scripts
├── docs/
│   ├── DATA_PREPARATION.md             # Required inputs and optional regeneration
│   └── REPRODUCTION.md                 # Environment, protocol, run and acceptance
├── CHECKSUMS.md                        # Historical checksums, not v1.4.0 hashes
├── NOTICE                             # External source and licence attribution
└── .github/workflows/ci.yml           # Self-contained CI tests
```

Local `*.local.json` files, prepared scientific inputs, models, logs and formal results are not committed. The directory tree is a **navigation map**, not a complete listing of every internal module.

## Code architecture

```mermaid
flowchart TD
    CLI["cli.py<br/>command dispatch"]
    CFG["config.py<br/>local configuration"]
    RUN["runner.py<br/>preflight and formal audit"]
    HPO["hpo_runner.py + hpo_contract.py<br/>formal development HPO"]
    PMFW["pmf_random10.py::_fit_formal<br/>formal PMF early-stop worker"]
    DIAG["hpo_pilot.py + pmf_random10.py<br/>explicit optional diagnostics"]
    PSPF["pspf_bridge.py + formal_v4.py<br/>PSPF v1.6.29 contract verification"]
    EXT["External PSPF source<br/>prepared inputs + 20-seed results"]
    DATA["wu_expression.py + raw_counts.py<br/>Wu inputs and QC"]
    PAR["parallel_runs.py<br/>seed-isolated execution"]
    METHODS["methods/*<br/>three baseline adapters"]
    VENDOR["third_party/*<br/>pinned native implementations"]
    REPORT["reporting.py + evaluation/*<br/>sealed metrics and result tables"]

    CLI --> CFG
    CLI --> RUN
    CLI --> HPO
    CLI --> DIAG
    HPO --> PMFW
    EXT --> PSPF
    PSPF --> RUN
    DATA --> RUN
    CFG --> RUN
    CFG --> HPO
    HPO --> METHODS
    PMFW --> METHODS
    RUN --> PAR
    PAR --> METHODS
    VENDOR --> METHODS
    METHODS --> REPORT
    REPORT --> RUN
```

This is a **logical module map**, not an import graph or a claim that HPO and final scoring execute simultaneously. `pmf_random10.py` retains its historical filename for import compatibility, but houses both the formal HPO worker `_fit_formal` and the explicit full-budget Random20 diagnostic. `hpo_pilot.py` is diagnostic only; its PMF SMAC option requires the separate `requirements-pilot-smac.txt` dependency. Neither optional diagnostic supplies the formal selection artifact. Formal runs reuse existing PSPF Joint results: the PSPF source is imported **read-only for contract reconstruction**, but PSPF models are **not retrained** here.

## Benchmark workflow

```mermaid
flowchart TD
    WU["Wu preprocessing<br/>CoGAPS input expression + cell metadata"]
    RAW["Wu raw UMI counts + TF census"]
    PSPF["PSPF v1.6.29<br/>source + frozen Wu prepared inputs"]
    JOINT["Completed PSPF Joint<br/>20-seed sealed predictions"]
    PRE["Preflight<br/>frozen candidate, split, prior and identity checks"]
    HPO["Development-only HPO<br/>GENELink: 15 × 3 = 45 fits<br/>PMF-GRN: 20 × 3 = 60 fits"]
    FIN["Formal baseline training<br/>GENELink + GRNBoost2 + PMF-GRN<br/>20 seeds per method = 60 runs"]
    EVAL["Matched sealed-test evaluation<br/>baseline scores + PSPF Joint comparator"]
    OUT["Four-row performance table<br/>seed metrics + fairness + manifest"]

    WU --> PRE
    RAW --> PRE
    PSPF --> PRE
    JOINT --> PRE
    PRE --> HPO
    HPO --> FIN
    FIN --> EVAL
    JOINT --> EVAL
    EVAL --> OUT
```

GENELink HPO uses **TRRUST development AUPRC**; PMF-GRN HPO uses **held-out stage-visible CollecTRI prior AUPRC**. Neither uses sealed-test labels for selection. GRNBoost2 has no external supervised HPO. The frozen PSPF Joint comparator is read and audited, **not trained** by this pipeline. Details and scientific limitations are in [Reproduction and scientific contract](docs/REPRODUCTION.md).

## Environment setup

The validated study workflow uses Python **3.13.9**. On Linux/HPC, use a matching Singularity/Apptainer image; with Conda, restore the archived environment or install the pinned baseline requirements.

```bash
# Manual Conda fallback
conda create -n baseline-repro python=3.13.9 pip -y
conda activate baseline-repro
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -m "not external" -q
```

For the archived container route, check the real SIF filename, interpreter and bind-mounted paths rather than assuming the example layout matches your server. **[Environment and container instructions](docs/REPRODUCTION.md#environment)**

## Prepare the input files

| Input group | What to provide | Preparation guide |
|---|---|---|
| Wu preprocessed data | `cogaps_input.h5ad` and processed malignant-cell `cell_metadata.csv` | [Wu preprocessing layout](docs/DATA_PREPARATION.md#suggested-workspace-not-a-required-archive-layout) |
| Raw Wu counts and TF census | `Exp_data_UMIcounts.mtx`, `Genes.txt`, raw `Cells.csv`, and `human-tfs.csv` | [Data preparation](docs/DATA_PREPARATION.md) |
| Frozen PSPF input contract | PSPF v1.6.29 code, original generated Wu run configuration, full prepared-input directory | [Reuse or rebuild prepared inputs](docs/DATA_PREPARATION.md#route-a-reuse-frozen-prepared-inputs-preferred) |
| PSPF comparator | Existing 20-seed Wu Joint View A outputs and their manifests/metrics | [PSPF input identity](docs/DATA_PREPARATION.md#configure-baseline-paths) |

Do not substitute the **raw** `Cells.csv` for the processed `cell_metadata.csv`. The `cogaps_input.h5ad` is the expression input to CoGAPS, **not** its posterior A/P matrices. If you must regenerate the PSPF prepared directory, use the frozen evidence and the [PSPF workflow commands](docs/DATA_PREPARATION.md#route-b-regenerate-matching-pspf-prepared-inputs-only-if-necessary), then verify identity against the completed comparator. **[Example workspace and exact JSON path fields](docs/DATA_PREPARATION.md)**

## Run

From the repository root, with validated inputs and the intended Python runtime:

```bash
cp config/baseline_config.example.json config/baseline_config.local.json
# Edit the local JSON: absolute input/PSPF paths, a new in-repo output_dir,
# and historical_reference_results_dir set to "" when no matched reference exists.
python -u -m grn_baselines.cli --config config/baseline_config.local.json --preflight &&
python -u -m grn_baselines.cli --config config/baseline_config.local.json --hpo --genelink-workers 10 --pmf-workers 10 &&
python -u -m grn_baselines.cli --config config/baseline_config.local.json --method all
```

The `--method all` path uses `parallel_workers` for its 60 final jobs; `pmf_final_workers` applies to a **standalone** `--method pmf_grn` run. The PMF-GRN final epoch cap is **10,000 in the example configuration**, separately from its 4,000-epoch HPO policy. Use host-appropriate worker counts and keep logs **outside** the strict formal results directory. **[Full execution, restart rules and single-method runs](docs/REPRODUCTION.md#scheduling-single-method-runs-and-interruption)**

## Check the outputs

```text
<output_dir>/
├── comparison/baseline_performance.tsv
└── audit/
    ├── baseline_seed_metrics.tsv
    ├── sealed_test_scores.tsv.gz
    ├── baseline_metric_differences.tsv
    ├── baseline_fairness_audit.json
    └── run_manifest.json
```

A full run requires `execution_status=COMPLETE`, **60 baseline method–seed results**, and passed fairness/formal-output audits. The comparison table includes PSPF Joint and three baselines. A successful **single-method** run is instead `PARTIAL` by design. **[Acceptance checks](docs/REPRODUCTION.md#evidence-fairness-reporting)**

The formal entry point is `grn_baselines/cli.py`, using `--preflight`, `--hpo`, then `--method all`. Explicit `--hpo-pilot` and `--pmf-random20` are optional diagnostics, not additional formal HPO systems. `run_wu_baselines.ps1` is a legacy wrapper and does not orchestrate HPO. The standalone `tools/legacy_v1_3_3/build_release_results.py`, `tools/legacy_v1_3_3/verify_v1_3_3_delivery.py` and `tools/legacy_v1_3_3/summarize_existing_results.py` retain **historical 1.3.3** assumptions; they are not called by the current formal CLI and should not be used unmodified for a v1.4.0 release. [Historical checksums](CHECKSUMS.md) and [third-party/source attribution](NOTICE) remain available for provenance.

For the upstream framework and input preparation see [PSPF](https://github.com/AlexanderWilliams1/PSPF), [PSPF-CoGAPS](https://github.com/AlexanderWilliams1/PSPF-CoGAPS), and [data_preprocess_for_PSPF](https://github.com/AlexanderWilliams1/data_preprocess_for_PSPF).
