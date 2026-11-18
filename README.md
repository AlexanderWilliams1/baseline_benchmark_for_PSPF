# Wu 2021 Baseline Benchmark for PSPF

This repository provides a reproducible benchmark of three gene regulatory network (GRN) inference methods, **GENELink**, **GRNBoost2**, and **PMF-GRN**, on the Wu 2021 malignant-epithelial-cell dataset used by the **GRN Predictions Source Provenance Framework (PSPF)**. It evaluates baseline predictions within the matched PSPF candidate, split, and sealed-test evaluation framework and reports their performance alongside the frozen PSPF v1.6.29 Joint (P+C) comparator.

The repository preserves method-specific training and model-selection procedures while enforcing the same frozen evaluation population and leakage controls. It records source and input identities, hyperparameter search decisions, seed-level predictions, and the final fairness audit. The baseline models provide **predictive-ranking comparisons**; the PSPF support-source audit is a distinct research objective. This benchmark does not claim that a high-scoring predicted edge is an experimentally verified regulatory interaction.

Scientific input datasets and large results are distributed separately from the source code. For the underlying support-provenance framework, see [PSPF](https://github.com/AlexanderWilliams1/PSPF); for the upstream expression-program construction, see [PSPF-CoGAPS](https://github.com/AlexanderWilliams1/PSPF-CoGAPS).

## Repository structure

```text
baseline_benchmark_for_PSPF/
├── README.md                          # Project overview and complete reproduction guide
├── LICENSE
├── NOTICE
├── CHECKSUMS.md                       # Release checksum information
├── requirements.txt                   # Pinned baseline Python packages
├── requirements-pilot-smac.txt        # Optional historical pilot dependencies
├── run_wu_baselines.ps1               # Legacy PowerShell preflight/method wrapper
├── config/
│   └── baseline_config.example.json   # Copy and edit as baseline_config.local.json
├── grn_baselines/
│   ├── cli.py                          # Existing command-line interface
│   ├── config.py                       # Local JSON validation and path resolution
│   ├── runner.py                       # Preflight, benchmark and final audits
│   ├── parallel_runs.py                # Final method-by-seed process execution
│   ├── seed_protocol.py                # Formal 20-seed roster and protocol identity
│   ├── hpo_runner.py                   # Formal GENELink and PMF-GRN HPO
│   ├── hpo_contract.py                 # Frozen HPO search and selection checks
│   ├── pmf_random10.py                 # PMF worker implementation (historical filename)
│   ├── pmf_prior_metric.py             # Held-out-prior metric implementation
│   ├── formal_v4.py                    # PSPF v1.6.29 formal-v4 input bridge
│   ├── pspf_bridge.py                  # PSPF comparator and provenance checks
│   ├── pspf_repeated.py                # PSPF repeated-result verification
│   ├── frozen_contract.py              # Frozen candidate/split/prior snapshot
│   ├── contracts.py                    # Contract and artifact integrity utilities
│   ├── adapter_integrity.py            # Original-method source integrity checks
│   ├── wu_expression.py                # Wu expression input handling
│   ├── raw_counts.py                   # Raw UMI-count reconstruction and QC
│   ├── negative_sampling.py            # GENELink matched negative sampling
│   ├── reporting.py                    # Metric tables and output aggregation
│   ├── regression.py                   # Comparison with reference results
│   ├── smoke.py                        # Self-contained smoke checks
│   ├── evaluation/
│   │   ├── common_evaluator.py         # Shared evaluation population and metrics
│   │   └── exact_metrics.py            # Registered exact metric definitions
│   └── methods/
│       ├── genelink_adapter.py         # GENELink training/scoring adapter
│       ├── grnboost2_adapter.py        # GRNBoost2 training/scoring adapter
│       ├── pmf_grn_adapter.py          # PMF-GRN training/scoring adapter
│       └── pmf_native_selection.py     # PMF final checkpoint selection
├── third_party/
│   ├── THIRD_PARTY_MANIFEST.json       # Source identities and attribution
│   ├── arboreto/                       # GRNBoost2 implementation
│   ├── genelink/                       # GENELink implementation
│   └── pmf_grn/                        # PMF-GRN implementation
├── tools/
│   ├── export_frozen_contract.py       # Frozen contract export/verification utility
│   ├── recalculate_pspf_evaluation.py  # PSPF comparison evaluation utility
│   ├── build_release_results.py        # Release results assembly
│   ├── summarize_existing_results.py   # Existing results summary
│   └── verify_v1_3_3_delivery.py        # Historical delivery verifier
├── tests/                              # Code, scientific-contract and regression tests
├── docs/
│   ├── CONTRACT.md                     # Candidate, evidence and isolation contract
│   ├── FORMAL_HPO_20261022.md          # Current formal HPO protocol
│   ├── ORIGINAL_METHOD_HPO.md          # Original-method HPO design context
│   ├── HPO_PILOT_20261019.md           # Historical pilot documentation
│   ├── PMF_RANDOM10_FULL4000.md        # Historical filename; Random20 trial protocol
│   ├── REPRODUCTION.md                 # Short reproduction checklist
│   └── RELEASE.md                      # Release notes
└── .github/                            # Continuous integration checks
```

Local configuration, scientific inputs, restored environments, trained models and generated results are **not committed** to the repository. The directory layout above describes tracked source files; it does not imply that the external study data are included.

## Workflow

```text
Wu malignant-cell expression + raw UMI counts + TF census
                       +
Verified PSPF v1.6.29 prepared inputs and 20-seed Joint results
                       |
                       v
             Frozen contract / preflight
                       |
                       v
          Development-only hyperparameter search
          GENELink: 15 configs × 3 seeds = 45 fits
          PMF-GRN: 20 configs × 3 seeds = 60 fits
          GRNBoost2: no external supervised HPO
                       |
                 fixed selection
                       v
       Final baseline evaluation: 3 methods × 20 seeds
                       |
                       v
       Sealed-test scores, metrics and fairness audit
                       |
                       v
         Formal output manifest and comparison table
```

Hyperparameters are chosen using development-only objectives, not sealed-test labels. PMF-GRN searches 20 **unique** configurations sampled with a fixed search seed from an expanded 96-combination space; the 60 HPO fits retain their frozen 4,000-epoch maximum. **Formal final PMF-GRN training is separately configurable:** the example configuration explicitly sets `pmf_grn.final_max_epochs` to **10,000** (and it may later be raised, e.g. to 20,000). This field is required at runtime; a missing field fails closed rather than silently falling back to the historical 4,000-epoch budget. MLL checkpoint selection remains at 100-epoch intervals, with a minimum of 1,000 epochs and a 500-epoch patience. The existing `pmf_grn.epochs=4000` stays unchanged as part of the frozen historical HPO settings. `final_max_epochs` does not enter the old HPO identity hash, so the same authenticated HPO selection artifact can be reused; it **does** enter the final seed-shard/run identity, so different budgets cannot silently share results. Preserve old final-run outputs separately; a 10,000-epoch result is a new formal training protocol, not a rewrite of the old 4,000-epoch run. See [the formal HPO protocol](docs/FORMAL_HPO_20261022.md) for the frozen grids, seeds, selection criteria and limitations of the expanded search.

# Reproduction guide

Follow **Step 1 → Step 2 → Step 3 → Step 4 → Step 5**. Step 2 provides alternative environments; use only the execution commands for the environment you selected. All paths shown below are placeholders, **not paths from the authors' computer or server**.

## Step 1. Get the source code and matching scientific inputs

### 1.1 Download the published code

New checkout:

```bash
git clone https://github.com/AlexanderWilliams1/baseline_benchmark_for_PSPF.git
cd baseline_benchmark_for_PSPF
```

Existing checkout, **after the reviewed release has been merged into `main`**:

```bash
git switch main
git pull --ff-only origin main
```

For a manuscript-associated release, retain the exact commit or tag used for reproduction:

```bash
git rev-parse HEAD
```

### 1.2 Obtain the frozen inputs

A simple arrangement is to place the checkout and external inputs under one shared workspace, with inputs outside the checkout. The inputs are not downloaded by the code. Follow the release's cited study-data record and the corresponding [PSPF](https://github.com/AlexanderWilliams1/PSPF) and [preprocessing repository](https://github.com/AlexanderWilliams1/data_preprocess_for_PSPF) instructions. Obtain matching, authorized **Wu malignant-only** preprocessing, raw UMI counts, independent human TF census, PSPF v1.6.29 source/prepared inputs, and PSPF's verified 20-seed Joint result artifacts. Check the release identifiers and published checksums; do not mix PSPF v1.6.28 with v1.6.29 results.

An illustrative directory layout (all names are placeholders) is:

```text
workspace/
├── baseline_benchmark_for_PSPF/                 # Git checkout
├── baseline-image.sif                           # Singularity route only
└── study_inputs/                                # Outside the Git checkout
    ├── data/
    │   ├── preprocessed/
    │   │   ├── cogaps_input.h5ad
    │   │   ├── cell_metadata.csv                 # processed malignant cells, barcode ordered
    │   │   └── human-tfs.csv
    │   └── raw/Wu/Data_Wu2021_Breast/
    │       ├── Exp_data_UMIcounts.mtx
    │       ├── Genes.txt
    │       └── Cells.csv                         # raw-cell index, not processed metadata
    └── pspf/
        ├── PSPF/grn_audit/_frozen_core.py
        ├── PSPF/external_inputs/formal_20261015/wu_2021/
        ├── PSPF/configs/formal_20261015/wu_2021.base.json
        └── results/wu_2021/                    # matching PSPF v1.6.29 seed results
```

This tree is an **example arrangement**, not an asserted download-archive structure. Keep these inputs read-only and outside the checkout.

## Step 2. Set up the software environment (choose one route)

### Option A. Singularity / Apptainer image (recommended for Linux/HPC)

**A1. Download the archived environment.** Obtain the baseline `.sif` image from the [Zenodo environment record](https://doi.org/10.5281/zenodo.23060002), shared with the archived Conda environment. Use the **actual file entry and checksum** on the record; do not infer the SIF filename from this README. The author-supplied image was used with `singularity exec` on a Linux HPC server.

**A2. Verify the local image and runtime.** Choose whichever executable is installed on the host (`singularity` or `apptainer`). Examples below use `singularity`:

```bash
command -v singularity
singularity inspect /path/to/workspace/baseline-image.sif
singularity exec /path/to/workspace/baseline-image.sif python --version
singularity exec /path/to/workspace/baseline-image.sif \
  python -c 'import numpy, torch, pyro, anndata, sklearn; print("IMPORT PASS")'
```

**A3. Make sure the input and output paths are visible inside the container.** In Step 4, use `--bind /path/to/workspace:/path/to/workspace` for the shared filesystem containing the checkout and scientific inputs, or specify additional bind mounts if they reside on different filesystems. Host Conda is not needed for this option.

### Option B. Archived Conda environment (native Python)

**B1.** Obtain the matching archived Conda environment from the [Zenodo environment record](https://doi.org/10.5281/zenodo.23060002).

**B2.** Restore it according to the **archive's actual format** and the instructions accompanying that artifact. Do not substitute an unpinned reinstall while claiming byte-identical environment recovery.

**B3.** Activate the environment and verify:

```bash
python --version
python -c 'import numpy, torch, pyro, anndata, sklearn; print("IMPORT PASS")'
python -m pip check
```

Record the absolute path reported by `which python` (Linux) or `Get-Command python` (PowerShell) for the JSON in Step 3.

### Option C. Manual Conda environment (fallback)

**C1. Create the baseline environment:**

```bash
conda create -n baseline-repro python=3.13.9 pip -y
conda activate baseline-repro
```

**C2. Install pinned dependencies:**

```bash
python -m pip install -r requirements.txt
python -m pip check
```

**C3. Verify Python and tests:**

```bash
python -c 'import numpy, torch, pyro, anndata, sklearn; print("IMPORT PASS")'
python -m pytest -m 'not external' -q
```

This reconstructs the specified Python dependencies but is not a claim of byte identity with the archived container. None of these routes requires R for the baseline benchmark.

## Step 3. Edit the local JSON directly

### 3.1 Create the local file

```bash
cp config/baseline_config.example.json config/baseline_config.local.json
```

For Windows PowerShell, use `Copy-Item` instead of `cp` if preferred. **Do not commit the edited local file.**

### 3.2 Set your own paths

Copy the example configuration to a local configuration file:

```bash
cp config/baseline_config.example.json config/baseline_config.local.json
```

Edit `config/baseline_config.local.json` and replace the example paths with absolute paths accessible to the selected Python environment. Scientific inputs are distributed separately from the source code and should remain outside the baseline repository. The raw and preprocessed study input archive is available at [Zenodo (10.5281/zenodo.22979436)](https://doi.org/10.5281/zenodo.22979436). The frozen PSPF prepared inputs and 20-seed results are distinct upstream artifacts; do not assume that the study input archive includes them.

**Input directory organization**

The following layout illustrates a Wu 2021 reproduction workspace based on an assembled HPC environment. Directory names may differ after extraction or on another machine. The entire frozen `prepared_inputs/wu_2021/` directory should be preserved, not just the example files shown.

```text
workspace/
├── baseline_benchmark_for_PSPF/
│   └── config/baseline_config.local.json
├── baseline.sif
├── input/
│   ├── data_preprocess_dataset/
│   │   ├── input/Wu/Data_Wu2021_Breast/
│   │   │   ├── Exp_data_UMIcounts.mtx
│   │   │   ├── Genes.txt
│   │   │   └── Cells.csv
│   │   └── output_of_datapreprocess/Wu2021/
│   │       ├── cogaps_input.h5ad
│   │       └── cell_metadata.csv
│   └── PSPF/input/
│       └── human-tfs.csv
├── PSPF-formal-new/
│   ├── grn_audit/
│   ├── frozen_inputs/
│   └── configs/formal_20261015/
│       └── wu_2021.base.json
└── pspf_reproduction_results/
    ├── prepared_inputs/wu_2021/
    │   ├── gene_table.tsv
    │   ├── independent_tf_universe.tsv
    │   ├── direct_priors.tsv
    │   └── ... (other frozen input files)
    └── formal_results/wu_2021/
        ├── seed_<seed_1>/
        ├── seed_<seed_2>/
        └── ... (20 registered seeds)
```

**Configuration example**

Replace `/path/to/workspace` with the absolute path to your workspace. This fragment illustrates path-related settings only; retain all remaining keys in the example configuration.

```json
{
  "cogaps_input_h5ad": "/path/to/workspace/input/data_preprocess_dataset/output_of_datapreprocess/Wu2021/cogaps_input.h5ad",
  "wu_preprocessing_root": "/path/to/workspace/input/data_preprocess_dataset/output_of_datapreprocess/Wu2021",
  "wu_raw_data_root": "/path/to/workspace/input/data_preprocess_dataset/input/Wu/Data_Wu2021_Breast",
  "cell_metadata_csv": "/path/to/workspace/input/data_preprocess_dataset/output_of_datapreprocess/Wu2021/cell_metadata.csv",
  "human_tf_csv": "/path/to/workspace/input/PSPF/input/human-tfs.csv",

  "pspf_formal_root": "/path/to/workspace/pspf_reproduction_results",
  "pspf_formal_code_root": "/path/to/workspace/PSPF-formal-new",
  "pspf_wu_prepared_inputs_root": "/path/to/workspace/pspf_reproduction_results/prepared_inputs/wu_2021",
  "pspf_wu_results_root": "/path/to/workspace/pspf_reproduction_results/formal_results/wu_2021",
  "pspf_wu_base_config": "/path/to/workspace/PSPF-formal-new/configs/formal_20261015/wu_2021.base.json",

  "historical_reference_results_dir": "",
  "output_dir": "/path/to/workspace/baseline_benchmark_for_PSPF/results",
  "python_executable": "/opt/conda/envs/baseline-repro/bin/python",
  "parallel_workers": 2,
  "pmf_final_workers": 20
}
```

**PSPF input dependencies**

The baseline benchmark requires three distinct PSPF components:

- **Formal source code:** `pspf_formal_code_root` must point to PSPF v1.6.29 source code, including `grn_audit/_frozen_core.py` and the frozen seed registry and hyperparameter files.
- **Prepared inputs:** `pspf_wu_prepared_inputs_root` must contain the **complete frozen Wu formal-v4 input set** referenced by the base configuration, including the gene table, independent TF universe, prior records, supervision labels, CoGAPS summaries, and other required artifacts. These are derived outputs of the upstream PSPF preparation workflow and are retained as versioned, hashed reproduction inputs; they are not additional independent biological datasets.
- **Completed comparator results:** `pspf_wu_results_root` must contain the 20 registered PSPF Joint (P+C) seed results, including run manifests, frozen-asset receipts, View A sealed-test predictions, and metrics.

`pspf_formal_root` identifies the PSPF reproduction workspace. The four more specific PSPF paths identify the exact source code, prepared inputs, results, and frozen base configuration. They may reside in different directory trees. The directory tree above is illustrative, not a mandatory filesystem layout.

The baseline workflow uses verified, existing PSPF Joint results as a comparator; it does **not** rerun PSPF training. Source identities, the frozen candidate universe and split, and the evaluation population are validated during preflight. The processed `cell_metadata.csv` must contain `barcode` and `cell_type` columns in the same order as the Wu CoGAPS input, restricted to malignant cells. The raw-count `Cells.csv` is a separate index and must not be used as processed cell metadata.

**Optional historical comparison**

`historical_reference_results_dir` is optional. Set it to `""` for a new independent reproduction without archived baseline comparisons. If configured, it must point to compatible **historical baseline results**, not the PSPF Joint result directory.

**Execution settings and scientific configuration**

Set `output_dir` to a new results directory **inside the baseline checkout**, and keep execution logs outside it. For Singularity, `python_executable` must identify an executable inside the image; verify the path rather than assuming every image uses `/opt/conda/envs/baseline-repro/bin/python`. Native Conda users should specify their environment's Python executable.

`parallel_workers` controls final method-level execution, while `pmf_final_workers` controls PMF-GRN final-fit worker concurrency. Adapt resource settings to the available hardware without changing the registered seeds or scientific protocol.

For the current formal PMF-GRN protocol, `pmf_grn.hpo_epochs` remains **4,000**, while `pmf_grn.final_max_epochs` is **10,000**. These govern different stages. The latter is a maximum training budget; final checkpoint selection follows marginal-log-likelihood early stopping. The historical `pmf_grn.epochs=4000` setting must also remain unchanged.

Do not change the frozen seed registry, HPO search protocol, candidate or split definitions, supervision, or other scientific settings when adapting the configuration to a new machine.

Run `--preflight` before HPO or final training. A successful file-path check alone does not establish input compatibility; the full preflight must pass.

### 3.3 Preserve the scientific configuration

Only change machine-specific paths and computational resource limits. Keep `delivery_version=1.4.0`, the registered formal protocol, frozen 20-seed roster, model settings, candidate/split evidence and HPO policy unchanged. The HPO worker counts are controlled by CLI options; `parallel_workers` controls final model-by-seed parallelism (permitted range: 1–8).

The current loader requires `output_dir` to be **inside the checkout**. Set it to the `results/` directory shown above, which is already excluded from Git. Do **not** place logs directly in this directory: the final output audit accepts only a specific allowlist of result files.

## Step 4. Execute the complete formal benchmark

The run consists of three **automatic, sequential** program stages:

1. **Preflight:** validate the raw expression, PSPF source/results, frozen candidate and split contracts, and evaluation identities.
2. **HPO:** 45 GENELink fits plus 60 PMF-GRN fits; select by the registered development AUPRC objective. GRNBoost2 is not externally tuned.
3. **Final benchmark:** run GENELink, GRNBoost2, and PMF-GRN across 20 formal seeds each, compute sealed-test metrics, and finalize audits.

There is **no pause for manual approval** between stages. Run the block for your chosen environment; a failed command must prevent later stages. The output paths below assume `output_dir` was set to `results/` in Step 3.

### Option A. Singularity on Linux/HPC

**4A.1. Open a persistent tmux session** from the checkout:

```bash
cd /path/to/workspace/baseline_benchmark_for_PSPF
mkdir -p run_logs
tmux new -s baseline_formal
```

**4A.2. Inside tmux, start the existing CLI stages with one container launch.** Replace the example workspace prefix with your own absolute filesystem path. The checkout, input tree and SIF shown here share one bind mount; if they are on different volumes, add matching bind mounts. The short Python commands are the same CLI entries used by the repository; `set -e` stops the sequence at the first failure.

```bash
set -o pipefail
singularity exec \
  --bind /path/to/workspace:/path/to/workspace \
  --pwd /path/to/workspace/baseline_benchmark_for_PSPF \
  /path/to/workspace/baseline-image.sif bash -c '
set -e
python -u -m grn_baselines.cli --config config/baseline_config.local.json --preflight
python -u -m grn_baselines.cli --config config/baseline_config.local.json --hpo --genelink-workers 10 --pmf-workers 10
python -u -m grn_baselines.cli --config config/baseline_config.local.json --method all
' 2>&1 | tee run_logs/formal_reproduction.log
status=${PIPESTATUS[0]}
printf 'PIPELINE_EXIT=%s\n' "$status"
[ "$status" -eq 0 ]
```

**4A.3. Detach or inspect progress.** Press `Ctrl+B`, then `D` to detach from tmux. Reconnect with `tmux attach -t baseline_formal`, or read `run_logs/formal_reproduction.log` from another session. Do not launch a second HPO while the first one is active.

If the host uses `apptainer` instead, replace the `singularity` executable with `apptainer`; the SIF and CLI stages are otherwise analogous. For batch-scheduled HPC systems, use the site's permitted job allocation or scheduler instead of assuming an interactive login node can host sustained computation.

### Option B or C. Native Conda Python on Linux/macOS

**4B.1.** Activate the matching environment and enter the checkout. Create the log directory outside the formal result directory:

```bash
cd /path/to/workspace/baseline_benchmark_for_PSPF
mkdir -p run_logs
```

**4B.2.** Run the three CLI stages in a fail-fast chain:

```bash
set -o pipefail
(
  python -u -m grn_baselines.cli --config config/baseline_config.local.json --preflight &&
  python -u -m grn_baselines.cli --config config/baseline_config.local.json --hpo --genelink-workers 10 --pmf-workers 10 &&
  python -u -m grn_baselines.cli --config config/baseline_config.local.json --method all
) 2>&1 | tee run_logs/formal_reproduction.log
status=${PIPESTATUS[0]}
printf 'PIPELINE_EXIT=%s\n' "$status"
[ "$status" -eq 0 ]
```

**4B.3.** For long SSH sessions, use `tmux` or a scheduler as appropriate. Do not change HPO settings after seeing development results.

### Windows PowerShell (native Conda)

Activate the same pinned Python environment, then run the existing Python CLI directly. The historical `run_wu_baselines.ps1` does **not** orchestrate HPO and still expects an environment variable, so it is not the no-environment-variable route described here.

```powershell
python -u -m grn_baselines.cli --config config/baseline_config.local.json --preflight
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -u -m grn_baselines.cli --config config/baseline_config.local.json --hpo --genelink-workers 10 --pmf-workers 10
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -u -m grn_baselines.cli --config config/baseline_config.local.json --method all
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
```

This is an available CLI route, not a claim of full real-data scientific validation on native Windows. The full SIF/HPC workflow and its resource behavior must be evaluated on the target execution platform.

## Step 5. Inspect results and verify completion

The pipeline saves the formal selection record independently of the final evaluation outputs:

```text
config/baseline_config.local.hpo_selection.local.json
results/
├── comparison/
│   └── baseline_performance.tsv
└── audit/
    ├── baseline_seed_metrics.tsv
    ├── sealed_test_scores.tsv.gz
    ├── baseline_metric_differences.tsv
    ├── baseline_fairness_audit.json
    └── run_manifest.json
run_logs/
└── formal_reproduction.log
```

The HPO artifact must identify **105 completed fits** (45 GENELink and 60 PMF-GRN); the final benchmark must contain **60 method-seed results** and a final `run_manifest.json` with `execution_status=COMPLETE`. Its required fairness and output-allowlist audits must pass. The logs should contain `PREFLIGHT_PASS` and `HPO_SELECTION_COMPLETE` and no terminating error. These are machine-verifiable completeness checks, **not** evidence of biological ground-truth regulation or superior model performance.

The formal output directory has a strict output-file allowlist. **Keep `run_logs/` outside `results/`; otherwise a valid computation may fail the final output audit.**

If HPO is interrupted, the runner can reuse previously finished per-fit shards only after validating the same input/config/search identity; the final selection file is protected against overwrites. Final benchmark partial outputs are intentionally fail-closed, **not automatically resumable**. Do not delete partial data or mix results across config revisions without an explicit restart plan.

## Scientific provenance and limitations

The baseline study is a matched predictive benchmark rather than a direct validation of edge-level support provenance. HPO uses development evidence only. The PMF-GRN search range for `prior_std_log_U` and `initial_annealing_factor` was expanded as an explicit benchmark adaptation and must not be described as an unchanged author-default search. PMF HPO's held-out-prior recovery metric is not an independent biological ground truth. Sealed-test labels are withheld from HPO; final evaluation scores must not be used to adjust the search protocol retrospectively.

The external input record, data access/licence restrictions, reference-release checksums, container filename and container checksum should accompany the published manuscript/release. The archived image provides a reproducible software environment only when its **exact version and file identity** are pinned. See [scientific contract](docs/CONTRACT.md), [formal HPO](docs/FORMAL_HPO_20261022.md), [reproduction checklist](docs/REPRODUCTION.md), and [release notes](docs/RELEASE.md).