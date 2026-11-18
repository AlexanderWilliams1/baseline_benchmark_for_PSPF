# Reproduction and scientific contract

This is the **current** Wu_2021 baseline v1.4.0 workflow. Source checkout, scientific inputs and matched PSPF formal artifacts must be version-consistent. Start with [Data preparation](DATA_PREPARATION.md), then follow this guide. Historical result-delivery utilities are isolated under `tools/legacy_v1_3_3/`. The optional `--hpo-pilot` and `--pmf-random20` diagnostics remain available through explicit CLI flags, but neither is formal HPO.

## Environment

Use a verified archived Singularity/Apptainer image or Conda environment, when accessible (environment record: `10.5281/zenodo.23060002`). Check actual artifact hashes and Python paths. A manually constructed pinned environment is not byte-identical to an archived one.

```bash
# Manual fallback, from baseline checkout
conda create -n baseline-repro python=3.13.9 pip -y
conda activate baseline-repro
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -m "not external" -q
```

For Linux/HPC, bind **all** scientific and repository paths referenced by the local config and check the image:

```bash
ROOT=/absolute/path/to/workspace
SIF="$ROOT/baseline.sif"
singularity inspect "$SIF"
singularity exec --bind "$ROOT:$ROOT" "$SIF" python -c 'import numpy, torch, pyro, anndata, sklearn; print("IMPORT PASS")'
```

The `python_executable` config value must name a real executable inside the chosen runtime. Source-only CI and environment restoration cannot establish real-data reproduction.

## Execute the formal benchmark

Create a local config using the full `config/baseline_config.example.json` as a template. Set input paths and an empty, **inside-checkout** output directory. Use one config/identity consistently through all stages. Leave `historical_reference_results_dir=""` unless an **identical 20-seed** reference exists.

```bash
cp config/baseline_config.example.json config/baseline_config.local.json
# Edit machine-specific paths and scheduling, not scientific parameters.
python -u -m grn_baselines.cli --config config/baseline_config.local.json --preflight
python -u -m grn_baselines.cli --config config/baseline_config.local.json --hpo --genelink-workers 10 --pmf-workers 10
python -u -m grn_baselines.cli --config config/baseline_config.local.json --method all
```

Each stage must exit successfully before beginning the next. The worker counts are hardware examples, not scientific parameters. The Linux/HPC container route runs the same three commands within the SIF and a bound workspace; use a fail-fast shell and store logs **outside** `output_dir`. For example:

```bash
ROOT=/absolute/path/to/workspace
cd "$ROOT/baseline_benchmark_for_PSPF"
mkdir -p run_logs
set -o pipefail
singularity exec --bind "$ROOT:$ROOT" --pwd "$PWD" "$ROOT/baseline.sif" bash -c '
set -e
python -u -m grn_baselines.cli --config config/baseline_config.local.json --preflight
python -u -m grn_baselines.cli --config config/baseline_config.local.json --hpo --genelink-workers 10 --pmf-workers 10
python -u -m grn_baselines.cli --config config/baseline_config.local.json --method all
' 2>&1 | tee run_logs/formal_reproduction.log
test "${PIPESTATUS[0]}" -eq 0
```

For another local config, substitute **the same** name in all three commands. An optional `config/baseline_config.server.local.json` works, and its `*.hpo_selection.local.json` is automatically named from that stem. `run_wu_baselines.ps1` is a legacy preflight/method launcher and does not orchestrate formal HPO.

## Formal stages and methodological boundaries

**Preflight (`--preflight`).** Validates 960 Wu nodes, 86 TFs, 82,474 directed non-self candidate edges; the sealed test has 8,246 evaluation edges and 13 held-out TRRUST positives. It checks raw/processed cell and gene alignment, malignant-only metadata, source/adapter integrity, evidence isolation, frozen split/candidate/TF hashes and the original **20 PSPF v1.6.29 Joint** sealed predictions. It reconstructs a temporary PSPF formal-v4 runtime snapshot from read-only original inputs and code, without retraining PSPF. Unlabeled pairs are **not** verified biological negatives.

**HPO (`--hpo`).** Performs **105 fits**, separately from sealed-test scoring: GENELink 15 combinations (five learning rates × three output dimensions) × seeds 17/42/101 = **45 fits**, selected by **TRRUST development AUPRC**; PMF-GRN samples 20 unique parameter combinations from 96 possibilities × the same three HPO seeds = **60 fits**, selected by held-out **stage-visible CollecTRI prior** target-row AUPRC. GRNBoost2 has no externally supervised HPO. Selection uses average score and earliest frozen candidate index on exact ties. PMF's prior-recovery score is not independently validated biology and is not the final sealed-test performance. The two HPO objectives are deliberately different to preserve method-specific training.

The current selection schema is `formal-original-method-hpo-v4-es100-mll500`. PMF HPO uses 1,000 minimum / 4,000 maximum training epochs, 100-epoch **training-epoch** patience, evaluations every 10 epochs through 100 then every 25; the 20×3 fit search uses a frozen random-search seed. The standalone full-4,000 `--pmf-random20` and `--hpo-pilot` are **diagnostic only** and must not supply official HPO selection. Do not use sealed-test scores to choose or extend HPO grids.

The selected HPO artifact is immutable and stored beside the local JSON as `config/baseline_config.local.hpo_selection.local.json`, with the appropriate stem for named configs. It binds source, development-prior, parameters, split and candidate identity and is required for final training. The final PMF budget is separately specified as `pmf_grn.final_max_epochs=10000` in the example config; it is **required**, not a runtime default. `pmf_grn.epochs` and `pmf_grn.hpo_epochs` remain 4,000 for historical HPO identity. Changing `final_max_epochs` does not change the HPO selection fingerprint, but **does** change final shard identity.

**Formal evaluation (`--method all`).** Trains GENELink, GRNBoost2 and PMF-GRN over the **same registered 20-seed roster** (60 method–seed runs), then writes the matched four-row performance table. PSPF P+C comparator comes from verified 20 completed Joint View A runs, excluding its primary 4217 seed, not from three historical seeds or PSPF retraining.

Final PMF fits the full stage-legal prior and selects the best importance-weighted marginal-log-likelihood (IW-MLL) checkpoint every 100 training epochs, with minimum 1,000 and 500-epoch patience, up to the **configured final 10,000** maximum. This is **not** the HPO prior-AUPRC checkpoint. GENELink retains per-TF 1:1 training-negative sampling within the permitted unlabeled pool and its training-positive adjacency. GRNBoost2 retains native importance scores including real zero scores. The methods share evaluation population and information boundaries, not identical architectures, losses or HPO objectives. The expanded PMF search grid is an explicit **benchmark adaptation**, not an unchanged upstream author default.

## Scheduling, single-method runs and interruption

| Command | Scheduling setting | Meaning |
|---|---|---|
| `--hpo` | `--genelink-workers` and `--pmf-workers` | Separate **sequential** spawn-isolated HPO pools; effective concurrency capped by CPU/memory |
| `--method all` | `parallel_workers` | Up to 60 final method–seed jobs; **not** `pmf_final_workers` |
| `--method pmf_grn` | `pmf_final_workers` | Up to 20 PMF final seed jobs |
| `--method genelink` or `--method grnboost2` | `parallel_workers` | Up to 20 selected-method seed jobs |

Any positive requested worker count is permitted; effective concurrency is constrained by remaining jobs, CPU and memory (heuristic 2 GiB per worker, not guaranteed peak RAM). Running a single method still requires the **joint immutable** HPO selection artifact. A successful single-method run intentionally writes `execution_status=PARTIAL`, not the full comparison.

HPO restarts may reuse complete, identity-matched per-fit shards before an HPO selection JSON exists. Final `parallel_runs.run_parallel` may reuse valid completed seed shards from `<output_dir>/runtime/shards/` **only before consolidated formal outputs exist**. Incomplete markers, mismatched identities, corrupt shards and pre-existing formal reports fail closed. No arbitrary overwrite or cross-config resume is supported. The output directory for a complete formal result is write-once.

## Evidence, fairness, reporting

The Wu contract reconstructs exact candidate and split identities, stage-specific prior masking including invisible pairs and PMIDs, development/calibration/test boundaries, and complete held-out-positive versus unlabeled test evaluation. Test labels are not HPO inputs. Evaluating baselines on a common split is not evidence that their training architectures or prior scores are interchangeable.

After `--method all`, the final results directory contains **six** formal files (rather than the historical 1.3.3 nine-run/five-file format):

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

Require `PREFLIGHT_PASS`, `HPO_SELECTION_COMPLETE` with 105 complete HPO fits, 60 complete formal method–seed results, `delivery_version=1.4.0`, `execution_status=COMPLETE`, fairness `PASS` and formal output allowlist `PASS`. `baseline_performance.tsv` contains PSPF P+C, GENELink, GRNBoost2, PMF-GRN with 20-seed mean and **sample SD** of AUPRC/AUROC. Verify the actual per-seed score rows and edge/evaluation hash identity. CI's `pytest -m "not external"` cannot replace an external-data run.

A successful single-method run leaves `execution_status=PARTIAL` and runtime shards plus method-specific audit files; it does **not** create the four-row performance table or `baseline_metric_differences.tsv`. Do not mix such results across local configs.

The optional `historical_reference_results_dir` compares **exactly matched** method/seed sets, edge identities and labels. An old 3-seed result cannot be used as a 20-seed reference. With this field empty, `baseline_metric_differences.tsv` is still created as a clearly marked not-configured audit output, not proof of historical metric equality.

The result manifest's `code_hash` is a checkout-tree digest with fixed
directory-name and file-type exclusions. Use the documented `results/`
directory, which is excluded by name. Files under a different output directory
name can contribute to the digest. Audit archived manifests with the checkout
that produced them.

## Current release boundary

The current `runner.run_all` produces the six output files and audits them. Only package/publicize a complete audited result with recorded source version, environment and verified source identities. **Do not use** `tools/legacy_v1_3_3/build_release_results.py` unmodified for v1.4.0: it still names and describes a 1.3.3 3-seed archive. `tools/legacy_v1_3_3/verify_v1_3_3_delivery.py` and `tools/legacy_v1_3_3/summarize_existing_results.py` are historical scripts with 3-seed assumptions, not invoked by the formal CLI. `tools/export_frozen_contract.py` and `tools/recalculate_pspf_evaluation.py` are independent historical maintenance utilities, **not** the current formal-v4 runtime snapshot path. Legacy v1.6.23 fixtures and v1.6.28 hashes are historical and must not be reused as current PSPF v1.6.29 identity receipts.

No computational benchmark confirms individual direct or causal TF→target regulation. The external data and artifact licenses, exact archived environment and valid release checksums must accompany public reproducibility claims.
