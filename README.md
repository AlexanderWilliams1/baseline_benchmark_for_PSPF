# Wu_2021 baseline benchmark v1.3.2

The benchmark compares GENELink, GRNBoost2 (Arboreto), and PMF-GRN with the
read-only PSPF v1.6.28 Joint P+C scorer. All four performance rows use seeds
`17, 42, 101`, arithmetic means and sample standard deviations (`ddof=1`).
PSPF's primary seed `4217` is excluded from this comparison.

The runtime loads an explicitly configured v1.6.28 contract snapshot without
importing or training PSPF. It checks all three existing Joint prediction
files against the same ordered sealed test of 8,246 edges and 13 held-out
TRRUST positives; the remaining candidates are unlabeled. Metrics are
independently recomputed before reporting.

The archived `frozen_contracts/wu_2021_pspf_v1.6.23` remains historical material.
It cannot serve as the v1.6.28 runtime snapshot. Export a new snapshot from
actual local v1.6.28 artifacts using [the contract guide](docs/CONTRACT.md).
The repository does not fabricate or relabel a v1.6.28 snapshot.

## Local setup

Use the original Python environment, inputs, and training configuration. Copy
`config/baseline_config.example.json` to the ignored
`config/baseline_config.local.json`, preserving the original model settings.
Set these environment variables if using the example:

`WU_BASELINE_COGAPS_H5AD`, `WU_BASELINE_WU_PREPROCESSING_ROOT`,
`WU_BASELINE_RAW_UMI_ROOT`, `WU_BASELINE_CELL_METADATA_CSV`,
`WU_BASELINE_TF_CSV`, `WU_BASELINE_PSPF_FROZEN_ROOT`,
`WU_BASELINE_PSPF_REPEATED_METRICS`, `WU_BASELINE_OUTPUT_DIR`,
`WU_BASELINE_PYTHON`, and `WU_BASELINE_V12_RESULTS_DIR`.

The frozen root must name the explicit `v1.6.28` directory.
`WU_BASELINE_PSPF_REPEATED_METRICS` names the existing
`repeated_seed_benchmark/repeated_seed_metrics.tsv`; that component's
`runs/seed_17`, `runs/seed_42`, and `runs/seed_101` directories must be present.
`pspf_contract_snapshot` names the exported snapshot inside this checkout.
Undefined or empty environment variables fail before training. No machine
paths are committed. An optional `historical_reference_results_dir` records
new-minus-old per-seed differences in the run manifest; metric equality is not
required, while edge order, labels and evaluation hashes must match.

## Corrected GENELink rerun

Use branch `fix/evaluation-audit-2026-10-03`, seeds `[17, 42, 101]`, the
original configuration and a new output directory. If the corrected runs
have already completed, use the summary command below instead of retraining.

```powershell
./run_wu_baselines.ps1 -Preflight
./run_wu_baselines.ps1 -Method genelink
```

Only start training after `PREFLIGHT_PASS` and exit code 0. The equivalent
Python entry points are:

```powershell
& $env:WU_BASELINE_PYTHON -m grn_baselines.cli --config config/baseline_config.local.json --preflight
& $env:WU_BASELINE_PYTHON -m grn_baselines.cli --config config/baseline_config.local.json --method genelink
```

This runs GENELink development epoch selection, final fitting and test scoring
in evaluation mode. It does not run GRNBoost2, PMF-GRN, CoGAPS or PSPF.
The partial manifest remains `PARTIAL`; result checks return `PASS_PARTIAL`,
without claiming that the whole benchmark was rerun. The adapter does not
save final model checkpoints, so it cannot perform checkpoint-only rescoring.

## Summarize existing results without training

Set `WU_BASELINE_OUTPUT_DIR` to a new, empty summary destination. Supply the
actual corrected GENELink and archived baseline result directories:

```powershell
& $env:WU_BASELINE_PYTHON tools/summarize_existing_results.py `
  --config config/baseline_config.local.json `
  --genelink-results $env:WU_BASELINE_CORRECTED_GENELINK_RESULTS `
  --archived-results $env:WU_BASELINE_ARCHIVED_RESULTS
```

The tool checks per-seed scores, metrics, final-refit metadata, candidate and
split hashes, expression input identity and original training settings before
combining the three corrected GENELink runs with archived GRNBoost2/PMF-GRN.
It reports the three existing PSPF Joint runs. Source result files remain
read-only. The manifest records each source's code hash and artifact hashes,
`execution_kind=consolidated_existing_results`, and `training_performed=false`.
A complete consolidated table does not mean every method was retrained.

The formal output contains five files: the comparison table, baseline seed
metrics, consolidated sealed scores, fairness audit and run manifest.
See [reproduction](docs/REPRODUCTION.md) and [release](docs/RELEASE.md).
`--method all` remains available for a separately authorized full rerun; it
is not the entry point for the GENELink-only correction or existing-results
summary. Its former v1.2 metric-equality blocker is replaced by a historical
difference report with strict evaluation identity checks.

## Adapter integrity and licenses

Adapter checksums are checked before execution. GRNBoost2 and PMF-GRN retain
the original v1.2 bytes; GENELink retains the evaluation-mode correction.
See [CHECKSUMS.md](CHECKSUMS.md). The benchmark glue is MIT licensed;
upstream implementations retain their licenses listed in [NOTICE](NOTICE)
and `third_party/THIRD_PARTY_MANIFEST.json`.
