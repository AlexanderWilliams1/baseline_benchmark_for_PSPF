# Wu_2021 baseline benchmark 1.3.3

This checkout is the independent, complete 1.3.3 rerun of the Wu_2021
baseline comparison. It runs GENELink, GRNBoost2 (Arboreto), and PMF-GRN for
the registered seeds `17`, `42`, and `101` (nine method--seed runs), and
compares them with the read-only PSPF v1.6.28 Joint comparator. Baseline rows
are arithmetic means with sample SD (`ddof=1`). The PSPF row is explicitly
reported as the audited three-run source (`17/42/101`); its primary seed
`4217` is excluded.

The branch preserves the GENELink evaluation-mode fix (`model.eval()` before
every development/test score), fractional inclusion of all ties at the
precision@100 boundary, and the fixed AUPRC/AUROC definitions. Development
evaluation selects epochs; the test set is never used for selection or tuning.

## Inputs and write isolation

Use the original Anaconda `general` environment and the actual local Wu input
and PSPF v1.6.28 paths from the previous benchmark configuration. Raw counts,
expression data, TF files, and the external PSPF release remain read-only.
Copy the example to the ignored local configuration and point `output_dir`,
`pspf_contract_snapshot`, and `pspf_v1628_eval_revision_dir` inside this
checkout. The repository does not contain raw data, model weights, formal
results, local configuration, or task caches.

The external frozen directory may be named `v1_6_28` in the local archive.
The runtime accepts that concrete path only after checking the v1.6.28 source
release manifest and every recorded artifact hash. The historical
`frozen_contracts/wu_2021_pspf_v1.6.23` snapshot is retained for provenance and
loader tests only; it cannot be used at runtime.

## Contract and evaluation revision

Export the compact v1.6.28 contract from the real frozen files. This writes
only the snapshot inside this checkout; it never writes to the PSPF directory:

```powershell
& $env:WU_BASELINE_PYTHON tools/export_frozen_contract.py `
  --frozen-root $env:WU_BASELINE_PSPF_FROZEN_ROOT `
  --repeated-seed-metrics $env:WU_BASELINE_PSPF_REPEATED_METRICS `
  --source-zip $env:WU_BASELINE_PSPF_SOURCE_ZIP `
  --output frozen_contracts/wu_2021_pspf_v1.6.28
```

Create the separate evaluation-revision directory from the existing Wu
predictions and labels before preflight. It records source paths and real
SHA-256 values, recalculates AUPRC/AUROC and the fractional tie-aware
precision/recall metrics, and leaves the original frozen metric file untouched:

```powershell
& $env:WU_BASELINE_PYTHON tools/recalculate_pspf_evaluation.py `
  --frozen-root $env:WU_BASELINE_PSPF_FROZEN_ROOT `
  --snapshot frozen_contracts/wu_2021_pspf_v1.6.28 `
  --output pspf_v1.6.28_evaluation_revision
```

Use `--verify` with the exporter and rerun the revision verifier before training
if a snapshot already exists. A snapshot or revision with fabricated hashes,
renamed historical files, or missing repeated artifacts is rejected.

## Complete reproduction

Set `WU_BASELINE_PYTHON` to the exact `general` interpreter and use a new,
empty output directory under this checkout. The PowerShell wrapper places
temporary files and caches under `.runtime` here; direct invocations must set
`PYTHONPYCACHEPREFIX`, `TMP`, `TEMP`, `NUMBA_CACHE_DIR`, `MPLCONFIGDIR`,
`TORCH_HOME`, and `XDG_CACHE_HOME` to subdirectories of this checkout.

Run preflight first and require both `PREFLIGHT_PASS` and exit code 0:

```powershell
./run_wu_baselines.ps1 -Preflight
./run_wu_baselines.ps1 -Method all
```

The `all` entry point is the only complete run. It performs all nine runs,
writes the sealed test scores and per-seed audit metadata, checks development
selection/final refit consistency, independently verifies the PSPF repeated
predictions, and finishes with `execution_status=COMPLETE` only after the
fairness and output-allowlist audits pass. Capture the command output to a
log under `run_logs/` in this checkout; no log belongs in the GitHub source
tree.

The formal result root contains:

- `comparison/baseline_performance.tsv` — PSPF plus the three new baseline rows;
- `audit/baseline_seed_metrics.tsv` — all nine method--seed metrics;
- `audit/sealed_test_scores.tsv.gz` — 74,214 ordered, labelled scores;
- `audit/baseline_metric_differences.tsv` — new minus the configured historical reference;
- `audit/baseline_fairness_audit.json` and `audit/run_manifest.json`.

The manifest records the 1.3.3 code/config identity, contract hashes, frozen
source provenance, actual PSPF seed count, input hashes, selection epochs,
final-fit epochs, and per-seed adapter metadata. A Chinese delivery summary,
independent verification report, and release checksum archive are generated
inside this checkout after the run.

## Publication boundary

Only source code, tests, documentation, the compact verified contract, and
license/provenance metadata are suitable for the GitHub pull request. Never
commit raw inputs, external PSPF assets, model checkpoints, local paths in a
machine configuration, caches, logs, or formal result directories. The PR
must state that the nine-run result and all verification artifacts were
generated locally from read-only inputs.
