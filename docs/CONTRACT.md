# PSPF v1.6.29 contract

The runtime requires an explicit `pspf_contract_snapshot` exported from actual
read-only PSPF v1.6.29 inputs. It contains gene/TF mappings, splits, complete
unlabeled pools, ordered evaluation arrays and labels, sanitized development
and final priors, and supervision publication metadata. The sealed Wu test
contains 8,246 edges and 13 held-out TRRUST positives.

The snapshot also retains `repeated_seed_metrics.tsv` and
`repeated_joint_evaluation_audit.tsv`. Its manifest records source ZIP,
prepared input and frozen asset hashes, repeated-run source hashes, each
Joint seed's evaluation audit, and the arithmetic mean/sample SD contract.
The canonical digest covers the semantic arrays/tables, repeated comparator
summary and repeated source artifact hashes. Hashes are generated from real
files; no v1.6.29 result or hash is hardcoded.

PSPF writes the repeated TSV with `model`, `heldout_positive_count`,
`test_unlabeled_count`, `test_hash`, and `candidate_hash` columns. The bridge
selects only `joint` at seeds 17/42/101. It requires exactly three complete
rows, excludes 4217, checks frozen epochs/hyperparameters, verifies each run's
v1.6.29 manifest and seed configuration, compares saved prediction edges and
labels with the snapshot, and independently recomputes AUPRC/AUROC.
A summary TSV alone is insufficient. Old-version runs are rejected explicitly.

## Maintenance export

Run from this checkout, using the original environment. Set
`WU_BASELINE_PSPF_SOURCE_ZIP` to the exact source ZIP inside the frozen
v1.6.29 directory; do not guess or rename a ZIP. The frozen layout must have
`code/grn_audit`, `cohort_runs/wu_2021/run_config.generated.json`, primary
results and prepared-input manifest. The repeated component may live elsewhere
and is selected by its explicit path.

```powershell
& $env:WU_BASELINE_PYTHON tools/export_frozen_contract.py `
  --frozen-root $env:WU_BASELINE_PSPF_FROZEN_ROOT `
  --repeated-seed-metrics $env:WU_BASELINE_PSPF_REPEATED_METRICS `
  --source-zip $env:WU_BASELINE_PSPF_SOURCE_ZIP `
  --output frozen_contracts/wu_2021_pspf_v1.6.29
```

For an existing snapshot, run the same command with `--verify`. The exporter
refuses to overwrite a snapshot or write inside the PSPF root. It temporarily
imports the frozen implementation only to reconstruct contract arrays; it
never trains a model. Normal benchmarking and summary do not import PSPF.

The required v1.6.29 frozen root must be named `v1_6_29` or `v1.6.29`; the bridge verifies
the release manifest and recorded v1.6.29 artifact hashes rather than trusting
the directory spelling. The v1.6.23 historical fixture is an externally distributed immutable frozen
input used only by tests marked `external`; it is not committed to this
repository. Production bridge calls always require v1.6.29. If required v1.6.29
inputs or repeat artifacts are absent,
export/preflight stops; there is no relabeling of v1.6.23 arrays or fallback to
seed 4217. Existing v1.6.28 checksums and performance numbers remain historical records; they must never be copied into a v1.6.29 manifest. The code migration alone does not establish compatibility with any as-yet-unverified v1.6.29 frozen package.

`tools/recalculate_pspf_evaluation.py` separately recalculates metrics from the
read-only primary Wu prediction file, labels, and the original metric weight
contract. Its manifest records source paths and hashes and explicitly states
that the comparison row is a single primary run; the main benchmark comparison
uses only the independently audited repeated seeds 17/42/101.
