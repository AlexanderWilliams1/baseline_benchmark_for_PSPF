# Reproduction guide

Use the original Python environment and local inputs. This repository does
not download or substitute research data, change dependencies, or train PSPF.

1. Preserve the existing local model configuration, training settings, seeds
   `[17,42,101]`, and all previous result directories.
2. Configure `pspf_v1628_frozen_root`, `pspf_v1628_repeated_seed_metrics` and
   `pspf_contract_snapshot`; see [CONTRACT.md](CONTRACT.md) for export/verification.
3. Set the new output directory in `WU_BASELINE_OUTPUT_DIR`.
4. Run preflight and require `PREFLIGHT_PASS` with exit code 0.
5. If corrected GENELink has not been completed, run only GENELink. If it has,
   use the existing-results summary command documented in the README.

```powershell
./run_wu_baselines.ps1 -Preflight
./run_wu_baselines.ps1 -Method genelink
```

Preflight verifies the audited adapter bytes, original expression/raw-count
alignment, v1.6.28 snapshot and source provenance, three repeated Joint scores,
and same ordered evaluation population. Before training, the method runner
also resolves the PSPF repeated comparator so absent inputs fail immediately.

A GENELink-only run is `PARTIAL` and its method result audit is `PASS_PARTIAL`.
The whole benchmark remains pending until explicitly consolidated. The
existing-results summary writes a new complete comparison with source lineage;
it records that summary performed no training and identifies corrected versus
archived method results. It verifies source method settings and expression,
candidate, split, edge-order and label identity before combining them.

The complete output has:

- `comparison/baseline_performance.tsv`
- `audit/baseline_seed_metrics.tsv`
- `audit/sealed_test_scores.tsv.gz`
- `audit/baseline_fairness_audit.json`
- `audit/run_manifest.json`

All four performance rows use mean and sample SD from seeds 17/42/101.
Per-seed historical deltas, when configured, are stored in the run manifest.
Changed metrics or selected epochs are recorded, not forced to match v1.2;
changed evaluation identities are failures. No original result is overwritten.
