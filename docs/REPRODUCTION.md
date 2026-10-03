# Reproduction guide

Use the original Python environment and local inputs. This repository does
not download or substitute research data, change dependencies, or train PSPF.

1. Preserve the existing local model configuration, training settings, seeds
   `[17,42,101]`, and all previous result directories.
2. Configure `pspf_v1628_frozen_root`, `pspf_v1628_repeated_seed_metrics`,
   `pspf_contract_snapshot`, and the separate evaluation-revision directory;
   see [CONTRACT.md](CONTRACT.md) for export/verification.
3. Set a new 1.3.3 output directory under this checkout and isolate all caches
   and temporary paths under this checkout.
4. Run preflight and require `PREFLIGHT_PASS` with exit code 0.
5. Run the complete `--method all` entry point once.

```powershell
./run_wu_baselines.ps1 -Preflight
./run_wu_baselines.ps1 -Method all
```

Preflight verifies the audited adapter bytes, original expression/raw-count
alignment, v1.6.28 snapshot and source provenance, three repeated Joint scores,
and same ordered evaluation population. Before training, the method runner
also resolves the PSPF repeated comparator so absent inputs fail immediately.

The complete run is `COMPLETE` only when all nine method--seed combinations,
the PSPF repeated comparator, input/split/label identities, final refits, and
the output allowlist pass. Historical metric differences are recorded without
requiring equality and without changing training.

The complete output has:

- `comparison/baseline_performance.tsv`
- `audit/baseline_seed_metrics.tsv`
- `audit/sealed_test_scores.tsv.gz`
- `audit/baseline_metric_differences.tsv`
- `audit/baseline_fairness_audit.json`
- `audit/run_manifest.json`

All four performance rows use mean and sample SD from seeds 17/42/101.
Per-seed historical deltas, when configured, are stored in the run manifest.
Changed metrics or selected epochs are recorded, not forced to match v1.2;
changed evaluation identities are failures. No original result is overwritten.
