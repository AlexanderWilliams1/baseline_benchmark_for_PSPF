# Reproduction guide

Use a Python environment that satisfies `pyproject.toml` plus the locally
bundled Arboreto runtime dependencies. No data are downloaded by this project.

1. Copy the example configuration to the ignored local configuration file.
2. Set the required `WU_BASELINE_*` variables listed in the README.
3. Confirm that `WU_BASELINE_PSPF_FROZEN_ROOT` names the explicit `v1.6.23`
   directory and is treated as read-only.
4. Run preflight, smoke, focused tests, and then the complete formal run.

```powershell
./run_wu_baselines.ps1 -Preflight
./run_wu_baselines.ps1 -Smoke
& $env:WU_BASELINE_PYTHON -m pytest
./run_wu_baselines.ps1 -Method all
```

Preflight verifies adapter bytes, the snapshot, raw-count alignment, external
v1.6.23 provenance, frozen assets, source ZIP, prepared inputs, and the Joint
metric contract. The formal run enforces the three registered seeds and blocks
delivery unless the new per-seed AUPRC/AUROC, selected epochs, sealed edge
order, labels, and evaluation hash match the archived v1.2 result at strict
numeric tolerance.

The formal output directory must be new. On success it contains exactly:

- `comparison/baseline_performance.tsv`
- `audit/baseline_seed_metrics.tsv`
- `audit/sealed_test_scores.tsv.gz`
- `audit/baseline_fairness_audit.json`
- `audit/run_manifest.json`


For the evaluation-mode correction, follow the targeted GENELink rerun in
[the README](../README.md#corrected-genelink-rerun). Its partial output is
audited separately; the historical complete-run equivalence instructions
above do not apply to corrected GENELink scores.
