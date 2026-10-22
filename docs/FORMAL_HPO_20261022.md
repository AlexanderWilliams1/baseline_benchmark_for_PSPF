# Formal Wu baseline HPO protocol (2026-10-22)

Branch: `feature/formal-baseline-hpo-20261022`. This supersedes the WIP HPO policy for *formal* runs; the historical pilot branches remain diagnostic only.

## Selection and training

- GENELink: exhaustive 5×3 grid, learning rates 0.001, 0.003, 0.005, 0.007, 0.009 and output dimensions 8, 16, 32. 15 candidates × 3 HPO seeds = 45 independent fits; select the maximum average TRRUST development AUPRC, earliest frozen grid index on exact ties.
- PMF-GRN: search seed `20261021`, uniform sampling **without replacement** of 20 candidates from 8 A std × 4 U std × 3 initial-annealing settings (96 combinations). A std [0.1,0.2,0.3,0.4,0.5,1,2,4], U std [2,5,10,20], annealing [1,10,20]. HPO biological seeds [17,42,101]. **Every one of the 60 fits executes all 4,000 epochs without early termination.** The best observed held-out target-row prior AUPRC over the 4,000-epoch trajectory controls each seed score; mean over seeds controls configuration selection, earliest candidate index on exact ties. AUROC is descriptive only. The `screening_would_stop_epoch` field is only a *counterfactual diagnostic*.
- GRNBoost2: no externally supervised hyperparameter selection.
- HPO is performed strictly on stage-visible development data, without reading sealed-test scores. PMF held-out prior recovery is not independent biological truth.
- Final PMF inference uses the existing full-stage-legal-prior training and importance-weighted marginal-likelihood checkpoint selector, not the HPO prior-AUPRC checkpoint. Formal benchmark uses unchanged 20-seed frozen roster.
- Training algorithms and underlying model architecture are untouched. The expanded PMF search ranges represent a declared benchmark adaptation, not identical original-author default search.

## Execution

```bash
python -m grn_baselines.cli --config config/baseline_config.local.json --preflight
python -m grn_baselines.cli --config config/baseline_config.local.json --hpo --genelink-workers 10 --pmf-workers 10
python -m grn_baselines.cli --config config/baseline_config.local.json --method all
```

The HPO selection file is `config/baseline_config.local.hpo_selection.local.json`. This file is immutable after successful selection; the command refuses to overwrite it. Search identity, full trial tables, all fit seeds, fixed budgets and selection calculations are checked by `verify_selection` before release and before formal 20-seed inference.

Both HPO methods use spawn-isolated processes, defaulting to 10 single-compute-thread workers each, subject to CPU/memory caps. GENELink uses the exhaustive 15-configuration grid (45 fits), PMF the full-budget 20-configuration search (60 fits). Their process pools execute sequentially to avoid resource contention. GENELink isolation is necessary because its official training/scoring code resets process-global PyTorch/NumPy RNG state. The simultaneous fit count is not the final benchmark 20-seed parallelism setting.

Per-fit restart shards live under `config/hpo_runtime/formal_hpo_trials/` (relative to the actual local config directory). When interrupted before completion, rerunning `--hpo` with the **same** config can reuse only shards whose frozen input identity, method, configuration, seed and search policy match. Once a final selection exists, rerunning HPO must refuse to overwrite it. Do not edit JSON shards manually, change any candidate, or use prior sealed-test results for parameter choice.

## Scientific verification gates

CI provides source-only contracts; no external Wu data are included. Before accepting claims, run the real-data preflight, verify candidate/split/prior hashes and fully stage-isolated prior, review complete 45+60 HPO fit provenance, rerun selected configuration checks, and verify 60 formal method-seed scores and report alignment. CI green alone is not an independent biological validation.
