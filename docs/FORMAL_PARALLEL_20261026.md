# Formal HPO / PMF final parallel expansion (2026-10-26)

This branch changes **resource scheduling**, not models, scoring, seeds, HPO search budgets, evidence isolation, or early-stopping policies.

* Formal GENELink HPO: 15 configurations x 3 seeds, requested 23 independent workers.
* Formal PMF-GRN HPO: 20 configurations x 3 seeds, requested 20 independent workers.
* Final PMF-GRN: 20 frozen seeds, requested 20 independent workers via `pmf_final_workers` in the local JSON (default 20 if absent).
* The two HPO pools run **sequentially**. Final only begins after completed selection.
* Each spawned HPO/final worker is limited to a single Torch/BLAS CPU computation thread. Each PMF fit retains the v4 early stopping and IW-MLL checkpoint policy.
* Actual effective worker counts are constrained by available CPU affinity/cgroup quota and a conservative 2 GiB per worker memory admission heuristic. This is **not** a measured peak RSS guarantee.
* `parallel_workers` remains the separate, legacy 1-8 setting for non-PMF final methods and must not be repurposed to configure PMF final.

## Server command

After cloning this branch and validating the separate local configuration (paths and frozen inputs unchanged):

```bash
singularity exec --bind /mnt/DATA:/mnt/DATA --pwd "$PWD" \
  /mnt/DATA/home/lenin823543/baseline.sif \
  /opt/conda/envs/baseline-repro/bin/python -u -m grn_baselines.cli \
  --config config/baseline_config.local.json --hpo \
  --genelink-workers 23 --pmf-workers 20

singularity exec --bind /mnt/DATA:/mnt/DATA --pwd "$PWD" \
  /mnt/DATA/home/lenin823543/baseline.sif \
  /opt/conda/envs/baseline-repro/bin/python -u -m grn_baselines.cli \
  --config config/baseline_config.local.json --method pmf_grn
```

Run from an attached tmux session, with shell `set -euo pipefail`, only after preflight and successful HPO. Avoid overlapping old tmux jobs. The existing `--pmf-random20` is an independent full-4000 diagnostic, not the new HPO.

## Final seed restart contract

Each seed is spawned independently under `<output_dir>/runtime/shards/pmf_grn/seed_<seed>`. A completed seed writes `completed.json` with frozen identity, the complete model/evaluation result and the score-file SHA-256. On relaunch using the *same empty-of-formal-reports output root*, verified complete seeds are reused; pending seeds run. Incomplete, corrupted, or mismatched-identity shards **fail closed**; investigate and manually isolate the failed shard before restart. No partial consolidated report is accepted as final. The parent process orders by the frozen seed list and consolidates once after exactly 20 successful seeds.

Do not reuse a completed run output directory; formal outputs are write-once. Never change model parameters, source data, selection, or stopping policy to obtain successful resumes. The new scheduling concurrency does not enter the scientific identity.
