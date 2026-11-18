# Formal Wu 2021 baseline reproduction checklist

The authoritative, step-by-step guide is the repository [README](../README.md). Follow its **Step 1 through Step 5** in order. Select one software environment route (Singularity/Apptainer image, archived Conda, or manually restored Conda); do not mix environments within a run.

## Complete reproduction

1. Obtain the source from `main` after the reviewed release has been merged, and retain its exact commit or release tag.
2. Obtain the matched Wu malignant-cell input data and the authentic PSPF v1.6.29 formal-v4 prepared inputs and 20-seed Joint comparator artifacts. Keep scientific inputs outside Git.
3. Prepare the selected software environment. For the archived image and Conda assets, use the [Zenodo environment record](https://doi.org/10.5281/zenodo.23060002); verify the actual downloaded artifact and checksum.
4. Copy `config/baseline_config.example.json` to `config/baseline_config.local.json`. **Edit the paths directly in JSON**; no `WU_BASELINE_*` environment variables are required by this procedure. Keep the frozen seeds, model parameters, evaluation protocol and HPO settings unchanged.
5. Execute the existing CLI sequentially, with fail-fast behavior, using the Python interpreter from the selected environment:

   ```bash
   python -u -m grn_baselines.cli --config config/baseline_config.local.json --preflight &&
   python -u -m grn_baselines.cli --config config/baseline_config.local.json --hpo --genelink-workers 10 --pmf-workers 10 &&
   python -u -m grn_baselines.cli --config config/baseline_config.local.json --method all
   ```

   For the image route, run these commands inside the `singularity exec ... bash -c` wrapper shown in the README. For long SSH sessions use tmux or the site's supported scheduler. Keep logs in `run_logs/`, outside the strict formal result directory.

6. Require `PREFLIGHT_PASS`, `HPO_SELECTION_COMPLETE` with **105 HPO fits** (45 GENELink, 60 PMF-GRN), and **60 final baseline method-seed runs** (three methods × 20 seeds). Verify `results/audit/run_manifest.json` has `execution_status=COMPLETE`, and both fairness and output audits pass.

A completed HPO selection is stored at `config/baseline_config.local.hpo_selection.local.json`. It is bound to the original input identities and cannot be overwritten. An interrupted HPO may resume only with valid matching trial shards; the final benchmark is fail-closed rather than automatically resumable.

## Further details

See [CONTRACT.md](CONTRACT.md) for input identity and isolation rules, [FORMAL_HPO_20261022.md](FORMAL_HPO_20261022.md) for the declared search and selection protocol, and [RELEASE.md](RELEASE.md) for release notes.

Neither the archived environment nor a successful completeness audit establishes biological ground truth for predicted edges. The PMF search expansion is a benchmark adaptation, not an unchanged original-author parameter range.
