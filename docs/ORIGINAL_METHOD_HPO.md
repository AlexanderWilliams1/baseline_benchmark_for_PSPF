# Original-method baseline selection (WIP protocol)

This branch retains the original core model source pinned under `third_party/`.
It changes the **benchmark selection procedure**, not the GENELink,
GRNBoost2, or PMF-GRN core architecture.

## Steps

1. Prepare the existing `config/baseline_config.local.json` as documented
   by the repository. The frozen Wu/PSPF release and raw UMI inputs are required.
2. Run the normal preflight, then run `python -m grn_baselines.cli --hpo
   --config config/baseline_config.local.json` in the validated environment.
3. The selection artifact is written alongside the local config as
   `baseline_config.local.hpo_selection.local.json` and is ignored by Git.
   Do not edit or overwrite it after inspecting results and trial records.
4. Run the existing formal `--method all` entry point with that same local
   config. Runs without an identity-matching HPO selection fail closed.

The HPO stage **does not read sealed-test scores**.

| Algorithm | Algorithm objective | Selection | Final score |
|---|---|---|---|
| GENELink | Official GAT+MLP with BCE | Wu TRRUST development AUPRC | softmax positive-class output |
| GRNBoost2 | Official Arboreto tree regression | No external HPO, OOB internal stop | native importance (including real zeros) |
| PMF-GRN | Official Gaussian3M with Pyro SVI ELBO | AUPRC for full target-row-held-out *stage-visible* prior | E_q[A] from best importance-weighted marginal-likelihood final checkpoint |

GENELink grid: LR `0.001,0.003,0.005` × embedding output
dimension `8,16,32`. PMF-GRN: the values from the upstream
`create_hp_search_scripts.py`, sampled into 10 reproducible configurations.
Each HPO candidate uses the fixed tuning seeds `17,42,101`;
formal evaluation preserves the previous frozen **20 distinct seeds**.
The 3-seed aggregation is our declared benchmark adapter, not an
upstream-author requirement.

PMF prior HPO follows `split_prior.py`: choose 20% target rows from the
*development-stage sanitized* CollecTRI prior, zero their entire prior rows,
and score held-out prior entries. The selection binds both the actual development prior TSV SHA-256 and the canonical frozen snapshot SHA-256. Full **legal final-stage** prior is used
for final inference. The implementation calls the unmodified upstream
`Gaussian3M` model and upstream-style Pyro `Trace_ELBO`, and transcribes
the author CLI's importance-weighted marginal likelihood logic because
`training/train.py` exposes it only as a nested closure; **this is not
a direct call to the complete upstream CLI**. It must not be called a
byte-exact reproduction of the original training script.

## Scientific caveats / release gate

- HPO is strictly separated from sealed-test data. No trial may be chosen
  on test AUPRC, including after inspecting formal results.
- GRNBoost2 does **not** become a supervised baseline simply because it
  is evaluated against held-out TRRUST edges.
- GENELink's upstream `F.dropout` remains active inside `model.eval()`; the wrapper pins a scoring RNG for reproducible identical calls without touching the author source. Training-positive edges define its symmetric GAT adjacency, as in upstream `Adj_Generate`.
- PMF-GRN's HPO AUPR follows the author Inferelator rank-confidence/trapezoid convention and its 10/100 validation cadence. Its AUPRC is over **known held-out prior entries**, not over
  independently validated biology. A prior-known zero is not proof of a
  biological non-edge. Score calibration and interpretability remain limited.
- Because this protocol changes benchmark configuration selection and
  PMF final checkpoint selection, earlier sealed metrics are **historical**.
  Do not mix them into the new primary formal 20-seed results.
- Actual external-input preflight, HPO run, one-seed smoke, and full 20-seed
  reproduction are mandatory before publication claims. Unit-test CI alone
  cannot establish scientific correctness.

## GENELink negative sampling fidelity

The ordinary upstream `Train_Test_Split.py::train_val_test_set` samples one
negative target for each positive, **within the same TF**. The distinct
`Hard_Negative_Specific_train_test_val` routine can use far more negatives;
we do not silently adopt that different class balance. This benchmark uses
per-TF 1:1 quota-matched sampling without replacement, restricted to its
frozen train-unlabeled pool; excludes known supervision, stage-visible prior,
self-edges and training positives; and fails closed if any TF's pool is
insufficient. The adjacency remains built only from training positives.
