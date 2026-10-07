# Reproduction checklist

The canonical, step-by-step reproduction runbook is the repository
[README](../README.md). Use that document for environment setup, local input
configuration, PSPF contract export, evaluation revision, preflight, execution,
expected outputs, and acceptance criteria.

This file is intentionally short so that there is only one authoritative run
sequence.

## Complete benchmark checklist

From the repository root:

1. Create the clean Conda environment and install `requirements.txt`.
2. Copy `config/baseline_config.example.json` to
   `config/baseline_config.local.json`.
3. Set all required `WU_BASELINE_*` environment variables documented in the
   README.
4. Export or verify the compact PSPF v1.6.28 contract.
5. Recalculate the local PSPF evaluation revision.
6. Run preflight and require `PREFLIGHT_PASS`.
7. Run the complete benchmark:

```powershell
.\run_wu_baselines.ps1 -Method all
```

8. Require all nine method-seed runs and final
   `execution_status=COMPLETE`.

The registered benchmark seeds are exactly `17`, `42`, and `101`.

## Detailed audit logic

See [CONTRACT.md](CONTRACT.md) for the PSPF comparator and integrity checks.
See [RELEASE.md](RELEASE.md) for release-specific notes.

Scientific inputs, the frozen PSPF release, and historical reference results
remain read-only. Generated outputs, local configuration, caches, logs, and
machine-specific paths must not be committed.
