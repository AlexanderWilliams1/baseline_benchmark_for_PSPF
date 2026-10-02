# Frozen PSPF contract

`frozen_contracts/wu_2021_pspf_v1.6.23` is a compact, auditable export of the
Wu contract required by the unchanged baseline adapters. It contains the gene
and TF mapping, split arrays, complete-unlabeled pools, development and test
evaluation arrays and labels, sanitized development/final priors, and
supervision publication metadata.

`manifest.json` records the v1.6.23 verified-source ZIP hash, prepared-input
hashes, frozen asset hashes, Joint-metric hash, snapshot file hashes, and a
canonical snapshot hash. The test set contains 8,246 edges and 13 positives.

At runtime, `pspf_bridge.py` is a compatibility facade only. It loads this
snapshot without importing PSPF. It then requires the configured v1.6.23
frozen root and fails closed unless the following match the committed manifest:

- the verified PSPF source ZIP;
- the generated Wu run configuration;
- the frozen asset manifest and candidate/gene/TF/split counts and hashes;
- every prepared input referenced by the generated configuration; and
- the `Joint` row in the sealed metrics file.

The v1.6.23 contract is registered as equivalent to the prior v1.6.22 Wu
contract for candidate, gene, TF, split, prepared-input, and Joint-metric
hashes; the benchmark uses v1.6.23 exclusively and has no v1.6.22 fallback.

## Maintenance export

The normal benchmark must not run this command. During controlled maintenance,
regenerate a temporary snapshot from the read-only frozen root and compare its
canonical hash to the committed snapshot:

```powershell
& $env:WU_BASELINE_PYTHON tools/export_frozen_contract.py `
  --frozen-root $env:WU_BASELINE_PSPF_FROZEN_ROOT `
  --output frozen_contracts/wu_2021_pspf_v1.6.23 --verify
```

The exporter is the only maintenance component that temporarily imports the
frozen PSPF audit implementation. It never writes into the frozen root.
