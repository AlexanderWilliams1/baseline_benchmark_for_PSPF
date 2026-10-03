# Committed integrity checksums

| Item | SHA256 |
| --- | --- |
| GRNBoost2 adapter (v1.2 byte-preserved) | `79afd586a16a56f21d28d8d04939633c548b49f10b828ce8388da0daedc1c798` |
| GENELink adapter (evaluation-mode correction) | `f9254bf06d97a541e61b1d8b7fa290f7d297047852361bb1d4f13e6bf330c0e1` |
| PMF-GRN adapter (v1.2 byte-preserved) | `5d51f63628f184de4e98892aae110da4f54b452b76acb7d8a5dfae0174a63983` |
| Archived v1.6.23 contract snapshot canonical hash | `e86ca5fd97a3d17a42e8194658711e21317961f130b3431c096daa84843460bf` |
| Archived v1.6.23 verified PSPF source ZIP | `abb2568df4d96a49b1cd3aeed282a90d99fafa29748716b47511761ec5c36788` |

The snapshot manifest records individual file, prepared-input, frozen-asset,
run-configuration, and Joint-metrics hashes.


The v1.6.28 snapshot and repeated-source checksums must be generated from
actual read-only local artifacts using `tools/export_frozen_contract.py`.
No historical checksum is reused as a v1.6.28 checksum. The runtime verifies
that snapshot and every repeated prediction source before reporting.
