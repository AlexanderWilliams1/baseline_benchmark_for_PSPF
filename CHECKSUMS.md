# Historical checksum ledger (not v1.4.0 release checksums)

The following entries are preserved only to identify **historical** adapter
and PSPF v1.6.23/v1.6.28 / baseline v1.3.3 artifacts. They do **not** identify
the current baseline v1.4.0 formal-v4 run or PSPF v1.6.29 20-seed comparator.
Do not copy these hashes into a current release manifest. For current runs,
inspect `audit/run_manifest.json` and the actual verified input/artifact
receipts; compute any new public release checksum from the final real files.

| Historical artifact / claim | Historical SHA-256 |
| --- | --- |
| GRNBoost2 adapter (v1.2 byte-preserved) | `79afd586a16a56f21d28d8d04939633c548b49f10b828ce8388da0daedc1c798` |
| GENELink adapter (historical evaluation-mode correction) | `f9254bf06d97a541e61b1d8b7fa290f7d297047852361bb1d4f13e6bf330c0e1` |
| PMF-GRN adapter (historical v1.2 byte-preserved) | `5d51f63628f184de4e98892aae110da4f54b452b76acb7d8a5dfae0174a63983` |
| Archived PSPF v1.6.23 snapshot | `e86ca5fd97a3d17a42e8194658711e21317961f130b3431c096daa84843460bf` |
| Archived PSPF v1.6.23 source ZIP | `abb2568df4d96a49b1cd3aeed282a90d99fafa29748716b47511761ec5c36788` |
| Historical baseline v1.3.3 / PSPF v1.6.28 snapshot | `843bd903d38b6e9bea34b06d1705b9308a376a282b51071c6b1df7ce044a6f11` |
| PSPF v1.6.28 source ZIP | `aae8b9e4adabdc7641a2d9f214ca861ad274371e472748501433cafcafaf9e22` |
| PSPF v1.6.28 repeated-seed metrics source | `d8ecec400e19477345d4ec9fc49d067b498854690651de4cc9035158f55008a2` |
| PSPF v1.6.28 primary sealed predictions | `f309cddbd504095510590802459176049a14c6f78d899bae127526e396c92e88` |
| PSPF v1.6.28 primary sealed metrics | `8d91476ecf921af679b841280fcd241c5f20b83425d869f103ec8b2fe41d35bf` |
| Historical baseline v1.3.3 source hash from old manifest | `70fddef2bf93759fb6faa935c9465bfced42535516cfdc09f597a10c68ff498c` |

The current runtime derives its PSPF formal-v4 snapshot from the real frozen
input directory, PSPF source and original 20-seed results, verifies file
identity, and records provenance in the current run manifest. Neither a file
name nor an old checksum can substitute for the runtime audit.
