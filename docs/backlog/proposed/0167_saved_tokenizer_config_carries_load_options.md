# Proposed: keep load options out of the tokenizer config a package saves

## Metadata

- Created: 2026-12-02
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: none.
- ADR impact: none.

## Context

Follow-up of the FLUX.3 packages ([0139](../completed/0139_flux3_published_packages.md)).
`TokenizerLoader` (`src/mflux/models/common/tokenizer/tokenizer_loader.py`) loads tokenizers with
`local_files_only=True`, and `ModelSaver._save_tokenizer` writes them back with
`tokenizer.save_pretrained`.

## Problem

With transformers 5.24.1, `mlxgen prepare` writes `"local_files_only": true` into
`text_encoder/tokenizer_config.json` of a FLUX.3 package (692 bytes); with transformers 5.0.0, the
version of `uv.lock`, the file has no such key (664 bytes). `pyproject.toml` accepts both versions.
The published packages were prepared with 5.0.0 and do not carry the key. Whether the key changes
how such a package loads was not tested; it is an option of the machine that prepared the package,
not a property of the tokenizer.

## Candidates

1. Remove load-time options (`local_files_only` and any other option the loader passes) from the
   tokenizer's saved configuration before `save_pretrained`, with a test on the saved file.
2. Copy the source tokenizer files into the package instead of saving the loaded tokenizer.
3. Keep the behavior and state the supported transformers range for `mlxgen prepare`.

## Promotion criteria

Promote before the next package is prepared in an environment other than `uv.lock`, or when the
lock file moves to a transformers version that writes the key. Applies to every family whose
package saves a tokenizer, not only FLUX.3.
