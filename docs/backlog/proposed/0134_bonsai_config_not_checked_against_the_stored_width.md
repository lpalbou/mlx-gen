# Proposed: a Bonsai config given or inferred from a name is not checked against the stored width

## Metadata

- Created: 2026-11-29
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0002](../../adr/0002_no_silent_automatic_fallbacks.md) (the exact requested
  model identity is resolved or refused, never substituted);
  [0003](../../adr/0003_runtime_truth_vs_consumer_convenience.md) (MLX-Gen is the authority on what
  ran).
- ADR impact: none until a direction is chosen.

## Context

Bonsai Image has two checkpoints, binary 1-bit and ternary 2-bit, and one catalog entry for each.
The weights always come from the path, and the stored width is read from
`transformer-packed-mflux/quantization_config.json`. Since 0.40.4, `BonsaiImage(model_path=...)`
without a `model_config` picks the catalog entry from that width. Every other way of loading
passes a config chosen from a name, and nothing compares it with the checkpoint.

## Problem

One checkpoint can run under the other's config. Two cases, both run on the binary checkpoint with
0.40.4:

1. **A local folder whose own name contains `bonsai` but no binary alias.** A folder named
   `bonsai-1bit` holding the binary checkpoint, `mlxgen generate --model <that folder>`: the saved
   metadata reads `base_model: prism-ml/bonsai-image-ternary-4B-mlx-2bit` with `quantize: 1`.
   `--base-model bonsai` on a binary folder selects the ternary entry the same way (by reading
   `ConfigResolution`; not run).
2. **A name and a path that disagree, from Python.**
   `load_generation_model(model="bonsai", model_path=<binary snapshot>)` loads the 1-bit weights
   under the ternary config.

A host that always passes one Bonsai config for both checkpoints is in the second case.

The effect is on names only. The two catalog entries differ in `aliases`, `inference_aliases`,
`model_name` and `priority`; steps, guidance and scheduler are the same, and the image generated
under the other entry is pixel-identical. The `quantize` field of the metadata is always the stored
width.

## Candidates

1. Correct the identity: when the stored width contradicts the config's catalog entry, keep the
   caller's `model_name` and switch `base_model` to the entry of the stored width.
2. Refuse: stop with a message naming the stored width and the entry that matches it.
3. Leave as is and document that `quantize` in the metadata is the authority on which checkpoint
   ran.

## Promotion criteria

Promote when a consumer reads `model` or `base_model` from Bonsai metadata to decide something
(a replay, a catalog, a licence notice), or when the two checkpoints stop sharing their settings.
