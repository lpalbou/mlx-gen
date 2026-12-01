# Proposed: a save into a folder that holds an earlier save leaves its weight shards in place

## Metadata

- Created: 2026-12-01
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0002](../../adr/0002_no_silent_automatic_fallbacks.md) (no silent mixing of
  weights from two sources).
- ADR impact: none.

## Context

Found while adding LoRA to FLUX.3 Image Klein ([0142](../completed/0142_flux3_lora_adapters.md)).
`ModelSaver._save_weights` (`src/mflux/models/common/weights/saving/model_saver.py`) writes each
component as shards `0.safetensors`, `1.safetensors`, ... and a `model.safetensors.index.json`. It
removes nothing first. Every family saves through it (`mlxgen prepare`, `save_model`).

## Problem

When `--path` names a folder that already holds an earlier save with more shards (for example a
bfloat16 save, then an 8-bit save into the same folder), the extra shards of the earlier save stay
beside the new ones. The index lists only the new shards, but `WeightLoader` reads every
`*.safetensors` file of a component folder, so the stale shards are loaded with the new ones.

## Candidates

1. Refuse a `--path` that already holds MLX-Gen weight files, unless an explicit overwrite option
   is given.
2. Before writing a component, remove the shards and index the saver itself wrote there (files
   named `<n>.safetensors` and `model.safetensors.index.json`), leaving other files alone.
3. Load only the files the index lists when an index is present.

## Promotion criteria

Promote with the next change to `ModelSaver` or `mlxgen prepare`, or when a user reports a package
that fails its load checks after a second `prepare` into the same folder. Any option needs a test
that saves twice into one folder with a different shard count.
