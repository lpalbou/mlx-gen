# Proposed: check adapter keys and shapes on the module tree before the weights load

## Metadata

- Created: 2026-12-01
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0002](../../adr/0002_no_silent_automatic_fallbacks.md) (a refused adapter changes
  nothing).
- ADR impact: none.

## Context

Follow-up of FLUX.3 LoRA support ([0142](../completed/0142_flux3_lora_adapters.md)).
`Flux3Initializer.init` (`src/mflux/models/flux3/flux3_initializer.py`) checks each adapter file's
kind, metadata and tensor types before any weight loads (`check_lora`), but matches its keys to
layers in `apply_lora`, after the transformer, text encoder and autoencoder are loaded.

## Problem

A file whose keys match no layer, or whose matrices do not fit the layer they name, is refused only
after every weight file is read (9.9 GB for the 8-bit package, about 20 GB for the official
repository).
The module tree and the shapes of its linear layers are known from the config before any weight is
read.

## Candidates

1. Build the transformer without weights, run the strict key match and a shape check of each
   `lora_A` / `lora_B` pair against it in `check_lora`, then load.
2. Match the keys against the names in the checkpoint's index file, without building modules.
3. Keep the check after the load.

## Promotion criteria

Promote with the next change to the shared LoRA loader ([0157](0157_strict_lora_loading_for_other_families.md))
or when a user reports a long wait before an adapter refusal. Needs a test that a refused file
loads no weight.
