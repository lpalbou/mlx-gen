# Proposed: strict adapter loading and the adapter precision cast for other families

## Metadata

- Created: 2026-12-01
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0002](../../adr/0002_no_silent_automatic_fallbacks.md) (a requested adapter
  that cannot be applied fails closed).
- ADR impact: none.

## Context

Follow-up of FLUX.3 LoRA support ([0142](../completed/0142_flux3_lora_adapters.md)). The shared
`LoRALoader.load_and_apply_lora(_detailed)` gained two keyword options, both off by default:

- `strict=True`: every key of every file must map to exactly one layer slot, and every file is
  checked before the first layer changes. Unmatched keys, duplicate slots, incomplete down/up
  pairs, missing targets, shape mismatches and bad alpha values raise `LoRAStrictLoadError` with
  the kind and the first five keys.
- `adapter_dtype=...`: adapter matrices are cast to the model precision, so a float32 adapter on a
  bfloat16 layer does not promote the layer output to float32.

Only FLUX.3 passes them (`Flux3Initializer.apply_lora`). The other families keep the default load:
unmatched keys are reported and skipped, a later key for the same slot wins, and adapter matrices
keep their stored type.

## Problem

On the other families, an adapter that only partly matches still runs, and a float32 adapter may
run the adapted layers in float32. Both are silent.

## Candidates

1. Switch every family to `strict=True` and `adapter_dtype=ModelConfig.precision`, after replaying
   the validated LoRA rows to check that their files load unchanged under strict matching.
2. Switch family by family, starting with those whose adapters have no validated row.
3. Keep the defaults and report the unmatched count more prominently.

## Promotion criteria

Promote with the next LoRA change on another family, or when a partly matched adapter is reported.
Before switching a family, its validated rows must load under strict mode with the same applied
target counts.
