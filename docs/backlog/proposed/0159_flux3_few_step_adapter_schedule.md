# Proposed: few-step adapters with their own output heads and schedule for FLUX.3

## Metadata

- Created: 2026-12-01
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0001](../../adr/0001_runtime_smoke_validation_for_model_routes.md) (model-backed
  proof before a route is described as working), [0002](../../adr/0002_no_silent_automatic_fallbacks.md)
  (an adapter that cannot be applied as published is refused).
- ADR impact: none.

## Context

Follow-up of FLUX.3 LoRA support ([0142](../completed/0142_flux3_lora_adapters.md)). A third party
publishes few-step adapters in a format that is not a plain LoRA: besides low-rank matrices, the
file holds its own output heads (`pdd.heads`, or a three-dimensional `proj_out.weight`) and a sigma
grid and shift in its metadata (`pdd_config`). One is published for the FLUX.3 base checkpoint
(`NoiseToNova/Flux-3-Klein-turbo-pdd-4_8-steps`, key list in
`tests/resources/flux3_lora_keys/`). FLUX.3 refuses
these files: `it is a few-step adapter with its own output heads and schedule, not a plain LoRA`.

## Problem

Running such a file needs the extra heads in the transformer and the file's own sigma grid in place
of the flow-match schedule, a second sampling path for one family. The distilled checkpoint already
samples in 4 to 16 steps, so the gain over it is not known.

## Candidates

1. Measure first: the base checkpoint with the adapter (in the reference implementation) against
   the distilled checkpoint at equal step counts (4 and 8), same prompts and seeds, for quality and
   time. Build only if the adapter is clearly better.
2. Build the heads and the schedule for FLUX.3.
3. Keep the refusal and point users to the distilled checkpoint.

## Promotion criteria

Promote when a user asks for one of these adapters. The measurement in candidate 1 comes before any
build.
