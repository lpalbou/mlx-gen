# Proposed: RMSNorm epsilon in FLUX.2 attention

## Metadata

- Created: 2026-11-30
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0001](../../adr/0001_runtime_smoke_validation_for_model_routes.md) (model-backed proof before a route or package is described as working)
- ADR impact: none.

## Context

Follow-up of the FLUX.3 Image Klein integration ([0138](../completed/0138_flux3_image_klein_family.md)). `Flux2Attention` normalises queries and keys with `RMSNorm(eps=1e-5)` by default. A note in
the packed Klein blocks (`flux2_transformer/klein_fast/blocks.py`) records that the FLUX.2 Klein
checkpoints declare `eps: 1e-06` in their `transformer/config.json`. FLUX.3 passes `1e-6`
explicitly through the new `eps` argument.

## Problem

FLUX.2 Klein may run its query and key normalisation with an epsilon ten times larger than its
checkpoint declares. The effect on images has not been measured.

## Candidates

1. Measure FLUX.2 Klein with `1e-6` against `1e-5` on the slow reference prompts and against the
   reference implementation; switch if it moves closer.
2. Leave `1e-5` and record the measurement.

## Promotion criteria

Promote with the next FLUX.2 Klein parity work. A switch changes FLUX.2 images for a given seed and
must be stated in the changelog.
