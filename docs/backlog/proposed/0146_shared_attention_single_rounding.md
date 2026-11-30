# Proposed: single rounding of queries and keys in the shared attention helper

## Metadata

- Created: 2026-11-30
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0001](../../adr/0001_runtime_smoke_validation_for_model_routes.md) (model-backed proof before a route or package is described as working)
- ADR impact: none.

## Context

Follow-up of the FLUX.3 Image Klein integration ([0138](../completed/0138_flux3_image_klein_family.md)). The shared attention helper used by FLUX.2 and FLUX.3 rounds the normalised queries and keys
to the stream dtype before applying the rotary embedding. The FLUX.3 reference keeps them in float32
through normalisation and rotation and rounds once.

## Problem

The two orders differ in the last bits. Measured on a random model in bfloat16, the distance to the
reference is 3.2e-3 to 4.1e-3 either way: no measurable effect today.

## Candidates

1. An opt-in single-rounding path in the shared helper, used by FLUX.3, which matches the reference
   order exactly; FLUX.2 keeps its current path unless measured otherwise.
2. Leave the helper unchanged.

## Promotion criteria

Promote if a parity comparison with real weights shows a gap this order explains, or together with
[0145](0145_flux3_step_speed.md) when the attention path is reworked.
