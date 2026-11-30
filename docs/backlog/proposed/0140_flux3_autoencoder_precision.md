# Proposed: autoencoder precision for FLUX.3 Image Klein

## Metadata

- Created: 2026-11-30
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0001](../../adr/0001_runtime_smoke_validation_for_model_routes.md) (model-backed proof before a route or package is described as working)
- ADR impact: none.

## Context

Follow-up of the FLUX.3 Image Klein integration ([0138](../completed/0138_flux3_image_klein_family.md)). The FLUX.3 autoencoder is published in float32. MLX-Gen loads it in bfloat16, as it does
for FLUX.2.

## Problem

Measured against the float32 reference:

- decode: 50.2 dB at `512x512`, 52.3 dB at `1024x1024`;
- reference-image tokens (the encoder output an edit conditions on) differ by 2.2 % with one
  reference and 3.0 % with two, where the reference implementation in bfloat16 differs by 0.2 %.

End-to-end edits still agree with the reference implementation at 45.1 dB (one reference) and
34.1 dB (two references), so the effect on finished images is not established.

## Candidates

1. Float32 arithmetic for the reference encode only: the tokens edits condition on move closest to
   the reference, at a small one-off cost per reference.
2. Float32 for the whole autoencoder: decode too; the extra memory at decode, where the default
   peak already sits (see [0141](0141_low_memory_autoencoder_decode.md)), must be measured first.
3. Keep bfloat16 and record the measured gap.

## Promotion criteria

Promote if edit fidelity to the references is reported as weak, or together with
[0141](0141_low_memory_autoencoder_decode.md) when the decode path is reworked.
