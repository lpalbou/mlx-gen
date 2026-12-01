# Proposed: FLUX.3 step speed

## Metadata

- Created: 2026-11-30
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0001](../../adr/0001_runtime_smoke_validation_for_model_routes.md) (model-backed proof before a route or package is described as working)
- ADR impact: none.

## Context

Follow-up of the FLUX.3 Image Klein integration ([0138](../completed/0138_flux3_image_klein_family.md)). A FLUX.3 denoising step in bfloat16 takes 2.2 to 2.5 s at `1024x1024` in runs made back to back
(1.1 to 1.5 s in another series of three runs) and 0.72 s at `512x512` on the base checkpoint, on
an Apple M5 Max.

## Problem

- The FLUX.3 step is not compiled; FLUX.2 Klein compiles its predict step.
- On the base checkpoint, the text and reference streams through the per-stream blocks do not
  depend on the step, yet they are recomputed at each of the two passes (conditional and
  unconditional) of each of the 50 steps.

## Candidates

1. Compile the step, following the FLUX.2 pattern (weights evaluated before compiling, one trace
   per input shape), and measure time and memory.
2. Cache the step-independent stream outputs once per run (and once per pass on base), and measure
   the memory they hold against the time saved.
3. Leave the step as is.

## Promotion criteria

Promote when FLUX.3 speed is requested, or after [0143](0143_flux3_transformer_numeric_fixture.md)
exists so a rework can be checked numerically. Output must stay pixel-identical or the difference
must be measured.
