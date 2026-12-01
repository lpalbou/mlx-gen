# Proposed: a reference image for the slow FLUX.3 test

## Metadata

- Created: 2026-11-30
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0001](../../adr/0001_runtime_smoke_validation_for_model_routes.md) (model-backed proof before a route or package is described as working)
- ADR impact: none.

## Context

Follow-up of the FLUX.3 Image Klein integration ([0138](../completed/0138_flux3_image_klein_family.md)). `tests/image_generation/test_generate_image_flux3_klein.py` generates a `512x512`, 16-step
image from the cached distilled checkpoint and checks its size, its metadata and that it is not
degenerate (pixel spread, distinct colours, spatial structure).

## Problem

The test compares against no stored image, so a change that alters the picture while keeping it
plausible passes. The other families' slow tests compare with a reference image, and
[0137](0137_flux2_klein_4b_reference_image_test_fails_on_mlx_0_32.md) shows that such references
also depend on the MLX version and chip they were made with.

## Candidates

1. Add a reference image made on the lowest supported MLX version, recorded beside it, and compare
   element-wise as the other slow tests do.
2. Add the reference and compare with a measure that tolerates a different MLX version (PSNR above a
   threshold), keeping the element-wise check for same-environment runs.
3. Keep the structural checks only.

## Promotion criteria

Promote with the decision on [0137](0137_flux2_klein_4b_reference_image_test_fails_on_mlx_0_32.md),
so all slow image tests follow one rule. Reference images are added or replaced only on an
explicit request.
