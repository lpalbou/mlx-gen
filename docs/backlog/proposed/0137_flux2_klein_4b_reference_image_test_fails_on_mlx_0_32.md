# Proposed: the FLUX.2 Klein 4B reference-image test fails on MLX 0.32

## Metadata

- Created: 2026-11-29
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0001](../../adr/0001_runtime_smoke_validation_for_model_routes.md)
  (model-backed runtime proof for model routes).
- ADR impact: none.

## Context

`tests/image_generation/test_generate_image_flux2_klein.py::test_flux2_klein_text_to_image` is a
slow test: it generates one 1024x1024 image with `black-forest-labs/FLUX.2-klein-4B` (4 steps,
seed 5) and compares it with `tests/resources/reference_flux2_klein_tiger_swim.png`, failing above
15% of differing elements. It is not part of the continuous-integration selection, which excludes
slow tests. The reference image was last replaced when MLX 0.31 was allowed; MLX-Gen requires MLX
0.32.4 or later since 0.40.2.

## Problem

On an M5 Max with MLX 0.32.5 the test fails: 67.0% of elements differ, mean absolute difference
21.4 of 255. The generated image is a correct picture of the same scene with a different
composition, not a degraded one.

The output does not depend on the MLX-Gen version: run in the same environment, the sources of
0.24.0, 0.40.1, 0.40.3 and 0.40.4 produce pixel-identical images, all failing the comparison alike.
The difference is therefore between the environment of the reference and the current one. In line
with that, MLX itself changes results for a fixed seed: the Bonsai binary checkpoint gives a
different image on MLX 0.32.4 and on 0.32.5 with the same MLX-Gen sources.

Not established: whether the MLX version, the chip, or both account for the difference; whether the
other slow reference tests are affected (the FLUX.2 Klein 9B ones were not run, their source
repository not being cached).

## Candidates

1. Regenerate the reference image on the lowest MLX version MLX-Gen supports and record that
   version beside it. Reference images are replaced only on an explicit request.
2. Record the MLX version and chip a reference was made with, and skip or report rather than fail
   when they differ.
3. Compare with a measure that tolerates a different composition of the same scene, keeping the
   element-wise comparison for same-environment regressions.

## Promotion criteria

Promote before the next release whose changes touch FLUX.2 Klein generation, where this test is the
proof that output is unchanged. Until then, same-environment equality across versions (as measured
above) is the usable check.
