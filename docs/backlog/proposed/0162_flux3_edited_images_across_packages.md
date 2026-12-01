# Proposed: whole edited images compared across the FLUX.3 packages

## Metadata

- Created: 2026-12-01
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0001](../../adr/0001_runtime_smoke_validation_for_model_routes.md) (model-backed
  proof before a route or package is described as working).
- ADR impact: none.

## Context

Follow-up of the FLUX.3 packages ([0139](../completed/0139_flux3_published_packages.md)). Same-seed
images and the blind rating cover text-to-image only. On the two recorded edit scenes the
transformer's velocity error is 0.039 at 6 bits against 0.016 at 8 bits, and a quantized text
encoder causes 0.0077 to 0.0081 at 8 and 6 bits and 0.0098 to 0.0107 at 4 bits. Six edits are
measured against their source outside the changed rectangle: 4.48 of 255 with the 8-bit package,
4.71 at the 4-bit package's widths and 5.96 at 4 bits throughout, the last two quantized at load
with the autoencoder's attention projections quantized as well. The docs say that whole edited
images are not compared across widths.

## Problem

An edit is judged by how well it keeps the reference outside the change and by the change itself.
The 4-bit package as stored is not run on edits, the bfloat16 weights are not in the six-edit
measurement, and no edit is rated.

## Candidates

1. One- and two-reference edits on the three packages, same prompts and seeds; source preservation
   outside the edited area and same-seed PSNR against bfloat16.
2. Add the edited images to a blind rating with the same rubric as the text-to-image one.
3. Keep the documented limit.

## Promotion criteria

Promote when edit quality of the 4-bit package is questioned, or before the 4-bit package is
recommended for editing. About 12 minutes of GPU time for candidate 1.
