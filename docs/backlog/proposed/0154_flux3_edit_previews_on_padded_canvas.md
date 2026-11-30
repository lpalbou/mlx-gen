# Proposed: FLUX.3 edit step previews are written on the padded canvas

## Metadata

- Created: 2026-12-01
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: none.
- ADR impact: none.

## Context

Follow-up of the FLUX.3 Image Klein integration ([0138](../completed/0138_flux3_image_klein_family.md)).
A one-reference FLUX.3 edit runs on the reference padded to the 16-pixel grid (a `500x380`
reference becomes a `512x384` canvas, the image placed at `(6, 2, 506, 382)` with reflected
borders), and `Flux3Klein.generate_image` crops the decoded result back to the reference's size
after the loop.

## Problem

`--stepwise-image-output-dir` decodes each step from the latents at the size of the run's `Config`,
which is the padded canvas. Step previews and their composite are therefore `512x384` with the
reflected border, while the final image is `500x380`. Several references and text-to-image are not
affected: their canvas is the output size.

## Candidates

1. Pass the crop box to the step-preview handler (through the callback context) so previews are
   cropped like the final image.
2. Keep the padded previews and state it on the previews page.

## Promotion criteria

Promote when previews are used to judge FLUX.3 edits, or with the next change to the shared
step-preview handler.
