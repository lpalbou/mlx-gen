# Proposed: say so when a FLUX.3 edit reuses the seed that generated its reference

## Metadata

- Created: 2026-12-02
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0002](../../adr/0002_no_silent_automatic_fallbacks.md) (a run that cannot give
  what was asked says so).
- ADR impact: none.

## Context

Follow-up of the FLUX.3 Image Klein integration ([0138](../completed/0138_flux3_image_klein_family.md)).
An edit starts from noise drawn from `--seed` at the canvas size, and the canvas of a
single-reference edit is the reference's own size. Images written by `mlxgen generate` carry their
seed, size and model in their metadata.

## Problem

When the reference is an image FLUX.3 generated, an edit run with the same seed at the same size
starts from the same noise and returns almost the same picture. Measured on
`AbstractFramework/flux-3-image-klein-8bit` with a `1024x1024` picture generated at seed 42: a
caption asking for a snow scene changes the picture by a mean absolute difference of 13.8 of 255 at
seed 42 (a light frost) and by 49.4 at seed 7 (the snow scene, the subject kept); a two-reference
caption that adds an object from the second picture adds nothing at seed 42 and adds it at seed 7.
A fuller caption at seed 42 stays weak, and the bfloat16 weights behave the same (13.7). The base
checkpoint does too (`512x512`, 50 steps, guidance 3.5: 14.8 at the reference's seed, 54.0 at
another). A local repaint still applies at the reference's seed (a tower repainted in bands: 10.3
at the same seed, 9.0 at another, the change present in both); what barely shows is a change
across the whole picture, such as weather and light, or an object added from a second reference.
The run gives no sign of it: it completes and writes an image.

## Candidates

1. Before the run, read the metadata of each reference; when it records the model family, the seed
   and the size of this run, print a warning that names the cause and suggests another seed.
2. Derive the noise of an edit from the seed and the references together, so that a reused seed
   cannot reproduce the reference's noise; this changes every edit's output for a given seed.
3. Document the rule only (guide, model card and agent skill). Done in 0.41.1: the guide shows it
   with pictures, and the FAQ and troubleshooting pages carry an entry for the symptom.

## Promotion criteria

Promote on a user report of an edit that returns its reference, or with the next FLUX.3 change.
Candidate 1 needs a test with a reference whose metadata matches and one whose metadata does not.
Whether FLUX.2 Klein edits show the same effect is not measured.
