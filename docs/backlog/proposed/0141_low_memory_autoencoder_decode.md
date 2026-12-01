# Proposed: low-memory autoencoder decode for the FLUX.2 latent space

## Metadata

- Created: 2026-11-30
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0001](../../adr/0001_runtime_smoke_validation_for_model_routes.md) (model-backed proof before a route or package is described as working)
- ADR impact: none.

## Context

Follow-up of the FLUX.3 Image Klein integration ([0138](../completed/0138_flux3_image_klein_family.md)). FLUX.2 Klein, Bonsai and FLUX.3 share the FLUX.2 autoencoder, which decodes the whole image
in one graph.

## Problem

At `1024x1024` the decode, not the denoising loop, sets the peak: about 32 GB of MLX memory during
decode against 28.6 GB during denoising, unquantized FLUX.3. `--low-ram` with the 8-bit package already
brings the whole FLUX.3 run to 8.1 GB, so the gain is for runs without `--low-ram` and for larger canvases.

## Candidates

1. A strip decoder that decodes horizontal bands with normalisation statistics computed over the
   full image, so the result matches the one-graph decode; lowers the default peak of FLUX.2,
   Bonsai and FLUX.3 alike.
2. Decode in independent tiles: simpler, but each tile normalises on its own statistics and seams
   can show.
3. Leave the decode as is and point memory-constrained users to `--low-ram`.

## Promotion criteria

Promote when a default-settings run at `1024x1024` or above is reported out of memory on a
supported machine, or when canvases above `1024x1024` become a documented profile. Output must stay
pixel-identical or the difference must be measured and documented.
