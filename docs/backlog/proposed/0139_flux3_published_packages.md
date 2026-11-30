# Proposed: published MLX packages for FLUX.3 Image Klein

## Metadata

- Created: 2026-11-30
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0001](../../adr/0001_runtime_smoke_validation_for_model_routes.md) (model-backed proof before a route or package is described as working)
- ADR impact: none.

## Context

Follow-up of the FLUX.3 Image Klein integration ([0138](../completed/0138_flux3_image_klein_family.md)). MLX-Gen publishes no FLUX.3 package. Users download the official repository (about 20 GB in
bfloat16, gated) and quantize at load with `-q 8`, or prepare a package themselves.

## Problem

Every user downloads 20 GB to run a model whose 8-bit form is 9.2 GB, and an application that
addresses packages by `AbstractFramework/<name>` has no FLUX.3 handle.

Measured for the distilled checkpoint at `1024x1024` (Apple M5 Max, MLX 0.32.5):

| Candidate | Disk | Peak memory | Same-seed PSNR against bfloat16 |
| --- | ---: | ---: | ---: |
| `AbstractFramework/flux-3-image-klein-8bit` (as `mlxgen prepare -q 8` writes it) | 9.2 GB | 24.8 GB | 39.1 dB; pixel-identical to `-q 8` at load |
| uniform 4-bit (load-time `-q 4`) | not measured as a package | 19.7 GB | 25.3 dB, visible changes of detail |

## Candidates

1. Publish `AbstractFramework/flux-3-image-klein-8bit` and `-base-8bit` as written by
   `mlxgen prepare -q 8`.
2. Add `-4bit` packages only after a mixed-width study: uniform 4-bit is 25.3 dB from bfloat16,
   against 39.1 dB at 8-bit, so the 4-bit package would keep sensitive layers wider, be measured
   against a 4/8 mix, and keep the `-4bit` name.
3. Publish nothing and keep load-time quantization as the documented path.

License duties for a derivative under the FLUX Kommunity License: a copy of the license, the
attribution notice with a statement that the model was modified, and no implied endorsement.
`mlxgen prepare` already writes `LICENSE.md`, `text_encoder/LICENSE` (the text encoder's Apache-2.0
license), `NOTICE.md` and a card with a gated-access prompt; the repositories go up public and
gated.

## Promotion criteria

Promote when FLUX.3 is requested by package id from an application, or when the 8-bit package is
wanted for download size alone. Upload only with explicit approval.
