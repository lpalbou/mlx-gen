# Proposed: published packages of the FLUX.3 Image Klein base checkpoint

## Metadata

- Created: 2026-12-01
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0001](../../adr/0001_runtime_smoke_validation_for_model_routes.md) (model-backed
  proof before a route or package is described as working).
- ADR impact: none.

## Context

Follow-up of the FLUX.3 packages ([0139](../completed/0139_flux3_published_packages.md)). The
distilled checkpoint is published at 8 bits, 4 bits (6-bit transformer, 4-bit text encoder) and
bfloat16. `black-forest-labs/flux-3-image-klein-base` has no package: users download about 20 GB and
quantize at load, or prepare a package themselves.

## Problem

The `-q` widths apply to the base checkpoint unchanged, but nothing was measured on it: no velocity
error, memory or same-seed comparison. Base runs 50 steps with classifier-free guidance, so errors
may accumulate differently from the 16-step distilled checkpoint. Packages at the three widths
would add about 35.1 GB of disk, the sum of the components at each width (18.5, 9.9 and 6.7 GB on the
distilled checkpoint).

## Candidates

1. Measure the base transformer with `tools/flux3_quant_probe.py transformer` on recorded base
   inputs, then publish `-8bit` (and `-4bit` if its error is in line with the distilled one).
2. Publish all three widths as the distilled checkpoint has them.
3. Keep load-time `-q` as the documented path for base.

## Promotion criteria

Promote when an application asks for the base checkpoint by package id, or when base LoRA training
users ask for a smaller download. Measurement before any upload.
