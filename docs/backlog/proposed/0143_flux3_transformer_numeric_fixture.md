# Proposed: a committed numeric fixture for the FLUX.3 transformer

## Metadata

- Created: 2026-11-30
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0001](../../adr/0001_runtime_smoke_validation_for_model_routes.md) (model-backed proof before a route or package is described as working)
- ADR impact: none.

## Context

Follow-up of the FLUX.3 Image Klein integration ([0138](../completed/0138_flux3_image_klein_family.md)). A tiny random-weight comparison of `Flux3Transformer` against the reference
implementation (distilled and base, with and without reference tokens) passes at a 5.6e-7 relative
error in float32. It runs from a script outside the repository and needs PyTorch.

## Problem

The fast suite checks shapes, configuration and wiring, not numbers against the reference. A wrong
position axis, modulation order or timestep handling would pass the fast suite and show only in a
slow run with real weights.

## Candidates

1. Commit the inputs and the reference outputs of the tiny model as a small test resource (a few
   hundred kilobytes) and compare in a fast test, with no PyTorch at test time.
2. Keep the script and run it by hand before releases that touch the transformer.

## Promotion criteria

Promote before the next change to the FLUX.3 transformer or to the FLUX.2 modules it uses.
