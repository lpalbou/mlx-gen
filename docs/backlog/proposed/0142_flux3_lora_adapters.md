# Proposed: LoRA adapters for FLUX.3 Image Klein

## Metadata

- Created: 2026-11-30
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0001](../../adr/0001_runtime_smoke_validation_for_model_routes.md) (model-backed proof before a route or package is described as working), [0002](../../adr/0002_no_silent_automatic_fallbacks.md) (unsupported requests fail closed)
- ADR impact: none.

## Context

Follow-up of the FLUX.3 Image Klein integration ([0138](../completed/0138_flux3_image_klein_family.md)). FLUX.3 takes no LoRA in 0.41.0: every capability row reports `lora_status:
"unsupported"`, and the router and the model refuse `--lora-paths` before loading weights.

## Problem

Adapters for FLUX.3 Image Klein exist and will multiply. Two kinds matter:

- plain LoRA on the transformer linears, which needs a key mapping for `Flux3Transformer` and a
  validation run with a real adapter (same seed, with and without the adapter);
- adapters extracted from the base model for the distilled one, which also use LoKr and direct
  weight deltas; the shared loader supports neither.

## Candidates

1. Plain LoRA first: key mapping, application report, one validated row on the distilled checkpoint
   (and the base one if an adapter targets it).
2. LoKr and weight-delta support in the shared loader, which would serve other families too.
3. Keep the refusal until a concrete adapter is requested.

## Promotion criteria

Promote when a specific FLUX.3 adapter is requested. A route becomes `validated` only with a
same-seed A/B proof.
