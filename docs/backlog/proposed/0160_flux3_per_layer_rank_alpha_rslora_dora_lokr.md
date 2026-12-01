# Proposed: per-layer rank or alpha patterns, rsLoRA, DoRA and LoKr on FLUX.3

## Metadata

- Created: 2026-12-01
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0002](../../adr/0002_no_silent_automatic_fallbacks.md) (a file that cannot be
  applied as trained is refused, not approximated).
- ADR impact: none.

## Context

Follow-up of FLUX.3 LoRA support ([0142](../completed/0142_flux3_lora_adapters.md)). FLUX.3 refuses,
before any weight loads:

- PEFT files whose `lora_adapter_metadata` sets a non-empty `alpha_pattern` or `rank_pattern`, or
  `use_rslora` / `use_dora` other than false;
- files with LoKr tensors (`lokr_*`) or DoRA magnitudes (`dora_scale`, `lora_magnitude_vector`).

Each is applied differently from a plain LoRA (per-layer alpha or rank, `alpha / sqrt(rank)`
scaling, a weight-norm magnitude, a Kronecker product), and the shared loader computes only
`scale x alpha / rank x up @ down`.

## Problem

None of the published FLUX.3 adapters recorded in `tests/resources/flux3_lora_keys/` uses these
forms, but trainers can write them, and such files are refused with a message.

## Candidates

1. Per-layer patterns and rsLoRA first: they change only the factor per layer, inside the existing
   arithmetic.
2. DoRA and LoKr in the shared loader, for every family, with their own layer types.
3. Keep the refusals.

## Promotion criteria

Promote when a user brings a FLUX.3 adapter in one of these forms. Each form needs a synthetic case
in `flux3_lora_cases.txt` (shared with AbstractVision) and, before any validated row, a same-seed
A/B against the reference implementation.
