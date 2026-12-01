# Proposed: align the `--family` choices of `generate` and `capabilities`

## Metadata

- Created: 2026-11-30
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0002](../../adr/0002_no_silent_automatic_fallbacks.md) (unsupported requests fail closed)
- ADR impact: none.

## Context

Follow-up of the FLUX.3 Image Klein integration ([0138](../completed/0138_flux3_image_klein_family.md)). `flux3` was added to both lists.

## Problem

`mlxgen generate --family` (from `router_options.py`) accepts `qwen`, `flux2`, `flux3`, `fibo`,
`z-image`, `ernie-image`, `wan` and `bonsai`. `mlxgen capabilities --family` (in `mlx_gen.py`)
accepts those plus `minimax-h3`, `seedvr2` and `swiftvr`. SeedVR2 and SwiftVR run through
`mlxgen upscale`, so their absence from `generate` is expected; `minimax-h3` is a `generate` family
that `generate --family` refuses as an invalid choice. The two lists are maintained separately.

## Candidates

1. Derive both lists from one source (the family ids task inference knows), with `generate` taking
   the families it routes, so `minimax-h3` is accepted.
2. Add `minimax-h3` to the `generate` list by hand.
3. Leave the lists and document the difference (`docs/api.md` already states both).

## Promotion criteria

Promote with the next router change or the next family added.
