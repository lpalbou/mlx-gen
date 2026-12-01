# Proposed: `validated_quantization_bits` and `recommended_quantize` on FLUX.3 rows

## Metadata

- Created: 2026-12-01
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0001](../../adr/0001_runtime_smoke_validation_for_model_routes.md) (fields that
  say "validated" need recorded evidence).
- ADR impact: none.

## Context

Follow-up of the FLUX.3 packages ([0139](../completed/0139_flux3_published_packages.md)). The
`flux3.text` and `flux3.edit` rows publish `measured_runs` of the packages; `weight_precision`,
`recommended_quantize` and `validated_quantization_bits` stay unset. MiniMax-H3 rows set all three.

## Problem

A host that builds a quantization control from these fields offers no default for FLUX.3 and
cannot tell measured widths from accepted ones. Setting `validated_quantization_bits` narrows the
widths a host accepts at load (AbstractVision reads it as the allowed set), and the 4-bit
measurements show a level blind score but a lower same-seed PSNR, which is not what "validated"
says on other families.

## Candidates

1. `weight_precision: "bf16"`, `recommended_quantize: 8`, `validated_quantization_bits: [8, 4]`
   on the distilled rows, base rows unset; check the effect on hosts first.
2. `weight_precision` and `recommended_quantize` only.
3. Keep the fields unset; hosts read `measured_runs`.

## Promotion criteria

Promote when a host asks for a FLUX.3 default width, or with the next capability-schema change.
