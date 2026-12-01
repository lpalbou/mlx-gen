# Proposed: align how a model with adapters loaded is saved

## Metadata

- Created: 2026-12-01
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0003](../../adr/0003_runtime_truth_vs_consumer_convenience.md) (the runtime
  reports what it does).
- ADR impact: none.

## Context

Follow-up of FLUX.3 LoRA support ([0142](../completed/0142_flux3_lora_adapters.md)). Two families
behave differently when `save_model` is called on an instance that has adapters loaded:

- FLUX.2 Klein (`Flux2Klein.save_model`) saves: `ModelSaver.save_component` bakes the adapters into
  the weights (`LoRASaver.bake_and_strip_lora`), and the model card says nothing about them.
- FLUX.3 Image Klein (`Flux3Klein.save_model`) refuses with
  `A FLUX.3 Image Klein model with adapters loaded cannot be saved: ...`.

`mlxgen prepare --lora-paths` is refused for every family, so the difference shows only from
Python.

## Problem

A FLUX.2 Klein package saved this way carries merged adapter weights that its card and metadata do
not declare, so the package presents itself as the base model.

## Candidates

1. Refuse on every family, as FLUX.3 does: adapters stay a run-time option.
2. Allow it everywhere, and have the card and `NOTICE.md` name each merged adapter with its scale.
3. Keep both behaviours and document the FLUX.2 one.

## Promotion criteria

Promote with the next change to `ModelSaver`, the model card, or `mlxgen prepare --lora-paths`.
