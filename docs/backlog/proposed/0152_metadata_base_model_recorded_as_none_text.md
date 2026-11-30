# Proposed: image metadata records the base model as the text "None"

## Metadata

- Created: 2026-12-01
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0003](../../adr/0003_runtime_truth_vs_consumer_convenience.md) (the runtime
  reports what it does).
- ADR impact: none.

## Context

`GeneratedImage._get_metadata` writes `"base_model": str(self.model_config.base_model)`. A model run
by its catalog name or official repository id has no base model, so the field holds the string
`"None"`, not JSON `null`. This holds in every image family; FLUX.3 exposed it because replay from
metadata is documented for it.

## Problem

- Consumers that read `base_model` from the sidecar get a non-empty string for a run that had no
  base model.
- `mlxgen generate -C <record>` reads the field and forwards it to the family command as
  `--base-model None`. For a catalog name the resolution ignores it, so a plain replay works. With
  an explicit `--model` pointed at a local package, it does not: replaying a record of a
  `black-forest-labs/flux-3-image-klein` run with `--model ./flux-3-image-klein-8bit` ends with a
  traceback, `InvalidBaseModel: Invalid base_model. Choose one of [...]` (0.41.0, empty offline
  Hugging Face home). `ModelConfig.from_name("./mypkg", base_model="None")` fails the same way.

## Candidates

1. Write `null` when the config has no base model, and treat the text `"None"` as absent when a
   record is read back, so existing sidecars replay too.
2. Only the read side: ignore `"None"` in the router and in `CommandLineParser.parse_args`.

Either way, a metadata contract test on the field and a router replay test with a `--model`
override.

## Promotion criteria

Promote with the next metadata change, or when a host reads `base_model` from sidecars. Changing
the written value is a metadata-contract change and goes in the changelog.
