# Proposed: FLUX.3 names written with a dot need `--base-model`

## Metadata

- Created: 2026-12-01
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0002](../../adr/0002_no_silent_automatic_fallbacks.md) (unsupported requests
  fail closed).
- ADR impact: none.

## Context

Follow-up of the FLUX.3 Image Klein integration ([0138](../completed/0138_flux3_image_klein_family.md)).
A model is FLUX.3 when its name resolves to the catalog entries `flux3-image-klein` or
`flux3-image-klein-base`, whose aliases are `flux3-image-klein`, `flux3-klein`, `flux-3-image-klein`
and the `-base` forms. The official repositories are lowercase
(`black-forest-labs/flux-3-image-klein`). Black Forest Labs writes the earlier families with a dot
(`FLUX.2-klein-4B`), and users type FLUX.3 the same way.

## Problem

`black-forest-labs/FLUX.3-image-klein` matches no FLUX.3 alias. Measured on 0.41.0 with an empty,
offline Hugging Face home:

| Command | Result |
| --- | --- |
| `mlxgen generate --model black-forest-labs/FLUX.3-image-klein --prompt x` | routed to the FLUX.2 command (the name contains `klein`), which prints the legacy-command warning and ends with a traceback: `ModelConfigError: Cannot infer base_model from black-forest-labs/FLUX.3-image-klein` |
| same, with `--base-model flux3-image-klein` | resolves as FLUX.3 and reaches the download hint |
| `ModelConfig.from_name("black-forest-labs/FLUX.3-image-klein")` | `ModelConfigError: Cannot infer base_model ...` |

## Candidates

1. Add the dotted forms (`flux.3-image-klein`, `flux.3-klein`, and the `-base` forms) as aliases of
   the two entries, so the name resolves like the lowercase one; check that the FLUX.2 rule no
   longer claims it.
2. Normalise `flux.3` to `flux-3` before alias matching for FLUX.3 names only.
3. Keep the behaviour and refuse the dotted form with a message that names the lowercase id,
   instead of routing it to FLUX.2.

## Promotion criteria

Promote with the next change to FLUX.3 identity or model-name resolution, or when a user reports
the traceback. Any option needs router, capabilities and prepare tests on the dotted name.
