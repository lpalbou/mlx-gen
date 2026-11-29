# Proposed: Bernini loaded with `model_path` set to a repository id is refused

## Metadata

- Created: 2026-11-29
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0007](../../adr/0007_role_aware_reference_conditioning_and_factored_model_sources.md)
  (factored model sources).
- ADR impact: none.

## Context

Bernini-R resolves its files as factored sources: the text encoder, tokenizer and VAE from a base
repository and the transformer from a transformer repository, each with its own required files.
`WanInitializer._resolve_component_sources` takes that route only when `model_path` is `None`. With
any `model_path` it resolves one monolithic source against the full Wan pattern list, which
includes `model_index.json`. The Bernini repositories publish `config.json` at their root and no
`model_index.json`.

## Problem

From Python, with `AbstractFramework/bernini-r-1.3B-diffusers-bf16` complete in the Hugging Face
cache (0.40.4):

| Call | Result |
| --- | --- |
| `BerniniRenderer(model_config=ModelConfig.from_name("bernini-r-1.3b-bf16"))` | resolves (factored) |
| same, `model_path=<snapshot folder>` | resolves (a folder is not checked against the patterns) |
| same, `model_path="AbstractFramework/bernini-r-1.3B-diffusers-bf16"` | `DownloadRequiredError`: `MLX-Gen will not download model files during generation`, naming a `mlxgen download` command for a repository that is already complete |

The refusal comes before any weight is read. `mlxgen generate --model bernini-r-1.3b-bf16` and the
repository id as `--model` are not affected: the CLI passes no `model_path` for a catalog name. A
host that passes the repository id as `model_path` is.

## Candidates

1. When the model config declares factored sources and `model_path` is a repository id equal to one
   of them, resolve as factored.
2. Give the monolithic route of a factored model the union of the base and transformer patterns
   instead of the Wan list, so one repository holding both resolves by id or by folder alike.
3. Either way, add a resolution test on a layout with the published Bernini file names.

## Promotion criteria

Promote when a host loads Bernini by repository id through `model_path`, or with the next change to
Wan source resolution.
