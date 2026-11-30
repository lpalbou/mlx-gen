# Proposed: an early FLUX.3 license check that does not depend on downloads being allowed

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
A FLUX.3 package must carry `LICENSE.md` and `text_encoder/LICENSE`.
`Flux3Initializer._resolve_root` checks for them before any weight is downloaded or loaded, but
only when `downloads_enabled()` is true, which is how it recognises the `mlxgen prepare` flow.
`Flux3Klein.save_model` checks again before writing.

## Problem

- The early check is tied to the download policy, not to the intent of packaging. A caller that
  constructs `Flux3Klein(...)` with downloads disabled and then calls `save_model` (the Python
  route to a package) loads all the weights, about 20 GB in bfloat16, before the license check
  refuses the source.
- In `mlxgen prepare` the refusal ends with a Python traceback; the message is the last line
  (`FileNotFoundError: '<folder>' lacks LICENSE.md and text_encoder/LICENSE, ...`), not a usage
  error.

## Candidates

1. Check the license files in the prepare entrypoint, from the resolved source, before the model is
   constructed, and report the refusal as a usage error; keep the check in `save_model` as the
   guarantee.
2. Pass an explicit packaging flag to the initializer instead of reading the download policy.
3. Keep the current behaviour; `mlxgen prepare` already checks early.

## Promotion criteria

Promote with the next change to `mlxgen prepare` or to FLUX.3 loading, or when a host prepares
FLUX.3 packages from Python.
