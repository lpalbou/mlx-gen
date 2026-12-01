# Proposed: a terminal progress event when the denoising loop fails

## Metadata

- Created: 2026-11-30
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0003](../../adr/0003_runtime_truth_vs_consumer_convenience.md) (the runtime reports what it does)
- ADR impact: none.

## Context

Follow-up of the FLUX.3 Image Klein integration ([0138](../completed/0138_flux3_image_klein_family.md)). Progress subscribers rely on exactly one terminal phase per run: `complete`, `failed` or
`interrupted`.

## Problem

When an exception other than an interruption is raised inside the denoising loop, the model's
callback registry emits no terminal event: a subscriber attached with
`model.callbacks.subscribe_progress(...)` sees `denoise` events and then nothing. The CLI event
stream (`--json-events`) and the `generate_outputs(..., progress_callback=...)` wrapper report
`failed` themselves. This holds in every image family; FLUX.3 behaves as FLUX.2 does. In FLUX.3 a
failure during decode does emit `failed`.

## Candidates

1. Emit `failed` from the shared loop context for any exception, in all image families at once.
2. Document that direct subscribers must also watch the call for exceptions.

## Promotion criteria

Promote when a host relies on model-level subscriptions without the wrapper, or with the next
change to the shared callback context.
