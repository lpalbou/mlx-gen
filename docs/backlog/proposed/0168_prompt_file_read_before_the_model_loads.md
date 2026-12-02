# Proposed: read the prompt before the model loads, and fail with a non-zero status
## Metadata

- Created: 2026-12-02
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0002](../../adr/0002_no_silent_automatic_fallbacks.md) (a request that cannot run is refused, not passed over).
- ADR impact: none.

## Context

Every family command reads its prompt with `PromptUtil.read_prompt(args)` inside the seed loop,
after the model is constructed (for FLUX.3: `src/mflux/models/flux3/cli/flux3_generate.py`, model
at the `Flux3Klein(...)` call, prompt in the `generate_image(...)` call). Thirty command modules
catch `PromptFileReadError` with `StopImageGenerationException`, print the message with
`cli_print` and return.

## Problem

A `--prompt-file` that does not exist or is empty is reported only after every weight file is
loaded (9.9 GB for the FLUX.3 8-bit package), on standard output, and the command ends with exit
status 0. A script or an agent reads that as success with no image. FLUX.3 documents a caption
file as its usual input, so a mistyped file name is a likely first mistake. The prompt is read
again for each seed on purpose, so that a file edited between seeds is picked up.

## Candidates

1. Read the prompt once with the other checks made before the load and refuse with
   `parser.error` (exit status 2) when the file is missing or empty; keep the per-seed read, and
   when it fails later exit non-zero with the message on standard error and a `failed` event under
   `--json-events`.
2. Only change the exit status and the stream of the late failure.
3. Keep the behavior and document it.

## Promotion criteria

Promote with the next change to the shared command plumbing or on a report of a silent failure.
Needs one test per family command pattern: a missing prompt file loads no weight and exits with
status 2.
