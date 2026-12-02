# Proposed: FLUX.3 messages and help a first-time user meets
## Metadata

- Created: 2026-12-02
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0002](../../adr/0002_no_silent_automatic_fallbacks.md) (refusals name what is wrong and what to do).
- ADR impact: none.

## Context

Follow-up of the FLUX.3 Image Klein integration ([0138](../completed/0138_flux3_image_klein_family.md)).
A first-use pass on mlx-gen 0.41.0 installed from PyPI, without loading weights, compared the
commands and refusals of `docs/flux3.md` with what the commands print.

## Problem

The requests are refused as documented, but several messages and help texts mislead:

1. `black-forest-labs/FLUX.3-image-klein` (dotted name): `mlxgen generate` ends in a Python
   traceback and a warning about a FLUX.2 command the user did not type; `mlxgen capabilities`
   returns FLUX.2 routes with exit status 0; the fix `docs/flux3.md` gives (`--base-model
   flux3-image-klein`) keeps the dotted name, which no repository has.
2. The license refusal of `mlxgen prepare` on a folder without its license files carries the
   documented message as an uncaught `FileNotFoundError`.
3. Of the 25 refusals of `mlxgen generate` for FLUX.3, 13 are printed under the program name
   `mlxgen-generate-flux3` with that command's usage block, which names `--image-paths` where the
   user typed `--image` or `--images`.
4. `mlxgen-generate-flux3 --help` reuses shared option texts for options the command refuses
   (`--lora-style`, `--scheduler`, `--canvas-policy exact-resize`) and gives a `--guidance`
   default of 3.5 that the distilled checkpoint refuses. `mlxgen generate --help` does not
   describe `-q` or `--stepwise-image-output-dir` and does not point to the family help.
5. A local adapter path that does not exist is answered as a repository to download.
6. `mlxgen prepare` on the prompt upsampler or on a FLUX.3 Dev name ends its message with a doubled
   full stop and a `--base-model` hint that cannot lift the refusal.
7. Small differences from the Refusals table: the negative-prompt message echoes the model name as
   typed and the route; `--image-strength` without an image gives another message; the family
   command run directly exits 1, not 2, for `--lora-scales` without `--lora-paths`.
8. `mlxgen --version` does not exist and falls through to `generate`; `mlxgen --help` prints the
   version.
9. After `mlxgen download` of a FLUX.3 model the suggested command uses a one-line prompt, where
   the guide asks for a full scene caption.
10. `skills/mlx-gen/references/capabilities-schema.md` does not name `supports_control_mask`, and
    its Python equivalent of `mlxgen validation` picks another default profile than the command
    for the 8-bit package.

## Candidates

1. Fix the messages and help texts in one change, each with a test on the printed text and exit
   status; refuse the dotted name with a message that names the repository id to use.
2. Fix items 1 to 3 (tracebacks and wrong program name) and leave the wording items.
3. Keep the behavior and correct `docs/flux3.md` where it differs.

## Promotion criteria

Promote on a user report of any of these, or with the next FLUX.3 change. None changes generated
images.
