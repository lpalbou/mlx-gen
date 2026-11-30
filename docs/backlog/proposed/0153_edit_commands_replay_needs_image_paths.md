# Proposed: replay from metadata on the FLUX.2 and Qwen edit commands needs `--image-paths`

## Metadata

- Created: 2026-12-01
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: none.
- ADR impact: none.

## Context

`CommandLineParser.parse_args` restores `image_paths` from a metadata record when the command
defines `--image-paths` and the command line gives none (0.41.0). `mlxgen-generate-flux3` defines it
as optional, so `mlxgen-generate-flux3 -C <record>` replays an edit with its references.
`mflux-generate-flux2-edit` and `mflux-generate-qwen-edit` declare `--image-paths` with
`required=True`.

## Problem

argparse checks required options before the record is read, so those two commands refuse a replay
that gives only the record (0.41.0, empty offline Hugging Face home):

| Command | Result |
| --- | --- |
| `mflux-generate-flux2-edit -C <record>` | `flux2_edit_generate.py: error: the following arguments are required: --image-paths` |
| `mflux-generate-qwen-edit -C <record>` | `qwen_image_edit_generate.py: error: the following arguments are required: --image-paths` |
| `mlxgen generate -C <record>` | routes and forwards the recorded images; not affected |

## Candidates

1. Make `--image-paths` optional on both commands and refuse after parsing when neither the command
   line nor the record gives an image, with the same message.
2. Leave the family commands as they are and document `mlxgen generate -C` as the replay path.

## Promotion criteria

Promote with the next change to either edit command, or when a user replays through a family
command directly.
