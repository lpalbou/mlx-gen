# Proposed: files required by path resolution that no run reads

## Metadata

- Created: 2026-11-29
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: none apply directly.
- ADR impact: none.

## Context

Path resolution treats every entry of a weight definition's `get_download_patterns()` as required:
a cached repository or a `./models/<name>` folder missing one of them is answered with
`MLX-Gen will not download model files during generation`. Files worth fetching that a run does not
need belong in `get_optional_download_patterns()`, which `mlxgen download` adds to what it fetches.
MiniMax-H3 follows this, and 0.40.4 moved Bonsai's `README.md`,
`LICENSE`, `NOTICE.md` and `manifest.json` there.

## Problem

Three required entries remain that no code reads at load or generation time:

| Definition | Entry | Where |
| --- | --- | --- |
| Bonsai Image | `scheduler/*.json` | `BonsaiImageWeightDefinition.get_download_patterns` |
| ERNIE Image Turbo | `README.md` | `ErnieImageWeightDefinition.get_download_patterns` |
| SeedVR2 3B prepared package | `README.md` | `SeedVR2WeightDefinition3BPrepared.get_download_patterns` |

For Bonsai this was run: a folder holding the binary checkpoint without `scheduler/` generates, and
the image is pixel-identical to the one from the full snapshot (Bonsai's scheduler is built in code
with a fixed shift). A folder is not checked against the patterns; the same content in a cache,
addressed by repository id, is refused. The ERNIE and SeedVR2 entries were established by reading:
no code under `src/` opens a model's `README.md` (LoRA compatibility reads the card of a LoRA
repository, not of a model).

## Candidates

1. Move the three entries to `get_optional_download_patterns()` of their definitions, with a
   resolution test per family that a layout without them resolves, as
   `test_bonsai_cache_with_only_the_files_a_run_needs_resolves` does. `mlxgen download` keeps
   fetching them; `test_download_command_uses_ernie_source_patterns` already expects `README.md` in
   the ERNIE download.
2. Review the other definitions the same way (`model_index.json` and `scheduler/*.json` on FIBO and
   Wan are read or not: not established here).

## Promotion criteria

Promote when a package or cache is produced without one of these files, or together with the next
change to any of the three definitions.
