# Proposed: bound the prompt cache by size for long captions

## Metadata

- Created: 2026-11-30
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0003](../../adr/0003_runtime_truth_vs_consumer_convenience.md) (the runtime reports what it does)
- ADR impact: none.

## Context

Follow-up of the FLUX.3 Image Klein integration ([0138](../completed/0138_flux3_image_klein_family.md)).
FLUX.2 Klein and FLUX.3 share one bounded least-recently-used prompt cache,
`PromptCache` in `src/mflux/utils/prompt_cache.py`, applied to the dict each loaded model holds as
`prompt_cache`. It keeps `PromptCache.MAX_ENTRIES` (8) prompts per model, a bound sized for FLUX.2
Klein 9B entries of about 12-13 MB. FLUX.3 captions are long (up to 8192 tokens) because the model
is trained on full scene captions.

## Problem

A FLUX.3 cache entry is about 40 KB per token: about 21 MB at 512 tokens and about 336 MB at the
8192-token cap. Eight entries at the cap hold about 2.7 GB, which a long-running host keeps for the
life of the model.

## Candidates

1. Bound the shared cache by bytes (for example a fixed budget) as well as by count, for every
   model that uses it.
2. Let each caller pass its own count, and lower it for FLUX.3.
3. Keep the count bound and document the worst case.

## Promotion criteria

Promote when a host keeps a FLUX.3 model loaded across many long captions, or when memory reports
from such a host show the cache.
