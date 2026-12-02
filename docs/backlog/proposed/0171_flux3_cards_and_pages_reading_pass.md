# Proposed: reading pass on the FLUX.3 cards and pages
## Metadata

- Created: 2026-12-02
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: none.
- ADR impact: none.

## Context

Follow-up of the FLUX.3 packages ([0139](../completed/0139_flux3_published_packages.md)). The
three cards on Hugging Face and the deployed pages have points that cost a first-time reader time.

## Problem

Nothing published is wrong; these points cost a reader time:

1. The cards advise the `mlxgen` Python import path and their own example imports from `mflux`.
2. The card examples run in order until the two-reference one, which needs a `lighthouse.png` that
   no earlier step makes and that the text does not present as the reader's own picture.
3. No card links the 4-bit package, the bfloat16 package or the collection; the 4-bit and
   bfloat16 cards link the 8-bit one only.
4. The 4-bit card says its images are 45.2 dB or more from the rated ones and the quantization
   page says 44.99 dB or more for the packages together; neither says which package sets the
   lower figure.
5. `docs/flux3-quantization.md`: the Summary table has eight columns and its last one falls
   outside the article column at a desktop width; the speed sentences list series of runs without
   giving one expectation.
6. `docs/quantization.md` gives the size of the three packages in GiB in its matrices and in GB in
   its FLUX.3 section.
7. `docs/huggingface-publishing.md` reads as an upload recipe for the AbstractFramework
   organisation.
8. The docs site serves the backlog pages: they are outside the navigation but inside the site
   search, next to the guides.

## Candidates

1. One documentation change for items 4 to 8, and a card template change for items 1 to 3 that
   takes effect on the next package prepared; the published cards stay as they are unless a Hub
   edit is decided separately.
2. Items 5 and 8 only (layout and search).
3. Leave as is.

## Promotion criteria

Promote with the next documentation pass or before the next package is published.
