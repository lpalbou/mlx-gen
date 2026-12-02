# Proposed: write package shards with one tensor layout in every environment

## Metadata

- Created: 2026-12-02
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0001](../../adr/0001_runtime_smoke_validation_for_model_routes.md) (model-backed
  proof before a package is described as working).
- ADR impact: none.

## Context

Follow-up of the FLUX.3 packages ([0139](../completed/0139_flux3_published_packages.md)).
`ModelSaver._save_weights` (`src/mflux/models/common/weights/saving/model_saver.py`) writes each
shard with `mx.save_safetensors`. The same commit prepared the 8-bit and 4-bit FLUX.3 packages in two
environments with MLX 0.32.5: the repository's `uv.lock` environment (Python 3.10, safetensors
0.7.0, transformers 5.0.0) and the built wheel installed alone (Python 3.11, safetensors 0.8.0,
transformers 5.24.1).

## Problem

Every tensor had the same name, type, shape and bytes in both builds (1960 of 1960 for each
package), and the 8-bit package of the second build generated the same image, pixel for pixel. The
tensors sat in a different order inside each `.safetensors` file, so the SHA-256 of every weight
file differed. A package cannot be proved equal to another build by file hash, and a user who
prepares a package cannot compare it with the published one that way. Within one environment the
files are byte-identical from one run to the next.

## Candidates

1. Write each shard with its tensors in sorted name order through a writer that fixes the layout,
   and add a test that two saves of one model in different insertion orders give the same bytes.
2. Keep the writer and save a manifest with the package (name, type, shape and SHA-256 of every
   tensor), with a command that compares a folder against a manifest.
3. Keep both as they are and document that packages compare by tensor, not by file.

## Promotion criteria

Promote when a published package has to be rebuilt in another environment, when a user reports a
hash that differs from the Hub's, or with the next change to `ModelSaver`. Candidate 1 changes the
bytes of every package prepared afterwards, so it needs a statement in the changelog and no change
to the published packages.
