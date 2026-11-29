# Proposed: low-RAM mode frees the Bonsai transformer only at the next garbage collection

## Metadata

- Created: 2026-11-29
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: none apply directly.
- ADR impact: none.

## Context

`--low-ram` (the `MemorySaver` callback) drops the text encoder before the denoising loop and, when
one image is requested, the transformer after it, so the VAE decode runs without them. On FLUX.2
Klein the transformer's memory comes back when `generate_image` returns. On Bonsai Image it does
not: the memory stays allocated until Python's cyclic garbage collector next runs.

## Problem

`Flux2KleinFastTransformer` (`src/mflux/models/flux2/model/flux2_transformer/klein_fast/transformer.py`)
stores a compiled forward function that closes over the transformer itself. Setting
`model.transformer = None` therefore leaves a reference cycle, which reference counting cannot free.

Measured with 0.40.4 on MLX 0.32.5, one 512x512 image, 4 steps, `MemorySaver(keep_transformer=False)`,
garbage collector disabled so the result does not depend on when it happens to run:

| Checkpoint | MLX memory after the run | After dropping the model and `gc.collect()` |
| --- | ---: | ---: |
| `prism-ml/bonsai-image-binary-4B-mlx-1bit` | 1.07 GB | 0.00 GB |
| `prism-ml/bonsai-image-ternary-4B-mlx-2bit` | 1.53 GB | 0.00 GB |

On the binary checkpoint with the model kept, a collection alone brings 1.07 GB down to 0.11 GB,
the VAE. Inside the run, right after the callback released the transformer and before the decode,
the transformer object was still alive (0.97 GB of MLX memory).

A second, smaller effect applies to every FLUX.2 Klein route: `generate_image` keeps the compiled
denoising function in a local variable until it returns, and that function closes over the
transformer. Checked with stand-in weights: the transformer is still alive in the after-loop
callback and is released when `generate_image` returns. The decode of a `--low-ram` run therefore
happens with the transformer still in memory on FLUX.2 Klein too.

## Candidates

1. Have the compiled forward close over the megakernel instead of the transformer, so releasing the
   transformer frees it at once. No change to results.
2. Drop the local reference to the compiled denoising function before the decode in the FLUX.2
   Klein generation loops (text-to-image, edit, inpaint, outpaint), so `--low-ram` decodes without
   the transformer as it states.
3. Not measured: the peak memory either change saves on real FLUX.2 Klein weights. On Bonsai the
   `--low-ram` peak at 512x512 was 4.26 GB (binary) and 5.33 GB (ternary) of MLX memory, reached
   before the decode, so the gain there is in memory held after the run, not in the peak.

## Promotion criteria

Promote when a host keeps a process alive after low-RAM Bonsai runs without collecting garbage
itself, or when a FLUX.2 Klein decode at a large canvas is the peak of a `--low-ram` run on a small
machine. A fix needs a test that the transformer is unreachable once released, without a
collection.
