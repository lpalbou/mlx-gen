# Completed: published MLX packages for FLUX.3 Image Klein

## Metadata

- Created: 2026-11-30
- Status: Completed
- Completed: 2026-12-02

## ADR status

- Governing ADRs: [0001](../../adr/0001_runtime_smoke_validation_for_model_routes.md) (model-backed
  proof before a route or package is described as working),
  [0002](../../adr/0002_no_silent_automatic_fallbacks.md) (a quantized package loads at the widths
  its tensors hold; a different `-q` is ignored with a warning, and damaged shapes are refused by name).
- ADR impact: none.

## Context

Follow-up of the FLUX.3 Image Klein integration ([0138](0138_flux3_image_klein_family.md)). The
proposal asked for an 8-bit package as `mlxgen prepare -q 8` writes it and for a 4-bit package only
after the widths of its layers were measured against a 4/8 mix.

## What shipped (release 0.41.0)

- Three packages of the distilled checkpoint, gated, FLUX Kommunity License, mlx-gen 0.41.0 or
  later, autoencoder at bfloat16 in all three:
  - `AbstractFramework/flux-3-image-klein-8bit`: transformer and text encoder at 8 bits, 9.9 GB of
    weight files (9,908,879,872 bytes);
  - `AbstractFramework/flux-3-image-klein-4bit`: transformer at 6 bits, text encoder at 4 bits,
    6.7 GB;
  - `AbstractFramework/flux-3-image-klein-bf16`: the released values at bfloat16, with the text
    encoder cut to the 32 layers the model reads, 18.5 GB.
- `-q 4` quantizes the transformer at 6 bits and the text encoder at 4 bits
  (`Flux3WeightDefinition.WIDE_AT_4`); `-q 3`, `5`, `6` and `8` are uniform; the autoencoder stays
  bfloat16 at every width. A package loads each layer at the width its tensors hold, read from their
  shapes.
- Measured numbers live in code once: `FLUX3_MEASURED_RUNS` and `FLUX3_PACKAGE_WEIGHT_BYTES`
  (`src/mflux/task_inference.py`) and `ModelCardSaver.FLUX3_MEASURED_FIDELITY`. The cards render
  their size and memory table and fidelity sentence from them, and the `flux3.text` and
  `flux3.edit` rows of the distilled checkpoint and its packages publish `measured_runs`.
- Docs: `docs/flux3-quantization.md` (new), `docs/flux3.md`, `docs/quantization.md`,
  `docs/recommendations.md`, `README.md`, the 0.41.0 changelog section, `llms.txt`,
  `llms-full.txt` and the agent skill.

## Why the 4-bit package is a 6-bit transformer with a 4-bit text encoder

Velocity error of the transformer output against bfloat16, 20 recorded inputs (unit: 0.0082, the
error a 0.1% change of the prompt embedding causes):

- 8, 6, 5 and 4 bits: 0.0186, 0.0421, 0.0800, 0.1578. 6 bits cost 0.042 for 1.39 GB more than
  4 bits, which cost 0.158.
- Keeping the first and last two or four single-stream blocks at 8 bits recovers little (0.147,
  0.132). Five families each cost more at 4 bits alone than the whole transformer at 6 bits. The
  one-family errors add in quadrature (0.1577 predicted for 4 bits throughout from the 8-bit error
  and the one-family rows, 0.1578 measured).
- The text encoder is cheap at 4 bits: 0.0241 of velocity error for 1.81 GB less than 8 bits.

On whole text-to-image images, with a 4-bit text encoder the same seed can give another composition:
the rows that have one are at a median of 18.9 and 18.8 dB from the bfloat16 image, where two
different seeds of the bfloat16 model on one prompt are 11.1 to 13.0 dB apart. In a blind rating of
16 images per row by two vision-language models, the 4-bit package's widths score level with the
8-bit package's (of 16 same-seed pairs, 14 score the same, 1 higher and 1 lower), and OCR reads
every requested string in every rated row. The rated 8-bit images come from an 8-bit package with
the autoencoder's attention projections also at 8 bits, and the 4-bit ones from quantization at
load with those projections quantized as well.

## Evidence

Local records under `validation_outputs/flux3-phase2/` (git-ignored, not committed):

- `packages/distilled/<package>.package_check.json` for each of the three packages: every file,
  shard size against its header, tensor names and widths against the official snapshot (15 of 15
  for each).
- `packages/distilled/<package>.sha256.json`: the hash of every file of each package folder.
- `packages/distilled/equivalence/<package>.json`: the package's image against the official
  repository at the same width (`-q` at load for the quantized packages), same prompt and seed
  (identical for all three, 0 differing pixels at `1024x1024`).
- `packages/distilled/tasks/<package>.json`: text-to-image, one- and two-reference edits, step
  previews and metadata replay on the package (all pass on the three packages).
- `packages/distilled/memory_report.json` (8-bit and 4-bit) and
  `packages/distilled/memory_report_bf16.json`: whole-process peak footprint, three runs per package
  and mode, the source of `FLUX3_MEASURED_RUNS`.
- `quant/RESULTS.md` with `quant/study/*.json`, `quant/e2e/` and `quant/screen-eval/report/`:
  velocity error, same-seed images and the blind rating.
- Tests: `tests/flux3/test_flux3_quantization_policy.py`, `tests/flux3/test_flux3_weights.py`,
  `tests/resolution/test_quantization_resolution.py`, `tests/flux3/test_flux3_model_card.py`,
  `tests/flux3/test_flux3_prepare.py`, `tests/flux3/test_flux3_quant_probe.py`; the measuring tool
  is `tools/flux3_quant_probe.py`.

## Follow-ups

Proposed items [0161](../proposed/0161_flux3_base_checkpoint_packages.md) (packages of the base
checkpoint), [0162](../proposed/0162_flux3_edited_images_across_packages.md) (whole edited images
across the packages), [0163](../proposed/0163_flux3_adapters_on_real_weights.md) (adapters beyond
the 8-bit package), [0164](../proposed/0164_flux3_quantization_fields_on_capability_rows.md)
(`validated_quantization_bits` and `recommended_quantize` on FLUX.3 rows) and
[0165](../proposed/0165_lora_key_check_before_weights_load.md) (adapter keys checked before the
weights load). Still open: [0140](../proposed/0140_flux3_autoencoder_precision.md) and
[0156](../proposed/0156_saver_leaves_earlier_shards_in_place.md).
