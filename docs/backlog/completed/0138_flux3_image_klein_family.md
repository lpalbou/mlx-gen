# Completed: FLUX.3 Image Klein family

## Metadata

- Created: 2026-11-30
- Status: Completed
- Completed: 2026-11-30

## ADR status

- Governing ADRs:
  [0001](../../adr/0001_runtime_smoke_validation_for_model_routes.md) (model-backed runs before a
  route is described as working),
  [0002](../../adr/0002_no_silent_automatic_fallbacks.md) (requests the model cannot serve are
  refused before weights load; a FLUX.3 name never falls through to another family),
  [0007](../../adr/0007_role_aware_reference_conditioning_and_factored_model_sources.md) (reference
  images keep their role).
- ADR impact: none.

## Scope

Run Black Forest Labs' FLUX.3 Image Klein, distilled (`black-forest-labs/flux-3-image-klein`) and
base (`black-forest-labs/flux-3-image-klein-base`), through `mlxgen generate`, `mlxgen
capabilities`, `mlxgen prepare` and the Python runtime, for text-to-image and for editing with one
to ten reference images, staying close to the reference implementation.

## What shipped (release 0.41.0)

- **Family `flux3`** with catalog entries `flux3-image-klein` and `flux3-image-klein-base` (aliases
  `flux3-klein`, `flux-3-image-klein`, `flux3-klein-base`, `flux-3-image-klein-base`), default steps
  16 and 50, guidance none and 3.5.
- **Model code** in `src/mflux/models/flux3/`: `Flux3Block` and `Flux3Transformer`, composed with the
  FLUX.2 rotary position embedding, timestep embedder, modulation, attention, feed-forward and
  output norm; the FLUX.2 autoencoder; the shared Qwen3 text tower (32 layers read) with
  `Flux3PromptEncoder`; reference preparation in `Flux3ReferenceImages`; the shared flow-match
  scheduler with a constant shift of 6.93; `Flux3Klein` serving text-to-image and every reference
  count from one instance.
- **Routing**: capability rows `flux3.text`, `flux3.edit` (one image), `flux3.multi-reference`
  (2 to 10), handler `flux3.generate`, runtime `flux3.klein`, family command
  `mlxgen-generate-flux3`. A model is FLUX.3 when its name resolves to one of the two catalog
  entries (or `--base-model` names one), read from the resolved identity ahead of the other
  families' name rules in task inference, the router, `mlxgen prepare`, the model card and LoRA
  compatibility; `flux-3` elsewhere in a name decides nothing. The prompt upsampler
  (`flux-3-image-klein-pup`) and FLUX.3 Dev names are refused by name.
- **Refusals before weights load**: guidance other than 1.0 or a negative prompt on the distilled
  checkpoint, guidance below 1.0 or a negative prompt with guidance 1.0 on base, more than 10
  references, sizes not on the 16-pixel grid (except the size a one-reference edit is cropped back
  to), fewer than 2 steps, a scale-factor size without a reference, a non-default `--scheduler`, an
  explicit non-default `--canvas-policy`, LoRA, and a model that is not FLUX.3 on
  `mlxgen-generate-flux3`.
- **Load checks**: a distilled checkpoint loaded as base (or the reverse), and a component with
  missing or foreign tensors, are refused with the component named; the command ends with a normal
  error and a `failed` event under `--json-events`.
- **Replay**: `-C` on `mlxgen-generate-flux3` restores the recorded reference images and negative
  prompt; explicit options win. The negative-prompt restore lives in the shared parser.
- **Packages**: `mlxgen prepare` writes the transformer, the 32-layer text encoder with tokenizer
  files, the autoencoder, a model card under the FLUX Kommunity License naming the catalog source as
  base model, `NOTICE.md` (attribution notice, modification statement, rights statement,
  text-encoder license statement) and copies of `LICENSE.md` and `text_encoder/LICENSE`. It checks
  for both license files before any weight is downloaded or loaded and fetches them into an empty
  cache; `mlxgen download` fetches both.
- **Shared code**: `Qwen3TextEncoder` takes explicit `position_ids`; `Flux2Attention` takes `eps`
  (defaults unchanged); the bounded prompt cache is `PromptCache` in
  `src/mflux/utils/prompt_cache.py`, used by FLUX.2 and FLUX.3; latent normalisation and image
  encoding for the FLUX.2 autoencoder are `Flux2LatentCreator.normalize_packed_latents` and
  `encode_packed_latents`, used by FLUX.2 Klein edits and FLUX.3.
- **Docs**: `docs/flux3.md`, family rows across the docs set, the agent skill reference
  `skills/mlx-gen/references/flux3.md`, and the 0.41.0 changelog section.

## Evidence

Tests:

- `tests/flux3/` (fast): CLI, model validation, latents, model card, prepare, prompt encoder,
  metadata replay, reference images, registry, router, transformer and weights; 380 passed.
- `tests/image_generation/test_generate_image_flux3_klein.py` (slow): a `512x512`, 16-step image
  from the cached distilled checkpoint, checked for size, metadata and a non-degenerate picture.

Measurements on an Apple M5 Max with 128 GB, macOS, MLX 0.32.5; one process per run; wall time
including load; peak physical footprint from `/usr/bin/time -l`; a 79-word scene caption, seed 7,
16 steps unless stated:

| Run | Size | Wall time | Peak memory |
| --- | --- | ---: | ---: |
| distilled, bfloat16 | 1024 x 1024 | 63 s | 30.7 GB |
| distilled, `-q 8` | 1024 x 1024 | 62 s | 23.3 GB |
| distilled, `-q 8 --low-ram` (with step previews) | 1024 x 1024 | 75 s | 8.9 GB |
| distilled, prepared 8-bit package | 1024 x 1024 | 52 s | 24.8 GB |
| distilled, `-q 4` | 1024 x 1024 | 56 s | 19.7 GB |
| distilled, `-q 8`, edit with one 500 x 380 reference | 500 x 380 | 21 s | 20.8 GB |
| distilled, `-q 8 --low-ram`, same edit | 500 x 380 | 21 s | 8.7 GB |
| distilled, `-q 8`, edit with two references (700 x 520 and 1300 x 667) | 688 x 512 | 83 s | 21.3 GB |
| base, bfloat16, 50 steps, guidance 3.5 | 512 x 512 | 65 s | 27.5 GB |
| base, `-q 8`, 30 steps, guidance 4, negative prompt | 512 x 512 | 41 s | 19.9 GB |

- Denoising in bfloat16: about 3.7 s per step at `1024x1024`, 0.75 s at `512x512`.
- Disk: official component layout about 20 GB; prepared 8-bit package 9.2 GB; `mlxgen prepare -q 8`
  took 6 s.
- Same-seed PSNR: `-q 8` against bfloat16 39.1 dB; `-q 4` against bfloat16 25.3 dB (visible changes
  of detail); `--low-ram` against the same run without it: identical pixels; the prepared 8-bit
  package against `-q 8` at load: identical pixels.
- Against the reference implementation (Diffusers 0.43.0 on PyTorch, both bfloat16, same initial
  noise, 16 steps): 43.7 dB at `512x512`, 44.1 dB at `1024x1024`, 45.1 dB for a one-reference edit,
  34.1 dB for a two-reference edit. The reference in bfloat16 against itself in float32 gives 38.8,
  43.7, 49.8 and 33.2 dB on the same four cases.
- A guidance of 4 on the distilled checkpoint exits in 0.2 s with the refusal message, before any
  weight loads.
- Attention memory at the real head size (24 heads of 128): the fused attention call holds no
  token-by-token score matrix, with no measurable memory above its inputs at 4,096, 16,544 and
  32,928 tokens. Large canvases and references cost time, which grows with the square of the token
  count.

## Follow-ups

Proposed items [0139](../proposed/0139_flux3_published_packages.md) (published packages),
[0140](../proposed/0140_flux3_autoencoder_precision.md) (autoencoder precision),
[0141](../proposed/0141_low_memory_autoencoder_decode.md) (low-memory decode),
[0142](../proposed/0142_flux3_lora_adapters.md) (LoRA),
[0143](../proposed/0143_flux3_transformer_numeric_fixture.md) (numeric fixture),
[0144](../proposed/0144_flux3_slow_test_reference_image.md) (slow-test reference image),
[0145](../proposed/0145_flux3_step_speed.md) (step speed),
[0146](../proposed/0146_shared_attention_single_rounding.md) (attention rounding),
[0147](../proposed/0147_prompt_cache_size_bound.md) (prompt cache bound),
[0148](../proposed/0148_terminal_progress_event_on_loop_failure.md) (terminal progress event),
[0149](../proposed/0149_flux2_attention_rmsnorm_epsilon.md) (FLUX.2 RMSNorm epsilon),
[0150](../proposed/0150_family_option_choices.md) (`--family` choices),
[0151](../proposed/0151_flux3_dotted_names_need_base_model.md) (dotted names),
[0152](../proposed/0152_metadata_base_model_recorded_as_none_text.md) (`base_model` recorded as
`"None"`),
[0153](../proposed/0153_edit_commands_replay_needs_image_paths.md) (edit-command replay),
[0154](../proposed/0154_flux3_edit_previews_on_padded_canvas.md) (edit previews on the padded
canvas) and
[0155](../proposed/0155_flux3_licence_check_independent_of_downloads.md) (early license check).
