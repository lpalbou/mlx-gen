# LoRA

LoRA support in MLX-Gen is route-specific and exact-row validated. The public support claim is not
"this family probably loads adapters"; it is "this exact model/package and route has a current
accepted A/B proof row."

MLX-Gen still fails closed on bad LoRA input:

- missing or unreadable adapter files;
- corrupt files;
- zero matched keys;
- zero applied targets;
- incompatible matrix shapes;
- known adapter/base-model mismatches from cached model-card metadata;
- unsupported route or model-family combinations.

Generation records what actually applied in output metadata:

- `lora_application_reports`
- `lora_applied_file_count`
- `lora_applied_target_count`

## Check Support First

Use `mlxgen capabilities` before a run:

```sh
mlxgen capabilities --model AbstractFramework/flux.2-klein-9b-8bit
```

Each capability row includes:

| Field | Meaning |
| --- | --- |
| `supports_lora` | Whether the route accepts LoRA arguments at all. |
| `lora_status` | `unsupported`, `mapped-unvalidated`, or `validated`. |
| `lora_target_roles` | Model components targeted by adapters, such as `transformer`. |
| `lora_validation_profile` | Exact proof row id for `mlxgen validation`. |

Treat only `lora_status="validated"` rows as production-supported. `mapped-unvalidated` means
MLX-Gen has a mapping and strict loader path for the route, but the exact model/package row has not
yet passed a visible accepted-adapter A/B proof.

Inspect the proof row directly:

```sh
mlxgen validation \
  --model AbstractFramework/qwen-image-edit-2511-8bit \
  --profile lora_qwen2511_q8_outpaint_multi_angle_2026_06_22
```

## Current Production-Supported Surface

These are the current exact validated LoRA rows in the public MLX-Gen contract.

| Exact model | Validated routes |
| --- | --- |
| `AbstractFramework/qwen-image-edit-8bit` | `qwen.edit` |
| `AbstractFramework/qwen-image-edit-2509-8bit` | `qwen.edit` |
| `AbstractFramework/qwen-image-edit-2511-8bit` | `qwen.edit`, `qwen.inpaint`, `qwen.multi-reference`, `qwen.reframe`, `qwen.outpaint` |
| `AbstractFramework/qwen-image-8bit` | `qwen.text`, `qwen.latent`, `qwen.control`, `qwen.control-inpaint` |
| `AbstractFramework/qwen-image-2512-8bit` | `qwen.text` |
| `AbstractFramework/z-image-turbo-8bit` | `z-image.text`, `z-image.latent` |
| `AbstractFramework/ernie-image-turbo-8bit` | `ernie-image.text`, `ernie-image.latent` |
| `AbstractFramework/flux.2-klein-9b-8bit` | `flux2.edit`, `flux2.multi-reference` |
| `AbstractFramework/flux.2-klein-base-4b-8bit` | `flux2.outpaint` |
| `AbstractFramework/flux-3-image-klein-8bit` | `flux3.text`, `flux3.edit` |
| `AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit` | `wan.text-video`, `wan.first-frame` |
| `AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit` | `wan.text-video` |
| `AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit` | `wan.first-frame` |

Current deliberate boundaries:

- `AbstractFramework/qwen-image-2512-8bit` latent img2img is not validated yet.
- Distilled FLUX.2 Klein LoRA support is not promoted as a general public surface. The exact
  current FLUX.2 claim is the three rows listed above and nothing broader.
- FLUX.3 Image Klein loads plain LoRA adapters on every route. The `flux3.text` and `flux3.edit`
  rows of `AbstractFramework/flux-3-image-klein-8bit` are validated; the other packages, the
  official repositories and the `flux3.multi-reference` rows report
  `lora_status: "mapped-unvalidated"`. See [FLUX.3 Image Klein LoRA](#flux3-image-klein-lora).
- SeedVR2, FIBO, and Bonsai are not public LoRA families.

## Published Proof Bundles

The current exact image-route completion bundle is:

- [LoRA route expansion report](assets/validation/lora-route-expansion-2026-06-22/lora_route_expansion_report.md)
- [LoRA route expansion command log](assets/validation/lora-route-expansion-2026-06-22/lora_route_expansion_command_log.md)
- [LoRA route expansion stats](assets/validation/lora-route-expansion-2026-06-22/lora_route_expansion_stats_m5max.json)
- [Z-Image Turbo q8 latent LoRA report](assets/validation/zimage-latent-lora-2026-06-24/zimage_latent_lora_report.md)
- [Z-Image Turbo q8 latent LoRA command log](assets/validation/zimage-latent-lora-2026-06-24/zimage_latent_lora_command_log.md)
- [Z-Image Turbo q8 latent LoRA stats](assets/validation/zimage-latent-lora-2026-06-24/zimage_latent_lora_stats_m5max.json)

That bundle includes accepted contact sheets for:

- base Qwen text realism;
- base Qwen latent realism;
- Z-Image Turbo latent children's-drawing style transfer;
- Qwen Image Edit 2511 multi-reference;
- Qwen Image Edit 2511 reframe;
- Qwen Image Edit 2511 outpaint;
- FLUX.2 Klein 9B multi-reference;
- FLUX.2 Klein base 4B outpaint;
- ERNIE latent img2img.

The exact Z-Image latent row is:

- `AbstractFramework/z-image-turbo-8bit` on `z-image.latent`
- adapter: `ostris/z_image_turbo_childrens_drawings:z_image_turbo_childrens_drawings.safetensors`
- proof shape: same source, prompt, seed, and latent strength; only the adapter changes

Wan video LoRA uses a separate MP4 proof bundle. See the Wan sections in this guide and
[Wan Video](wan-video.md).

## Download Adapters Explicitly

Generation does not download LoRA files. Download the adapter repository first:

```sh
mlxgen download --model fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA --all-files
```

Then reference either:

- a local `.safetensors` path, or
- a cached Hugging Face adapter id in `owner/repo:file.safetensors` form.

The file part can include a subdirectory:

```sh
mlxgen download --model dx8152/Flux2-Klein-9B-Consistency --all-files

mlxgen generate \
  --model AbstractFramework/flux.2-klein-9b-8bit \
  --image path/to/source.png \
  --prompt "Make it a snowy evening. Keep the same subject, proportions, and camera angle." \
  --steps 20 \
  --guidance 1 \
  --lora-paths dx8152/Flux2-Klein-9B-Consistency:Flux2-Klein-9B-consistency-V2.safetensors \
  --lora-scales 0.8 \
  --output with_lora.png
```

That is the validated FLUX.2 Klein 9B `flux2.edit` row (profile
`lora_flux2_klein9b_q8_consistency_edit_2026_06_11`): an image-to-image LoRA for
`black-forest-labs/FLUX.2-klein-9B` that keeps edits consistent with the source, with no trigger
word, validated at scale 0.8.

The number of `--lora-scales` values must match the number of `--lora-paths` values exactly.
Passing scales without paths fails before model load.

## Adapter Compatibility

Read the adapter model card and match its base model. A LoRA trained for one model family is not
automatically compatible with another.

Example:

- `lovis93/Flux-2-Multi-Angles-LoRA-v2` targets `black-forest-labs/FLUX.2-dev`
- MLX-Gen currently validates FLUX.2 Klein rows, not FLUX.2-dev
- MLX-Gen rejects that adapter on Klein routes

The same rule applies inside one family: do not assume a text-only proof automatically validates a
latent, multi-reference, reframe, or outpaint route.

## Exact Example Rows

### Base Qwen latent img2img

Validated row:

- model: `AbstractFramework/qwen-image-8bit`
- route: `qwen.latent`
- adapter: `prithivMLmods/Qwen-Image-Studio-Realism:qwen-studio-realism.safetensors`

Representative command:

```sh
mlxgen generate \
  --model AbstractFramework/qwen-image-8bit \
  --image docs/assets/validation/lora-route-expansion-2026-06-22/qwen_q8_latent_source_portrait_illustration.png \
  --i2i-mode latent \
  --image-strength 0.6 \
  --prompt "Studio Realism, photorealistic portrait of the same young woman of African descent standing in the same sunlit park with arms crossed, the same loose shoulder-length curls, the same pendant necklace, and the same sleeveless taupe dress. Preserve the same pose, framing, and background layout. Natural skin texture, realistic hair strands, subtle outdoor depth of field, no text." \
  --width 512 \
  --height 512 \
  --steps 24 \
  --guidance 5 \
  --seed 4421 \
  --lora-paths prithivMLmods/Qwen-Image-Studio-Realism:qwen-studio-realism.safetensors \
  --lora-scales 1.0 \
  --output qwen_q8_latent_with_lora.png
```

### Qwen Image Edit 2511 reframe/outpaint/multi-reference

Validated rows:

- model: `AbstractFramework/qwen-image-edit-2511-8bit`
- adapters:
  - `lightx2v/Qwen-Image-Edit-2511-Lightning:Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors`
  - `fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA:qwen-image-edit-2511-multiple-angles-lora.safetensors`

These rows are validated route-by-route. The Lightning adapter is the fast baseline; the
multi-angle adapter is what changes the viewpoint behavior on top of that exact route.

### FLUX.2 Klein 9B edit

Validated row (profile `lora_flux2_klein9b_q8_consistency_edit_2026_06_11`):

- model: `AbstractFramework/flux.2-klein-9b-8bit`
- route: `flux2.edit`
- adapter: `dx8152/Flux2-Klein-9B-Consistency:Flux2-Klein-9B-consistency-V2.safetensors`

An image-to-image LoRA for `black-forest-labs/FLUX.2-klein-9B` (apache-2.0) that keeps Klein edits
consistent with the source; it has no trigger word. Validated command:

```sh
mlxgen generate \
  --model AbstractFramework/flux.2-klein-9b-8bit \
  --image docs/assets/examples/spaceship-snow/01_t2i_spaceship_snow.png \
  --prompt "Edit the source into the same spaceship after a hard landing in the snow at blue hour. Preserve the same spaceship design, hull proportions, cockpit shape, engine placement, snowy canyon layout, and wide camera angle. Add disturbed snow, bent landing struts, a shallow scrape trail, broken ice chunks, and a thin smoke plume. Keep the ship solid, sharp, and consistent." \
  --width 432 \
  --height 240 \
  --steps 20 \
  --guidance 1 \
  --seed 9801 \
  --lora-paths dx8152/Flux2-Klein-9B-Consistency:Flux2-Klein-9B-consistency-V2.safetensors \
  --lora-scales 0.8 \
  --output flux2_klein9b_q8_with_lora_edit.png
```

A/B evidence: [contact sheet](assets/validation/lora-2026-06-11/flux2_klein9b_q8_consistency_ab_contact_sheet.png).

### FLUX.2 Klein base 4B outpaint

Validated row:

- model: `AbstractFramework/flux.2-klein-base-4b-8bit`
- route: `flux2.outpaint`
- adapter: `fal/flux-2-klein-4B-outpaint-lora:flux-outpaint-lora.safetensors`

Representative command:

```sh
mlxgen generate \
  --model AbstractFramework/flux.2-klein-base-4b-8bit \
  --image docs/assets/validation/reframe-outpaint-2026-06-08/source-b-cropped-starship.png \
  --outpaint-padding "5%,80%,5%,60%" \
  --prompt "Fill the green spaces according to the image" \
  --steps 20 \
  --guidance 4 \
  --seed 8612 \
  --lora-paths fal/flux-2-klein-4B-outpaint-lora:flux-outpaint-lora.safetensors \
  --lora-scales 1.0 \
  --output flux2_base4b_q8_outpaint_with_lora.png
```

`flux2.outpaint` runs without a LoRA. This row exists to prove the dedicated outpaint adapter on
the same green-canvas route and seed. It improves results generally, and most when the padding adds
a large amount of new space. When it is loaded, `--outpaint-fill auto` paints the pure-green canvas
the adapter is trained on.

`outpaint_recommended_lora` is published per route. It names this adapter on the FLUX.2 Klein base
4B and base 9B `flux2.outpaint` rows, which share the base weights it was trained against;
distilled Klein rows publish `outpaint_recommended_lora: null` and run the same route without an
adapter. The recommendation and the LoRA validation status are separate fields: only the base 4B
row carries `lora_status: "validated"` with
`lora_validation_profile: "lora_flux2_klein_base4b_q8_outpaint_2026_06_22"`, which is why the table
above lists that one row. Read both off the row you are about to use:

```sh
mlxgen capabilities --model AbstractFramework/flux.2-klein-base-4b-8bit
```

See [Reframe and Outpaint](reframe-outpaint.md) for the conditioning-canvas options.

## Lightning Caveat For Qwen

For the LightX2V Qwen Lightning adapters, keep one distinction clear:

- MLX-Gen's validated public routes use the published `AbstractFramework/*-8bit` q8 packages.
- The upstream LightX2V note about BF16-versus-FP8 Lightning compatibility applies to external
  FP8 Qwen checkpoints, not to MLX-Gen's q8 packages.

Current MLX-Gen recommendation:

1. use the validated q8 MLX-Gen package for the route you want;
2. use the exact documented Lightning adapter for that route;
3. do not generalize those results to unrelated third-party FP8 checkpoints.

Upstream reference:

- <https://github.com/ModelTC/LightX2V-Qwen-Image-Lightning#-using-lightning-loras-with-fp8-models>

## MiniMax-H3 LoRA

MiniMax-H3 loads adapters in both published key layouts: the diffusers module names the lightx2v
Turbo adapters use, and the original checkpoint's names that civitai / ai-toolkit / ComfyUI / kohya
and musubi-tuner adapters are trained against (fused `attn.qkv_proj`, `mlp.fc1`, `blocks.N`), in
PEFT or kohya naming. On a Turbo entry the adapters you pass replace the automatic one, so list the
Turbo file alongside yours. The scale rule (metadata `alpha`, kohya `.alpha`, or `alpha == rank`
when a PEFT file carries neither) and the one refused layout (DiffSynth-Studio's interleaved fused
QKV) are documented in [MiniMax-H3: Adapters](minimax-h3.md#adapters), with the character-adapter
evidence clips.

## FLUX.3 Image Klein LoRA

FLUX.3 Image Klein loads plain LoRA adapters for its transformer on both checkpoints, in bfloat16,
with `-q` at load and on a prepared package; several files stack. It reads two key layouts:
Diffusers / PEFT names (`transformer.single_transformer_blocks.0.attn.to_q.lora_A.weight`) and
Black Forest Labs / ai-toolkit / ComfyUI names
(`diffusion_model.single_blocks.0.q_proj.lora_down.weight`). Each file is applied at
`scale x alpha / rank`, with alpha from per-layer `.alpha` tensors or, without them, from the PEFT
`lora_alpha` in the file's metadata. Run an adapter trained on the base checkpoint on the distilled
one.

FLUX.3 checks every file strictly: a key that matches no layer is refused, and so are few-step
adapters with their own output heads and schedule, distillation extracts, LoKr and DoRA adapters,
the flat kohya layout, an adapter for the target-timestep embedder on the base checkpoint, and PEFT
files that use `alpha_pattern`, `rank_pattern`, rsLoRA or DoRA. A refused file changes nothing.
Adapters are applied at run time only: `mlxgen prepare --lora-paths` is refused, and a model with
adapters loaded cannot be saved.

Published adapters run on `AbstractFramework/flux-3-image-klein-8bit` at 16 steps, seed 7, with
and without the adapter (third-party repositories, each under its own license):

| Adapter | Task | Status |
| --- | --- | --- |
| `pandacooming/FLUX-3-Image-Klein-TrueRelight-LoRA` | edit, one reference, scale 1.0 | validated on the 8-bit package; on the bfloat16 weights, 50.6 dB from Diffusers with PEFT and the same adapter |
| `akhaliq/flux-3-image-klein-angles-lora` | edit, one reference, scale 1.0 | validated on the 8-bit package |
| `jejunepixels/Hammershoi-Flux3-LoRA` | text-to-image, scale 1.0 | validated on the 8-bit package |
| `ausboss/FLUX-3-Image-Klein-Outpaint-LoRA` | edit of a padded canvas, scale 1.5 | not validated: on the scene tested it fills the padded area but redraws the picture instead of keeping it in place, as Diffusers with PEFT does with the same adapter |

The few-step adapter file of `NoiseToNova/Flux-3-Klein-turbo-pdd-4_8-steps` is refused before any
weight loads. There is no Lightning or Hyper adapter for FLUX.3 Image Klein: the distilled
checkpoint is the few-step model, trained for 4 to 16 steps. What each adapter changed, the rules,
the messages and an example are in [FLUX.3 Image Klein: Adapters](flux3.md#adapters-lora).

## Wan Video LoRA

Wan video LoRA is now exact-route validated on the current q8 public rows.

TI2V-5B:

- `AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit` on `wan.text-video`
- `AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit` on `wan.first-frame`

A14B:

- `AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit` on `wan.text-video`
- `AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit` on `wan.first-frame`

For A14B, pass the intended `high_noise_transformer` / `low_noise_transformer` role assignment
explicitly when you use separate adapter files. MLX-Gen does not silently duplicate roles.

Video-to-video (plain and masked) on `Wan2.2-T2V-A14B` also accepts the T2V Lightning pairs
through the public `unipc` route. Bounded validation on 2026-07-04 covered
`Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1` (two seeds, conference and ship clips at
480x832/25f and 448x256/17f, plus the `--video-mask-path` combination) and
`...-Seko-V2.0` (one seed; slightly closer source tracking). Recipe: `--steps 4
--video-strength 0.75 --guidance 1 --guidance-2 1 --flow-shift 5 --solver unipc`. Negative
prompts are inert at guidance 1, unmasked runs re-synthesize the scene more than the
20-step CFG-on baseline, and the 4-step lattice cannot reach the motion-preserving strength
band (fast and motion-preserving are mutually exclusive; see
[Motion Fidelity Versus Strength](wan-video.md#motion-fidelity-versus-strength)); see also
[Wan Video](wan-video.md#fast-video-to-video-with-lightning) and
the included proof bundle [docs/assets/validation/lightning-v2v-2026-07-04/](assets/validation/lightning-v2v-2026-07-04/README.md).
The stable copy-paste adapter form works directly from the Hugging Face cache:

```sh
--lora-paths "lightx2v/Wan2.2-Lightning:Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1/high_noise_model.safetensors" \
             "lightx2v/Wan2.2-Lightning:Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1/low_noise_model.safetensors" \
--lora-target-roles high_noise_transformer low_noise_transformer
```

For the current A14B fast path:

```sh
mlxgen download --model lightx2v/Wan2.2-Lightning --all-files
```

Then use the paired T2V or I2V files shown in the current validation examples. The stable public
adapter form is `owner/repo:subdir/file.safetensors`, and absolute local file paths are also fine
after download.
