# FLUX.3 Image Klein

Open this file to generate or edit with FLUX.3 Image Klein (family `flux3`, mlx-gen 0.41.0 or
newer): checkpoints, access, captions, editing rules, quantization, LoRA adapters, costs and
refusals.

## Checkpoints

| Alias | Repository | Default steps | Guidance | Negative prompt |
| --- | --- | ---: | --- | --- |
| `flux3-image-klein` (`flux3-klein`, `flux-3-image-klein`) | `black-forest-labs/flux-3-image-klein` | 16 (trained for 4 to 16) | none: only unset or `1.0` | refused |
| `flux3-image-klein-base` (`flux3-klein-base`, `flux-3-image-klein-base`) | `black-forest-labs/flux-3-image-klein-base` | 50 | `3.5` by default | accepted with guidance other than `1.0` |

- Use the distilled checkpoint for generation and editing; the base one is slower (two transformer
  passes per step when guidance is on).
- Routes: `flux3.text`, `flux3.edit` (exactly one image), `flux3.multi-reference` (2 to 10), all
  handler `flux3.generate`. No latent, masked, reframe or outpaint route. Every row publishes
  `supports_lora: true` and `lora_status: "mapped-unvalidated"` (no validated adapter). Distilled
  rows publish `supports_guidance: false`.
- Sizes: positive multiples of 16; default `1024x1024`. At least 2 steps. Base guidance is at least
  `1.0` (`1.0` runs without classifier-free guidance and takes no negative prompt).
- Identity: a model is FLUX.3 only when its name resolves to one of the two entries above (alias,
  repository id, a repository or folder named after one such as `flux-3-image-klein-8bit`, or
  `--base-model flux3-image-klein` / `flux3-image-klein-base`). `flux-3` elsewhere in a name (a
  `Flux-3D` LoRA, a fine-tune folder) decides nothing. A dotted name such as
  `black-forest-labs/FLUX.3-image-klein` is not recognised: use the lowercase repository id or add
  `--base-model flux3-image-klein`. `black-forest-labs/flux-3-image-klein-pup` (the prompt
  upsampler, a language model) and FLUX.3 Dev names are refused.

## Access and license

Both repositories are gated under the FLUX Kommunity License v1.0: non-commercial use, and
commercial use of outputs by organisations under US$5M in annual revenue, which must filter content
or review outputs before release and disclose AI generation where the law requires. Confirm with the
user that the use fits the license before downloading. The user accepts the license on the model
page and signs in on the Mac (`hf auth login` or `HF_TOKEN`, set by the user, never pasted into the
conversation). Download is about 20 GB per checkpoint and includes `LICENSE.md` and
`text_encoder/LICENSE` (Apache-2.0, the text encoder's):

```sh
mlxgen download --model "black-forest-labs/flux-3-image-klein"
```

## Captions

The model needs a full scene caption (medium and style, scene, lighting, camera, each subject with
colours, materials and position). A short prompt gives generic output. MLX-Gen encodes the text as
given and runs no prompt upsampler: write the caption yourself (or with a language model) from the
user's request, save it to a file, and pass `--prompt-file`. Up to 8192 tokens.

- References are named `<ref_image_0>`, `<ref_image_1>`, ... in the order passed. An edit caption
  describes the whole result with the change folded in.
- Layout boxes are caption text, not an option: tag elements in the prose (`a red kite <kite_1>`),
  then append `[{"id": "kite_1", "bbox": [top, left, bottom, right], "desc": "..."}]` on a 0 to
  1000 grid. Boxes guide placement; they are not a mask.

## Recipes

```sh
# Text-to-image, 8-bit at load
mlxgen generate --model "black-forest-labs/flux-3-image-klein" -q 8 --prompt-file "<caption.txt>" \
  --seed 7 --steps 16 --width 1024 --height 1024 --metadata --output "<OUT.png>"

# Edit one image: the result keeps the input's size unless --width/--height are given
mlxgen generate --model "black-forest-labs/flux-3-image-klein" -q 8 --image "<reference.png>" \
  --prompt-file "<edit_caption.txt>" --seed 7 --steps 16 --output "<EDIT.png>"

# Combine 2 to 10 images: the canvas follows the first one
mlxgen generate --model "black-forest-labs/flux-3-image-klein" -q 8 --images "<first.png>" "<second.png>" \
  --prompt-file "<combine_caption.txt>" --seed 7 --steps 16 --output "<COMBINED.png>"

# Base checkpoint with a negative prompt
mlxgen generate --model "black-forest-labs/flux-3-image-klein-base" -q 8 --prompt-file "<caption.txt>" \
  --negative-prompt "blurry, low contrast, washed out colors" --guidance 4 --steps 30 \
  --seed 7 --width 512 --height 512 --output "<BASE.png>"
```

Canvas rules: one reference is kept whole (downscaled only above 4 megapixels or 4096 pixels a
side), padded to the 16-pixel grid, and the result is cropped back to its size. Several references
are each fitted under 1 megapixel and centre-cropped to the grid; references of `700x520` and
`1300x667` give `688x512`. A scale factor (`--width 2x`) sizes from the first reference and is
refused without one. A one-reference edit also accepts the size it is cropped back to (what its
metadata records, e.g. `--width 500 --height 380`). `--scheduler` other than the default and
`--canvas-policy exact-resize` are refused.

Replay: `mlxgen generate -C "<OUT>.metadata.json" --output "<AGAIN.png>"` restores the recorded
model, prompt, negative prompt, seed, steps, guidance, quantization and references; explicit
options win. The size is not restored: repeat `--width` / `--height` if the run set them.

## Quantization and packages

- `-q 3|4|5|6|8` at load on the official repository. MLX-Gen publishes no FLUX.3 package. `-q`
  quantizes the transformer's linear layers and the text encoder's linear layers and token
  embedding; the autoencoder (float32 in the release) is converted to bfloat16 and never quantized.
- `mlxgen prepare --model "black-forest-labs/flux-3-image-klein" -q 8 --path "./flux-3-image-klein-8bit"`
  writes `transformer/`, `text_encoder/` (32 layers and tokenizer files), `vae/`, `README.md`
  (base model: the official repository), `NOTICE.md`, `LICENSE.md` and `text_encoder/LICENSE`
  (9.2 GB at 8-bit). It checks for both license files before any weight is downloaded or loaded,
  fetches them into an empty cache, and refuses a folder without them (`'<folder>' lacks
  LICENSE.md and text_encoder/LICENSE, ...`; fix with `mlxgen download`). Run the package without
  `-q`: it loads at the widths stored in its tensors, and a different `-q` is ignored with a
  warning. A folder not named after its checkpoint needs `--base-model flux3-image-klein` or
  `--base-model flux3-image-klein-base`.
- At load, weights of the other checkpoint kind, or a component with missing or foreign tensors
  (`The FLUX.3 Image Klein <component> weights at '<path>' do not match the model: ...`), are
  refused: exit status 1, and a `failed` event under `--json-events`. Download or prepare again.
- Distributing a package means keeping `LICENSE.md`, `text_encoder/LICENSE` and `NOTICE.md` with it
  and implying no endorsement by Black Forest Labs.

## LoRA adapters

Plain LoRA files for the transformer load at run time on both checkpoints, on every route, in
bfloat16, with `-q` and on a prepared package. Several files stack; one scale per file (1.0 when
omitted). Generation never downloads adapters: `mlxgen download --model "<OWNER/LORA_REPO>"
--all-files` first.

```sh
mlxgen generate --model "black-forest-labs/flux-3-image-klein" -q 8 --prompt-file "<caption.txt>" \
  --lora-paths "<OWNER/LORA_REPO>:<FILE.safetensors>" --lora-scales 0.8 \
  --seed 7 --steps 16 --width 1024 --height 1024 --metadata --output "<WITH_LORA.png>"
```

- Status is `mapped-unvalidated`: say so to the user, and judge the adapter by the same seed with
  and without it.
- Run an adapter trained on the base checkpoint on the distilled one (Black Forest Labs builds base
  for LoRA training and distilled for generation).
- Layouts read: Diffusers / PEFT (`transformer.single_transformer_blocks.0.attn.to_q.lora_A.weight`)
  and Black Forest Labs / ai-toolkit / ComfyUI (`diffusion_model.single_blocks.0.q_proj.lora_down.weight`).
- Strength is `scale x alpha / rank`, alpha from per-layer `.alpha` tensors, else from the PEFT
  `lora_alpha` in the file metadata, else 1.
- Refused, exit status 1, message `LoRA file <path> ...`, nothing applied: keys that match no layer,
  few-step adapters with their own output heads and schedule, distillation extracts (use the
  distilled model), LoKr / DoRA, the flat kohya layout (`lora_unet_...`), a target-timestep
  embedder adapter on base (run it on `flux3-image-klein`), PEFT `alpha_pattern` / `rank_pattern` /
  `use_rslora` / `use_dora`. Do not retry the same file: tell the user why it was refused.
- Run time only: `mlxgen prepare --lora-paths` is refused, and a model with adapters loaded cannot
  be saved. The sidecar records `lora_paths`, `lora_scales` and `lora_application_reports`; `-C`
  applies them again.

## Cost (Apple M5 Max, 128 GB, MLX 0.32.5; whole process, load included; peak physical footprint)

| Run | Size | Wall time | Peak |
| --- | --- | ---: | ---: |
| distilled, bfloat16, 16 steps | 1024 x 1024 | 63 s | 30.7 GB |
| distilled, `-q 8` | 1024 x 1024 | 62 s | 23.3 GB |
| distilled, `-q 8 --low-ram` (with step previews) | 1024 x 1024 | 75 s | 8.9 GB |
| distilled, prepared 8-bit package | 1024 x 1024 | 52 s | 24.8 GB |
| distilled, `-q 4` | 1024 x 1024 | 56 s | 19.7 GB |
| distilled, `-q 8`, one 500 x 380 reference | 500 x 380 | 21 s | 20.8 GB (8.7 GB with `--low-ram`) |
| distilled, `-q 8`, two references | 688 x 512 | 83 s | 21.3 GB |
| base, bfloat16, 50 steps, guidance 3.5 | 512 x 512 | 65 s | 27.5 GB |
| base, `-q 8`, 30 steps, guidance 4, negative prompt | 512 x 512 | 41 s | 19.9 GB |

- `-q 8` is 39.1 dB from bfloat16 for the same seed; `-q 4` is 25.3 dB with visible changes of
  detail. Prefer `-q 8`, and add `--low-ram` (identical pixels) on machines under 32 GB.
- `--low-ram` releases the text encoder before denoising and the transformer before decoding.
- Step previews (`--stepwise-image-output-dir`) use `madebyollin/taef2` when downloaded, the full
  autoencoder otherwise.
- Large canvases and references cost time (it grows with the square of the token count), not
  attention memory: one `500x380` reference took 21 s, two references (`700x520`, `1300x667`) 83 s at
  8-bit, whole process.

## Python

```python
from pathlib import Path

from mflux.models.common.config import ModelConfig
from mflux.models.flux3.variants import Flux3Klein

model = Flux3Klein(quantize=8, model_config=ModelConfig.flux3_image_klein())
# With adapters: Flux3Klein(..., lora_paths=["<FILE.safetensors>"], lora_scales=[0.8])
image = model.generate_image(
    seed=7, prompt=Path("<caption.txt>").read_text(), num_inference_steps=16, width=1024, height=1024,
)
image.save("<OUT.png>")
edited = model.generate_image(seed=7, prompt=Path("<edit_caption.txt>").read_text(), image_paths=["<reference.png>"])
```

`generate_image(seed, prompt, num_inference_steps=None, height=None, width=None, guidance=None,
image_paths=None, negative_prompt=None)` returns a `GeneratedImage`; refused requests raise
`ValueError` before work starts, a refused adapter file `LoRAApplicationError` (a `ValueError`); a non-FLUX.3 config or mismatched weights raise `ModelConfigError`
(a `ValueError`). `ModelConfig.flux3_image_klein_base()` selects the base checkpoint;
`model_path=` a prepared package. `load_generation_model(model=..., image_count=...)` resolves to
runtime `flux3.klein`.

## Refusals (all before weights load, exit status 2 on the CLI)

| Request | Message starts with | Fix |
| --- | --- | --- |
| `--guidance` other than 1.0 on the distilled checkpoint | `The distilled FLUX.3 Image Klein samples without classifier-free guidance` | drop it, or use `flux3-image-klein-base` |
| `--negative-prompt` on the distilled checkpoint | `--negative-prompt is not supported on flux3.text` | drop it, or use `flux3-image-klein-base` |
| `--guidance` below 1.0 on base | `FLUX.3 Image Klein base needs guidance of at least 1.0` | 1.0 or more |
| `--negative-prompt` with `--guidance 1` on base | `A negative prompt needs guidance other than 1.0` | omit `--guidance` (3.5) or set it above 1 |
| more than 10 references | `FLUX.3 multi-reference image-to-image accepts at most 10 input images` | at most 10 |
| missing reference file | `FLUX.3 reference image not found` | fix the path |
| width or height not a multiple of 16 | `FLUX.3 Image Klein width must be a positive multiple of 16` | round to a multiple of 16 |
| `--steps 1` | `FLUX.3 Image Klein got 1 inference steps` | 2 or more |
| `--width 2x` without a reference | `A scale factor such as 2x sizes the output from the first reference image` | give pixels, or a reference |
| `--scheduler` other than the default | `FLUX.3 Image Klein samples with one schedule` | drop it |
| `--canvas-policy exact-resize` | `FLUX.3 Image Klein follows the first reference's canvas` | drop it |
| `flux-3-image-klein-pup` or a FLUX.3 Dev name | `... is the FLUX.3 Image Klein prompt upsampler` / `... names FLUX.3 Dev` | use `flux3-image-klein` or `-base` |
| `--lora-style` | `--lora-style selects a FLUX.1 in-context adapter` | pass the adapter file with `--lora-paths` |
| `--lora-scales` without `--lora-paths` | `--lora-scales requires --lora-paths.` | add the paths, one scale each |
| `--image-strength`, `--i2i-mode latent`, `--mask-path`, `--reframe-padding`, `--outpaint-padding` | `... is only supported for ...` / `FLUX.3 does not support latent image-to-image generation.` | not available on FLUX.3; use FLUX.2 Klein or Qwen Image Edit for those modes |

`mlxgen-generate-flux3` run directly also refuses a model that is not FLUX.3
(`'<model>' is not a FLUX.3 Image Klein model. ...`).

On a version before 0.41.0, a FLUX.3 name is read as FLUX.2 by `capabilities` and as FLUX.1 by
`prepare`: upgrade. The prompt upsampler, adapters other than plain LoRA, masked edits and FLUX.3
Video are not available.

Source doc: <https://raw.githubusercontent.com/lpalbou/mlx-gen/main/docs/flux3.md>
