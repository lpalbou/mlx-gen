# FLUX.3 Image Klein

MLX-Gen runs Black Forest Labs' FLUX.3 Image Klein natively on Apple Silicon, from mlx-gen 0.41.0.
One model generates an image from a scene caption and edits with one to ten reference images. Use
this page for access, prompting, sizing, editing, quantization, adapters, memory and current
limits; use
[API and CLI](api.md) for the command surface shared with the other families,
[Model management](model-management.md) for the download and prepare contract, and
[Architecture](architecture.md) for how the model families fit together.

## What You Get

- **Text-to-image** (`text-to-image` public task, capability `flux3.text`).
- **Editing with one reference image** (`image-to-image`, `edit-reference` mode, capability
  `flux3.edit`): the result comes back at the size of the input unless you give a size.
- **Generation from two to ten reference images** (`image-to-image`, `multi-reference` mode,
  capability `flux3.multi-reference`).
- **LoRA adapters** at run time on every route and both checkpoints (see
  [Adapters (LoRA)](#adapters-lora)).
- **Two checkpoints** that share one architecture:

| Alias | Repository | Kind | Default `--steps` | Guidance | Negative prompt |
| --- | --- | --- | ---: | --- | --- |
| `flux3-image-klein` (also `flux3-klein`, `flux-3-image-klein`) | `black-forest-labs/flux-3-image-klein` | step-distilled flow map, trained for 4 to 16 steps | 16 | none | no |
| `flux3-image-klein-base` (also `flux3-klein-base`, `flux-3-image-klein-base`) | `black-forest-labs/flux-3-image-klein-base` | undistilled | 50 | classifier-free, `3.5` by default | yes |

The distilled checkpoint is the one to generate and edit with. The base checkpoint is slower (50
steps, and two transformer passes per step when guidance is on) and accepts `--guidance` and
`--negative-prompt`.

Both checkpoints use the language tower of Qwen3-VL-4B as their text encoder (text only) and the
FLUX.2 autoencoder. Sizes are multiples of 16 pixels; the default canvas is `1024x1024`.

A model runs as FLUX.3 Image Klein when its name resolves to one of these two entries: an alias or
repository id from the table, a repository or folder named after one (such as
`flux-3-image-klein-8bit`), or any name given with `--base-model flux3-image-klein` or
`--base-model flux3-image-klein-base`. Text such as `flux-3` elsewhere in a folder, repository or
LoRA name (a `Flux-3D` adapter, for example) does not make a model FLUX.3. A name written with a
dot, such as `black-forest-labs/FLUX.3-image-klein`, is not recognised on its own: add
`--base-model flux3-image-klein`. The prompt upsampler `black-forest-labs/flux-3-image-klein-pup`
and FLUX.3 Dev names are refused with a message that says what they are.

## Access And License

The official repositories are gated. Accept the license on the model page
([distilled](https://huggingface.co/black-forest-labs/flux-3-image-klein),
[base](https://huggingface.co/black-forest-labs/flux-3-image-klein-base)) with your Hugging Face
account, sign in on the Mac (`hf auth login`, or `HF_TOKEN` in the environment), then download:

```sh
mlxgen download --model black-forest-labs/flux-3-image-klein
```

Each checkpoint is about 20 GB in the official component layout: transformer 11.1 GB, text encoder
8.9 GB, autoencoder 0.34 GB. The text encoder and autoencoder files are the same in both
repositories. `mlxgen download` fetches the weight, config and tokenizer files and the two license
files: `LICENSE.md` (the FLUX Kommunity License) and `text_encoder/LICENSE` (the Apache-2.0 license
of the text encoder).

The weights are under the **FLUX Kommunity License v1.0**. In short: non-commercial use, and
commercial use of outputs by organisations under US$5M in annual revenue, which must then filter
generated content or review it before release, and disclose it as AI-generated where the law
requires. The text encoder is under Apache-2.0. The license governs; read it on the model page
before you use or distribute the weights or their outputs.

## Quick Start

The model reads its prompt from a full scene caption, so a caption file is the practical input.
Write `caption.txt` (see [Prompting](#prompting)), then:

```sh
mlxgen generate --model black-forest-labs/flux-3-image-klein --prompt-file caption.txt \
  --seed 7 --steps 16 --width 1024 --height 1024 --output lighthouse.png --metadata
```

With 8-bit weights quantized at load, which lowers the peak from 30.7 GB to 23.3 GB at 39.1 dB
from the bfloat16 image (see [Memory And Speed](#memory-and-speed)):

```sh
mlxgen generate --model black-forest-labs/flux-3-image-klein -q 8 --prompt-file caption.txt \
  --seed 7 --steps 16 --width 1024 --height 1024 --output lighthouse.png
```

Inspect the routes first, without loading weights:

```sh
mlxgen capabilities --model black-forest-labs/flux-3-image-klein
```

## Prompting

FLUX.3 Image Klein is trained on full scene captions: medium and style, the scene, lighting and
camera, and each subject with its colours, materials and position in the frame. A short prompt sent
as typed gives generic output. Write the caption in whole sentences, for example:

```text
A wide-angle photograph of a white stone lighthouse on a rocky headland at dusk. The lighthouse
stands slightly right of centre, its lantern room glowing warm yellow, a thin beam reaching out
over the sea to the left. Dark granite rocks fill the foreground, wet and glistening, with low
waves breaking into white foam between them. A narrow gravel path winds from the bottom left
corner up to a small keeper's cottage with a slate roof at the foot of the tower. The sky fades
from deep blue overhead to soft orange at the horizon, with a few thin clouds. Long exposure,
smooth water, natural colours, sharp focus.
```

MLX-Gen encodes the text exactly as given. It does not run the prompt upsampler that Black Forest
Labs publishes for this model (`black-forest-labs/flux-3-image-klein-pup`, a separate 9B language
model under Apache-2.0 that expands a short request into such a caption). To start from a short
request, have a language model of your choice write the caption first, then pass the result with
`--prompt-file` or `--prompt`. A prompt is encoded up to 8192 tokens.

**Layout with boxes** is part of the caption text; there is no separate option. Tag each element
in the prose with an id in angle brackets, then append a JSON list that places each id with a box
`[top, left, bottom, right]` on a 0 to 1000 grid:

```text
A flat graphic poster of a hot-air balloon <balloon_1> drifting over rolling green hills
<hills_1> under a pale morning sky. Clean vector shapes, soft gradients, no text.
[{"id": "hills_1", "bbox": [600, 0, 1000, 1000], "desc": "Rolling green hills in three overlapping bands."},
 {"id": "balloon_1", "bbox": [120, 380, 520, 640], "desc": "A red and white striped hot-air balloon with a wicker basket."}]
```

Boxes guide placement and scale; they are not a mask, and an element can extend past its box.

## Text-To-Image

- `--width` and `--height` must be positive multiples of 16; without them the canvas is
  `1024x1024`.
- `--steps` defaults to 16 on the distilled checkpoint (trained for 4 to 16) and 50 on the base
  one; at least 2 steps are required.
- Several seeds (`--seed 1 2 3` or `--auto-seeds N`) run one after another on the loaded model and
  write one image per seed, as for every image family.

## Editing With Reference Images

Pass the references with `--image` (one) or `--images` (several) on `mlxgen generate`; the family
command `mlxgen-generate-flux3` takes them as `--image-paths`. In the caption, the references are
named `<ref_image_0>`, `<ref_image_1>`, ... in the order you pass them. Write the caption as a
complete description of the result, with the change folded in.

**One reference.**

```sh
mlxgen generate --model black-forest-labs/flux-3-image-klein -q 8 --image reference.png \
  --prompt-file edit_caption.txt --seed 7 --steps 16 --output edit.png
```

```text
The lighthouse scene from <ref_image_0>, with the same headland, rocks, keeper's cottage, framing
and dusk light. The lighthouse tower is now painted in broad red and white horizontal bands, and
its lantern room still glows warm yellow.
```

The reference is kept whole: it is downscaled only when it is larger than 4 megapixels or 4096
pixels on a side, padded to the 16-pixel grid, and the result is cropped back to the reference's
own size. An edit therefore comes back at the size of the input unless you pass `--width` and
`--height`. Passing exactly that size (the one an edit's metadata records, for example
`--width 500 --height 380` for a `500x380` reference) is accepted although it is off the 16-pixel
grid, and gives the same canvas as passing no size.

**Several references** (two to ten):

```sh
mlxgen generate --model black-forest-labs/flux-3-image-klein -q 8 --images first.png second.png \
  --prompt-file combine_caption.txt --seed 7 --steps 16 --output combined.png
```

```text
A photograph of the keeper's cottage from <ref_image_0> at dusk, seen from the same position. The
wooden rowing boat from <ref_image_1>, painted dark blue with a white stripe, now rests on the
gravel in front of the cottage door, its oars laid across the seats.
```

Each reference is fitted under 1 megapixel and centre-cropped to the 16-pixel grid. The canvas
follows the first reference unless you give a size: for example, references of `700x520` and
`1300x667` give a `688x512` result. Put the image whose framing you want first.

A scale factor such as `--width 2x` sizes the output from the first reference; without a reference
it is refused.

## The Base Checkpoint

The base checkpoint runs classifier-free guidance, 3.5 by default, and accepts a negative prompt.
Guidance must be at least 1.0. At 1.0 the base checkpoint runs without classifier-free guidance
(one transformer pass per step) and takes no negative prompt.

```sh
mlxgen generate --model black-forest-labs/flux-3-image-klein-base --prompt-file caption.txt \
  --seed 7 --width 512 --height 512 --output base.png

mlxgen generate --model black-forest-labs/flux-3-image-klein-base -q 8 --prompt-file caption.txt \
  --negative-prompt "blurry, low contrast, washed out colors" --guidance 4 --steps 30 \
  --seed 7 --width 512 --height 512 --output base.png
```

On the distilled checkpoint, a guidance other than 1.0 and a negative prompt are refused before any
weight loads:

```text
The distilled FLUX.3 Image Klein samples without classifier-free guidance: leave guidance unset (or 1.0), or use flux3-image-klein-base.
```

## Quantization And Prepared Packages

Run either checkpoint with `-q 3`, `-q 4`, `-q 5`, `-q 6` or `-q 8` to quantize at load, or prepare a
package once and run it without `-q`:

```sh
mlxgen prepare --model black-forest-labs/flux-3-image-klein -q 8 --path ./flux-3-image-klein-8bit
mlxgen generate --model ./flux-3-image-klein-8bit --prompt-file caption.txt \
  --seed 7 --steps 16 --width 1024 --height 1024 --output lighthouse.png
```

`-q` quantizes the linear layers of the transformer, and the linear layers and the token embedding
of the text encoder. The autoencoder is never quantized: released in float32, it is converted to
bfloat16 and kept at bfloat16 at every `-q` setting.

A prepared package loads at the widths stored in its own tensors, so it runs without `-q`; a `-q`
that differs from the package's width is ignored with the warning
`Model is pre-quantized at 8-bit. Ignoring -q 4 flag.`

A prepared package holds:

- `transformer/`, `text_encoder/` (the 32 language-model layers the model reads, with the
  tokenizer files) and `vae/`, in the MLX-Gen saved-weight layout;
- `README.md`, a model card that names the official repository as its base model and states the
  FLUX Kommunity License terms;
- `NOTICE.md`, the license's attribution notice, a statement of how the weight files were modified
  (converted, the text encoder cut to the layers the model reads, the autoencoder converted from
  float32 to bfloat16, and the transformer and text encoder quantized when `-q` was given) and with
  which mlx-gen version, a statement that the rights to use the model are granted
  by Black Forest Labs directly to each recipient under the license, and a statement that the text
  encoder is under the Apache License 2.0;
- `LICENSE.md`, a copy of the FLUX Kommunity License from the source;
- `text_encoder/LICENSE`, a copy of the Apache-2.0 license of the text encoder.

`mlxgen prepare` checks for `LICENSE.md` and `text_encoder/LICENSE` before any weight is downloaded
or loaded. When the Hugging Face cache does not hold them, it fetches them from the official
repository first; a local folder that lacks either is refused with a message that names the
missing files, the `mlxgen download` command and the links to copy them from. The 8-bit package is
9.2 GB on disk and took 6 s to prepare. A folder named after its checkpoint
(`flux-3-image-klein-8bit`, `flux-3-image-klein-base-8bit`) is identified from its name; for any
other folder name, add `--base-model flux3-image-klein` or `--base-model flux3-image-klein-base`.

When it loads a snapshot or a package, MLX-Gen checks the weights against the model:

- a distilled package loaded as the base checkpoint, or the reverse, is refused with the alias to
  use;
- a component with missing tensors, or with tensors the model does not have, is refused with a
  message that names the component and the tensors, for example
  `The FLUX.3 Image Klein transformer weights at '<path>' do not match the model: 2 missing tensors (...)`,
  and asks you to download the checkpoint or prepare the package again.

Such an error ends the command with an error message and exit status 1; with `--json-events` it is
also reported as a `failed` event.

Publishing a package is a distribution under the license: keep `LICENSE.md`,
`text_encoder/LICENSE` and `NOTICE.md` with it, and do not imply that Black Forest Labs endorses it.
MLX-Gen publishes no FLUX.3 package: run the official repository with `-q`, or prepare a package as
above.

## Memory And Speed

Measured on an Apple M5 Max with 128 GB of memory, macOS, MLX 0.32.5. One process per run; wall
time is the whole process, model load included; peak memory is the peak physical footprint of the
process reported by `/usr/bin/time -l`. Prompt: a 79-word scene caption, seed 7, 16 steps unless
stated.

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

- Denoising in bfloat16 takes about 3.7 s per step at `1024x1024` and 0.75 s per step at `512x512`.
- Disk: about 20 GB for the official component layout, 9.2 GB for a prepared 8-bit package.
- Large canvases and large references cost time rather than memory. Each reference adds its tokens
  to the sequence the transformer attends over at every step, and attention time grows with the
  square of the token count. Attention memory does not: the fused attention call holds no
  token-by-token score matrix, and measured at the model's head size (24 heads of 128) it used no
  memory beyond its inputs at 4,096, 16,544 and 32,928 tokens. At 8-bit, an edit of one
  `500x380` reference took 21 s and two references of `700x520` and `1300x667` took 83 s, whole
  process.

Image agreement for the same seed (PSNR):

| Comparison | PSNR |
| --- | ---: |
| `-q 8` against bfloat16 | 39.1 dB |
| `-q 4` against bfloat16 | 25.3 dB, with visible changes of detail |
| `--low-ram` against the same run without it | identical pixels |
| prepared 8-bit package against `-q 8` at load | identical pixels |

`-q 8` is the recommended trade-off. `-q 4` lowers the peak further and changes the picture
visibly.

Agreement with the reference implementation (Diffusers 0.43.0 on PyTorch, both in bfloat16, same
initial noise, 16 steps): 43.7 dB at `512x512`, 44.1 dB at `1024x1024`, 45.1 dB for a
one-reference edit and 34.1 dB for a two-reference edit. For scale, the reference implementation in
bfloat16 against itself in float32 gives 38.8, 43.7, 49.8 and 33.2 dB on the same four cases.

## Low-RAM Mode And Step Previews

`--low-ram` releases the text encoder before the denoising loop and the transformer before the
image is decoded. With `-q 8` it brings a `1024x1024` run from 23.3 GB to 8.9 GB peak (75 s with
step previews, against 62 s), with identical pixels:

```sh
mlxgen generate --model black-forest-labs/flux-3-image-klein -q 8 --low-ram --prompt-file caption.txt \
  --seed 7 --steps 16 --width 1024 --height 1024 --output lighthouse.png --stepwise-image-output-dir steps
```

`--stepwise-image-output-dir` writes one preview per step. FLUX.3 shares the FLUX.2 latent space,
so previews use the `madebyollin/taef2` tiny decoder when it is downloaded and the full autoencoder
otherwise; see [Generation previews](previews.md). The final image is always decoded with the full
autoencoder.

## Adapters (LoRA)

Both checkpoints take plain LoRA adapters for the transformer at run time, on every route: in
bfloat16, with `-q` at load, and on a prepared package. Pass the files with `--lora-paths` and one
scale per file with `--lora-scales` (1.0 for every file when omitted). Several files stack on the
same layers:

```sh
mlxgen generate --model black-forest-labs/flux-3-image-klein -q 8 --prompt-file caption.txt \
  --lora-paths loras/watercolor.safetensors loras/film-grain.safetensors --lora-scales 0.8 0.5 \
  --seed 7 --steps 16 --width 1024 --height 1024 --output lighthouse-watercolor.png
```

A path is a local `.safetensors` file or a downloaded adapter written `owner/repo:file.safetensors`;
generation does not download adapters (see [LoRA](lora.md#download-adapters-explicitly)). Adapter
matrices are applied in bfloat16, the precision the model runs at.

Every FLUX.3 capability row reports `supports_lora: true` and `lora_status: "mapped-unvalidated"`,
with `lora_validation_profile: null`: adapters load through a strict key mapping, and no FLUX.3 row
carries a validation record. Judge an adapter by comparing the same seed with and without it.

**Which checkpoint.** Black Forest Labs publishes the base checkpoint for fine-tuning and LoRA
training and the distilled checkpoint for generation and editing (see the model cards linked in
[Access And License](#access-and-license)). Run an adapter trained on the base checkpoint on the
distilled one; MLX-Gen accepts it on either. An adapter whose cached model card names a base model
of another family is refused before loading (see [LoRA](lora.md#adapter-compatibility)).

**Key layouts.** Two layouts are read, each with `lora_A` / `lora_B` or `lora_down` / `lora_up`
names:

| Layout | Example key |
| --- | --- |
| Diffusers / PEFT names | `transformer.single_transformer_blocks.0.attn.to_q.lora_A.weight` |
| Black Forest Labs / ai-toolkit / ComfyUI names | `diffusion_model.single_blocks.0.q_proj.lora_down.weight` |

Before a key is matched, at most one of `base_model.model.model.`, `base_model.model.`,
`lora_unet.` and `lora_transformer.` is removed from its start, then at most one of `transformer.`
and `diffusion_model.`; nothing else is removed. One adapter name may sit between `lora_A` /
`lora_B` and `.weight` (as in `lora_A.default.weight`). Every key must name exactly one matrix of
one transformer layer: a key that matches no layer (an adapter for the text encoder, for example),
two keys for the same matrix, and a down matrix without its up matrix are refused.

**Strength.** Each file's matrices are applied at `scale x alpha / rank`:

- When the file holds per-layer `.alpha` tensors, each layer uses its own alpha (one finite
  positive number); a layer without one uses a factor of 1, and the file's metadata is not read.
- Otherwise the PEFT configuration stored in the file's `lora_adapter_metadata` decides: its
  `lora_alpha` divided by the rank of the matrices. The configuration is read from its entries
  prefixed `transformer.` when it has any, otherwise from its unprefixed entries. A declared `r`
  must equal that rank, and a `lora_alpha` needs one rank for all layers. Without `lora_alpha` the
  factor is 1.
- Nothing else in the metadata sets the strength.

For example, a rank-16 PEFT file with `lora_alpha` 32 at `--lora-scales 0.5` changes each layer by
`0.5 x 32 / 16 = 1.0` times its low-rank product.

**Refused files.** The kind of a file, its metadata and its tensor types are checked before any
model weight loads; its keys are matched once the model is loaded, and every file is checked before
the first layer changes. A refused file changes nothing, and the command ends with the message and
exit status 1 (a `failed` event under `--json-events`). Each message starts with
`LoRA file <path>`:

| File | Reason given |
| --- | --- |
| a few-step adapter that carries its own output heads and schedule | `it is a few-step adapter with its own output heads and schedule, not a plain LoRA; it cannot be loaded with --lora-paths` |
| a distillation extract (the difference between the distilled and base weights) | `it is a distillation extract: use the distilled model flux3-image-klein instead` |
| a LoKr or DoRA adapter | `LoKr / DoRA adapters are not supported` |
| the flat kohya layout (keys that start with `lora_unet_` or `lora_transformer_`) | `the flat kohya layout is not supported for FLUX.3; re-export with dotted names` |
| an adapter for the target-timestep embedder, on the base checkpoint | `it adapts the target-time embedder of the distilled model, which flux3-image-klein-base does not have; run it on flux3-image-klein` |
| a PEFT file with `alpha_pattern`, `rank_pattern`, `use_rslora` or `use_dora` | `... sets a different alpha for some layers (alpha_pattern in lora_adapter_metadata), which is not supported.` and the like for each setting |
| a matrix of another type than F16, BF16 or F32 (F64, for example) | `... is of type F64; the matrices of a FLUX.3 LoRA are of type F16, BF16 or F32` |
| keys that match no layer | `... key(s) match no layer of this model: ...` followed by the two layouts read |

**Packages and saving.** Adapters are applied at run time only. `mlxgen prepare --lora-paths` is
refused, and a model with adapters loaded cannot be saved (`save_model` raises
`A FLUX.3 Image Klein model with adapters loaded cannot be saved: ...`). Prepare the package
without adapters, then pass them when you generate.

**Metadata.** `--metadata` records `lora_paths`, the `lora_scales` you gave, and for each file how
many keys matched and how many layers it changed (`lora_application_reports`,
`lora_applied_file_count`, `lora_applied_target_count`). A replay with `-C` applies the recorded
adapters at the recorded scales.

## Python

One loaded instance serves text-to-image and editing:

```python
from pathlib import Path

from mflux.models.common.config import ModelConfig
from mflux.models.flux3.variants import Flux3Klein

model = Flux3Klein(quantize=8, model_config=ModelConfig.flux3_image_klein())

caption = Path("caption.txt").read_text()
image = model.generate_image(seed=7, prompt=caption, num_inference_steps=16, width=1024, height=1024)
image.save("lighthouse.png")

edit_caption = Path("edit_caption.txt").read_text()
edited = model.generate_image(seed=7, prompt=edit_caption, image_paths=["reference.png"])
edited.save("edit.png")
```

`generate_image(seed, prompt, num_inference_steps=None, height=None, width=None, guidance=None,
image_paths=None, negative_prompt=None)` returns a `GeneratedImage`. Use
`ModelConfig.flux3_image_klein_base()` for the base checkpoint, and `model_path=...` for a prepared
package. Adapters are constructor arguments, applied for the life of the instance:
`Flux3Klein(quantize=8, model_config=ModelConfig.flux3_image_klein(),
lora_paths=["loras/watercolor.safetensors"], lora_scales=[0.8])`. Missing model files raise
`DownloadRequiredError` with the download command. A request the model refuses (guidance, negative
prompt, size, step count, number of references) raises `ValueError` before any work starts; a
refused adapter file raises `LoRAApplicationError` (a `ValueError`). A model configuration that is
not FLUX.3, and weights that do not match the model, raise `ModelConfigError` (a `ValueError`).

The route-resolved runtime knows the family as well: `load_generation_model(model=...,
image_count=...)` and `resolve_generation_runtime(...)` resolve FLUX.3 names to handler
`flux3.generate` (runtime `flux3.klein`) and capability `flux3.text`, `flux3.edit` (exactly one
image) or `flux3.multi-reference` (2 to 10). See [Python integration](python-integration.md).

## Replaying A Run

`--metadata` writes a JSON record next to the image. Pass it back with `-C`
(`--config-from-metadata`) to run the same request again:

```sh
mlxgen generate -C edit.metadata.json --output edit-again.png
```

The replay restores the recorded model, prompt, negative prompt, seed, steps, guidance,
quantization, reference images and adapters with their scales; any option you give on the command
line wins over the record, except `--lora-paths` and `--lora-scales`, which add to the recorded
adapters.
The size is not restored: give `--width` and `--height` again when the run used a size other than
the default. For a one-reference edit, the size its metadata records is accepted as is (see
[Editing With Reference Images](#editing-with-reference-images)).

## Refusals

These requests stop with a usage error (exit status 2) before any weight loads. The messages are
those of `mlxgen generate`:

| Request | Message |
| --- | --- |
| `--guidance` other than 1.0 on the distilled checkpoint | `The distilled FLUX.3 Image Klein samples without classifier-free guidance: leave guidance unset (or 1.0), or use flux3-image-klein-base.` |
| `--negative-prompt` on the distilled checkpoint | `--negative-prompt is not supported on flux3.text for flux3-image-klein. FLUX.3 Image Klein distilled weights run no classifier-free guidance branch to steer; flux3-image-klein-base accepts it. Drop --negative-prompt.` |
| `--guidance` below 1.0 on the base checkpoint | `FLUX.3 Image Klein base needs guidance of at least 1.0 (1.0 runs without classifier-free guidance), got 0.5.` |
| `--negative-prompt` with `--guidance 1` on the base checkpoint | `A negative prompt needs guidance other than 1.0 on FLUX.3 Image Klein base.` |
| more than 10 reference images | `FLUX.3 multi-reference image-to-image accepts at most 10 input images, got 11.` |
| `--images` with no path | `argument --images/--input-images/--image-paths: expected at least one argument` |
| a reference file that does not exist | `FLUX.3 reference image not found: missing.png` |
| a width or height that is not a multiple of 16 | `FLUX.3 Image Klein width must be a positive multiple of 16, got 1000.` |
| `--steps 1` | `FLUX.3 Image Klein got 1 inference steps: FlowMatchEulerDiscreteScheduler requires at least 2 inference steps.` |
| `--steps 0` | `--steps must be greater than zero.` |
| a scale-factor size such as `2x` without a reference | `A scale factor such as 2x sizes the output from the first reference image: give --image-paths, or --width and --height in pixels.` |
| `--scheduler` other than the default | `FLUX.3 Image Klein samples with one schedule (flow_match_euler_discrete); drop --scheduler.` |
| `--canvas-policy exact-resize` | `FLUX.3 Image Klein follows the first reference's canvas, or --width and --height when given; drop --canvas-policy.` |
| `--lora-scales` without `--lora-paths` | `--lora-scales requires --lora-paths.` |
| `--lora-style` | `--lora-style selects a FLUX.1 in-context adapter and does not apply to FLUX.3 Image Klein; give the adapter file with --lora-paths.` |
| `--image-strength` | `--image-strength is only supported for latent image-to-image mode.` |
| `--i2i-mode latent` | `FLUX.3 does not support latent image-to-image generation.` |
| `--mask-path` | `--mask-path is only supported for image-to-image modes with mask support.` |
| `--reframe-padding` | `--reframe-padding is only supported for image-to-image edit models with generative reframe support.` |
| `--outpaint-padding` | `--outpaint-padding is only supported for image-to-image modes with outpaint support.` |
| `--model black-forest-labs/flux-3-image-klein-pup` | `black-forest-labs/flux-3-image-klein-pup is the FLUX.3 Image Klein prompt upsampler, a language model that rewrites prompts, not an image checkpoint, and MLX-Gen does not run it. Use flux3-image-klein or flux3-image-klein-base to generate images.` |
| a FLUX.3 Dev name, such as `black-forest-labs/FLUX.3-dev` | `black-forest-labs/FLUX.3-dev names FLUX.3 Dev, which is not released and has no MLX-Gen configuration. MLX-Gen runs FLUX.3 Image Klein: flux3-image-klein or flux3-image-klein-base.` |

The family command `mlxgen-generate-flux3`, run directly, prints the same messages where it has the
option, with three differences: more than 10 references read
`FLUX.3 Image Klein takes at most 10 reference images, got 11.`; a negative prompt on the distilled
checkpoint reads
`The distilled FLUX.3 Image Klein takes no negative prompt; use flux3-image-klein-base for one.`; and
a model that is not FLUX.3 is refused, for example
`'black-forest-labs/FLUX.2-klein-4B' is not a FLUX.3 Image Klein model. Use 'flux3-image-klein' or 'flux3-image-klein-base' (for a local folder: --base-model flux3-image-klein).`
It has no strength, mask, reframe or outpaint options.

Adapter files that cannot be applied end the command with exit status 1; see
[Adapters (LoRA)](#adapters-lora).

## Not Supported

- The prompt upsampler: MLX-Gen encodes the caption you give.
- Adapters other than plain LoRA (LoKr, DoRA, few-step adapters with their own output heads and
  schedule, distillation extracts), adapters for the text encoder, and adapters merged into a
  prepared package.
- A layout-box option: boxes are written in the caption.
- Masked edits, strength-based image-to-image, reframe and outpaint.
- Other schedules and canvas policies: FLUX.3 samples with one schedule, and the canvas follows the
  rules in [Editing With Reference Images](#editing-with-reference-images). `--scheduler` and
  `--canvas-policy` with a value other than their default are refused.
- FLUX.3 Video and FLUX.3 Image (full) are not open-weight releases; nothing in FLUX.3 Image Klein
  produces audio.

## How It Is Built

FLUX.3 Image Klein is composed mostly from modules MLX-Gen already ships. The transformer adds two
classes of its own, `Flux3Block` and `Flux3Transformer`; its rotary position embedding, timestep
embedder, modulation, attention, feed-forward and output norm are the FLUX.2 modules. The text
encoder is the shared Qwen3 language tower (32 layers read), whose encodings go through the bounded
prompt cache shared with FLUX.2 Klein (the eight most recent prompts of a loaded model), the
autoencoder is the FLUX.2 autoencoder, and sampling uses the shared flow-match scheduler with a
constant shift of 6.93. The
autoencoder encodes each reference image into tokens that the transformer reads beside the text and
the image being generated, each reference at its own position layer. Adapters go through the
shared LoRA loader, with a FLUX.3 key mapping for the two layouts. See
[Architecture](architecture.md#model-families) for how the families fit the router and runtime.
