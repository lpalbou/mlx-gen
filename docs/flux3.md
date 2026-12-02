# FLUX.3 Image Klein

MLX-Gen runs Black Forest Labs' FLUX.3 Image Klein natively on Apple Silicon, from mlx-gen 0.41.0.
One model generates an image from a scene caption and edits with one to ten reference images. Use
this page for access, prompting, sizing, editing, quantization, adapters, memory and current
limits; use
[FLUX.3 Image Klein Quantization](flux3-quantization.md) for what each published package stores
and how each width compares with the bfloat16 weights,
[FLUX.3 Image Klein Comparison](flux3-comparison.md) for how its output, speed and memory compare
with FLUX.2 Klein 9B, Z-Image Turbo and Qwen Image,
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
Write `caption.txt` (see [Prompting](#prompting)). The 8-bit package of the distilled checkpoint is
a 9.9 GB download and runs without `-q`; its repository is gated like the official one (accept the
license on its page and sign in first):

```sh
mlxgen download --model AbstractFramework/flux-3-image-klein-8bit
mlxgen generate --model AbstractFramework/flux-3-image-klein-8bit --prompt-file caption.txt \
  --seed 7 --steps 16 --width 1024 --height 1024 --output lighthouse.png --metadata
```

The official repository runs the same model at bfloat16, or quantized at load with `-q`:

```sh
mlxgen download --model black-forest-labs/flux-3-image-klein
mlxgen generate --model black-forest-labs/flux-3-image-klein -q 8 --prompt-file caption.txt \
  --seed 7 --steps 16 --width 1024 --height 1024 --output lighthouse.png
```

Inspect the routes first, without loading weights:

```sh
mlxgen capabilities --model AbstractFramework/flux-3-image-klein-8bit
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
- The distilled checkpoint is the few-step model: pass `--steps 8` when time matters. Scored
  against 16 steps on 14 prompts at four seeds, 8 steps scores close to 16 on every dimension; the
  largest gap is on exact counts of objects (0.87 against 0.96), under the threshold of the
  comparison's rule. A `1024x1024` picture takes 30 s instead of 57 s. `--steps 4` (18 s) is a draft setting: lower on 11 of the 14 prompts, with
  about twice the artefacts. See
  [FLUX.3 Image Klein Comparison: By Step Count](flux3-comparison.md#by-step-count).
- Several seeds (`--seed 1 2 3` or `--auto-seeds N`) run one after another on the loaded model and
  write one image per seed, as for every image family.

## Editing With Reference Images

Pass the references with `--image` (one) or `--images` (several) on `mlxgen generate`; the family
command `mlxgen-generate-flux3` takes them as `--image-paths`. In the caption, the references are
named `<ref_image_0>`, `<ref_image_1>`, ... in the order you pass them. Write the caption as a
complete description of the result, with the change folded in.

**Give an edit another seed than the picture it edits.** When a reference was generated by this
model, an edit with the same seed and size starts from the same noise and stays close to the
reference: a local repaint still applies, while a change across the whole picture, or an object
brought from a second reference, barely shows. With another seed, the change shows. When you chain edits,
each one working on the result of the one before, give every step a seed of its own. A run without
`--seed` takes a new time-based seed, which also satisfies the rule; `--metadata` records the seed
used, so a result can be replayed.

[![A harbour picture and four edits of it at two seeds](assets/flux3/edit-seed-rule.jpg)](assets/flux3/edit-seed-rule.jpg)

Left to right: a `1024x1024` picture generated by the 8-bit package at seed 42; a snow-scene edit
of it at seed 42, 13.8 of 255 from the reference (mean absolute difference); the same edit at seed
7, 49.4 from the reference; a lighthouse brought from a second picture at seed 42, where it does
not appear; the same at seed 7, where it stands at the end of the quay. On the same snow caption
the base checkpoint gives 14.8 at seed 42 and 54.0 at seed 7 (at `512x512`), and the bfloat16
weights 13.7 at seed 42. The edit commands below use seed 11 for references made at seed 7.

**One reference.**

```sh
mlxgen generate --model AbstractFramework/flux-3-image-klein-8bit --image reference.png \
  --prompt-file edit_caption.txt --seed 11 --steps 16 --output edit.png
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
mlxgen generate --model AbstractFramework/flux-3-image-klein-8bit --images first.png second.png \
  --prompt-file combine_caption.txt --seed 11 --steps 16 --output combined.png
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

Three packages of the distilled checkpoint are published, each gated on its own page under the
FLUX Kommunity License and loaded by mlx-gen 0.41.0 or later:

| Package | `-q` | Transformer | Text encoder | Autoencoder | Weight files |
| --- | --- | --- | --- | --- | ---: |
| `AbstractFramework/flux-3-image-klein-8bit` | 8 | 8 bits | 8 bits | bfloat16 | 9.9 GB |
| `AbstractFramework/flux-3-image-klein-4bit` | 4 | 6 bits | 4 bits | bfloat16 | 6.7 GB |
| `AbstractFramework/flux-3-image-klein-bf16` | none | bfloat16 | bfloat16 | bfloat16 | 18.5 GB |

The 8-bit package is the recommended one: its weights are closer to the bfloat16 weights than
those of the 4-bit package. See
[FLUX.3 Image Klein Quantization](flux3-quantization.md) for what each package stores, its peak
memory, and how each width compares with the bfloat16 weights.

Run either checkpoint with `-q 3`, `-q 4`, `-q 5`, `-q 6` or `-q 8` to quantize at load, or prepare a
package once and run it without `-q`:

```sh
mlxgen prepare --model black-forest-labs/flux-3-image-klein -q 8 --path ./flux-3-image-klein-8bit
mlxgen generate --model ./flux-3-image-klein-8bit --prompt-file caption.txt \
  --seed 7 --steps 16 --width 1024 --height 1024 --output lighthouse.png
```

`-q` quantizes the linear layers of the transformer, and the linear layers and the token embedding
of the text encoder. `-q 4` is a 6-bit transformer with a 4-bit text encoder; the other widths are
uniform. The autoencoder is never quantized: released in float32, it is converted to bfloat16 and
kept at bfloat16 at every `-q` setting.

A quantized package (8-bit or 4-bit) loads at the widths stored in its own tensors, so it runs
without `-q`; a `-q` that differs from the package's width is ignored with the warning
`Model is pre-quantized at 8-bit. Ignoring -q 4 flag.` The bfloat16 package stores no quantization:
with `-q` it is quantized at load, as the official repository is.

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
missing files, the `mlxgen download` command and the links to copy them from. Prepare each package
into an empty folder. A folder named after its checkpoint (`flux-3-image-klein-8bit`,
`flux-3-image-klein-base-8bit`) is identified from its name; for any other folder name, add
`--base-model flux3-image-klein` or `--base-model flux3-image-klein-base`.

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
The published packages are `AbstractFramework/flux-3-image-klein-8bit`,
`AbstractFramework/flux-3-image-klein-4bit` and `AbstractFramework/flux-3-image-klein-bf16`, all of
the distilled checkpoint. No package of the base checkpoint is published: run
`black-forest-labs/flux-3-image-klein-base` with `-q`, or prepare a package as above.

## Memory And Speed

Measured on an Apple M5 Max with 128 GB of memory, macOS, MLX 0.32.5. One process per run; wall
time is the whole process, model load included; peak memory is the peak physical footprint of the
process reported by `/usr/bin/time -l`. Every row runs a 114-word scene caption, or a 70-word edit
caption for the edits, at seed 101. The distilled rows run 16 steps and are the median of three
runs, with the lowest and highest peak; the base row is a single run. The distilled runs were made
back to back, in series; the base run belongs to a faster series (see the step times under the
table).

| Run | Size | Wall time | Peak memory | Lowest to highest |
| --- | --- | ---: | ---: | --- |
| distilled, official repository, bfloat16 | 1024 x 1024 | 40 s | 32.6 GB | 31.49 to 32.57 GB |
| distilled, bfloat16 package | 1024 x 1024 | 44 s | 32.6 GB | 31.69 to 32.61 GB |
| distilled, bfloat16 package, `--low-ram` | 1024 x 1024 | 44 s | 12.6 GB | 12.58 to 12.63 GB |
| distilled, 8-bit package | 1024 x 1024 | 43 s | 23.7 GB | 23.68 to 23.71 GB |
| distilled, 8-bit package, `--low-ram` | 1024 x 1024 | 44 s | 8.1 GB | 8.09 to 8.09 GB |
| distilled, 4-bit package | 1024 x 1024 | 45 s | 21.7 GB | 21.75 to 21.75 GB |
| distilled, 4-bit package, `--low-ram` | 1024 x 1024 | 44 s | 8.0 GB | 6.89 to 7.96 GB |
| distilled, bfloat16 package, edit with one 1024 x 768 reference | 1024 x 768 | 68 s | 32.2 GB | 31.42 to 32.36 GB |
| distilled, 8-bit package, edit with one 1024 x 768 reference | 1024 x 768 | 66 s | 23.1 GB | 22.75 to 23.53 GB |
| distilled, 4-bit package, edit with one 1024 x 768 reference | 1024 x 768 | 69 s | 20.4 GB | 19.74 to 20.36 GB |
| base, official repository, bfloat16, 50 steps, guidance 3.5 | 512 x 512 | 40 s | 27.6 GB | one run |

- The same request repeated differs by up to 1.1 GB of peak memory.
- In the table's distilled runs, a denoising step at `1024x1024` took 2.2 to 2.8 s at every width
  (bfloat16, 8-bit and 4-bit), and about 4 s for the edit with a `1024x768` reference. Speed varied
  from one series of runs to another: in another series, three runs of the official repository in
  bfloat16 took 23 s, 23 s and 29 s for the whole process (1.1 to 1.5 s per step), and the base run
  of the table, made right after them, took 0.72 s per step, its two passes included. No package
  was timed in that series, and what made it faster was not measured.
- Fewer steps cost less time and the same memory: in another, slower series (the table's 8-bit
  row took 43 s), one `1024x1024` picture per process with the 8-bit package took 57 s at 16 steps,
  30 s at 8 and 18 s at 4, model load included, at a peak of 23 to 24 GB (see
  [FLUX.3 Image Klein Comparison: By Cost](flux3-comparison.md#by-cost)).
- Disk: about 20 GB for the official component layout; weight files of 9.9 GB for the 8-bit
  package, 6.7 GB for the 4-bit package and 18.5 GB for the bfloat16 package.
- Large canvases and large references cost time rather than memory. Each reference adds its tokens
  to the sequence the transformer attends over at every step, and attention time grows with the
  square of the token count. Attention memory does not: the fused attention call holds no
  token-by-token score matrix, and measured at the model's head size (24 heads of 128) it used no
  memory beyond its inputs at 4,096, 16,544 and 32,928 tokens.

Image agreement for the same seed (PSNR):

| Comparison | PSNR |
| --- | ---: |
| `--low-ram` against the same text-to-image run without it | identical pixels |
| prepared 8-bit package against `-q 8` at load | identical pixels |
| prepared 4-bit package against `-q 4` at load | identical pixels |

How far each package's image is from the bfloat16 image, velocity error by width and a blind
rating are on [FLUX.3 Image Klein Quantization](flux3-quantization.md#quality-by-width). The 8-bit
package is the recommended one: its weights are closer to the bfloat16 weights than those of the
4-bit package.

Agreement with the reference implementation (Diffusers 0.43.0 on PyTorch, both in bfloat16, same
initial noise, 16 steps): 43.7 dB at `512x512`, 44.1 dB at `1024x1024`, 45.1 dB for a
one-reference edit and 34.1 dB for a two-reference edit. For scale, the reference implementation in
bfloat16 against itself in float32 gives 38.8, 43.7, 49.8 and 33.2 dB on the same four cases.

## Compared With Other Image Models

The 8-bit package at 16 steps was compared with FLUX.2 Klein 9B, Z-Image Turbo and Qwen Image 2512
with its Lightning adapter on 14 prompts, and with FLUX.2 Klein 9B and Qwen Image Edit 2511 with
its Lightning adapter on 6 edit tasks, each from its 8-bit package at four seeds. Two independent
judges, both vision-language models, scored the pictures under a rule fixed in advance. On this
suite the models make pictures of comparable quality, and the measured differences are narrow:

- Better than FLUX.2 Klein 9B at counting (0.97 against 0.76 on a scale of 0 to 1, ahead on all 8
  pairs of pictures with the same prompt and seed).
- Better at text rendering against FLUX.2 Klein 9B, and at dense and unusual scenes against
  Z-Image Turbo, both at the limit of the rule.
- No dimension worse; no clear difference elsewhere, including every dimension against Qwen Image
  2512 + Lightning and editing against FLUX.2 Klein 9B and Qwen Image Edit 2511 + Lightning. Single
  prompts go both ways; lower by more than 0.10 on two: the whole-picture restyle edit and the
  watch dial.
- One `1024x1024` picture in its own process, model load included, in one series of runs: 57 s at
  16 steps, 30 s at 8 and 18 s at 4, against 28 s for FLUX.2 Klein 9B at 4 steps, 58 s for Z-Image
  Turbo at 9 and 50 s for Qwen Image 2512 + Lightning at 4. Peak memory: 23 to 24 GB, against
  30.3, 24.2 and 47.0 GB.
- The Qwen Image 2512 row pairs the model with its Lightning 4-step adapter at `1024x1024`, a
  pairing this repository has not validated (the model's native square is `1328x1328`).

The rule, the pictures side by side, the files to run it again and its limits are on
[FLUX.3 Image Klein Comparison](flux3-comparison.md).

## Low-RAM Mode And Step Previews

`--low-ram` releases the text encoder before the denoising loop and the transformer before the
image is decoded. With the 8-bit package it brings a `1024x1024` text-to-image run from
23.7 GB to 8.1 GB peak, and a text-to-image run gives the pixels of the default mode. An
edit with `--low-ram` encodes its reference in tiles, so its image can differ slightly from the
default mode (see [FLUX.3 Image Klein Quantization](flux3-quantization.md#summary)).

```sh
mlxgen generate --model AbstractFramework/flux-3-image-klein-8bit --low-ram --prompt-file caption.txt \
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

**Adapters run on the real weights.** These published adapters were run at 16 steps, seed 7, with
and without the adapter on `AbstractFramework/flux-3-image-klein-8bit`, and with the adapter on the
official repository in bfloat16, except where the task names the base checkpoint. Each is a third-party
repository under its own license.

| Adapter | Task | Scale | Observed | Status |
| --- | --- | ---: | --- | --- |
| `pandacooming/FLUX-3-Image-Klein-TrueRelight-LoRA` | edit, one reference | 1.0 | A directional warm relight with the objects kept (difference 20.7); the bfloat16 run makes the same edit, 33.4 dB from it. On the bfloat16 weights with the same initial noise, the image is 50.6 dB from the image of Diffusers with PEFT and the same adapter (45.8 dB without the adapter). | validated on the 8-bit package |
| `akhaliq/flux-3-image-klein-angles-lora` | edit, one reference, prompt `<mva> left side view, elevated shot` | 1.0 | An elevated left side view (difference 26.6); the bfloat16 run makes the same edit, 46.8 dB from it. | validated on the 8-bit package |
| `jejunepixels/Hammershoi-Flux3-LoRA` | text-to-image, trigger `hmrsh style` | 1.0 | A muted, painterly rendering (difference 19.7); the bfloat16 run is 35.8 dB from it. | validated on the 8-bit package |
| `ausboss/FLUX-3-Image-Klein-Outpaint-LoRA` | edit of a padded canvas | 1.5 | Loads on 258 layers and fills the padded area, but on the scene tested the picture is redrawn rather than kept in place (difference 28.3 from the source in that area, 34.2 without the adapter). Diffusers with PEFT gives the same outcome on the bfloat16 weights (31.7 with the adapter and 30.2 without; MLX-Gen 32.3 and 30.0). From the same initial noise the two implementations are 44.8 dB apart at scale 1.0 and 19.3 dB at scale 1.5, where the objects sit in slightly different places. | not validated |
| `Muinez/flux3-klein-distil-4step` | load on the base checkpoint | | Loads with 271 linear layers adapted (`lora_down` / `lora_up` names, an alpha per layer). | loads; not validated |

Difference is the mean absolute difference, on the 0 to 255 scale, from the 8-bit package's image
without the adapter (from the source image, for the kept area of the outpaint); dB is the PSNR
between the bfloat16 run and the 8-bit run with the adapter. TrueRelight uses Diffusers / PEFT key
names and the Outpaint adapter Black Forest Labs key names; each adapts 258 layers. Two adapters
stacked run together (258 and 258 layers), and an adapter runs with `-q 4` at load.

The `validated` status applies to `AbstractFramework/flux-3-image-klein-8bit`: its `flux3.text`
and `flux3.edit` rows report `lora_status: "validated"`, with the validation profiles
`lora_flux3_klein_q8_hammershoi_t2i_2026_12_01` and
`lora_flux3_klein_q8_relight_angles_edit_2026_12_01` (read them with
`mlxgen validation --model AbstractFramework/flux-3-image-klein-8bit --profile <id>`). The other
packages, the official repositories and the 8-bit package's `flux3.multi-reference` row report
`supports_lora: true` and `lora_status: "mapped-unvalidated"`, with `lora_validation_profile: null`:
the adapter loads through the strict key mapping, and nothing more is recorded. Judge any other
adapter by comparing the same seed with and without it.

**Few-step adapters.** The few-step adapter file of `NoiseToNova/Flux-3-Klein-turbo-pdd-4_8-steps`
is refused before any weight loads, with the few-step adapter message of the table under Refused
files below. There is no Lightning or Hyper adapter for FLUX.3 Image Klein: the distilled
checkpoint is the few-step model, trained for 4 to 16 steps.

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
edited = model.generate_image(seed=11, prompt=edit_caption, image_paths=["reference.png"])
edited.save("edit.png")
```

`generate_image(seed, prompt, num_inference_steps=None, height=None, width=None, guidance=None,
image_paths=None, negative_prompt=None)` returns a `GeneratedImage`. Use
`ModelConfig.flux3_image_klein_base()` for the base checkpoint, `model_path=...` for a prepared
package, and
`Flux3Klein(model_config=ModelConfig.from_name("AbstractFramework/flux-3-image-klein-8bit"))` for a
published package. Adapters are constructor arguments, applied for the life of the instance:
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
