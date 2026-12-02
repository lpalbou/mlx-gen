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
  `supports_lora: true`; `lora_status` is `"validated"` on the `flux3.text` and `flux3.edit` rows of
  `AbstractFramework/flux-3-image-klein-8bit` and `"mapped-unvalidated"` elsewhere. Distilled
  rows publish `supports_guidance: false`.
- Sizes: positive multiples of 16; default `1024x1024`. At least 2 steps. Base guidance is at least
  `1.0` (`1.0` runs without classifier-free guidance and takes no negative prompt).
- Steps on the distilled checkpoint: 16 by default; `--steps 8` when the user wants speed (no clear
  difference from 16 in a blind scoring, largest gap on exact counts of objects; 30 s against 57 s
  for a `1024x1024` picture); `--steps 4` (18 s) for drafts only. Same peak memory at every count.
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
conversation). The distilled checkpoint is published as three packages, each gated on its own page
under the same license (mlx-gen 0.41.0 or later; weight files, GB of 10^9 bytes):

| Package | Transformer | Text encoder | Autoencoder | Weight files |
| --- | --- | --- | --- | ---: |
| `AbstractFramework/flux-3-image-klein-8bit` (use this one first) | 8 bits | 8 bits | bfloat16 | 9.9 GB |
| `AbstractFramework/flux-3-image-klein-4bit` | 6 bits | 4 bits | bfloat16 | 6.7 GB |
| `AbstractFramework/flux-3-image-klein-bf16` | bfloat16 | bfloat16 | bfloat16 | 18.5 GB |

The official repositories are about 20 GB per checkpoint. Every download includes `LICENSE.md` and
`text_encoder/LICENSE` (Apache-2.0, the text encoder's). No package of the base checkpoint is
published: run `black-forest-labs/flux-3-image-klein-base` with `-q`.

```sh
mlxgen download --model "AbstractFramework/flux-3-image-klein-8bit"
```

## Captions

The model needs a full scene caption (medium and style, scene, lighting, camera, each subject with
colours, materials and position). A short prompt gives generic output. MLX-Gen encodes the text as
given and runs no prompt upsampler: write the caption yourself (or with a language model) from the
user's request, save it to a file, and pass `--prompt-file`. Up to 8192 tokens.

- References are named `<ref_image_0>`, `<ref_image_1>`, ... in the order passed. An edit caption
  describes the whole result with the change folded in.
- Editing an image this model generated: use a seed other than the one that made it. The same seed
  at the same size starts from the same noise and stays close to the reference: a local repaint
  still applies, but a change across the whole picture, or an object from a second reference,
  barely shows. With another seed, the change shows. In a chain of edits give every step its own seed; a
  run without `--seed` takes a new time-based seed. If a user reports that an edit "did nothing",
  check the two seeds first.
- Layout boxes are caption text, not an option: tag elements in the prose (`a red kite <kite_1>`),
  then append `[{"id": "kite_1", "bbox": [top, left, bottom, right], "desc": "..."}]` on a 0 to
  1000 grid. Boxes guide placement; they are not a mask.

## Recipes

```sh
# Text-to-image from the 8-bit package (no -q: it loads at its stored widths)
mlxgen generate --model "AbstractFramework/flux-3-image-klein-8bit" --prompt-file "<caption.txt>" \
  --seed 7 --steps 16 --width 1024 --height 1024 --metadata --output "<OUT.png>"

# Edit one image: the result keeps the input's size unless --width/--height are given
mlxgen generate --model "AbstractFramework/flux-3-image-klein-8bit" --image "<reference.png>" \
  --prompt-file "<edit_caption.txt>" --seed 11 --steps 16 --output "<EDIT.png>"

# Combine 2 to 10 images: the canvas follows the first one
mlxgen generate --model "AbstractFramework/flux-3-image-klein-8bit" --images "<first.png>" "<second.png>" \
  --prompt-file "<combine_caption.txt>" --seed 11 --steps 16 --output "<COMBINED.png>"

# The official repository, quantized at load
mlxgen generate --model "black-forest-labs/flux-3-image-klein" -q 8 --prompt-file "<caption.txt>" \
  --seed 7 --steps 16 --width 1024 --height 1024 --output "<OUT.png>"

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

- Never pass `-q` with the 8-bit or 4-bit package: it loads each layer at the width its tensors
  hold, and a different `-q` is ignored with `Model is pre-quantized at 8-bit. Ignoring -q 4 flag.`
  The bfloat16 package stores no quantization: `-q` quantizes it at load, as it does the official
  repository.
- `-q 3|4|5|6|8` at load on an official repository. `-q` quantizes the transformer's linear layers
  and the text encoder's linear layers and token embedding: `-q 3`, `5`, `6` and `8` both at that
  width, `-q 4` the transformer at 6 bits and the text encoder at 4 bits (the shape of the 4-bit
  package). The autoencoder (float32 in the release) is converted to bfloat16 and never quantized.
- `mlxgen prepare --model "black-forest-labs/flux-3-image-klein" -q 8 --path "./flux-3-image-klein-8bit"`
  writes `transformer/`, `text_encoder/` (32 layers and tokenizer files), `vae/`, `README.md`
  (base model: the official repository), `NOTICE.md`, `LICENSE.md` and `text_encoder/LICENSE`
  (9.9 GB of weight files at 8-bit). Prepare into an empty folder: a second `prepare` with fewer
  shards leaves the earlier ones. It checks for both license files before any weight is downloaded or loaded,
  fetches them into an empty cache, and refuses a folder without them (`'<folder>' lacks
  LICENSE.md and text_encoder/LICENSE, ...`; fix with `mlxgen download`). Run a quantized package
  without `-q`: it loads at the widths stored in its tensors, and a different `-q` is ignored with
  a warning. A folder not named after its checkpoint needs `--base-model flux3-image-klein` or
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
mlxgen generate --model "AbstractFramework/flux-3-image-klein-8bit" --prompt-file "<caption.txt>" \
  --lora-paths "<OWNER/LORA_REPO>:<FILE.safetensors>" --lora-scales 0.8 \
  --seed 7 --steps 16 --width 1024 --height 1024 --metadata --output "<WITH_LORA.png>"
```

- Status: `validated` on the `flux3.text` and `flux3.edit` rows of
  `AbstractFramework/flux-3-image-klein-8bit`; `mapped-unvalidated` on its `flux3.multi-reference`
  row, the other packages and the official repositories. Say which applies, and judge any other
  adapter by the same seed with and without it.
- Run on the 8-bit package at 16 steps, seed 7 (third-party repositories, each under its own
  license): `pandacooming/FLUX-3-Image-Klein-TrueRelight-LoRA` (edit, scale 1.0),
  `akhaliq/flux-3-image-klein-angles-lora` (edit, scale 1.0, prompt
  `<mva> left side view, elevated shot`) and `jejunepixels/Hammershoi-Flux3-LoRA` (text-to-image,
  scale 1.0, trigger `hmrsh style`) are validated; `ausboss/FLUX-3-Image-Klein-Outpaint-LoRA` (scale
  1.5) fills the padded canvas but does not keep the picture in place on the scene tested, as in
  Diffusers with PEFT: not validated.
- The few-step adapter of `NoiseToNova/Flux-3-Klein-turbo-pdd-4_8-steps` is refused. There is no
  Lightning or Hyper adapter for FLUX.3 Image Klein: the distilled checkpoint is the few-step model,
  trained for 4 to 16 steps.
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

The official repository in bfloat16 takes 40 s and peaks at 32.6 GB for a `1024x1024` image at 16
steps in runs made back to back (23 s in one faster series of three runs; speed varies between
series); the base checkpoint in bfloat16 (`512x512`, 50 steps, guidance 3.5) took 40 s and peaked
at 27.6 GB in one run of that faster series. The packages, 16 steps, median of three runs:

| Package | `1024x1024` | With `--low-ram` | Edit of one `1024x768` reference |
| --- | ---: | ---: | ---: |
| `AbstractFramework/flux-3-image-klein-bf16` | 32.6 GB | 12.6 GB | 32.2 GB |
| `AbstractFramework/flux-3-image-klein-8bit` | 23.7 GB | 8.1 GB | 23.1 GB |
| `AbstractFramework/flux-3-image-klein-4bit` | 21.7 GB | 8.0 GB | 20.4 GB |

- The same request repeated differs by up to 1.1 GB of peak. `mlxgen capabilities --model
  "AbstractFramework/flux-3-image-klein-8bit"` lists these runs as `measured_runs` on `flux3.text`
  and `flux3.edit`.
- Prefer the 8-bit package; it gives pixels identical to `-q 8` at load, and its weights are
  closer to the bfloat16 weights than those of the 4-bit package. Add `--low-ram` when the default
  peak does not fit the machine: text-to-image gives the pixels of the default mode; an edit encodes
  its reference in tiles and can differ slightly.
- The 4-bit package's widths score level with the 8-bit package's in a blind rating of 16
  text-to-image images per row by two vision-language models (of 16 same-seed pairs, 14 score the
  same, 1 higher, 1 lower), and every requested text string is read back exactly by OCR (on the
  image or a copy enlarged twice) in every rated row. The rated 8-bit images come from an 8-bit
  package with the autoencoder's attention also at 8 bits, and the 4-bit ones from quantization at
  load with that attention quantized too. For the same prompt and seed the 4-bit package's image
  differs more from the bfloat16 image (median PSNR 18.8 dB over 8 images, against 31.9 dB for the
  8-bit package). Whole edited images are not compared across widths.
- `--low-ram` releases the text encoder before denoising and the transformer before decoding.
- Step previews (`--stepwise-image-output-dir`) use `madebyollin/taef2` when downloaded, the full
  autoencoder otherwise.
- Large canvases and references cost time (it grows with the square of the token count), not
  attention memory.

## Compared with other image models

The 8-bit package at 16 steps against FLUX.2 Klein 9B (8-bit, 4 steps, guidance 1), Z-Image Turbo
(8-bit, 9 steps) and Qwen Image 2512 (8-bit with its Lightning 4-step adapter, guidance 1), and for
edits against FLUX.2 Klein 9B and Qwen Image Edit 2511 (8-bit with its Lightning adapter): 14
prompts in seven dimensions and 6 edit tasks at four seeds, two blind vision-language judges, a rule
fixed in advance (8 pairs, margin 0.10, sign test p of 0.10 or less, both judges agreeing). The
models make pictures of comparable quality on this suite; tell the user so, and give the narrow
differences below as such.

- Better than FLUX.2 Klein 9B at counting (0.97 against 0.76, 8 of 8 pairs). At the limit of the
  rule: text rendering against FLUX.2 Klein 9B (a three-line menu) and dense and unusual scenes
  against Z-Image Turbo. No dimension worse; no clear difference elsewhere, including all of Qwen
  Image 2512 and editing (0.94 against 0.95 and 0.98).
- Single prompts, which the rule does not test, go both ways (against FLUX.2 Klein 9B, higher on 6
  and lower on 6). Lower by more than 0.10 on two: a whole-picture restyle edit (0.81 against
  1.00) and a watch dial (0.66 against 0.78 for FLUX.2 Klein 9B).
- Change in the kept area of edits (mean absolute difference outside the changed region, of 255,
  20 pictures each): mean 4.09 for FLUX.3, 4.62 for FLUX.2 Klein 9B and 2.68 for Qwen Image Edit 2511; median
  3.84, 3.45 and 1.62. Qwen Image Edit 2511 keeps it closest on 19 of 20 pictures (after resampling
  its `1248x832` output); FLUX.3 and FLUX.2 Klein 9B are not ordered.
- FLUX.3 against itself, scored in a set of its own (16, 8 and 4 steps, all 14 prompts: 0.919,
  0.908 and 0.876): 8 steps shows no clear difference from 16 on any dimension; its one gap above
  0.01 is on counting (0.88 against 0.96, under the rule's margin); 4 steps is lower on 11 of 14 prompts
  with about twice the artefact points, and 16 steps is better at counting at the limit of the
  rule (0.96 against 0.83).
- Cost of one `1024x1024` picture in its own process, model load included, median of three rounds
  of one series (time, peak physical footprint): FLUX.3 at 16 steps 57 s and 23.1 GB, at 8 steps
  30 s and 23.7 GB, at 4 steps 18 s and 23.6 GB; FLUX.2 Klein 9B 28 s and 30.3 GB; Z-Image Turbo
  58 s and 24.2 GB; Qwen Image 2512 + Lightning 50 s and 47.0 GB. Edits of a `768x512` source:
  FLUX.3 40 s and 21.4 GB, FLUX.2 Klein 9B 23 s and 27.5 GB, Qwen Image Edit 2511 + Lightning 98 s
  and 47.9 GB. Speed varies between series of runs, so compare these rows with each other only.
- Caveats: two prompts per dimension; the 8-step and 4-step settings are compared with 16 steps
  only, not with the other models; the Qwen Lightning pairing at `1024x1024` is not validated in
  this repository. Full tables, pictures, the prompt files and the scoring method:
  <https://raw.githubusercontent.com/lpalbou/mlx-gen/main/docs/flux3-comparison.md>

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
edited = model.generate_image(seed=11, prompt=Path("<edit_caption.txt>").read_text(), image_paths=["<reference.png>"])
```

`generate_image(seed, prompt, num_inference_steps=None, height=None, width=None, guidance=None,
image_paths=None, negative_prompt=None)` returns a `GeneratedImage`; refused requests raise
`ValueError` before work starts, a refused adapter file `LoRAApplicationError` (a `ValueError`); a non-FLUX.3 config or mismatched weights raise `ModelConfigError`
(a `ValueError`). `ModelConfig.flux3_image_klein_base()` selects the base checkpoint;
`model_path=` a prepared package; `ModelConfig.from_name("AbstractFramework/flux-3-image-klein-8bit")` (or
`-4bit`, `-bf16`) selects a published package, run without `quantize`. `load_generation_model(model=..., image_count=...)` resolves to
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

Quantization page: <https://raw.githubusercontent.com/lpalbou/mlx-gen/main/docs/flux3-quantization.md>

Comparison page: <https://raw.githubusercontent.com/lpalbou/mlx-gen/main/docs/flux3-comparison.md>
