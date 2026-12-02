# Troubleshooting

## MLX-Gen Will Not Download Files During Generation

This is expected. Runtime generation uses files that are already available locally. Run the command shown in the error message, then retry the generation.

Common commands:

```sh
mlxgen download --model Qwen/Qwen-Image
mlxgen prepare --model Qwen/Qwen-Image --path ./models/qwen-image-8bit --quantize 8
mlxgen download --model depth-pro
```

If you created a local MLX-Gen package under `./models/<repo-name>`, you can use either that local path or
the matching Hugging Face handle. MLX-Gen checks the local MLX-Gen package only when it is complete:

```sh
mlxgen generate --model ./models/wan2.2-i2v-a14b-diffusers-8bit ...
mlxgen generate --model AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit ...
```

`mlxgen download` stops with `--model must resolve to a Hugging Face repo id for download` when
`--model` is a local path or a name that is neither a model alias nor an `owner/repo` id. Pass the
alias or the repository id.

## Local Path Cannot Be Classified

A local folder or custom repository name that contains no catalog model name cannot be identified.
Only the folder's own name counts (inside a Hugging Face cache, the repository id `org/name` and the
path below the snapshot), never a parent directory: `~/models/qwen-image/my-package` names nothing,
and since 0.40.3 stops here, with a message that names the folder and asks for `--base-model`,
instead of running as the model its parent names.
`mlxgen generate` and `mlxgen capabilities` stop with one of these usage errors:

| Message starts with | Fix |
| --- | --- |
| `Could not infer a supported backend from model '<name>'.` | Add `--base-model <alias>`. The message lists family names, but a family alone does not identify the model. |
| `Could not infer a supported backend from model '<path>': a local folder is identified by its own name` | Add `--base-model <alias>`, or rename the folder after its model. |
| `family='<family>' is not enough to configure model '<name>'.` | Keep or drop `--family`, and add `--base-model <alias>`. |

```sh
mlxgen generate \
  --model ./models/my-package \
  --base-model qwen-image \
  --prompt "A clean studio product photo" \
  --output image.png
```

A folder whose name does contain a catalog model name loads, but can publish fewer routes than the
model supports until `--base-model` is passed; see
[Prepare A Local MLX-Gen Package](model-management.md#prepare-a-local-mlx-gen-package).

FLUX.1 aliases and repositories (`dev`, `schnell`, `krea-dev`) produce the same `Could not infer a
supported backend` error because `mlxgen generate` and `mlxgen capabilities` do not route FLUX.1.
`mlxgen download` and `mlxgen prepare` accept those aliases, and FLUX.1 generation runs through the
`mflux-generate` compatibility entry point. For new work in the unified CLI, use a FLUX.2 Klein
model such as `flux2-klein-4b`.

## Bonsai Image Stops Before The First Step

From 0.25.0 to 0.40.3, every Bonsai Image generation stopped with
`'BonsaiImage' object has no attribute 'compiled_predict_cache'`, from the CLI and from Python.
Upgrade to 0.40.4 or later. Two related refusals are also gone in 0.40.4:

| Up to 0.40.3 | From 0.40.4 |
| --- | --- |
| `--model prism-ml/bonsai-image-ternary-4B-mlx-2bit` answered `MLX-Gen will not download model files during generation` with the repository fully downloaded. | The repository id is accepted. Passing the snapshot folder also works, as before. |
| A Bonsai cache without `README.md`, `LICENSE`, `NOTICE.md` or `manifest.json` was refused with the same message. | Those four files are fetched by `mlxgen download` and not required by a run. |

## Step Previews Stop With `object has no attribute 'lora_paths'`

Up to 0.40.3, `--stepwise-image-output-dir` stopped before the first step on the families that take
no LoRA, for example `'SeedVR2' object has no attribute 'lora_paths'` on
`mlxgen upscale --image-path`: the preview writer read LoRA fields these families do not carry
(SeedVR2, FIBO, FIBO Edit). Upgrade to 0.40.4 or later, or drop the option.

## FLUX.3 Image Klein Download Is Refused

The official repositories `black-forest-labs/flux-3-image-klein` and
`black-forest-labs/flux-3-image-klein-base`, and the packages
`AbstractFramework/flux-3-image-klein-8bit`, `AbstractFramework/flux-3-image-klein-4bit` and
`AbstractFramework/flux-3-image-klein-bf16`, are gated, each on its own page: accepting the license
on one repository does not open another. When `mlxgen download` reports an authorization or
gated-repository error, open the page of the repository you asked for on Hugging Face with the
account you use on this Mac, accept the FLUX Kommunity License, sign in with `hf auth login` (or set
`HF_TOKEN`), and run the download again. Each official checkpoint is about 20 GB; the 8-bit package
is 9.9 GB.

## A FLUX.3 Name Is Treated As FLUX.2 Or FLUX.1

Before 0.41.0, MLX-Gen did not know FLUX.3: `mlxgen capabilities` read a FLUX.3 name as FLUX.2
(the name contains `klein`) and `mlxgen prepare` loaded it as FLUX.1. Check `mlxgen --help` for the
installed version and upgrade to 0.41.0 or later. From 0.41.0, `mlxgen capabilities --model
black-forest-labs/flux-3-image-klein` reports `"family": "flux3"`.

A name written with a dot, such as `black-forest-labs/FLUX.3-image-klein`, is not recognised as
FLUX.3: `mlxgen generate` sends it to the FLUX.2 command, which stops with
`Cannot infer base_model from black-forest-labs/FLUX.3-image-klein`. Use the repository id as
published (`black-forest-labs/flux-3-image-klein`) or an alias, or add
`--base-model flux3-image-klein`.

## `mlxgen prepare` Stops With "lacks LICENSE.md" On FLUX.3

A FLUX.3 Image Klein package must carry the FLUX Kommunity License of the model (`LICENSE.md`) and
the Apache-2.0 license of its text encoder (`text_encoder/LICENSE`). `mlxgen prepare` checks for
both before it downloads or loads any weight, and stops with a message such as
`'<folder>' lacks LICENSE.md and text_encoder/LICENSE, and a FLUX.3 Image Klein package must carry
...` when the source folder misses either. Run
`mlxgen download --model black-forest-labs/flux-3-image-klein` (or `-base`) to fetch them, or copy
them from the links the message gives into the same place in that folder, then prepare again.

## FLUX.3 Stops With "The weights at ... are the FLUX.3 Image Klein distilled checkpoint"

The distilled and base checkpoints share one architecture, and MLX-Gen checks which one the weights
are at load. The message names the alias to use: pass `--model` with that alias, or, for a local
folder, `--base-model flux3-image-klein` (distilled) or `--base-model flux3-image-klein-base`
(base).

## FLUX.3 Stops With "The FLUX.3 Image Klein ... weights at ... do not match the model"

MLX-Gen checks every tensor of the transformer, the text encoder and the autoencoder at load. A
snapshot or package with missing tensors (an interrupted download, a file removed by hand) or with
tensors the model does not have (another model's files in the folder) is refused, and the message
names the component and the first tensors concerned. Download the checkpoint again with
`mlxgen download`, or prepare the package again from the official repository.

## A FLUX.3 Edit Returns Almost The Same Picture

This happens when the edit has the seed and size of the FLUX.3 picture it edits: it starts from
the same noise. A photograph, or a picture from another model, is not affected. A local repaint
still applies; a change across the whole picture, or an object brought from a second reference,
barely shows. Run the edit with another `--seed` (or with none, which takes a new time-based
seed), and give each step of a chain of edits its own seed. See
[Editing With Reference Images](flux3.md#editing-with-reference-images).

## A Package Calls `mflux-generate-flux2*` Directly And Fails

If another package shells out to `mflux-generate-flux2` or `mflux-generate-flux2-edit`, treat that
as a legacy integration path. New integrations should call `mlxgen generate` instead.

For FLUX.2, this difference matters because MLX-Gen's public FLUX.2 contract is:

- use `mlxgen generate`;
- omit `--negative-prompt` entirely;
- use `--image` for image-conditioned edit/reference workflows;
- use `mlxgen capabilities --model <flux2-model>` when you need the route contract before running.

Example migration:

```sh
# Legacy compatibility entry point
mflux-generate-flux2-edit \
  --model AbstractFramework/flux.2-klein-9b-8bit \
  --image-paths input.png \
  --prompt "Add sunglasses"
```

```sh
# Supported public entry point
mlxgen generate \
  --model AbstractFramework/flux.2-klein-9b-8bit \
  --image input.png \
  --prompt "Add sunglasses" \
  --output edited.png
```

If the old integration also forwarded `--negative-prompt` to distilled FLUX.2 Klein weights, remove
it there: those weights have no guidance branch and the option is rejected before loading. Base
FLUX.2 Klein models accept it with `--guidance` above 1.0.

## ERNIE Images Look Cropped At Tiny Sizes

ERNIE Image Turbo is validated for practical generation at 384px and above. Very small outputs, such as 256x256, can crop or truncate subjects even when the pipeline is working.

Use 512x512 for small benchmark runs:

```sh
mlxgen generate \
  --model baidu/ERNIE-Image-Turbo \
  --prompt "A clean centered product photo of a white ceramic mug" \
  --width 512 \
  --height 512 \
  --steps 8 \
  --guidance 1 \
  --output image.png
```

## Output File Already Exists

Generation commands replace the requested output path by default. If `--output image.png` already exists, MLX-Gen writes the new image to `image.png`.

Use `--replace false` or `--no-replace` when you want to preserve an existing output file. In that mode, MLX-Gen writes the new image as `image_1.png`, then `image_2.png`, and keeps incrementing the suffix without overwriting the existing file.

## ERNIE Prompt Enhancer Files Are Missing

`--use-prompt-enhancer` requires ERNIE's `pe/` and `pe_tokenizer/` files. The default ERNIE download skips those files to keep ordinary generation setup smaller.

Run:

```sh
mlxgen download --model baidu/ERNIE-Image-Turbo --all-files
```

Then retry generation with `--use-prompt-enhancer`.

## ERNIE Rejects Multiple Image Inputs Or Edit Tasks

ERNIE Image Turbo supports text-to-image and single-image latent image-to-image. It
does not support edit/reference or multi-reference image-to-image.

Use one input image for ERNIE image-to-image:

```sh
mlxgen generate \
  --model baidu/ERNIE-Image-Turbo \
  --image input.png \
  --prompt "Turn the scene into a pencil sketch" \
  --width 512 \
  --height 512 \
  --steps 8 \
  --guidance 3 \
  --image-strength 0.25 \
  --output edited.png
```

If you pass `--task edit`, `--i2i-mode edit`, multiple `--images`, or `--image-strength` without an
image, MLX-Gen fails before loading the model and tells you which input shape and mode ERNIE
supports.

If ERNIE image-to-image changes the source too much, lower `--image-strength` or use Qwen Image
Edit for a true image-conditioned edit. If ERNIE barely applies the requested style, raise
`--image-strength` or increase `--steps` to 12-16.

## Image-To-Image Output Size Differs From `--width` And `--height`

This is expected with the default `--canvas-policy source-aspect`. For ordinary I2I, MLX-Gen treats
`--width` and `--height` as a size target and preserves the first input image's aspect ratio. Check
the generated metadata for `canvas_policy`, `requested_width`, `requested_height`,
`source_image_width`, `source_image_height`, and final `width`/`height`.

Use `--canvas-policy exact-resize` only when you intentionally want the exact requested canvas and
accept that the model may reshape or recompose the source. When the exact canvas has a different
aspect ratio than the source, add `--resize-mode crop` (center-crop) or `--resize-mode pad`
(letterbox) to map the source onto it without distortion; the default `resize` stretches to fill.

## Outpainted Area Continues The Border Texture Instead Of Adding New Content

The space `--outpaint-padding` added returns as a stretched continuation of the source border, or as
directional streaks, rather than as new subject matter.

What you are seeing is the conditioning canvas. `edge` fill builds it by stretching a strip of the
source border outward across the padded area, so it continues an existing texture rather than
inventing one. The depth that strip covers is the *edge-fill reach*; past it, the same strip is
stretched far enough to read as one-dimensional streaks. The remedy is to pick a canvas that suits
the padding depth, and `auto` makes that choice for you.

Check which canvas the run used. Every outpaint run prints its resolved canvas on stderr before
denoising:

```text
Outpaint: fill=edge, canvas 928x1536 from source 768x766, padding top=0 right=76 bottom=766 left=76.
```

A second line follows only when `--outpaint-fill auto` resolved the mode, and it names the reason,
the padding depth, and the edge-fill reach the depth was measured against. A run that named its fill
explicitly prints the first line alone. Add `--metadata` to keep the same values in the JSON sidecar
as `outpaint_fill`, `outpaint_fill_requested`, `outpaint_fill_reason`,
`outpaint_edge_fill_reach_px`, and `outpaint_edge_fill_overreach`. To read the route contract
without running a job:

```sh
mlxgen capabilities --model AbstractFramework/flux.2-klein-base-4b-8bit
```

The `flux2.outpaint` row reports `supports_outpaint_fill`, `outpaint_fill_modes`,
`outpaint_default_fill_mode`, `outpaint_preservation`, and `outpaint_recommended_lora`.

On FLUX.2 Klein routes — distilled 4B/9B and base 4B/9B alike — ask for a blank conditioning canvas
so the model generates instead of continuing a texture:

```sh
mlxgen generate \
  --model AbstractFramework/flux.2-klein-base-4b-8bit \
  --image photo.png \
  --outpaint-padding "0%,10%,100%,10%" \
  --outpaint-fill neutral \
  --prompt "Extend this photo downward: the same scene continues, same lighting, same background." \
  --steps 20 \
  --guidance 4 \
  --seed 1234 \
  --output extended.png
```

Two further routes to better deep-padding results:

- Load the recommended outpaint adapter. Download it first, because generation does not download
  LoRA files. `--outpaint-fill auto` then paints the pure-green canvas the adapter is trained on:

  ```sh
  mlxgen download --model fal/flux-2-klein-4B-outpaint-lora --all-files

  mlxgen generate \
    --model AbstractFramework/flux.2-klein-base-4b-8bit \
    --image input.png \
    --outpaint-padding "5%,80%,5%,60%" \
    --prompt "Fill the green spaces according to the image" \
    --steps 20 \
    --guidance 4 \
    --seed 8612 \
    --lora-paths fal/flux-2-klein-4B-outpaint-lora:flux-outpaint-lora.safetensors \
    --lora-scales 1.0 \
    --output outpaint.png
  ```

- Extend in two moderate passes instead of one large one. Each pass gives the model a nearby edge to
  work from and runs on a smaller canvas, and outpaint attention cost grows faster than canvas area.
  This is also the route on Qwen Image Edit, which always builds an edge-extended canvas and takes
  no fill option.

`--outpaint-padding` computes the output size from the source and the padding, so do not add
`--width`, `--height`, or `--canvas-policy` to any of these commands.

To confirm the result, rerun with the same seed and read the first stderr line: it should report the
fill you asked for, and the added area should contain new content rather than stretched border
texture. See [Reframe and Outpaint](reframe-outpaint.md#the-conditioning-canvas) for the full mode
table and padding guidance, and
[Expanding On Any Side](reframe-outpaint.md#expanding-on-any-side) for `auto` results across
single-side, single-axis, and four-side padding on three source aspect ratios.

## Wan Video Quality Looks Weak At Tiny Sizes

Wan2.2 supports TI2V-5B text-to-video, TI2V-5B first-frame image-to-video, T2V-A14B text-to-video, T2V-A14B prompt-guided video-to-video (plain or masked with `--video-mask-path`), and I2V-A14B image-to-video. Very small or very short runs are useful for quick command checks, but they are not quality settings.

Use the upstream TI2V-5B settings when validating that route at its intended native scale:

```sh
mlxgen generate \
  --model Wan-AI/Wan2.2-TI2V-5B-Diffusers \
  --prompt "A short cinematic video of a glowing orange glass sphere floating above teal water" \
  --width 1280 \
  --height 704 \
  --frames 121 \
  --steps 50 \
  --guidance 5 \
  --fps 24 \
  --output video.mp4
```

For practical five-second prompt iteration on an M5 Max, A14B has produced stronger results than
TI2V-5B in the recorded starship-takeoff profile at much smaller dimensions: `480x240` or
`240x480`, `101` frames, 20 fps, and `20-25` steps. That profile takes about 30 minutes at
`480x240` on the recorded machine. TI2V-5B at `832x480`, `101` frames, 20 fps, and 25 steps took
about 12 minutes but was visually weaker; TI2V-5B at `1280x704` took about 35 minutes and improved
without matching the A14B result. See [Wan Video](wan-video.md) for the comparison clips and exact
prompt.

Use lower dimensions, frame counts, or step counts only to validate routing and MP4 writing. For
image-to-video, pass exactly one input image; MLX-Gen infers I2V from the image input and selected
Wan model. Multi-image Wan interpolation is not enabled.

For Wan image-to-video prompts, describe concrete motion rather than only a style. Name the moving
body parts or object parts, keep continuity constraints in the positive prompt, and put common
failure modes such as `static still image`, `only camera movement`, `detached arm`, `malformed
hands`, `oversized foot`, `black frames`, and `sudden scene cut` in the negative prompt. See
[How Should I Prompt Wan Image-To-Video?](faq.md#how-should-i-prompt-wan-image-to-video) for
examples.

Wan defaults to the model's official negative prompt when the option is omitted. If a simple
abstract scene turns into noisy texture, retry with `--negative-prompt ""` to disable the default
negative prompt explicitly.

For T2V-A14B source/BF16 quality checks, use 1280x720 or 720x1280, 81 frames, 40 steps, `--guidance 4`, optional `--guidance-2 3`, and 16 fps. For mixed q8/BF16 packages, use the exact documented benchmark settings when comparing published measurements, and measure your target full-size profile before planning a long job. The separate I2V-A14B path requires a complete local `Wan-AI/Wan2.2-I2V-A14B-Diffusers` snapshot and one `--image` input.

Wan uses frame-count control rather than a separate duration flag. Duration is `frames / fps`; at 24 fps, 121 frames is about 5.04 seconds, and at 16 fps, 81 frames is about 5.06 seconds. Frame counts are normalized to `4n + 1`, and width/height are normalized to the selected Wan model's VAE/patch multiple. TI2V-5B requires 32-pixel width/height multiples; A14B requires 16-pixel multiples. For image-to-video, MLX-Gen also preserves the source image aspect ratio and resolves the final output canvas from the input image plus the requested size target. See [What Wan Video Resolutions Should I Use?](faq.md#what-wan-video-resolutions-should-i-use) for the full table.

If Wan generation or MP4 save validation fails, the CLI writes a failure manifest next to the intended output path, for example `video.failure.json` for `video.mp4`. The manifest includes the error, tensor-health report when available, seed, prompt, dimensions, frames, steps, guidance, fps, output path, and memory-related runtime flags.

## A Wan Result Does Not Match One Made With 0.40.1

For a given prompt and seed, Wan output from 0.40.2 differs slightly from 0.40.1's: the prompt is
encoded in float32, where 0.40.1 encoded it in bfloat16, so the scene and composition match and
details differ. This is expected and does not depend on any option. To reproduce a 0.40.1 clip
exactly, install that version (`python -m pip install "mlx-gen==0.40.1"`) and rerun the
recorded prompt, seed and settings. For new work, keep 0.40.2 or later. Prompt embeddings cached by
0.40.1 are not reused, so the first run of each prompt encodes it again, in seconds. See
[Wan prompt encoding](wan-text-encoder.md#compatibility-with-0401-results).

## Bernini Rejects Quantization Or Produces Weak Reference Fidelity

Bernini-R 1.3B is currently BF16-only. Omit `--quantize`. Generic Wan q4 was tested and produced
invalid overexposed latent-like output; nominal q8 quantized zero Bernini transformer linear
layers while labeling the run q8. Current MLX-Gen releases reject both instead of silently
returning a broken or misleading result.

The BF16 route itself is experimental and not yet promoted. Seven official public 1.3B example rows
plus `ads2v` at mid profile are qualitatively accepted with committed proof in
`docs/assets/validation/bernini-r-1.3b-2026-08-11/`. The historical schema-v3 bundle from 2026-08-04
still fails visual quality at the bounded 17-frame profile. Weak motion, missed references,
four-frame cadence jumps, or corruption from roughly frame 13 are known blockers on that historical
profile, not settings that the current docs claim to solve. Preserve the MP4 and metadata and
compare them with the committed parity bundle before assuming a successful exit means a successful
edit.

For a memory-constrained host, keep `--low-ram` enabled. The bounded model-backed proof peaked at
9.45 GB whole-process physical footprint on the 128 GB validation host, which predicts a useful
margin on an 18 GB Mac but is not a direct 18 GB-host proof. That does not mean 18 GB of fresh disk
is sufficient: the pinned BF16 package is about 15.60 GiB and requires 2 GiB headroom, for
17.60 GiB free, and the FP32 source alias `bernini-r-1.3b` needs 28.94 GiB free. Run:

```sh
mlxgen download --model bernini-r-1.3b-bf16
```

Then generate with the same alias, `--model bernini-r-1.3b-bf16`.

If R2V is coherent but misses requested accessories, check these before treating it as a runtime
bug:

- name references in their exact CLI order (`image0`, `image1`, ...);
- keep the prompt within the 512-token warning boundary;
- use the official 40-step quality budget and 848px default condition cap;
- use focused source images; a low-resolution 20-step proof can establish routing without
  retaining every reference detail;
- do not compare MLX and PyTorch integer seeds as pixel parity—export exact initial tensors for
  numerical comparison.

For RV2V/V2V, Bernini requires source-aspect, resize-only video conditioning. It intentionally
rejects crop, pad, exact-resize, `--video-strength`, masks, LoRA, and non-UniPC solvers. See
[Bernini-R 1.3B](bernini.md) and its [validation bundle](assets/validation/bernini-r-1.3b-2026-08-11/README.md).

## MiniMax-H3 Stops At Load With "Needs About N GiB Of Resident Weights"

A MiniMax-H3 run holds the transformer without its AdaLN projections in memory: 20 GiB at 8-bit and
37.5 GiB at 16-bit, plus the Turbo adapter and the VAEs. When that part alone is more than 85% of
the machine's memory the runtime stops before reading it and names the remedies, instead of
letting the OS kill the process partway through. In order of preference:

- pass `--stream-blocks --low-ram`, which reads each transformer block from disk at every step and
  holds one block at a time;
- load a smaller package: `AbstractFramework/minimax-h3-8bit` instead of the 16-bit weights, or
  `AbstractFramework/minimax-h3-4bit`;
- on the source snapshot, pass `--quantize 8` or `--quantize 4`.

The check compares against your own hardware, and the capability row publishes `measured_runs` and
`unquantized_weights_bytes` so an application can make the same decision in advance.

## MiniMax-H3 Runs Out Of Memory Or Disk

Disk: the 16-bit package is 115 GiB, the 8-bit package 64.3 GiB and the mixed 4-bit one 44.9 GiB;
the source snapshot is 134 GiB of weight files. If `mlxgen download` stops early, check free disk
space and rerun it (downloads resume).

Memory: on a `960x544`, 124-frame clip the 8-bit package peaks at a 37.0 GiB process footprint with
default settings, 26.3 GiB with `--low-ram` and 11.1 GiB with `--stream-blocks --low-ram`. The
16-bit weights peak at 54.4 GiB, 44.0 GiB and 11.7 GiB in the same three modes, and the mixed 4-bit
package at 32.5 GiB and 21.9 GiB with `--low-ram`. At `1344x768` the default mode peaks at 38.3 GiB
(8-bit) and 55.7 GiB (16-bit). When a run does not fit:

- add `--low-ram` (a 1 GB MLX cache, and the transformer freed before the decode), then
  `--stream-blocks --low-ram` (each transformer block read from disk at every step). The clip is
  the same file in every mode; `--stream-blocks` adds about 3% to a step on average and
  `--low-ram` roughly 5 to 13%, and together they add both;
- pick the mode by machine size from [Memory By Machine](minimax-h3.md#memory-by-machine): the
  8-bit package completes a `960x544` clip within 48 GB by default, within 36 GB with `--low-ram`
  and within 24 GB with `--stream-blocks --low-ram` (tested on a 128 GB Mac with the rest of its
  memory locked); the 16-bit weights within 96 GB, 64 GB and 32 GB;
- close other memory-heavy applications: their memory counts;
- prefer `minimax-h3-turbo-544p` over the 768p entries while iterating; the 768p canvas costs about
  5.5 to 6 minutes per step.

The MLX free-buffer cache is capped at the process default (an eighth of the machine's memory, up
to 8 GiB); `--mlx-cache-limit-gb`
lowers or lifts that cap, and what it allows adds to the footprint.

If stderr says "the transformer blocks are not streamed from disk", `--stream-blocks` did not
apply and the transformer stayed in memory. The message names the reason: a source snapshot loaded
with `--quantize` (stream from a prepared package, or load the snapshot without `--quantize`), or
an adapter that trains the per-block AdaLN projections.

## MiniMax-H3 Stops With "Changed On Disk After The Model Was Loaded"

Streamed transformer blocks, the AdaLN projections and the VAEs are read from the weight files
after the model is loaded. When one of those files is replaced while the model is loaded, the
weights not read yet would come from the new file, so MLX-Gen checks the files before it reads
streamed transformer blocks, the AdaLN projections and the VAEs, and stops with an error when one
changed. The conditioner is read in full at each encode and is not part of that check. Load the model again; do not rewrite or re-download a
package while a process is generating from it.

If loading a package stops with "splits `<d>` ... into several tokens", its tokenizer does not carry
the model's dialogue markers. Prepare the package again; the message names the command.

A repository id such as `AbstractFramework/minimax-h3-8bit` resolves to a complete
`./models/minimax-h3-8bit` or `~/models/minimax-h3-8bit` folder before the Hugging Face cache.
`mlxgen generate` prints `Loaded weights from <folder>`; rename or remove a local folder of that
name when you mean the downloaded package.

## `generate --path` Fails

`--path` belongs to `mlxgen prepare`, where it names the local MLX-Gen package to create. It is not a generation option. `mlxgen generate --path ...` stops with `--path prepares a local model folder and is not a generation option.` and prints the equivalent `mlxgen prepare` command.

To create a quantized MLX-Gen package:

```sh
mlxgen prepare --model black-forest-labs/FLUX.2-klein-4B --path models/flux.2-klein-4b-4bit --quantize 4
```

To choose the generated image or video path, use `--output` with `mlxgen generate`.

## LoRA Is Missing

LoRA support is route-specific. A requested LoRA is required: MLX-Gen fails the run rather than
continuing without it. Download the LoRA repository or use a local `.safetensors` file path.

```sh
mlxgen download --model RiverZ/normal-lora --all-files
```

If a repository contains several `.safetensors` files, specify the file, as in this validated
FLUX.2 Klein 9B edit:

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

`--lora-scales` must have exactly one value per adapter, and it cannot be used without
`--lora-paths`.

## LoRA Is Not Compatible With The Model

LoRA adapters are trained for a specific base model. If MLX-Gen can read cached model-card
metadata, it rejects known incompatible combinations before loading model weights. It also checks
LoRA matrix shapes while applying the adapter.

For example, `lovis93/Flux-2-Multi-Angles-LoRA-v2` targets `black-forest-labs/FLUX.2-dev`.
Current FLUX.2 support in MLX-Gen is FLUX.2 Klein 4B/9B, so that adapter is not accepted for
`flux2-klein-*` or `AbstractFramework/flux.2-klein-*` models. Use an adapter trained for the exact
model family, or wait for first-class FLUX.2-dev support.

## MiniMax-H3 Adapter Is Refused Or Matches No Keys

MiniMax-H3 loads adapters over the diffusers module names (`transformer_blocks.N.attn.to_q`) and
over the original checkpoint's names (`blocks.N.attn.qkv_proj`, with or without a
`diffusion_model.` prefix, PEFT or kohya naming, musubi-tuner's flattened `lora_unet_` keys). Two
messages remain:

- "did not match any known adapter keys": the file is not a MiniMax-H3 transformer adapter (for
  example one trained for another model, or a text-encoder adapter). Check its model card.
- "keeps the raw checkpoint's per-head interleaved fused QKV": a DiffSynth-Studio export. Its fused
  QKV rows are ordered differently from every other producer's, and MLX-Gen refuses it rather than
  apply the rows in the wrong order. Re-export the adapter with ai-toolkit, musubi-tuner or diffusers
  module names.

On a Turbo entry, `--lora-paths` replaces the automatic Turbo adapter. A character or style adapter
passed alone therefore runs the 50-step base schedule under an 8-step configuration and produces a
noisy clip; pass the Turbo file with it (see [MiniMax-H3: Adapters](minimax-h3.md#adapters)).

## FLUX.3 Image Klein Adapter Is Refused

FLUX.3 checks each adapter file strictly and ends the command with exit status 1 and a message that
starts `LoRA file <path>`. The file changes nothing. The messages and their fixes:

- "key(s) match no layer of this model", followed by the two layouts read: the file is not a
  FLUX.3 transformer adapter in either layout (for example one for another model or for the text
  encoder). Check its model card.
- "it is a few-step adapter with its own output heads and schedule": not a plain LoRA, and not
  loadable with `--lora-paths`. Use the distilled checkpoint for few-step generation.
- "it is a distillation extract": the file holds the difference between the distilled and base
  weights. Run the distilled model `flux3-image-klein` instead.
- "LoKr / DoRA adapters are not supported", or a PEFT file that "sets a different alpha for some
  layers", "sets a different rank for some layers", "uses rank-stabilized scaling (rsLoRA)" or "is
  a DoRA adapter": these forms are not read. Use a plain LoRA export of the adapter.
- "the flat kohya layout is not supported for FLUX.3": re-export with dotted names (Diffusers /
  PEFT or Black Forest Labs / ComfyUI).
- "it adapts the target-time embedder of the distilled model": the file was trained on the
  distilled checkpoint; run it on `flux3-image-klein`.
- "mlxgen prepare --lora-paths/--lora-scales is gated": adapters are applied at run time; prepare
  the package without them and pass them to `mlxgen generate`.

See [FLUX.3 Image Klein: Adapters](flux3.md#adapters-lora).

## hf_transfer Error

`HF_HUB_ENABLE_HF_TRANSFER=1` is optional. It can make explicit Hugging Face downloads faster, but it is not required to authorize downloads.

If you enable it and the `hf_transfer` package is unavailable, install MLX-Gen with the extra package available to the environment:

```sh
uv tool install --upgrade mlx-gen --with hf_transfer
```
