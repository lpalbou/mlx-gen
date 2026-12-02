# FLUX.3 Image Klein Quantization

FLUX.3 Image Klein runs an 11.1 GB transformer and a 7.2 GB text encoder (the 32 layers the model
reads) at bfloat16. This page explains what the three published packages of the distilled
checkpoint store, where MLX-Gen decides the width of each layer, how much memory each package
needs, how far each width moves the output from the bfloat16 weights, and which tests stand behind
every figure. For commands, prompting,
editing and adapters see [FLUX.3 Image Klein](flux3.md); for the quantization policy of every model
family see [Quantization](quantization.md); for the license files a package carries see
[Hugging Face Publishing](huggingface-publishing.md#license-and-access-wording); for how the 8-bit
package compares with other image models see
[FLUX.3 Image Klein Comparison](flux3-comparison.md).

Every measurement on this page uses the distilled checkpoint (`black-forest-labs/flux-3-image-klein`)
on an Apple M5 Max with 128 GB of unified memory and MLX 0.32.5, at 16 steps. Sizes are in GB
(10^9 bytes).

## Summary

| Package | `-q` | Transformer | Text encoder | Autoencoder | Weight files | Peak, `1024x1024` | With `--low-ram` |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| `AbstractFramework/flux-3-image-klein-bf16` | none | bfloat16 | bfloat16 | bfloat16 | 18.5 GB | 32.6 GB | 12.6 GB |
| `AbstractFramework/flux-3-image-klein-8bit` | 8 | 8 bits | 8 bits | bfloat16 | 9.9 GB | 23.7 GB | 8.1 GB |
| `AbstractFramework/flux-3-image-klein-4bit` | 4 | 6 bits | 4 bits | bfloat16 | 6.7 GB | 21.7 GB | 8.0 GB |

- **Same pixels as the official repository.** Each package gives the image of the official
  repository at the same width (`-q` at load for the two quantized packages): identical pixels for
  all three.
- **`--low-ram`.** A text-to-image run with `--low-ram` gives the image of the default mode
  (identical pixels on the 8-bit and the 4-bit package). An edit with `--low-ram` encodes its
  reference in tiles, so its image can differ slightly from the default mode: one edit of a
  `1024x1024` reference, run with an adapter on the 8-bit package, differs by a mean absolute
  difference of 2.2 of 255 (largest 69).
- **Same-seed images.** For the same prompt and seed, the 4-bit package's image differs from the
  bfloat16 image: median PSNR 18.8 dB over 8 text-to-image images (lowest 16.6 dB), against 31.9 dB
  for the 8-bit package. With a 4-bit text encoder the same seed can give another composition; for
  scale, two different seeds of the bfloat16 model on one prompt are 11.1 to 13.0 dB apart. Fine
  detail stays at 0.92 to 1.05 times the bfloat16 image's. See
  [Same-Seed Images](#same-seed-images).
- **Blind rating.** Two independent judges, both vision-language models, rated 16 text-to-image
  images per row blind. The 4-bit package's widths score level with the 8-bit package's (0.920 and
  0.936 against 0.920 and 0.940); of the 16 pairs with the same prompt and seed, 14 score the same,
  1 higher and 1 lower. The rated 8-bit images come from an 8-bit package with the autoencoder's
  attention projections also at 8 bits, and the 4-bit ones from quantization at load with those
  projections quantized as well; the published packages keep them at bfloat16, and their own
  images of the same prompts and seeds are 44.99 dB or more from the rated ones. See
  [Blind Rating](#blind-rating).
- **Which package.** The 8-bit package is the recommended one: its weights are closer to the
  bfloat16 weights than those of the 4-bit package (velocity error of the transformer 0.0186
  against 0.0421, of the text encoder 0.0091 against 0.0241; see
  [Velocity Error](#velocity-error)). Whole edited images are not compared.

## What Each Package Stores

`mlxgen prepare` writes each package from the official repository:

```mermaid
flowchart LR
    src["black-forest-labs/flux-3-image-klein"]
    subgraph pbf16["flux-3-image-klein-bf16"]
        bt["Transformer<br/>bfloat16, 11.10 GB"]
        be["Text encoder, 32 layers<br/>bfloat16, 7.24 GB"]
        ba["Autoencoder<br/>bfloat16, 0.17 GB"]
    end
    subgraph p8["flux-3-image-klein-8bit"]
        et["Transformer<br/>8 bits, 5.90 GB"]
        ee["Text encoder, 32 layers<br/>8 bits, 3.85 GB"]
        ea["Autoencoder<br/>bfloat16, 0.17 GB"]
    end
    subgraph p4["flux-3-image-klein-4bit"]
        ft["Transformer<br/>6 bits, 4.51 GB"]
        fe["Text encoder, 32 layers<br/>4 bits, 2.04 GB"]
        fa["Autoencoder<br/>bfloat16, 0.17 GB"]
    end
    src -- "prepare" --> pbf16
    src -- "prepare -q 8" --> p8
    src -- "prepare -q 4" --> p4
```

Size of each component at each width:

| Component | Quantized layers | bfloat16 | 8 bits | 6 bits | 4 bits |
| --- | --- | ---: | ---: | ---: | ---: |
| Transformer | all linear layers | 11.10 GB | 5.90 GB | 4.51 GB | 3.12 GB |
| Text encoder | the linear layers of its 32 layers and the token embedding | 7.24 GB | 3.85 GB | 2.94 GB | 2.04 GB |
| Autoencoder | none | 0.17 GB | | | |

- The text encoder is the language tower of Qwen3-VL-4B. The model reads the hidden states of its
  first 32 layers, so a package stores those 32 layers and leaves out the last four.
- The autoencoder is not quantized: its eight attention projections would save 2 to 3 MB and move a
  decode to about 45 dB from the unquantized one (45.5 dB at 8 bits, 44.9 dB at 4 bits, the lowest
  PSNR of five decodes of recorded latents). It is released in float32 and stored in bfloat16, the precision it
  runs at.
- The bfloat16 package holds the released transformer and text encoder values, with the text
  encoder cut to the 32 layers the model reads.
- Every package also holds the tokenizer files, a model card, `NOTICE.md`, `LICENSE.md` (the FLUX
  Kommunity License) and `text_encoder/LICENSE` (Apache-2.0).

## Where A Width Is Decided

Every quantizable layer of the model belongs to exactly one family, and `-q` sets a width for each
family:

```mermaid
flowchart TD
    official["Official repository<br/>transformer and text encoder bfloat16, autoencoder float32"]
    bf16["bfloat16 package<br/>the three components at bfloat16"]
    package["8-bit or 4-bit package<br/>its shards record the package width"]
    asked{"-q N given?"}
    asis["No quantization<br/>the three components at bfloat16"]
    families["Every quantizable layer belongs to one family<br/>13 in the transformer, 3 in the text encoder, 1 in the autoencoder"]
    uniform["N = 3, 5, 6 or 8<br/>transformer and text-encoder families at N"]
    recipe["N = 4<br/>transformer families at 6, text-encoder families at 4"]
    kept["Autoencoder family<br/>bfloat16 at every N"]
    memory["Model in memory"]
    stored["Each layer at the width its stored tensors hold<br/>read from their shapes; a layer stored without scales stays bfloat16"]
    ignored["A different -q is ignored with a warning"]
    official --> asked
    bf16 --> asked
    asked -- "no" --> asis --> memory
    asked -- "yes" --> families
    families --> uniform --> memory
    families --> recipe --> memory
    families --> kept --> memory
    memory -- "mlxgen prepare -q N writes shards, card, NOTICE.md" --> package
    memory -- "mlxgen prepare without -q" --> bf16
    package --> stored --> memory
    package -. "run with -q" .-> ignored
```

- `-q 3`, `-q 5`, `-q 6` and `-q 8` put every transformer and text-encoder family at that width.
- `-q 4` puts the transformer families at 6 bits and the text-encoder families at 4 bits.
- The autoencoder family stays at bfloat16 at every width.
- An 8-bit or 4-bit package loads each layer at the width its own tensors hold, read from their
  shapes, so it runs without `-q`. A `-q` that differs from the package's width is ignored with a
  warning, for example `Model is pre-quantized at 8-bit. Ignoring -q 4 flag.` A tensor whose shape
  fits no width is refused with its name.
- The bfloat16 package stores no quantization: with `-q` it is quantized at load as the official
  repository is.

The families:

| Component | Family | Layers |
| --- | --- | --- |
| Transformer | `single_attn_qk` | query and key projections of the 28 single-stream blocks |
| Transformer | `single_attn_v` | value projections of the single-stream blocks |
| Transformer | `single_attn_out` | attention output projections of the single-stream blocks |
| Transformer | `single_ff_in` | feed-forward input layers of the single-stream blocks |
| Transformer | `single_ff_out` | feed-forward output layers of the single-stream blocks |
| Transformer | `image_blocks` | the five blocks of the image being generated |
| Transformer | `image_cond_blocks` | the five blocks of the reference images |
| Transformer | `txt_blocks` | the five blocks of the text |
| Transformer | `context_embedder` | the text input projection |
| Transformer | `modulations` | the modulation projections of the blocks |
| Transformer | `output` | the modulation projection of the output norm, and the output layer |
| Transformer | `timestep_embedders` | the timestep embedders |
| Transformer | `x_embedders` | the input projections of the image and of the references |
| Text encoder | `te_embed` | the token embedding |
| Text encoder | `te_attn` | the attention projections of the 32 layers |
| Text encoder | `te_mlp` | the feed-forward projections of the 32 layers |
| Autoencoder | `vae` | the eight attention projections of the encoder and decoder |

## Usage

Each package repository is gated on its own page: accept the FLUX Kommunity License there with your
Hugging Face account and sign in on the Mac (`hf auth login`, or `HF_TOKEN`) before the download.
Write the scene caption into `caption.txt` (see [Prompting](flux3.md#prompting)).

```sh
# The 8-bit package.
mlxgen download --model AbstractFramework/flux-3-image-klein-8bit
mlxgen generate --model AbstractFramework/flux-3-image-klein-8bit --prompt-file caption.txt \
  --seed 7 --steps 16 --width 1024 --height 1024 --output lighthouse.png

# The 4-bit package with less memory.
mlxgen generate --model AbstractFramework/flux-3-image-klein-4bit --low-ram --prompt-file caption.txt \
  --seed 7 --steps 16 --width 1024 --height 1024 --output lighthouse.png

# An edit with one reference.
mlxgen generate --model AbstractFramework/flux-3-image-klein-8bit --image reference.png \
  --prompt-file edit_caption.txt --seed 11 --steps 16 --output edit.png

# The official repository, quantized at load: the widths of the 4-bit package.
mlxgen generate --model black-forest-labs/flux-3-image-klein -q 4 --prompt-file caption.txt --seed 7 --output lighthouse.png

# Prepare a package yourself, each into an empty folder.
mlxgen prepare --model black-forest-labs/flux-3-image-klein --path ./flux-3-image-klein-bf16
mlxgen prepare --model black-forest-labs/flux-3-image-klein -q 4 --path ./flux-3-image-klein-4bit

# The routes of a package, without loading weights.
mlxgen capabilities --model AbstractFramework/flux-3-image-klein-4bit
```

The three package ids resolve to the distilled checkpoint. From Python:

```python
from pathlib import Path

from mflux.models.common.config import ModelConfig
from mflux.models.flux3.variants import Flux3Klein

model = Flux3Klein(model_config=ModelConfig.from_name("AbstractFramework/flux-3-image-klein-4bit"))
image = model.generate_image(seed=7, prompt=Path("caption.txt").read_text(), width=1024, height=1024)
image.save("lighthouse.png")
```

## Memory And Speed

| Package | Mode | Size | Peak (median of 3) | Lowest to highest | Wall time |
| --- | --- | --- | ---: | --- | ---: |
| bfloat16 | default | `1024x1024` | 32.6 GB | 31.69 to 32.61 GB | 44 s |
| bfloat16 | `--low-ram` | `1024x1024` | 12.6 GB | 12.58 to 12.63 GB | 44 s |
| 8-bit | default | `1024x1024` | 23.7 GB | 23.68 to 23.71 GB | 43 s |
| 8-bit | `--low-ram` | `1024x1024` | 8.1 GB | 8.09 to 8.09 GB | 44 s |
| 4-bit | default | `1024x1024` | 21.7 GB | 21.75 to 21.75 GB | 45 s |
| 4-bit | `--low-ram` | `1024x1024` | 8.0 GB | 6.89 to 7.96 GB | 44 s |
| bfloat16 | default, edit of one `1024x768` reference | `1024x768` | 32.2 GB | 31.42 to 32.36 GB | 68 s |
| 8-bit | default, edit of one `1024x768` reference | `1024x768` | 23.1 GB | 22.75 to 23.53 GB | 66 s |
| 4-bit | default, edit of one `1024x768` reference | `1024x768` | 20.4 GB | 19.74 to 20.36 GB | 69 s |

Peak memory is the peak physical footprint of the whole `mlxgen generate` process, model load
included, as `/usr/bin/time -l` reports it; each cell is the median of three runs, one process per
run, and wall time is that of the whole process. `--low-ram` releases the text encoder before
denoising and the transformer before decoding. The same request repeated differs by up to
1.1 GB, so a difference between two rows smaller than that does not separate them. The runs were
made back to back, at 2.2 to 2.8 s per denoising step at `1024x1024` and about 4 s for the edits.
Speed varied between series of runs: the official repository in bfloat16 took 40 s in such a series
and 23 s in another, in which no package was timed. For that, for the official repository at
bfloat16 and for the base checkpoint, see
[FLUX.3 Image Klein: Memory And Speed](flux3.md#memory-and-speed).

## Quality By Width

Quantization changes the weights, so it can change the image. Two measurements compare each width
with the bfloat16 weights.

**Velocity error.** The bfloat16 model runs five scenes: three text-to-image scenes (a still life
of three objects on a kitchen table, a bakery storefront with two painted signs, and a portrait of
a beekeeper in an orchard), an edit with one reference and an edit with two references. Its
transformer inputs are recorded at steps 1, 6, 12 and 16, 20 inputs in all. Each width then
predicts the velocity on those same inputs, and the result is compared with the bfloat16 prediction
as a relative RMS error. The unit of comparison is the error of the bfloat16 model itself when its
prompt embedding is changed by 0.1%: 0.0082. It shows how much the prediction moves for a change far
smaller than any quantization.

**Whole images.** Images of the same prompt and seed are compared with the bfloat16 image, and rated
blind.

### Velocity Error

Transformer width, with the text encoder at bfloat16:

| Transformer | Size | Mean velocity error | In units of the 0.1% change |
| --- | ---: | ---: | ---: |
| bfloat16 | 11.10 GB | reference | |
| 8 bits | 5.90 GB | 0.0186 | 2.3 |
| 6 bits | 4.51 GB | 0.0421 | 5.1 |
| 5 bits | 3.81 GB | 0.0800 | 9.8 |
| 4 bits | 3.12 GB | 0.1578 | 19.3 |

By scene:

| Transformer | Still life | Storefront | Portrait | Edit, one reference | Edit, two references |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 bits | 0.0180 | 0.0230 | 0.0190 | 0.0164 | 0.0163 |
| 6 bits | 0.0432 | 0.0447 | 0.0452 | 0.0388 | 0.0386 |
| 4 bits | 0.1663 | 0.1618 | 0.1709 | 0.1449 | 0.1452 |

Text-encoder width, with the transformer at bfloat16:

| Text encoder | Size | Mean velocity error it causes | Text-to-image scenes | Edit scenes |
| --- | ---: | ---: | --- | --- |
| bfloat16 | 7.24 GB | 0.0000 | | |
| 8 bits | 3.85 GB | 0.0091 | 0.0097 to 0.0104 | 0.0077 to 0.0081 |
| 6 bits | 2.94 GB | 0.0133 | 0.0135 to 0.0215 | 0.0077 to 0.0079 |
| 4 bits | 2.04 GB | 0.0241 | 0.0299 to 0.0365 | 0.0098 to 0.0107 |

The mean is over the five scenes; the two right-hand columns give the lowest and highest scene of
each kind.

### The 4-Bit Package Against 4/8 Mixes

A 4/8 mix keeps some families at 8 bits and puts the others at 4. Transformer velocity error of the
uniform widths and of such mixes, with the text encoder at bfloat16:

| Transformer | Size | Mean velocity error |
| --- | ---: | ---: |
| 8 bits | 5.90 GB | 0.0186 |
| 6 bits (the 4-bit package's transformer) | 4.51 GB | 0.0421 |
| 5 bits | 3.81 GB | 0.0800 |
| 4 bits | 3.12 GB | 0.1578 |
| 4 bits, the first and last 2 single-stream blocks at 8 | 3.37 GB | 0.1467 |
| 4 bits, the first and last 4 single-stream blocks at 8 | 3.61 GB | 0.1320 |
| 8 bits, `single_attn_qk` at 4 | 5.63 GB | 0.0330 |
| 8 bits, `single_attn_v` at 4 | 5.76 GB | 0.0454 |
| 8 bits, `single_attn_out` at 4 | 5.76 GB | 0.0373 |
| 8 bits, `single_ff_in` at 4 | 5.10 GB | 0.0860 |
| 8 bits, `single_ff_out` at 4 | 5.50 GB | 0.0516 |
| 8 bits, `image_blocks` at 4 | 5.59 GB | 0.0336 |
| 8 bits, `image_cond_blocks` at 4 | 5.59 GB | 0.0199 |
| 8 bits, `txt_blocks` at 4 | 5.59 GB | 0.0234 |
| 8 bits, `context_embedder` at 4 | 5.86 GB | 0.0199 |
| 8 bits, `modulations` at 4 | 5.81 GB | 0.0401 |
| 8 bits, `output` at 4 | 5.89 GB | 0.0725 |
| 8 bits, `timestep_embedders` at 4 | 5.89 GB | 0.0332 |
| 8 bits, `x_embedders` at 4 | 5.90 GB | 0.0629 |
| 8 bits, `single_ff_out`, `image_cond_blocks`, `txt_blocks`, `single_attn_qk` and `single_attn_out` at 4 | 4.49 GB | 0.0699 |

- 6 bits cost 0.042 where 4 bits cost 0.158, for 1.39 GB more.
- Keeping the first and last two or four single-stream blocks at 8 bits recovers little: 0.147 and
  0.132.
- Five families each cost more at 4 bits alone than the whole transformer costs at 6 bits: value
  projection 0.045, feed-forward output 0.052, input projections 0.063, output layer 0.073,
  feed-forward input 0.086.
- Errors of separate parts add in quadrature: the square of the 8-bit error plus what each
  one-family row adds to that square predicts 0.1577 for 4 bits throughout, and 0.1578 is
  measured.
- The 4/8 mix of the last row has the size of the 6-bit transformer (4.49 GB against 4.51 GB) and
  measures 0.0699, against 0.0421 at 6 bits.

### Same-Seed Images

Two prompts (the bakery storefront with two painted signs, and the beekeeper portrait) at four seeds
each, `1024x1024`, against the bfloat16 image of the same prompt and seed. PSNR is on 8-bit RGB;
fine detail is the variance of the Laplacian as a multiple of the bfloat16 image's.

| Weights | Weight size | Images | PSNR median | Lowest | Fine detail |
| --- | ---: | ---: | ---: | ---: | --- |
| 8-bit transformer, 8-bit text encoder (the 8-bit package's widths) | 9.9 GB | 8 | 31.9 dB | 21.3 dB | 0.96 to 1.04 |
| 8-bit transformer, 4-bit text encoder (a 4/8 mix) | 8.1 GB | 8 | 18.9 dB | 16.4 dB | 0.96 to 1.04 |
| 6-bit transformer, 4-bit text encoder (the 4-bit package's widths) | 6.7 GB | 8 | 18.8 dB | 16.6 dB | 0.92 to 1.05 |
| 4 bits throughout | 5.3 GB | 8 | 17.1 dB | 12.8 dB | 0.90 to 1.33 |

The images of this table were decoded with the autoencoder's attention projections quantized as
well: at 8 bits in the first two rows, at 6 bits in the third and at 4 bits in the last. Against
the bfloat16 decode, the lowest PSNR of five decodes of recorded latents is 45.5 dB with those
projections at 8 bits and 44.9 dB at 4 bits; a decode at 6 bits is not measured. The packages keep
the autoencoder at bfloat16. Their own images, on the same two prompts and four seeds: the 8-bit
package at a median of 31.9 dB (lowest 21.3 dB), fine detail 0.96 to 1.04; the 4-bit package at a
median of 18.8 dB (lowest 16.6 dB), fine detail 0.92 to 1.05.

- PSNR measures how far two images of one seed diverge, not which is better.
- With a 4-bit text encoder the same seed can give another composition: those rows are at a median of
  18.9 and 18.8 dB from the bfloat16 image, and the 4-bit package's own images at 18.8 dB, where
  two different seeds of the bfloat16 model on one prompt are 11.1 to 13.0 dB apart (12 pairs,
  median 12.1 dB).
- With the text encoder at 4 bits, a 6-bit transformer is as far from the bfloat16 image as an
  8-bit one (18.8 against 18.9 dB) in a package 1.39 GB smaller, and 4 bits throughout is further
  (17.1 dB, lowest 12.8 dB).

### Blind Rating

Two independent judges, both vision-language models, rate the images. Each judge rates its own
shuffled copy of the set, under random codes. The prompts are the storefront and the portrait at
four seeds, and a chalkboard menu with a title and three priced lines, a row of five traffic cones,
a pocket-watch dial and a dragonfly on a reed at two seeds: 16 text-to-image images per row. The
score is the mean of the elements the prompt requires and the accuracy of its text, from 0 to 1;
artefacts are the sum of four scales from 0 to 2 (anatomy, geometry, texture, seams or banding),
lower is better.

The rated 8-bit images come from an 8-bit package with the autoencoder's attention projections
also at 8 bits; the other two rows were quantized at load, with the autoencoder's attention
projections quantized as well. The published packages keep those projections at bfloat16.

| Weights | Images | Score, judge A | Score, judge B | Artefacts A | Artefacts B |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8-bit transformer, 8-bit text encoder (the 8-bit package's widths) | 16 | 0.920 | 0.940 | 0.44 | 0.50 |
| 6-bit transformer, 4-bit text encoder (the 4-bit package's widths) | 16 | 0.920 | 0.936 | 0.38 | 0.56 |
| 4 bits throughout | 16 | 0.911 | 0.921 | 0.69 | 0.69 |

The bfloat16 weights are rated on the storefront and the portrait only. On those 8 images:

| Weights | Images | Score, judge A | Score, judge B |
| --- | ---: | ---: | ---: |
| bfloat16 | 8 | 0.965 | 0.964 |
| 8-bit transformer, 8-bit text encoder | 8 | 0.965 | 0.964 |

- The 4-bit package's widths score level with the 8-bit package's (0.920 and 0.936 against 0.920
  and 0.940). Of the 16 pairs with the same prompt and seed, compared by the mean of the two
  judges' scores, 14 score the same, 1 higher and 1 lower.
- 4 bits throughout scores 0.911 and 0.921; of its 16 pairs with the 8-bit row, 12 score the same
  and 4 lower.
- On the 8 images of the storefront and the portrait, the 8-bit row scores what the bfloat16
  weights score.
- Every requested text string is read back exactly by OCR in every row (macOS Vision, language
  correction off, on the image or on a copy enlarged twice: the two sign strings at four seeds, and
  the menu's title and three priced lines at two seeds). The same holds for the images of the 8-bit
  and the 4-bit package.
- The two judges give the same score to 92% of the required elements; their image scores correlate
  at 0.91.

### Editing

On the two edit scenes the transformer's velocity error is 0.039 at 6 bits against 0.016 at 8 bits.
A quantized text encoder causes 0.0077 to 0.0081 on these scenes at 8 and 6 bits, and 0.0098 to
0.0107 at 4 bits.

Six edits (three edit captions on two source images, two seeds each, `768x512`) are measured
against their source image, outside the rectangle the caption changes and a 16-pixel band around
it. The mean absolute difference from the source there is 4.48 of 255 with the 8-bit package, 4.71
with the 4-bit package's widths and 5.96 with 4 bits throughout (per edit: 3.5 to 5.9, 3.5 to 6.5
and 4.9 to 7.3). The last two rows were quantized at load with the autoencoder's attention
projections quantized as well (at 6 and 4 bits), which in an edit also encode the reference; the
4-bit package, which keeps them at bfloat16, is not measured on edits. Each rectangle is fixed on
the source image, independently of any result. Whole edited images are not compared across widths,
and edits are not rated.

## How The Results Are Validated

| Claim | Test |
| --- | --- |
| Every quantizable layer falls in exactly one family, on the released key lists | `tests/flux3/test_flux3_quantization_policy.py`: `test_every_quantizable_module_falls_in_exactly_one_family`, `test_the_families_cover_the_linears_of_the_released_checkpoint` |
| `-q 3`, `5`, `6` and `8` are uniform, and the autoencoder keeps bfloat16 at every width | same file: `test_the_empty_table_quantizes_every_module_but_the_autoencoder_at_the_requested_width`, `test_the_autoencoder_keeps_its_precision_at_every_width_unless_a_table_names_it` |
| `-q 4` is a 6-bit transformer with a 4-bit text encoder | same file: `test_the_shipped_four_bit_recipe_keeps_the_transformer_at_six_bits`, `test_a_filled_table_changes_4_bits_only` |
| A package loads at its stored widths; a tensor whose shape fits no width is refused by name | same file: `test_a_filled_table_sets_the_widths_at_load_and_a_package_keeps_them_when_the_table_changes`, `test_the_stored_width_is_read_from_the_shapes`, `test_a_package_with_a_tensor_that_fits_no_width_is_refused_naming_it` |
| A package gives the output of load-time quantization | `tests/flux3/test_flux3_weights.py`: `test_a_complete_tree_loads_saves_and_reloads_with_the_same_transformer_output`; on the real weights, the 8-bit and the 4-bit package each give the image of the same `-q` at load, pixel for pixel |
| A different `-q` on a package is ignored with a warning | `tests/resolution/test_quantization_resolution.py`: `test_prequantized_conflicting_request_uses_stored`, `test_prequantized_conflicting_request_warns` |
| `--low-ram` releases the text encoder and the transformer around the denoising loop; a reference wider than one 512-pixel tile is encoded in overlapping tiles, within 0.01 of the untiled tokens | `tests/flux3/test_flux3_klein.py`: `test_the_text_encoder_and_transformer_can_be_dropped_around_the_loop`, `test_the_tiled_reference_encode_of_low_ram_gives_the_untiled_tokens`; on the real weights, the text-to-image memory runs of each package with and without `--low-ram` (8-bit: identical; 4-bit: identical) |
| The card and `NOTICE.md` state the widths the tensors hold; the size and memory table and the fidelity sentence come from the measured values in the code; the card's commands parse | `tests/flux3/test_flux3_model_card.py`: `test_a_mixed_package_card_and_notice_list_the_widths_of_its_tensors`, `test_measured_runs_render_a_size_and_memory_table_of_the_measured_packages`, `test_the_size_column_reads_the_published_weight_bytes`, `test_measured_fidelity_is_rendered_only_for_its_package`, `test_no_fidelity_sentence_holds_a_phrase_ruled_out`, `test_every_example_command_parses_with_the_real_cli`; `tests/flux3/test_flux3_prepare.py` |
| The capability rows of `mlxgen capabilities` publish the measured runs of their own route, and the measured values describe the published packages | `tests/flux3/test_flux3_registry.py`: `test_each_row_publishes_the_runs_of_its_own_capability_and_no_precision_fields`, `test_a_package_publishes_the_runs_measured_on_its_source_row_by_row`, `test_the_published_measurements_describe_the_published_packages` |
| The measuring tool quantizes through the predicate the product uses | `tests/flux3/test_flux3_quantization_policy.py`: `test_the_product_and_an_explicit_table_quantize_through_one_predicate`; `tests/flux3/test_flux3_quant_probe.py` |

`tools/flux3_quant_probe.py` produces the velocity errors and the same-seed images of this page. It
is in the source repository and is not installed with the package. `capture` runs the bfloat16
model on a list of scenes and records the transformer inputs and velocity; `transformer` measures
the velocity error of a list of widths and 4/8 mixes on those recordings (a mix is written as, for
example, `q8:single_ff_out=4,image_cond_blocks=4`); `text-encoder` measures how far a list of
text-encoder widths moves the prompt embedding, and with `--velocity` the velocity error of the
bfloat16 transformer on those embeddings; `vae` measures the decode PSNR of a quantized
autoencoder; `e2e` writes whole images for a list of prompts and seeds, from a width or from a
package folder; `report` merges the results.

## Limits

- The measurements cover the distilled checkpoint. The base checkpoint
  (`black-forest-labs/flux-3-image-klein-base`) takes the same `-q` widths, and nothing on this page
  was measured on it; no package of the base checkpoint is published.
- One machine (Apple M5 Max, 128 GB) and one MLX version (0.32.5). Another MLX version changes the
  arithmetic slightly, so the same seed can give different pixels.
- Sample sizes: velocity error on 20 recorded inputs from five scenes at one seed; same-seed images
  on 8 images per row from two prompts; the blind rating on 16 images per row from six prompts (8
  for bfloat16, from two); memory on three runs per cell; a package against the official
  repository on one image per package; `--low-ram` against the default mode on one text-to-image
  request per quantized package and one edit; edits against their source on six images.
- `-q 5` is measured by velocity error only, and `-q 3` is not measured.
- Whole edited images are not compared across widths.
- Prepare a package into an empty folder. `mlxgen prepare` into a folder that holds an earlier
  package with more weight files leaves the extra files in place.
