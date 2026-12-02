# Model Recommendations

Use this page when you want a conservative starting point for MLX-Gen model selection on Apple
Silicon Macs with `18 GB`, `24 GB`, `32 GB`, `64 GB`, or `128+ GB` unified memory.

These recommendations are based on published MLX-Gen validation profiles, not on package size
alone. When a benchmark includes full-process Darwin physical peak memory, that is the number used
for tiering. Otherwise this page falls back to the closest published peak RSS figure for the same
route. Larger canvases, more denoise steps, longer videos, and heavier editing modes can require
more memory than the example profile shown here.

Use the linked topic pages for the full command surface and benchmark details:

- [Quantization](quantization.md)
- [Image edit capabilities](edit-capabilities.md)
- [Image upscaling](upscaling.md)
- [Wan video](wan-video.md)
- [MiniMax-H3 video with audio](minimax-h3.md) and its [memory page](minimax-h3-memory.md)
- [Bernini-R 1.3B](bernini.md)
- [FLUX.3 Image Klein](flux3.md) and its [quantization page](flux3-quantization.md)
- [FLUX.3 Image Klein Comparison](flux3-comparison.md)

## Recommended By Memory Tier

| Memory tier | Text-to-image | Image-to-image and edit | Video generation | Upscaling and video restore |
| --- | --- | --- | --- | --- |
| `18 GB` | Start with `prism-ml/bonsai-image-ternary-4B-mlx-2bit`, `AbstractFramework/flux.2-klein-4b-8bit`, or `AbstractFramework/ernie-image-turbo-8bit`. | Use `ernie-image-turbo-8bit` for latent restyle and `flux.2-klein-4b-8bit` for lighter edit/reference work. Avoid Qwen edit and control routes here. | No production recommendation. Bernini-R 1.3B fits the tested low-RAM memory shapes but remains experimental despite accepted official-example proof at full profile. | `seedvr2-3b` and `seedvr2-7b` image upscaling packages fit comfortably. Treat published SeedVR2 video restore as a higher-memory workflow. |
| `24 GB` | Add `AbstractFramework/fibo-8bit`, `AbstractFramework/z-image-turbo-8bit`, and `AbstractFramework/qwen-image-2512-8bit` text-only runs, and `AbstractFramework/flux-3-image-klein-8bit` or `AbstractFramework/flux-3-image-klein-4bit` with `--low-ram` (8.1 GB and 8.0 GB peak at `1024x1024`). | `z-image-turbo-8bit` latent and native inpaint become practical. `flux.2-klein-4b-8bit` remains the lighter edit default. | No conservative Wan A14B recommendation since the 2026-06-12 q8 runtime-precision fix (A14B now needs BF16-class memory, ~33 GiB physical peak). Video with a synchronized stereo soundtrack runs here with `AbstractFramework/minimax-h3-8bit` and `--stream-blocks --low-ram` (11.1 GiB peak at `960x544`, 124 frames, completed within 24 GB, tested on a 128 GB Mac with the rest of its memory locked; each transformer block is read from disk at every step, and the package needs 64.3 GiB of disk, see [MiniMax-H3](minimax-h3.md#memory-by-machine)). | SeedVR2 image upscaling remains easy. The published five-second video-restore profile still needs more headroom than this tier. |
| `32 GB` | The 24 GB image recommendations remain good with more headroom; FLUX.3 Image Klein runs from `AbstractFramework/flux-3-image-klein-8bit` with no `--low-ram` (23.7 GB peak at `1024x1024`). | `qwen-image-2512-8bit` text-only runs are comfortable. FLUX.3 Image Klein edits from `AbstractFramework/flux-3-image-klein-8bit` (23.1 GB peak for one `1024x768` reference). For edit-heavy work, `z-image-turbo-8bit` and `flux.2-klein-4b-8bit` are still the safer defaults than Qwen Edit. | Wan A14B runs at BF16-class memory since 2026-06-12 (~33 GiB physical peak at the small low-RAM profile), above this tier's conservative envelope. MiniMax-H3 runs with `--stream-blocks --low-ram` from the 8-bit package (11.1 GiB peak) or from the released 16-bit weights, `AbstractFramework/minimax-h3-bf16` (11.7 GiB peak, 115 GiB of disk). | `seedvr2-3b-8bit` published `29/8` five-second video restore is in range; `seedvr2-7b` video restore is still above this tier in the published profile. |
| `64 GB` | All image families above are practical. | Add `AbstractFramework/qwen-image-edit-2511-8bit` for strong layout-preserving edit/reference work, plus `AbstractFramework/qwen-image-8bit` control and control-inpaint. | Wan A14B (q8 storage or BF16; both run at BF16-class memory, ~33 GiB physical peak in the small low-RAM profile) is the first conservative tier for A14B video. MiniMax-H3 runs here with `AbstractFramework/minimax-h3-8bit` and default settings (37.0 GiB peak at `960x544`, 124 frames; default settings fit from 48 GB and `--low-ram` from 36 GB), and the released 16-bit weights with `--low-ram` (44.0 GiB peak). | `seedvr2-7b` image upscaling is easy. For published video-restore proofs, keep using `seedvr2-3b` unless you have more than 64 GB free. |
| `128+ GB` | Everything above. | Everything above, plus room for larger or more exploratory runs. | Add native `AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit` high-resolution video profiles such as `1280x704, 17 frames, 20 steps`, and the released 16-bit MiniMax-H3 weights, `AbstractFramework/minimax-h3-bf16`, with default settings (54.4 GiB peak at `960x544`, 124 frames; they fit from 96 GB, see [MiniMax-H3](minimax-h3.md#memory-by-machine)). | Add published `seedvr2-7b` five-second `29/8` video restore and larger Wan experimentation with real headroom. |

## Benchmark Basis

| Route | Model | Published profile | Peak memory used for recommendations |
| --- | --- | --- | --- |
| T2I | `prism-ml/bonsai-image-ternary-4B-mlx-2bit` | `512px`, `4` steps | `3.57 GiB` peak RSS |
| T2I | `AbstractFramework/flux.2-klein-4b-8bit` | `512px`, `4` steps | `9.23 GiB` peak RSS |
| T2I / latent I2I | `AbstractFramework/ernie-image-turbo-8bit` | `512px`, `8` steps | `12.9 GiB` peak RSS |
| T2I | `AbstractFramework/fibo-4bit` | `512px`, `8` steps | `11.39 GB` max RSS |
| T2I | `AbstractFramework/fibo-8bit` | `512px`, `8` steps | `15.89 GB` max RSS |
| T2I | `AbstractFramework/qwen-image-2512-8bit` | `768x336`, `4` steps | `10.73 GiB` peak RSS |
| Latent I2I | `AbstractFramework/z-image-turbo-8bit` | `768x432`, `9` steps | `11.49 GiB` peak RSS |
| Native inpaint | `AbstractFramework/z-image-turbo-8bit` | `768x432`, `9` steps | `10.57 GiB` peak RSS (improved by the 0.23.0 denoise dtype fix; pre-fix value was `18.11 GiB`) |
| Edit/reference I2I | `AbstractFramework/qwen-image-edit-2511-8bit` | `768x432`, `4` steps | `30.91 GiB` peak RSS |
| Control-inpaint | `AbstractFramework/qwen-image-8bit` | `768x432`, `4` steps | `34.94 GiB` peak RSS |
| Image upscale | `AbstractFramework/seedvr2-3b-8bit` | `5x` from `133x113` source | `4.73 GiB` max RSS |
| Image upscale | `AbstractFramework/seedvr2-7b-8bit` | `5x` from `133x113` source | `8.90 GiB` max RSS |
| Video restore | `ByteDance-Seed/SeedVR2-3B` | five-second `149` frame `29/8` published profile | `27.40 GB` max RSS |
| Video restore | `ByteDance-Seed/SeedVR2-7B` | five-second `149` frame `29/8` published profile | `66.18 GB` max RSS |
| T2V | `AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit` | `384x224`, `33` frames, `12` steps, low-RAM | `33.0 GiB` physical peak (BF16-class since the 2026-06-12 q8 runtime fix; pre-fix value was `20.7 GiB`) |
| I2V | `AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit` | `384x384`, `33` frames, `12` steps, low-RAM | `33.7 GiB` physical peak (BF16-class since the 2026-06-12 q8 runtime fix; pre-fix value was `21.5 GiB`) |
| T2V / I2V | `AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit` | `1280x704`, `17` frames, `20` steps | `103.7 GiB` physical peak |
| T2V with audio | `AbstractFramework/minimax-h3-8bit` | `960x544`, `124` frames, `8` steps | `37.0 GiB` physical peak; `26.3 GiB` with `--low-ram`; `11.1 GiB` with `--stream-blocks --low-ram` |
| T2V with audio | `AbstractFramework/minimax-h3-bf16` | `960x544`, `124` frames, `8` steps | `54.4 GiB` physical peak; `44.0 GiB` with `--low-ram`; `11.7 GiB` with `--stream-blocks --low-ram` |
| T2V with audio | `AbstractFramework/minimax-h3-4bit` | `960x544`, `124` frames, `8` steps | `32.5 GiB` physical peak; `21.9 GiB` with `--low-ram` |
| R2V | `ByteDance/Bernini-R-1.3B-Diffusers` factored BF16 | `320x192`, `17` frames, `20` steps, 8 references, low-RAM | `9.12 GB` sampled physical peak |
| RV2V | `ByteDance/Bernini-R-1.3B-Diffusers` factored BF16 | `176x320`, `17` frames, `20` steps, source + reference, low-RAM | `9.22 GB` sampled physical peak |
| V2V control | `ByteDance/Bernini-R-1.3B-Diffusers` factored BF16 | `176x320`, `17` frames, `20` steps, source only, low-RAM | `9.45 GB` sampled physical peak |

FLUX.3 Image Klein, in GB of 10^9 bytes:

| Route | Model | Published profile | Peak memory used for recommendations |
| --- | --- | --- | --- |
| T2I | `AbstractFramework/flux-3-image-klein-8bit` | `1024x1024`, `16` steps | `23.7 GB` physical peak (median of three runs); `8.1 GB` with `--low-ram`; `32.6 GB` from `black-forest-labs/flux-3-image-klein` in bfloat16 |
| T2I | `AbstractFramework/flux-3-image-klein-4bit` | `1024x1024`, `16` steps | `21.7 GB` physical peak (median of three runs); `8.0 GB` with `--low-ram` |
| Edit/reference I2I | `AbstractFramework/flux-3-image-klein-8bit` | one `1024x768` reference, `16` steps | `23.1 GB` physical peak (median of three runs) |
| Edit/reference I2I | `AbstractFramework/flux-3-image-klein-4bit` | one `1024x768` reference, `16` steps | `20.4 GB` physical peak (median of three runs) |

## Practical Reading

- `18 GB` is enough for compact image families and SeedVR2 image upscaling. Bernini BF16 low-RAM
  fits the tested shapes (9.45 GB maximum bounded-matrix peak; 8.17 GB for the 33-frame,
  eight-reference 848-condition structural probe), but it is not recommended for production:
  its visual release gate fails. The official 81-frame profile remains unmeasured, and a fresh
  download separately needs 17.60 GiB free disk including headroom for `bernini-r-1.3b-bf16`, or
  28.94 GiB for the FP32 source `bernini-r-1.3b`.
- MiniMax-H3 video with sound runs from `24 GB` with the 8-bit package and
  `--stream-blocks --low-ram`, from `36 GB` with `--low-ram`, and from `48 GB` with default
  settings. The released 16-bit weights run from `32 GB`, `64 GB` and `96 GB` in the same three
  modes. Each size is the smallest a `960x544`, 124-frame clip completed on, tested on a 128 GB Mac
  with the difference in RAM locked; the three modes write the same clip, and
  `--stream-blocks` reads the transformer blocks from disk at every step. See
  [Tested Machine Sizes](minimax-h3-memory.md#tested-machine-sizes).
- FLUX.3 Image Klein runs from its published packages. With `--low-ram` a `1024x1024` image peaks
  at 8.1 GB from the 8-bit package and 8.0 GB from the 4-bit package, which places it in
  the `24 GB` tier; without `--low-ram` the 8-bit package peaks at 23.7 GB, so plan `32 GB`. The
  8-bit package needs 9.9 GB of disk and the 4-bit package 6.7 GB. See
  [FLUX.3 Image Klein Quantization](flux3-quantization.md#memory-and-speed).
- `64 GB` is the first conservative tier for Wan A14B video: since the 2026-06-12 q8
  runtime-precision fix, A14B runs at BF16-class memory (~33 GiB physical peak even at the small
  low-RAM benchmark profile).
- `32 GB` is the first tier where the published five-second `SeedVR2 3B` video-restore profile fits
  the published memory envelope.
- `64 GB` is the first tier where Qwen edit and Qwen control routes become practical without
  running at the ceiling.
- `128+ GB` is where the current native TI2V-5B high-resolution benchmark belongs.

## Choosing Between Image Models

Memory decides what fits; it does not say which model to prefer for a task.
[FLUX.3 Image Klein Comparison](flux3-comparison.md) scores FLUX.3 Image Klein, FLUX.2 Klein 9B,
Z-Image Turbo and Qwen Image 2512 with its Lightning adapter on the same 14 prompts, and FLUX.3
Image Klein, FLUX.2 Klein 9B and Qwen Image Edit 2511 with its Lightning adapter on the same 6 edit
tasks, each from its 8-bit package. The models make pictures of comparable quality on that suite.
Under the page's rule, FLUX.3 Image Klein is better than FLUX.2 Klein 9B at counting, two more
differences pass at the limit of the rule, and there is no clear difference elsewhere. FLUX.3
Image Klein at 8 steps takes about as long as FLUX.2 Klein 9B at 4 steps and shows no clear
difference from its own 16 steps. Use the tiers above to see what fits, then the comparison to
choose among the models that fit.

Peak memory in the comparison runs (default mode, one process generating four pictures, peak
physical footprint, GB of 10^9 bytes; the highest of the 14 processes of a text-to-image row or of
the 6 processes of an edit row):

| Route | Model | Profile | Peak memory |
| --- | --- | --- | ---: |
| T2I | `AbstractFramework/flux-3-image-klein-8bit` | `1024x1024`, `16` steps | `25.8 GB` |
| T2I | `AbstractFramework/flux.2-klein-9b-8bit` | `1024x1024`, `4` steps | `31.6 GB` |
| T2I | `AbstractFramework/z-image-turbo-8bit` | `1024x1024`, `9` steps | `26.1 GB` |
| T2I | `AbstractFramework/qwen-image-2512-8bit` with the 2512 Lightning adapter | `1024x1024`, `4` steps (a pairing not validated in this repository at this size) | `48.9 GB` |
| Edit/reference I2I | `AbstractFramework/flux-3-image-klein-8bit` | one `768x512` source, `16` steps | `21.9 GB` |
| Edit/reference I2I | `AbstractFramework/flux.2-klein-9b-8bit` | one `768x512` source, `4` steps | `28.1 GB` |
| Edit/reference I2I | `AbstractFramework/qwen-image-edit-2511-8bit` with the 2511 Edit Lightning adapter | one `768x512` source, output `1248x832`, `4` steps | `49.5 GB` |

These profiles are larger than the ones the tiers rest on for Z-Image Turbo (`768x432`) and Qwen
Image 2512 (`768x336`, without the adapter), which are peak RSS figures. At `1024x1024` in default
mode, plan for the figures of this table.

## Not Yet Published As Memory Recommendations

MLX-Gen has additional validated quality surfaces that are not promoted here because the current
docs do not yet include a strong enough route-specific memory benchmark for a conservative public
recommendation. That includes `FLUX.2 Klein 9B`, `Qwen` q4 edit packages, and broader `Z-Image`
q4/q8 route combinations outside the measured rows above. FLUX.2 Klein 9B's 8-bit package is
measured in the comparison profile only (31.6 GB at `1024x1024`, 28.1 GB for an edit of a `768x512`
source), with no smaller profile and no `--low-ram` run.
