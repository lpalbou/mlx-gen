# Proposed: FLUX.3 LoRA adapters beyond the 8-bit package

## Metadata

- Created: 2026-12-01
- Status: Proposed
- Completed: N/A

## ADR status

- Governing ADRs: [0001](../../adr/0001_runtime_smoke_validation_for_model_routes.md) (a route is
  `validated` only with a model-backed proof).
- ADR impact: none.

## Context

Follow-up of FLUX.3 LoRA support ([0142](../completed/0142_flux3_lora_adapters.md)). Published
adapters ran on `AbstractFramework/flux-3-image-klein-8bit` at 16 steps, seed 7, with and without
the adapter, and on the official repository in bfloat16:

- `pandacooming/FLUX-3-Image-Klein-TrueRelight-LoRA` (edit, scale 1.0, Diffusers / PEFT names, 258
  layers): on the bfloat16 weights with the same exported initial noise, 50.6 dB from Diffusers with
  PEFT and the same adapter (45.8 dB without it); on the 8-bit package a directional warm relight
  with the objects kept. Validated.
- `akhaliq/flux-3-image-klein-angles-lora` (edit, scale 1.0) and `jejunepixels/Hammershoi-Flux3-LoRA`
  (text-to-image, scale 1.0): the adapter's effect on the 8-bit package, with the bfloat16 run 46.8
  and 35.8 dB from it. Validated.
- Two adapters stack; an adapter runs with `-q 4` at load; `Muinez/flux3-klein-distil-4step`
  (`lora_down` / `lora_up` names, an alpha per layer) loads on the base checkpoint with 271 layers
  adapted; the few-step file of `NoiseToNova/Flux-3-Klein-turbo-pdd-4_8-steps` is refused before
  any weight loads.

The `flux3.text` and `flux3.edit` rows of the 8-bit package report `lora_status: "validated"`.
Records: `validation_outputs/flux3-phase2/lora/lora_report.json` and `lora_report.txt`, with the
adapter revisions and SHA-256 in `lora/adapters/revisions.json` (git-ignored, not committed).

## Problem

Three things remain open:

1. `ausboss/FLUX-3-Image-Klein-Outpaint-LoRA` (Black Forest Labs names, scale 1.5) loads on 258
   layers and fills the padded canvas, but the kept area is not preserved on the scene tested (mean
   absolute difference 28.3 of 255 from the source; 34.2 without the adapter): the picture is
   redrawn, not kept in place. Diffusers with PEFT gives the same outcome on the bfloat16 weights
   (31.7 with the adapter, 30.2 without; MLX-Gen 32.3 and 30.0). From the same initial noise the
   two implementations are 44.8 dB apart at scale 1.0 and 19.3 dB at scale 1.5; on the first
   denoising step the adapter's effect has the same size in both (ratio 1.005, cosine 0.991), and
   the MLX-Gen image at scale 1.5 moves by 43.0 dB when its initial noise is changed by 1%. The
   scene tested, a gray padded canvas with a caption asking to continue the picture, may not be the
   conditioning the adapter was trained with. It is not validated.
2. Adapters are validated on the 8-bit package only. The 4-bit and bfloat16 packages, the official
   repositories and every `flux3.multi-reference` row report `mapped-unvalidated`.
3. The torch CUDA route has not run with a FLUX.3 adapter.

## Candidates

1. Find the conditioning the Outpaint adapter was trained with (padding colour, caption wording,
   scale), run it on more than one scene in MLX-Gen and in the reference implementation, and
   validate it or record why not.
2. Run the three validated adapters on the 4-bit and bfloat16 packages and on a two-reference edit,
   and extend the validated rows that pass.
3. Keep the validated rows as they are.

## Promotion criteria

Promote when a user reports an outpaint adapter result, when a host needs validated rows on the
4-bit or bfloat16 package or on multi-reference, or when the torch CUDA route is set up.
