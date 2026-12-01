# Completed: LoRA adapters for FLUX.3 Image Klein

## Metadata

- Created: 2026-11-30
- Status: Completed
- Completed: 2026-12-01

## ADR status

- Governing ADRs: [0001](../../adr/0001_runtime_smoke_validation_for_model_routes.md) (model-backed proof before a route or package is described as working), [0002](../../adr/0002_no_silent_automatic_fallbacks.md) (unsupported requests fail closed)
- ADR impact: none.

## Context

Follow-up of the FLUX.3 Image Klein integration ([0138](0138_flux3_image_klein_family.md)). As first
shipped, FLUX.3 took no LoRA: every capability row reported `lora_status: "unsupported"`, and the
router and the model refused `--lora-paths` before loading weights. The proposal asked for plain
LoRA first (key mapping, application report, A/B proof) and left LoKr and weight deltas to the
shared loader.

## What shipped (release 0.41.0)

- **Key mapping** `Flux3LoRAMapping` (`src/mflux/models/flux3/weights/flux3_lora_mapping.py`) for
  every linear layer of the transformer, in two layouts: Diffusers / PEFT names and Black Forest
  Labs / ai-toolkit / ComfyUI names. The Black Forest Labs output modulation, stored as
  `[shift; scale]`, is mapped onto `norm_out.linear` with its row halves swapped
  (`LoraTransforms.swap_row_halves`, shared with MiniMax-H3).
- **File check before any weight loads** (`Flux3LoRAMapping.check_file`, called from
  `Flux3Initializer.check_lora`): refuses few-step adapters with their own output heads and
  schedule, distillation extracts, LoKr / DoRA, the flat kohya layout, a target-timestep embedder
  adapter on the base checkpoint, and matrices outside F16 / BF16 / F32; reads the alpha factor from
  the header (per-layer `.alpha` tensors, else the PEFT `lora_alpha`, else 1) and refuses PEFT
  `alpha_pattern`, `rank_pattern`, `use_rslora` and `use_dora`.
- **Strict application** (`Flux3Initializer.apply_lora`): the shared loader's strict mode matches
  every key of every file to exactly one layer slot before the first layer changes; adapter
  matrices are cast to the model precision (bfloat16). Works on bfloat16, `-q` at load and prepared
  packages; several files stack.
- **Surface**: capability rows `flux3.text`, `flux3.edit` and `flux3.multi-reference` publish
  `supports_lora: true` and `lora_status: "mapped-unvalidated"`; `mlxgen-generate-flux3` takes
  `--lora-paths` / `--lora-scales` and refuses `--lora-style`; `Flux3Klein(lora_paths=...,
  lora_scales=...)`; metadata records the paths, the scales given and the per-file application
  reports, and `-C` applies them again. Base-trained adapters run on the distilled checkpoint
  (`LoRACompatibility` treats both checkpoints as one class). `mlxgen prepare --lora-paths` stays
  refused and `Flux3Klein.save_model` refuses a model with adapters loaded.
- **Docs**: `docs/flux3.md#adapters-lora`, `docs/lora.md`, `docs/faq.md`,
  `docs/troubleshooting.md`, the skill reference `skills/mlx-gen/references/flux3.md`, and the
  0.41.0 changelog section.

## Evidence

- `tests/flux3/test_flux3_lora_mapping.py` and `tests/flux3/test_flux3_lora_runtime.py`: 131
  passed on 2026-12-01 (mapping of both layouts, the recorded key lists of published adapters,
  refusals by kind, alpha and scale arithmetic at bfloat16, 8 and 4 bits, prepared packages,
  metadata, replay, CLI, `--low-ram`, save and prepare refusals). `tests/test_lora_loader_options.py`
  (shared loader strict mode and adapter precision): 63 passed.
- `tests/resources/flux3_lora_keys/flux3_lora_cases.txt`: the file rules and synthetic cases,
  shared byte for byte with AbstractVision, with the recorded key lists of five published FLUX.3
  adapter files beside it.
- Refusal messages checked through `mlxgen generate` with synthetic files, ending with exit status 1
  before any weight loads.

Real-weights validation of published adapters (a same-seed A/B per route) is tracked separately;
no FLUX.3 row is `validated`.

## Follow-ups

Proposed items [0156](../proposed/0156_saver_leaves_earlier_shards_in_place.md) (stale shards in a
reused save folder), [0157](../proposed/0157_strict_lora_loading_for_other_families.md) (strict
loading and adapter precision for other families),
[0158](../proposed/0158_align_saving_a_model_with_adapters.md) (saving with adapters loaded),
[0159](../proposed/0159_flux3_few_step_adapter_schedule.md) (few-step adapters with their own heads)
and [0160](../proposed/0160_flux3_per_layer_rank_alpha_rslora_dora_lokr.md) (per-layer patterns,
rsLoRA, DoRA, LoKr).
