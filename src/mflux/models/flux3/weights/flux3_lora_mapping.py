from pathlib import Path

from mflux.models.common.lora.mapping.lora_loader import LoRAApplicationError, LoRALoader
from mflux.models.common.lora.mapping.lora_mapping import LoRAMapping, LoRATarget
from mflux.models.common.lora.mapping.lora_transforms import LoraTransforms


class Flux3LoRAMapping(LoRAMapping):
    # Block groups and block parts: (our module, Diffusers name, Black Forest Labs / ComfyUI name).
    BLOCK_GROUPS = (
        ("mode_blocks.image.{block}", "mode_blocks.image.{block}", "content_mode_blocks.image.{block}"),
        (
            "mode_blocks.image_cond.{block}",
            "mode_blocks.image_cond.{block}",
            "content_mode_blocks.image_cond.{block}",
        ),
        ("txt_mode_blocks.{block}", "txt_mode_blocks.{block}", "txt_mode_blocks.{block}"),
        ("single_transformer_blocks.{block}", "single_transformer_blocks.{block}", "single_blocks.{block}"),
    )
    BLOCK_PARTS = (
        ("attn.to_q", "attn.to_q", "q_proj"),
        ("attn.to_k", "attn.to_k", "k_proj"),
        ("attn.to_v", "attn.to_v", "v_proj"),
        ("attn.to_out", "attn.to_out.0", "attn_out"),
        ("ff.linear_in", "ff.linear_in", "mlp_in"),
        ("ff.linear_out", "ff.linear_out", "mlp_out"),
    )
    # Global linears: (our module = Diffusers name, Black Forest Labs / ComfyUI name).
    GLOBALS = (
        ("context_embedder", "txt_in"),
        ("timestep_embedder.linear_1", "time_in.in_layer"),
        ("timestep_embedder.linear_2", "time_in.out_layer"),
        ("target_timestep_embedder.linear_1", "ref_time_in.in_layer"),
        ("target_timestep_embedder.linear_2", "ref_time_in.out_layer"),
        ("x_embedders.image", "emb_in.image"),
        ("x_embedders.image_cond", "emb_in.image_cond"),
        ("early_stream_modulations.image.linear", "early_stream_modulations.image.lin"),
        ("early_stream_modulations.image_cond.linear", "early_stream_modulations.image_cond.lin"),
        ("early_stream_modulations.txt.linear", "early_stream_modulations.txt.lin"),
        ("single_stream_modulations.image.linear", "single_stream_modulations.image.lin"),
        ("single_stream_modulations.image_cond.linear", "single_stream_modulations.image_cond.lin"),
        ("single_stream_modulations.txt.linear", "single_stream_modulations.txt.lin"),
        ("proj_out", "final_layer.image.linear"),
    )
    # Black Forest Labs stores the output modulation as [shift; scale]; ours holds [scale; shift].
    NORM_OUT = "norm_out.linear"
    SWAPPED_NORM_OUT = "final_layer.image.adaLN_modulation.1"
    TARGET_TIME_MODULES = frozenset({"target_timestep_embedder", "ref_time_in"})

    PREFIXES = ("", "transformer.", "diffusion_model.")
    UP_SUFFIXES = ("lora_B.weight", "lora_up.weight")
    DOWN_SUFFIXES = ("lora_A.weight", "lora_down.weight")
    FLAT_PREFIXES = ("lora_unet_", "lora_transformer_")
    MATRIX_TYPES = frozenset({"F16", "BF16", "F32"})
    ALPHA_TYPES = MATRIX_TYPES | {"I8", "I16", "I32", "I64", "U8", "U16", "U32", "U64"}

    LAYOUTS_READ = (
        "FLUX.3 Image Klein reads two layouts: Diffusers / PEFT names such as "
        "transformer.single_transformer_blocks.0.attn.to_q.lora_A.weight, and Black Forest Labs / ComfyUI names "
        "such as diffusion_model.single_blocks.0.q_proj.lora_down.weight."
    )
    FEW_STEP = (
        "it is a few-step adapter with its own output heads and schedule, not a plain LoRA; "
        "it cannot be loaded with --lora-paths"
    )
    EXTRACT = "it is a distillation extract: use the distilled model flux3-image-klein instead"
    LOKR_DORA = "LoKr / DoRA adapters are not supported"
    FLAT = "the flat kohya layout is not supported for FLUX.3; re-export with dotted names"
    TARGET_TIME_ON_BASE = (
        "it adapts the target-time embedder of the distilled model, which flux3-image-klein-base does not have; "
        "run it on flux3-image-klein"
    )

    @staticmethod
    def get_mapping() -> list[LoRATarget]:
        targets = []
        for group, diffusers_group, bfl_group in Flux3LoRAMapping.BLOCK_GROUPS:
            for part, diffusers_part, bfl_part in Flux3LoRAMapping.BLOCK_PARTS:
                module = f"{group}.{part}"
                targets.append(Flux3LoRAMapping._target(module, f"{diffusers_group}.{diffusers_part}"))
                targets.append(Flux3LoRAMapping._target(module, f"{bfl_group}.{bfl_part}"))
        for module, bfl_name in Flux3LoRAMapping.GLOBALS:
            targets.append(Flux3LoRAMapping._target(module, module))
            targets.append(Flux3LoRAMapping._target(module, bfl_name))
        targets.append(Flux3LoRAMapping._target(Flux3LoRAMapping.NORM_OUT, Flux3LoRAMapping.NORM_OUT))
        targets.append(
            Flux3LoRAMapping._target(
                Flux3LoRAMapping.NORM_OUT,
                Flux3LoRAMapping.SWAPPED_NORM_OUT,
                up_transform=LoraTransforms.swap_row_halves,
            )
        )
        return targets

    @staticmethod
    def check_file(path: str | Path, flow_map: bool) -> float:
        # One header read refuses the kinds of file this model cannot take and gives the file's alpha / rank factor.
        metadata, shapes, types = LoRALoader.read_header(path)
        reason = Flux3LoRAMapping._refusal(shapes, flow_map) or Flux3LoRAMapping._type_refusal(types)
        if reason is not None:
            raise LoRAApplicationError(f"LoRA file {path} was not loaded: {reason}.")
        return LoRALoader.alpha_scale_from_header(metadata, shapes, source=str(path))

    @staticmethod
    def _type_refusal(types: dict[str, str]) -> str | None:
        for key, dtype in sorted(types.items()):
            if key.endswith(".alpha") and dtype not in Flux3LoRAMapping.ALPHA_TYPES:
                return f"the alpha {key} is of type {dtype}; an alpha is of type F16, BF16, F32 or an integer type"
            if not key.endswith(".alpha") and dtype not in Flux3LoRAMapping.MATRIX_TYPES:
                return f"{key} is of type {dtype}; the matrices of a FLUX.3 LoRA are of type F16, BF16 or F32"
        return None

    @staticmethod
    def _refusal(shapes: dict[str, tuple[int, ...]], flow_map: bool) -> str | None:
        parts = {key: key.split(".") for key in shapes}
        if any(
            "pdd.heads" in key or (parts[key][-2:] == ["proj_out", "weight"] and len(shape) == 3)
            for key, shape in shapes.items()
        ):
            return Flux3LoRAMapping.FEW_STEP
        if any(key.endswith((".diff", ".diff_b", ".set_weight")) or "delta" in parts[key][:-1] for key in shapes):
            return Flux3LoRAMapping.EXTRACT
        if any(
            any(part.startswith("lokr_") or part in ("dora_scale", "lora_magnitude_vector") for part in parts[key])
            for key in shapes
        ):
            return Flux3LoRAMapping.LOKR_DORA
        if any(key.startswith(Flux3LoRAMapping.FLAT_PREFIXES) for key in shapes):
            return Flux3LoRAMapping.FLAT
        if not flow_map and any(Flux3LoRAMapping.TARGET_TIME_MODULES.intersection(parts[key]) for key in shapes):
            return Flux3LoRAMapping.TARGET_TIME_ON_BASE
        return None

    @staticmethod
    def _target(module: str, source: str, up_transform=None) -> LoRATarget:
        prefixes = Flux3LoRAMapping.PREFIXES
        return LoRATarget(
            model_path=module,
            possible_up_patterns=[f"{p}{source}.{s}" for p in prefixes for s in Flux3LoRAMapping.UP_SUFFIXES],
            possible_down_patterns=[f"{p}{source}.{s}" for p in prefixes for s in Flux3LoRAMapping.DOWN_SUFFIXES],
            possible_alpha_patterns=[f"{p}{source}.alpha" for p in prefixes],
            up_transform=up_transform,
        )
