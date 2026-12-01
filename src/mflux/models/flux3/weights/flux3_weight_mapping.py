from dataclasses import replace
from typing import List

from mflux.models.common.weights.mapping.weight_mapping import WeightMapping, WeightTarget
from mflux.models.flux2.weights.flux2_weight_mapping import Flux2WeightMapping


class Flux3WeightMapping(WeightMapping):
    TEXT_ENCODER_SOURCE_PREFIX = "model.language_model."
    TARGET_TIME_NAMES = (
        "target_timestep_embedder.linear_1.weight",
        "target_timestep_embedder.linear_2.weight",
    )

    @staticmethod
    def get_transformer_mapping() -> List[WeightTarget]:
        # Module names are the checkpoint names, except that attn.to_out is one Linear, not a list.
        names = ["context_embedder.weight", "norm_out.linear.weight", "proj_out.weight"]
        names += ["timestep_embedder.linear_1.weight", "timestep_embedder.linear_2.weight"]
        names += [f"x_embedders.{mode}.weight" for mode in ("image", "image_cond")]
        names += [
            f"{stream}.{mode}.linear.weight"
            for stream in ("early_stream_modulations", "single_stream_modulations")
            for mode in ("image", "image_cond", "txt")
        ]
        # Only the distilled checkpoint carries the target-time weights; Flux3Initializer checks them against the config.
        names += Flux3WeightMapping.TARGET_TIME_NAMES
        targets = [WeightTarget(to_pattern=name, from_pattern=[name]) for name in names]
        for prefix in ("mode_blocks.image", "mode_blocks.image_cond", "txt_mode_blocks", "single_transformer_blocks"):
            targets += Flux3WeightMapping._block_targets(prefix)
        return targets

    @staticmethod
    def get_vae_mapping() -> List[WeightTarget]:
        return Flux2WeightMapping.get_vae_mapping()

    @staticmethod
    def get_text_encoder_mapping() -> List[WeightTarget]:
        # The checkpoint is a whole Qwen3-VL model: its language tower sits under model.language_model.
        prefix = Flux3WeightMapping.TEXT_ENCODER_SOURCE_PREFIX
        return [
            replace(target, from_pattern=[prefix + pattern.removeprefix("model.") for pattern in target.from_pattern])
            for target in Flux2WeightMapping.get_text_encoder_mapping()
        ]

    @staticmethod
    def _block_targets(prefix: str) -> List[WeightTarget]:
        parts = ["attn.to_q", "attn.to_k", "attn.to_v", "attn.norm_q", "attn.norm_k", "ff.linear_in", "ff.linear_out"]
        targets = [
            WeightTarget(
                to_pattern=f"{prefix}.{{block}}.{part}.weight", from_pattern=[f"{prefix}.{{block}}.{part}.weight"]
            )
            for part in parts
        ]
        targets.append(
            WeightTarget(
                to_pattern=f"{prefix}.{{block}}.attn.to_out.weight",
                from_pattern=[f"{prefix}.{{block}}.attn.to_out.0.weight"],
            )
        )
        return targets
