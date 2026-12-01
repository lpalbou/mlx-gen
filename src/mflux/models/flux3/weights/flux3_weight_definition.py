import inspect
import re
from typing import List, Mapping

from mflux.cli.defaults import defaults as ui_defaults
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.tokenizer import LanguageTokenizer
from mflux.models.common.weights.loading.loaded_weights import LoadedWeights
from mflux.models.common.weights.loading.weight_applier import WeightApplier
from mflux.models.common.weights.loading.weight_definition import ComponentDefinition, TokenizerDefinition
from mflux.models.flux3.model.flux3_transformer.flux3_transformer import Flux3Transformer
from mflux.models.flux3.weights.flux3_weight_mapping import Flux3WeightMapping


class Flux3WeightDefinition:
    # The prompt embedding reads hidden states up to layer 32, so the last four layers are never loaded.
    TEXT_ENCODER_LAYERS = 32
    TOKENIZER_NAME = "qwen3_vl"
    # A package redistributes the weights, so it carries their licenses: the FLUX Kommunity License of the model and
    # the Apache-2.0 license of the Qwen3-VL text encoder.
    LICENSE_FILES = ("LICENSE.md", "text_encoder/LICENSE")
    # Families that keep their released precision at every requested width unless a table names them: quantizing the
    # eight attention projections of the autoencoder saves 2 MB and costs fidelity.
    KEPT_FAMILIES = frozenset({"vae"})
    # Every quantizable module of each component falls in exactly one family (full-path regular expressions).
    FAMILIES = {
        "transformer": (
            ("single_attn_qk", r"single_transformer_blocks\.\d+\.attn\.to_[qk]"),
            ("single_attn_v", r"single_transformer_blocks\.\d+\.attn\.to_v"),
            ("single_attn_out", r"single_transformer_blocks\.\d+\.attn\.to_out"),
            ("single_ff_in", r"single_transformer_blocks\.\d+\.ff\.linear_in"),
            ("single_ff_out", r"single_transformer_blocks\.\d+\.ff\.linear_out"),
            ("image_blocks", r"mode_blocks\.image\.\d+\.(attn\.to_(q|k|v|out)|ff\.linear_(in|out))"),
            ("image_cond_blocks", r"mode_blocks\.image_cond\.\d+\.(attn\.to_(q|k|v|out)|ff\.linear_(in|out))"),
            ("txt_blocks", r"txt_mode_blocks\.\d+\.(attn\.to_(q|k|v|out)|ff\.linear_(in|out))"),
            ("context_embedder", r"context_embedder"),
            ("modulations", r"(early|single)_stream_modulations\.(image|image_cond|txt)\.linear"),
            ("output", r"norm_out\.linear|proj_out"),
            ("timestep_embedders", r"(target_)?timestep_embedder\.linear_[12]"),
            ("x_embedders", r"x_embedders\.(image|image_cond)"),
        ),
        "text_encoder": (
            ("te_embed", r"embed_tokens"),
            ("te_attn", r"layers\.\d+\.self_attn\.[qkvo]_proj"),
            ("te_mlp", r"layers\.\d+\.mlp\.(gate|up|down)_proj"),
        ),
        "vae": (("vae", r"(encoder|decoder)\.mid_block\.attentions\.\d+\.to_(q|k|v|out)"),),
    }
    # The single source of the 4-bit recipe: the width each family named here takes when 4 bits are requested; every
    # other family takes 4. Besides family names, "te" sets the whole text encoder and "edgeN" the first and last N
    # single-stream blocks (a family named here still wins inside them). Widths 3, 5, 6 and 8 stay uniform.
    # The recipe: the transformer at 6 bits, the text encoder at 4.
    WIDE_AT_4: dict[str, int] = {family: 6 for family, _ in FAMILIES["transformer"]}

    @staticmethod
    def get_components() -> List[ComponentDefinition]:
        return [
            ComponentDefinition(
                name="vae",
                hf_subdir="vae",
                precision=ModelConfig.precision,
                mapping_getter=Flux3WeightMapping.get_vae_mapping,
            ),
            ComponentDefinition(
                name="transformer",
                hf_subdir="transformer",
                precision=ModelConfig.precision,
                mapping_getter=Flux3WeightMapping.get_transformer_mapping,
            ),
            ComponentDefinition(
                name="text_encoder",
                hf_subdir="text_encoder",
                precision=ModelConfig.precision,
                num_layers=Flux3WeightDefinition.TEXT_ENCODER_LAYERS,
                weight_prefix_filters=[Flux3WeightMapping.TEXT_ENCODER_SOURCE_PREFIX],
                mapping_getter=Flux3WeightMapping.get_text_encoder_mapping,
            ),
        ]

    @staticmethod
    def get_tokenizers() -> List[TokenizerDefinition]:
        # The tokenizer files (chat template included) sit next to the text encoder weights.
        return [
            TokenizerDefinition(
                name=Flux3WeightDefinition.TOKENIZER_NAME,
                hf_subdir="text_encoder",
                tokenizer_class="Qwen2TokenizerFast",
                encoder_class=LanguageTokenizer,
                max_length=ModelConfig.flux3_image_klein().max_sequence_length,
                use_chat_template=True,
                download_patterns=[
                    "text_encoder/tokenizer.json",
                    "text_encoder/tokenizer_config.json",
                    "text_encoder/vocab.json",
                    "text_encoder/merges.txt",
                    "text_encoder/chat_template.*",
                ],
            ),
        ]

    @staticmethod
    def get_download_patterns() -> List[str]:
        return [
            "vae/*.safetensors",
            "vae/*.json",
            "transformer/*.safetensors",
            "transformer/*.json",
            "text_encoder/*.safetensors",
            "text_encoder/*.json",
        ]

    @staticmethod
    def get_optional_download_patterns() -> List[str]:
        # Fetched when present, never required: a prepared package writes no merges.txt, the official one no .jinja.
        return [
            "text_encoder/*.jinja",
            "text_encoder/merges.txt",
            *Flux3WeightDefinition.LICENSE_FILES,
            "NOTICE.md",
        ]

    @staticmethod
    def quantization_predicate_for_loaded_weights(weights: LoadedWeights | None, bits: int):
        # A prepared package loads at the widths its own tensors were stored with, whatever the table says today.
        if weights is not None:
            return WeightApplier.stored_width_predicate(weights, Flux3WeightDefinition.component_of)
        return Flux3WeightDefinition.predicate_for_widths(bits, Flux3WeightDefinition.widths(bits))

    @staticmethod
    def predicate_for_widths(bits: int, widths: Mapping[str, int]):
        # `bits` for every family `widths` does not name, but a kept one.
        Flux3WeightDefinition.validate_widths(widths)

        def predicate(path: str, module):
            if not hasattr(module, "to_quantized"):
                return False
            width = Flux3WeightDefinition.module_bits(path, bits, widths)
            if width is None:
                return False
            return True if width == bits else {"bits": width}

        return predicate

    @staticmethod
    def module_bits(path: str, bits: int, widths: Mapping[str, int] | None = None) -> int | None:
        # None for a module that keeps its released precision.
        widths = Flux3WeightDefinition.widths(bits) if widths is None else widths
        component = Flux3WeightDefinition.component_of(path)
        family = Flux3WeightDefinition.family(component, path)
        if family in widths:
            return widths[family]
        if family in Flux3WeightDefinition.KEPT_FAMILIES:
            return None
        if component == "text_encoder" and "te" in widths:
            return widths["te"]
        edge = next((key for key in widths if key.startswith("edge")), None)
        if edge is not None and family.startswith("single_"):
            count, index = int(edge[len("edge") :]), int(path.split(".")[1])
            blocks = inspect.signature(Flux3Transformer).parameters["num_single_layers"].default
            if index < count or index >= blocks - count:
                return widths[edge]
        return bits

    @staticmethod
    def widths(bits: int | None) -> Mapping[str, int]:
        if bits != 4:
            return {}
        Flux3WeightDefinition.validate_widths(Flux3WeightDefinition.WIDE_AT_4)
        return Flux3WeightDefinition.WIDE_AT_4

    @staticmethod
    def family(component: str | None, path: str) -> str:
        matches = [
            family
            for family, pattern in Flux3WeightDefinition.FAMILIES.get(component, ())
            if re.fullmatch(pattern, path)
        ]
        if len(matches) != 1:
            raise ValueError(
                f"The module {path!r} is in no FLUX.3 Image Klein {component or 'model'} quantization family."
            )
        return matches[0]

    @staticmethod
    def component_of(path: str) -> str | None:
        # The three components share no module path, so a path names its component.
        for component, families in Flux3WeightDefinition.FAMILIES.items():
            if any(re.fullmatch(pattern, path) for _, pattern in families):
                return component
        return None

    @staticmethod
    def validate_widths(widths: Mapping[str, int]) -> None:
        names = {family for families in Flux3WeightDefinition.FAMILIES.values() for family, _ in families} | {"te"}
        edges = [key for key in widths if key.startswith("edge")]
        for key, width in widths.items():
            if key not in names and not (key in edges and key[len("edge") :].isdigit()):
                raise ValueError(
                    f"{key!r} is not a FLUX.3 Image Klein quantization family; use one of {', '.join(sorted(names))}, "
                    "or edgeN for the first and last N single-stream blocks."
                )
            if width not in ui_defaults.QUANTIZE_CHOICES:
                raise ValueError(
                    f"{key}={width}: the width must be one of {', '.join(map(str, sorted(ui_defaults.QUANTIZE_CHOICES)))}."
                )
        if len(edges) > 1:
            raise ValueError(f"Only one edgeN entry may be given, got {', '.join(edges)}.")
