from typing import List

from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.tokenizer import LanguageTokenizer
from mflux.models.common.weights.loading.weight_definition import ComponentDefinition, TokenizerDefinition
from mflux.models.flux3.weights.flux3_weight_mapping import Flux3WeightMapping


class Flux3WeightDefinition:
    # The prompt embedding reads hidden states up to layer 32, so the last four layers are never loaded.
    TEXT_ENCODER_LAYERS = 32
    TOKENIZER_NAME = "qwen3_vl"
    # A package redistributes the weights, so it carries their licenses: the FLUX Kommunity License of the model and
    # the Apache-2.0 license of the Qwen3-VL text encoder.
    LICENSE_FILES = ("LICENSE.md", "text_encoder/LICENSE")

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
    def quantization_predicate(path: str, module) -> bool:
        return hasattr(module, "to_quantized")
