import math

import mlx.core as mx

from mflux.models.common.tokenizer import Tokenizer
from mflux.models.flux2.model.flux2_text_encoder.prompt_encoder import Flux2PromptEncoder
from mflux.models.flux2.model.flux2_text_encoder.qwen3_text_encoder import Qwen3TextEncoder
from mflux.utils.prompt_cache import PromptCache
from mflux.utils.runtime_memory import RuntimeMemory


class Flux3PromptEncoder:
    OUTPUT_LAYERS = (4, 8, 12, 16, 20, 24, 28, 32)
    PAD_MULTIPLE = 80
    PADDING_POSITION = 1

    @staticmethod
    def encode_prompt(
        prompt: str,
        tokenizer: Tokenizer,
        text_encoder: Qwen3TextEncoder,
        max_sequence_length: int,
        prompt_cache: dict[str, tuple[mx.array, mx.array]] | None = None,
    ) -> tuple[mx.array, mx.array]:
        cache_key = repr((prompt, max_sequence_length))
        cached = PromptCache.get(prompt_cache, cache_key)
        if cached is not None:
            return cached

        input_ids, attention_mask = Flux3PromptEncoder.tokenize(prompt, tokenizer, max_sequence_length)
        prompt_embeds = text_encoder.get_prompt_embeds(
            input_ids=input_ids,
            attention_mask=attention_mask,
            hidden_state_layers=Flux3PromptEncoder.OUTPUT_LAYERS,
            position_ids=Flux3PromptEncoder.positions(attention_mask),
        ).astype(mx.bfloat16)
        # (0, 0, 0, token index) per token, as FLUX.2; the transformer takes one (L, 4) float32 table.
        text_ids = Flux2PromptEncoder.prepare_text_ids(prompt_embeds)[0].astype(mx.float32)
        return PromptCache.put(prompt_cache, cache_key, RuntimeMemory.materialize_tensors(prompt_embeds, text_ids))

    @staticmethod
    def tokenize(prompt: str, tokenizer: Tokenizer, max_sequence_length: int) -> tuple[mx.array, mx.array]:
        if not isinstance(prompt, str):
            raise ValueError(f"FLUX.3 encodes one prompt at a time, got {type(prompt).__name__}")
        hf_tokenizer = tokenizer.tokenizer
        text = hf_tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        # The transformer attends to the padding, so the window (the prompt rounded up to the pad multiple) and the
        # padding side are part of the recipe.
        real_length = len(hf_tokenizer(text, truncation=True, max_length=max_sequence_length)["input_ids"])
        multiple = Flux3PromptEncoder.PAD_MULTIPLE
        window = min(math.ceil(real_length / multiple) * multiple, max_sequence_length)
        tokens = hf_tokenizer(
            text,
            padding="max_length",
            padding_side="right",
            truncation=True,
            max_length=window,
            return_tensors="np",
        )
        return mx.array(tokens["input_ids"]), mx.array(tokens["attention_mask"])

    @staticmethod
    def positions(attention_mask: mx.array) -> mx.array:
        length = attention_mask.shape[-1]
        positions = mx.broadcast_to(mx.arange(length, dtype=mx.int32), attention_mask.shape)
        return mx.where(attention_mask == 0, Flux3PromptEncoder.PADDING_POSITION, positions)
