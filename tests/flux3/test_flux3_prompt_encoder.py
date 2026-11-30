import math

import mlx.core as mx
import numpy as np
import pytest

from mflux.models.common.tokenizer import LanguageTokenizer
from mflux.models.flux2.model.flux2_text_encoder.qwen3_text_encoder import Qwen3TextEncoder
from mflux.models.flux3.model.flux3_text_encoder import Flux3PromptEncoder
from mflux.utils.prompt_cache import PromptCache


class _WordTokenizer:
    PAD_ID = 0

    def __init__(self):
        self.chat_calls = []
        self.vocabulary = {}

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        self.chat_calls.append((messages, tokenize, add_generation_prompt))
        return f"<|im_start|> user {messages[0]['content']} <|im_end|> <|im_start|> assistant"

    def __call__(self, text, truncation=False, max_length=None, padding=False, padding_side=None, return_tensors=None):
        ids = [self.vocabulary.setdefault(word, 1 + len(self.vocabulary) % 60) for word in text.split()]
        if truncation:
            ids = ids[:max_length]
        mask = [1] * len(ids)
        if padding == "max_length":
            assert padding_side == "right"
            ids = ids + [self.PAD_ID] * (max_length - len(ids))
            mask = mask + [0] * (max_length - len(mask))
        if return_tensors == "np":
            return {"input_ids": np.array([ids], dtype=np.int32), "attention_mask": np.array([mask], dtype=np.int32)}
        return {"input_ids": ids, "attention_mask": mask}


class _CountingEncoder:
    def __init__(self):
        self.prompts = []

    def get_prompt_embeds(self, input_ids, attention_mask=None, hidden_state_layers=(), position_ids=None):
        self.prompts.append(input_ids)
        return mx.zeros((1, input_ids.shape[1], 8))


class _Tiny:
    TEMPLATE_WORDS = 5

    @staticmethod
    def encoder(num_hidden_layers: int) -> Qwen3TextEncoder:
        mx.random.seed(7)
        encoder = Qwen3TextEncoder(
            vocab_size=64,
            hidden_size=16,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=2,
            num_key_value_heads=1,
            intermediate_size=32,
            head_dim=8,
            rope_theta=5e6,
        )
        mx.eval(encoder.parameters())
        return encoder

    @staticmethod
    def tokenizer() -> LanguageTokenizer:
        return LanguageTokenizer(tokenizer=_WordTokenizer(), use_chat_template=True)

    @staticmethod
    def prompt(word_count: int) -> str:
        return " ".join(f"w{index}" for index in range(word_count - _Tiny.TEMPLATE_WORDS))

    @staticmethod
    def hidden_states_of_the_original_call_path(encoder: Qwen3TextEncoder, input_ids: mx.array) -> list[mx.array]:
        # The forward pass as it ran before position ids could be passed: arange positions, causal mask, no padding.
        batch_size, seq_len = input_ids.shape
        hidden_states = encoder.embed_tokens(input_ids)
        dtype = hidden_states.dtype
        upper = mx.arange(seq_len)[None, :] > mx.arange(seq_len)[:, None]
        causal = mx.where(upper, mx.full((seq_len, seq_len), -float("inf"), dtype), mx.zeros((seq_len, seq_len), dtype))
        mask = mx.broadcast_to(causal[None, None], (batch_size, 1, seq_len, seq_len))
        mask = mask + mx.zeros((batch_size, 1, 1, seq_len), dtype=dtype)
        positions = mx.broadcast_to(mx.arange(seq_len, dtype=mx.int32)[None], (batch_size, seq_len))
        position_embeddings = encoder.rotary_emb(hidden_states, positions)
        states = [hidden_states]
        for layer in encoder.layers:
            hidden_states, _ = layer(hidden_states, mask, position_embeddings, past_key_value=None)
            states.append(hidden_states)
        return states


@pytest.mark.fast
def test_without_position_ids_the_embeddings_are_bit_identical_to_the_arange_path():
    encoder = _Tiny.encoder(num_hidden_layers=4)
    input_ids = mx.array([[3, 9, 12, 5, 7, 2]])
    layers = (1, 2, 4)

    default = encoder.get_prompt_embeds(input_ids, hidden_state_layers=layers)
    explicit_none = encoder.get_prompt_embeds(input_ids, hidden_state_layers=layers, position_ids=None)
    explicit_arange = encoder.get_prompt_embeds(input_ids, hidden_state_layers=layers, position_ids=mx.arange(6)[None])
    states = _Tiny.hidden_states_of_the_original_call_path(encoder, input_ids)
    original = mx.concatenate([states[k] for k in layers], axis=-1)

    assert mx.array_equal(default, explicit_none).item()
    assert mx.array_equal(default, explicit_arange).item()
    assert mx.array_equal(default, original).item()


@pytest.mark.fast
def test_hidden_state_k_is_the_output_of_decoder_layer_k_without_the_final_norm():
    encoder = _Tiny.encoder(num_hidden_layers=3)
    input_ids = mx.array([[4, 8, 15, 16]])
    states = _Tiny.hidden_states_of_the_original_call_path(encoder, input_ids)

    embeds = encoder.get_prompt_embeds(input_ids, hidden_state_layers=(0, 3))
    normed_last, _ = encoder(input_ids)

    assert mx.array_equal(embeds[..., :16], encoder.embed_tokens(input_ids)).item()
    assert mx.array_equal(embeds[..., 16:], states[3]).item()
    assert not mx.allclose(embeds[..., 16:], normed_last).item()


@pytest.mark.fast
def test_layers_are_stacked_layer_major_like_the_reference():
    encoder = _Tiny.encoder(num_hidden_layers=4)
    input_ids = mx.array([[1, 2, 3, 4, 5]])
    layers = (1, 2, 3, 4)
    states = [np.array(state) for state in _Tiny.hidden_states_of_the_original_call_path(encoder, input_ids)]

    embeds = np.array(encoder.get_prompt_embeds(input_ids, hidden_state_layers=layers))
    # torch.stack([h[k] for k in layers], dim=1).permute(0, 2, 1, 3).reshape(B, L, n * D)
    expected = np.stack([states[k] for k in layers], axis=1).transpose(0, 2, 1, 3).reshape(1, 5, 4 * 16)

    np.testing.assert_array_equal(embeds, expected)
    np.testing.assert_array_equal(embeds[0, 2, 16:32], states[2][0, 2])


@pytest.mark.fast
def test_padded_positions_are_one_and_real_positions_count_from_zero():
    mask = mx.array([[1, 1, 1, 1, 0, 0, 0]])

    positions = Flux3PromptEncoder.positions(mask)

    assert positions.tolist() == [[0, 1, 2, 3, 1, 1, 1]]
    assert positions.dtype == mx.int32


@pytest.mark.fast
def test_padding_positions_change_only_the_padded_rows():
    encoder = _Tiny.encoder(num_hidden_layers=2)
    input_ids = mx.array([[5, 6, 7, 0, 0]])
    mask = mx.array([[1, 1, 1, 0, 0]])

    default = encoder.get_prompt_embeds(input_ids, mask, hidden_state_layers=(1, 2))
    flux3 = encoder.get_prompt_embeds(
        input_ids, mask, hidden_state_layers=(1, 2), position_ids=Flux3PromptEncoder.positions(mask)
    )

    assert mx.allclose(default[:, :3], flux3[:, :3]).item()
    assert not mx.allclose(default[:, 3:], flux3[:, 3:]).item()


@pytest.mark.fast
@pytest.mark.parametrize(("token_count", "window"), [(1 + _Tiny.TEMPLATE_WORDS, 80), (80, 80), (81, 160), (200, 240)])
def test_the_window_is_the_prompt_rounded_up_to_a_multiple_of_80(token_count, window):
    tokenizer = _Tiny.tokenizer()

    input_ids, mask = Flux3PromptEncoder.tokenize(_Tiny.prompt(token_count), tokenizer, max_sequence_length=8192)

    assert input_ids.shape == (1, window) and mask.shape == (1, window)
    assert window % Flux3PromptEncoder.PAD_MULTIPLE == 0
    assert mask.tolist() == [[1] * token_count + [0] * (window - token_count)]
    assert input_ids[0, token_count:].tolist() == [_WordTokenizer.PAD_ID] * (window - token_count)


@pytest.mark.fast
def test_the_window_is_capped_at_the_maximum_sequence_length():
    tokenizer = _Tiny.tokenizer()

    capped_round_up, capped_mask = Flux3PromptEncoder.tokenize(_Tiny.prompt(100), tokenizer, max_sequence_length=120)
    truncated, truncated_mask = Flux3PromptEncoder.tokenize(_Tiny.prompt(300), tokenizer, max_sequence_length=200)

    assert capped_round_up.shape == (1, 120)
    assert int(capped_mask.sum()) == 100
    assert truncated.shape == (1, 200)
    assert int(truncated_mask.sum()) == 200


@pytest.mark.fast
def test_the_prompt_is_one_user_turn_with_the_generation_prompt():
    tokenizer = _Tiny.tokenizer()

    Flux3PromptEncoder.tokenize("a red kite over dunes", tokenizer, max_sequence_length=8192)

    assert tokenizer.tokenizer.chat_calls == [([{"role": "user", "content": "a red kite over dunes"}], False, True)]


@pytest.mark.fast
def test_a_list_of_prompts_is_refused():
    with pytest.raises(ValueError, match="one prompt"):
        Flux3PromptEncoder.tokenize(["a", "b"], _Tiny.tokenizer(), max_sequence_length=8192)


@pytest.mark.fast
def test_text_ids_advance_on_the_last_axis_only_in_float32():
    _, ids = Flux3PromptEncoder.encode_prompt(_Tiny.prompt(9), _Tiny.tokenizer(), _CountingEncoder(), 8192)

    assert ids.dtype == mx.float32
    assert ids.shape == (80, 4)
    assert ids[:4].tolist() == [[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 2], [0, 0, 0, 3]]


@pytest.mark.fast
def test_a_cached_prompt_is_encoded_once_and_returned_as_stored():
    encoder, tokenizer, cache = _CountingEncoder(), _Tiny.tokenizer(), {}

    first = Flux3PromptEncoder.encode_prompt("a red kite", tokenizer, encoder, 8192, prompt_cache=cache)
    second = Flux3PromptEncoder.encode_prompt("a red kite", tokenizer, encoder, 8192, prompt_cache=cache)

    assert len(encoder.prompts) == 1
    assert second[0] is first[0] and second[1] is first[1]


@pytest.mark.fast
def test_the_cache_key_includes_the_sequence_cap():
    encoder, tokenizer, cache = _CountingEncoder(), _Tiny.tokenizer(), {}

    Flux3PromptEncoder.encode_prompt("a red kite", tokenizer, encoder, 8192, prompt_cache=cache)
    Flux3PromptEncoder.encode_prompt("a red kite", tokenizer, encoder, 160, prompt_cache=cache)

    assert len(encoder.prompts) == 2
    assert len(cache) == 2


@pytest.mark.fast
def test_the_cache_keeps_the_shared_bound_and_evicts_the_least_recently_used_prompt():
    encoder, tokenizer, cache = _CountingEncoder(), _Tiny.tokenizer(), {}
    bound = PromptCache.MAX_ENTRIES
    assert bound == 8

    for index in range(bound):
        Flux3PromptEncoder.encode_prompt(f"prompt {index}", tokenizer, encoder, 8192, prompt_cache=cache)
    # A hit makes "prompt 0" the most recent, so the next new prompt evicts "prompt 1".
    Flux3PromptEncoder.encode_prompt("prompt 0", tokenizer, encoder, 8192, prompt_cache=cache)
    Flux3PromptEncoder.encode_prompt("prompt new", tokenizer, encoder, 8192, prompt_cache=cache)

    assert len(cache) == bound
    assert len(encoder.prompts) == bound + 1
    Flux3PromptEncoder.encode_prompt("prompt 0", tokenizer, encoder, 8192, prompt_cache=cache)
    assert len(encoder.prompts) == bound + 1
    Flux3PromptEncoder.encode_prompt("prompt 1", tokenizer, encoder, 8192, prompt_cache=cache)
    assert len(encoder.prompts) == bound + 2


@pytest.mark.fast
def test_without_a_cache_every_call_encodes():
    encoder, tokenizer = _CountingEncoder(), _Tiny.tokenizer()

    Flux3PromptEncoder.encode_prompt("a red kite", tokenizer, encoder, 8192)
    Flux3PromptEncoder.encode_prompt("a red kite", tokenizer, encoder, 8192)

    assert len(encoder.prompts) == 2


@pytest.mark.fast
def test_encode_prompt_stacks_the_eight_layers_in_bfloat16_with_padded_positions():
    encoder = _Tiny.encoder(num_hidden_layers=32)
    tokenizer = _Tiny.tokenizer()
    prompt = _Tiny.prompt(30)

    tokens, text_ids = Flux3PromptEncoder.encode_prompt(prompt, tokenizer, encoder, max_sequence_length=8192)
    input_ids, mask = Flux3PromptEncoder.tokenize(prompt, tokenizer, max_sequence_length=8192)
    expected = encoder.get_prompt_embeds(
        input_ids,
        mask,
        hidden_state_layers=Flux3PromptEncoder.OUTPUT_LAYERS,
        position_ids=Flux3PromptEncoder.positions(mask),
    ).astype(mx.bfloat16)

    assert Flux3PromptEncoder.OUTPUT_LAYERS == tuple(range(4, 33, 4))
    assert tokens.shape == (1, 80, len(Flux3PromptEncoder.OUTPUT_LAYERS) * 16)
    assert tokens.dtype == mx.bfloat16
    assert mx.array_equal(tokens, expected).item()
    assert text_ids.shape == (80, 4)
    assert text_ids[:, 3].tolist() == list(range(80))
    assert math.isclose(float(text_ids[:, :3].abs().sum()), 0.0)


@pytest.mark.fast
def test_the_shared_cache_moves_a_hit_to_the_end_and_drops_the_oldest_entry():
    cache: dict[str, int] = {}
    for index in range(PromptCache.MAX_ENTRIES):
        assert PromptCache.put(cache, f"prompt {index}", index) == index

    assert PromptCache.get(cache, "prompt 0") == 0
    PromptCache.put(cache, "prompt new", -1)

    assert len(cache) == PromptCache.MAX_ENTRIES
    assert list(cache)[-2:] == ["prompt 0", "prompt new"]
    assert PromptCache.get(cache, "prompt 1") is None
    assert "prompt 1" not in cache


@pytest.mark.fast
def test_the_shared_cache_without_a_dict_stores_nothing():
    assert PromptCache.get(None, "prompt") is None
    assert PromptCache.put(None, "prompt", 3) == 3
