import os

import mlx.core as mx
import numpy as np
import PIL.Image
import pytest

from mflux.callbacks.callback_registry import CallbackRegistry
from mflux.models.common.config.config import Config
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.vae.tiling_config import TilingConfig
from mflux.models.common.weights.loading.weight_loader import WeightLoader
from mflux.models.flux3.flux3_initializer import Flux3Initializer
from mflux.models.flux3.latent_creator.flux3_latent_creator import Flux3LatentCreator
from mflux.models.flux3.model.flux3_transformer.flux3_transformer import Flux3Transformer
from mflux.models.flux3.variants.flux3_klein import Flux3Klein
from mflux.models.flux3.weights.flux3_weight_definition import Flux3WeightDefinition
from mflux.utils.exceptions import ModelConfigError, StopImageGenerationException
from mflux.utils.generated_image import GeneratedImage
from mflux.utils.prompt_cache import PromptCache

SIGMAS_16_STEPS = [
    1.0,
    0.99047166,
    0.97980207,
    0.96777314,
    0.9541074,
    0.9384464,
    0.9203186,
    0.8990919,
    0.8738966,
    0.8435055,
    0.8061264,
    0.7590361,
    0.6978852,
    0.6152707,
    0.4974874,
    0.3160055,
    0.0,
]


class _StubHfTokenizer:
    def __init__(self):
        self.prompts = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        self.prompts.append(messages[0]["content"])
        return f"<user>{messages[0]['content']}</user><assistant>"

    def __call__(self, text, truncation=True, max_length=None, padding=None, padding_side=None, return_tensors=None):
        ids = [(ord(character) % 60) + 1 for character in text][:max_length]
        mask = [1] * len(ids)
        if padding == "max_length":
            ids += [0] * (max_length - len(ids))
            mask += [0] * (max_length - len(mask))
        if return_tensors == "np":
            return {"input_ids": np.array([ids], dtype=np.int32), "attention_mask": np.array([mask], dtype=np.int32)}
        return {"input_ids": ids, "attention_mask": mask}


class _StubTokenizer:
    def __init__(self):
        self.tokenizer = _StubHfTokenizer()


class _TinyTextEncoder:
    WIDTH = 32

    def __init__(self):
        self.table = mx.random.normal((64, _TinyTextEncoder.WIDTH), key=mx.random.key(0))
        self.calls = 0
        self.fail = False

    def get_prompt_embeds(self, input_ids, attention_mask=None, hidden_state_layers=(), position_ids=None):
        self.calls += 1
        if self.fail:
            raise RuntimeError("encoding failed")
        return self.table[input_ids]


class _BatchNormStats:
    def __init__(self):
        self.running_mean = mx.zeros((128,))
        self.running_var = mx.ones((128,))
        self.eps = 1e-4


class _TinyVAE:
    # The tiled encode reads these: 32 latent channels, 8 pixels per latent cell.
    latent_channels = 32
    spatial_scale = 8

    def __init__(self):
        self.bn = _BatchNormStats()
        self.encode_calls = 0
        self.fail_decode = False

    def encode(self, image):
        self.encode_calls += 1
        if image.ndim == 5:
            image = image[:, :, 0]
        batch, _, height, width = image.shape
        pooled = image.reshape(batch, 3, height // 8, 8, width // 8, 8).mean(axis=(1, 3, 5))
        return mx.broadcast_to(pooled[:, None], (batch, 32, height // 8, width // 8))

    def decode_packed_latents(self, packed_latents):
        if self.fail_decode:
            raise RuntimeError("decode failed")
        pixels = mx.tanh(packed_latents[:, :3].astype(mx.float32))
        return mx.repeat(mx.repeat(pixels, 16, axis=2), 16, axis=3)


class _RecordingTransformer:
    def __init__(self, flow_map: bool):
        self.inner = Flux3Transformer(
            num_layers=1,
            num_single_layers=2,
            attention_head_dim=8,
            num_attention_heads=2,
            joint_attention_dim=_TinyTextEncoder.WIDTH,
            mlp_ratio=2.0,
            axes_dims_rope=(2, 2, 2, 2),
            flow_map=flow_map,
        )
        self.flow_map = flow_map
        self.calls = []
        self.interrupt_on_call = None
        self.fail_on_call = None

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.interrupt_on_call == len(self.calls):
            raise KeyboardInterrupt
        if self.fail_on_call == len(self.calls):
            raise RuntimeError("transformer failed")
        return self.inner(**kwargs)


class _Events:
    def __init__(self, model):
        self.names = []
        self.text_encoder_calls_at_before_loop = None
        self.vae_encodes_at_before_loop = None
        self.model = model
        original_start = model.callbacks.start

        def start(*args, **kwargs):
            self.names.append("start")
            return original_start(*args, **kwargs)

        model.callbacks.start = start
        model.callbacks.register(self)
        model.callbacks.subscribe_progress(self._on_progress)

    def call_before_loop(self, **kwargs):
        self.names.append("before_loop")
        self.text_encoder_calls_at_before_loop = self.model.text_encoder.calls
        self.vae_encodes_at_before_loop = self.model.vae.encode_calls

    def call_in_loop(self, **kwargs):
        self.names.append("in_loop")

    def call_after_loop(self, **kwargs):
        self.names.append("after_loop")

    def call_interrupt(self, **kwargs):
        self.names.append("interruption")

    def _on_progress(self, event):
        if event.phase in {"complete", "failed", "interrupted"}:
            self.names.append(event.phase)


class _Tiny:
    @staticmethod
    def install(monkeypatch) -> None:
        def fake_init(model, model_config, quantize, model_path=None, lora_paths=None, lora_scales=None):
            model.prompt_cache = {}
            model.root_path = None
            model.model_config = model_config
            model.callbacks = CallbackRegistry()
            model.tiling_config = None
            model.tokenizers = {Flux3WeightDefinition.TOKENIZER_NAME: _StubTokenizer()}
            model.vae = _TinyVAE()
            model.transformer = _RecordingTransformer(flow_map=model_config.transformer_overrides["flow_map"])
            model.text_encoder = _TinyTextEncoder()
            model.bits = None
            model.lora_paths = list(lora_paths or [])
            model.lora_scales = list(lora_scales or [])

        monkeypatch.setattr(Flux3Initializer, "init", staticmethod(fake_init))

    @staticmethod
    def model(monkeypatch, model_config: ModelConfig) -> Flux3Klein:
        _Tiny.install(monkeypatch)
        return Flux3Klein(model_config=model_config)

    @staticmethod
    def open_descriptors() -> int:
        return len(os.listdir("/dev/fd"))

    @staticmethod
    def reference(tmp_path, name: str, size: tuple[int, int]) -> str:
        rng = np.random.default_rng(len(name) + size[0])
        pixels = rng.integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
        path = tmp_path / name
        PIL.Image.fromarray(pixels).save(path)
        return str(path)


@pytest.mark.fast
def test_distilled_text_to_image_returns_a_generated_image_with_one_call_per_step(monkeypatch):
    model = _Tiny.model(monkeypatch, ModelConfig.flux3_image_klein())

    image = model.generate_image(seed=3, prompt="a lighthouse at dusk", num_inference_steps=2, height=64, width=64)

    assert isinstance(image, GeneratedImage)
    assert image.image.size == (64, 64)
    assert (image.width, image.height) == (64, 64)
    calls = model.transformer.calls
    assert len(calls) == 2
    assert all(call["cond_hidden_states"] is None and call["cond_ids"] is None for call in calls)
    assert calls[0]["hidden_states"].shape == (1, 16, 128)
    assert model.text_encoder.calls == 1


@pytest.mark.fast
def test_distilled_passes_the_current_sigma_as_timestep_and_the_next_one_as_target(monkeypatch):
    model = _Tiny.model(monkeypatch, ModelConfig.flux3_image_klein())

    model.generate_image(seed=3, prompt="a lighthouse at dusk", num_inference_steps=2, height=64, width=64)

    sigmas = Config(
        model_config=ModelConfig.flux3_image_klein(),
        num_inference_steps=2,
        height=64,
        width=64,
        scheduler="flow_match_euler_discrete",
    ).scheduler.sigmas.tolist()
    calls = model.transformer.calls
    assert [call["timestep"].tolist() for call in calls] == [[sigmas[0]], [sigmas[1]]]
    assert [call["target_timestep"].tolist() for call in calls] == [[sigmas[1]], [0.0]]
    assert sigmas[0] == pytest.approx(1.0)


@pytest.mark.fast
def test_base_makes_two_calls_per_step_and_records_guidance_and_negative_prompt(monkeypatch):
    model = _Tiny.model(monkeypatch, ModelConfig.flux3_image_klein_base())

    image = model.generate_image(
        seed=3,
        prompt="a lighthouse at dusk",
        num_inference_steps=2,
        height=64,
        width=64,
        negative_prompt="fog",
    )

    calls = model.transformer.calls
    assert len(calls) == 4
    assert all(call["target_timestep"] is None for call in calls)
    assert calls[0]["timestep"].tolist() == calls[1]["timestep"].tolist()
    assert calls[0]["encoder_hidden_states"] is not calls[1]["encoder_hidden_states"]
    assert model.text_encoder.calls == 2
    assert image.guidance == Flux3Klein.DEFAULT_BASE_GUIDANCE
    assert image.negative_prompt == "fog"


@pytest.mark.fast
def test_base_without_negative_prompt_uses_the_empty_prompt_as_unconditional(monkeypatch):
    model = _Tiny.model(monkeypatch, ModelConfig.flux3_image_klein_base())

    model.generate_image(seed=3, prompt="a lighthouse at dusk", num_inference_steps=2, height=64, width=64)

    assert len(model.transformer.calls) == 4
    assert model.tokenizers[Flux3WeightDefinition.TOKENIZER_NAME].tokenizer.prompts == ["a lighthouse at dusk", ""]


@pytest.mark.fast
def test_base_with_guidance_one_makes_one_call_per_step(monkeypatch):
    model = _Tiny.model(monkeypatch, ModelConfig.flux3_image_klein_base())

    model.generate_image(seed=3, prompt="a lighthouse", num_inference_steps=2, height=64, width=64, guidance=1.0)

    assert len(model.transformer.calls) == 2


@pytest.mark.fast
def test_guidance_combination_is_computed_in_float32_and_cast_back(monkeypatch):
    model = _Tiny.model(monkeypatch, ModelConfig.flux3_image_klein_base())
    conditional = mx.full((1, 4, 128), 2.0, dtype=mx.bfloat16)
    unconditional = mx.full((1, 4, 128), 1.0, dtype=mx.bfloat16)
    text = mx.zeros((1, 80, 32))
    empty = mx.ones((1, 80, 32))
    model.transformer = lambda **kwargs: conditional if kwargs["encoder_hidden_states"] is text else unconditional

    velocity = model._velocity(
        latents=mx.zeros((1, 4, 128)),
        latent_ids=mx.zeros((4, 4)),
        text_tokens=text,
        text_ids=mx.zeros((80, 4)),
        uncond_tokens=empty,
        uncond_ids=mx.zeros((80, 4)),
        cond_tokens=None,
        cond_ids=None,
        guidance=3.5,
        timestep=mx.array([1.0]),
        target_timestep=None,
    )

    assert velocity.dtype == mx.bfloat16
    assert np.allclose(np.array(velocity.astype(mx.float32)), 4.5)


@pytest.mark.fast
def test_the_schedule_is_the_shared_scheduler_shifted_by_6_93():
    for side in (256, 2048):
        config = Config(
            model_config=ModelConfig.flux3_image_klein(),
            num_inference_steps=16,
            height=side,
            width=side,
            scheduler="flow_match_euler_discrete",
        )
        assert np.allclose(np.array(config.scheduler.sigmas), SIGMAS_16_STEPS, atol=1e-6)


@pytest.mark.fast
def test_callbacks_run_in_order_with_prompts_encoded_before_the_loop(monkeypatch):
    model = _Tiny.model(monkeypatch, ModelConfig.flux3_image_klein_base())
    events = _Events(model)

    model.generate_image(seed=3, prompt="a lighthouse", num_inference_steps=2, height=64, width=64)

    assert events.names == ["start", "before_loop", "in_loop", "in_loop", "after_loop", "complete"]
    assert events.text_encoder_calls_at_before_loop == 2


@pytest.mark.fast
def test_a_keyboard_interrupt_reports_the_interruption_then_stops(monkeypatch):
    model = _Tiny.model(monkeypatch, ModelConfig.flux3_image_klein())
    events = _Events(model)
    model.transformer.interrupt_on_call = 2

    with pytest.raises(StopImageGenerationException):
        model.generate_image(seed=3, prompt="a lighthouse", num_inference_steps=2, height=64, width=64)

    assert events.names == ["start", "before_loop", "in_loop", "interrupted", "interruption"]


@pytest.mark.fast
def test_a_decode_error_reports_failed_and_propagates(monkeypatch):
    model = _Tiny.model(monkeypatch, ModelConfig.flux3_image_klein())
    events = _Events(model)
    model.vae.fail_decode = True

    with pytest.raises(RuntimeError, match="decode failed"):
        model.generate_image(seed=3, prompt="a lighthouse", num_inference_steps=2, height=64, width=64)

    assert events.names[-2:] == ["after_loop", "failed"]


@pytest.mark.fast
def test_an_error_in_the_loop_propagates_without_a_terminal_event_as_in_flux2(monkeypatch):
    # FLUX.2 Klein catches only KeyboardInterrupt in its loop and reports failed for the decode alone.
    model = _Tiny.model(monkeypatch, ModelConfig.flux3_image_klein())
    events = _Events(model)
    model.transformer.fail_on_call = 2

    with pytest.raises(RuntimeError, match="transformer failed"):
        model.generate_image(seed=3, prompt="a lighthouse", num_inference_steps=2, height=64, width=64)

    assert events.names == ["start", "before_loop", "in_loop"]


@pytest.mark.fast
def test_an_error_while_encoding_propagates_before_any_callback_as_in_flux2(monkeypatch):
    # FLUX.2 Klein encodes before it starts the callbacks, so an encoding error reaches none of them.
    model = _Tiny.model(monkeypatch, ModelConfig.flux3_image_klein())
    events = _Events(model)
    model.text_encoder.fail = True

    with pytest.raises(RuntimeError, match="encoding failed"):
        model.generate_image(seed=3, prompt="a lighthouse", num_inference_steps=2, height=64, width=64)

    assert events.names == []
    assert model.transformer.calls == []


@pytest.mark.fast
def test_the_text_encoder_and_transformer_can_be_dropped_around_the_loop(monkeypatch):
    model = _Tiny.model(monkeypatch, ModelConfig.flux3_image_klein_base())

    class _DropComponents:
        def call_before_loop(self, **kwargs):
            model.text_encoder = None

        def call_after_loop(self, **kwargs):
            model.transformer = None

    model.callbacks.register(_DropComponents())

    image = model.generate_image(seed=3, prompt="a lighthouse", num_inference_steps=2, height=64, width=64)

    assert image.image.size == (64, 64)


@pytest.mark.fast
def test_noise_comes_from_the_latent_creator_at_call_time(monkeypatch):
    model = _Tiny.model(monkeypatch, ModelConfig.flux3_image_klein())
    requested = []

    def exported_noise(seed, height, width):
        requested.append((seed, height, width))
        return mx.zeros((1, (height // 16) * (width // 16), 128))

    monkeypatch.setattr(Flux3LatentCreator, "create_noise", staticmethod(exported_noise))

    model.generate_image(seed=9, prompt="a lighthouse", num_inference_steps=2, height=64, width=32)

    assert requested == [(9, 64, 32)]
    assert np.array(model.transformer.calls[0]["hidden_states"]).max() == 0.0


@pytest.mark.fast
def test_size_defaults_to_1024_square_without_references(monkeypatch):
    model = _Tiny.model(monkeypatch, ModelConfig.flux3_image_klein())
    events = _Events(model)
    # Stop at the first step: only the canvas the run starts on matters here.
    model.transformer.interrupt_on_call = 1
    sizes = []

    def noise(seed, height, width):
        sizes.append((width, height))
        return mx.zeros((1, (height // 16) * (width // 16), 128))

    monkeypatch.setattr(Flux3LatentCreator, "create_noise", staticmethod(noise))

    with pytest.raises(StopImageGenerationException):
        model.generate_image(seed=1, prompt="a lighthouse", num_inference_steps=2)

    assert sizes == [(1024, 1024)]
    assert "interrupted" in events.names


@pytest.mark.fast
def test_one_reference_runs_on_its_canvas_and_crops_back_to_the_fitted_box(monkeypatch, tmp_path):
    model = _Tiny.model(monkeypatch, ModelConfig.flux3_image_klein())
    events = _Events(model)
    reference = _Tiny.reference(tmp_path, "street.png", (40, 56))

    image = model.generate_image(seed=3, prompt="the street at night", num_inference_steps=2, image_paths=[reference])

    assert image.image.size == (40, 56)
    assert (image.width, image.height) == (40, 56)
    assert image.image_paths == [reference]
    call = model.transformer.calls[0]
    assert call["hidden_states"].shape == (1, 16, 128)
    assert call["cond_hidden_states"].shape == (1, 16, 128)
    assert set(np.array(call["cond_ids"])[:, 3].tolist()) == {-1.0}
    assert events.vae_encodes_at_before_loop == 1


@pytest.mark.fast
def test_one_reference_with_another_size_keeps_that_size(monkeypatch, tmp_path):
    model = _Tiny.model(monkeypatch, ModelConfig.flux3_image_klein())
    reference = _Tiny.reference(tmp_path, "street.png", (40, 56))

    image = model.generate_image(
        seed=3, prompt="the street", num_inference_steps=2, width=96, height=64, image_paths=[reference]
    )

    assert image.image.size == (96, 64)


@pytest.mark.fast
def test_several_references_each_get_their_own_layer_and_the_first_sets_the_canvas(monkeypatch, tmp_path):
    model = _Tiny.model(monkeypatch, ModelConfig.flux3_image_klein())
    first = _Tiny.reference(tmp_path, "first.png", (64, 48))
    second = _Tiny.reference(tmp_path, "second.png", (32, 32))

    image = model.generate_image(seed=3, prompt="both together", num_inference_steps=2, image_paths=[first, second])

    assert image.image.size == (64, 48)
    cond_ids = np.array(model.transformer.calls[0]["cond_ids"])
    assert cond_ids.shape == (12 + 4, 4)
    assert cond_ids[:12, 3].tolist() == [-1.0] * 12
    assert cond_ids[12:, 3].tolist() == [-2.0] * 4


@pytest.mark.fast
@pytest.mark.parametrize(
    ("model_config", "request_kwargs", "message"),
    [
        (ModelConfig.flux3_image_klein(), {"guidance": 3.5}, "without classifier-free guidance"),
        (ModelConfig.flux3_image_klein(), {"negative_prompt": "fog"}, "no negative prompt"),
        (ModelConfig.flux3_image_klein_base(), {"negative_prompt": "fog", "guidance": 1.0}, "guidance other than"),
        (ModelConfig.flux3_image_klein(), {"width": 72, "height": 64}, "multiple of 16"),
        (ModelConfig.flux3_image_klein(), {"num_inference_steps": 1}, "at least 2 inference steps"),
        (ModelConfig.flux3_image_klein_base(), {"guidance": 0.5}, "at least 1.0"),
        (ModelConfig.flux3_image_klein_base(), {"guidance": -2.0}, "at least 1.0"),
    ],
)
def test_refused_requests_raise_before_anything_is_encoded(monkeypatch, model_config, request_kwargs, message):
    model = _Tiny.model(monkeypatch, model_config)

    with pytest.raises(ValueError, match=message):
        model.generate_image(seed=1, prompt="a lighthouse", **{"height": 64, "width": 64, **request_kwargs})

    assert model.text_encoder.calls == 0
    assert model.transformer.calls == []


@pytest.mark.fast
def test_more_than_ten_references_are_refused_before_any_image_is_opened(monkeypatch):
    model = _Tiny.model(monkeypatch, ModelConfig.flux3_image_klein())

    with pytest.raises(ValueError, match="at most 10 reference images"):
        model.generate_image(seed=1, prompt="a lighthouse", image_paths=[f"missing-{i}.png" for i in range(11)])

    assert model.vae.encode_calls == 0


@pytest.mark.fast
def test_distilled_accepts_guidance_one():
    Flux3Klein.validate_request(model_config=ModelConfig.flux3_image_klein(), guidance=1.0)


@pytest.mark.fast
def test_a_missing_lora_file_is_refused_before_any_weight_loads(monkeypatch):
    def no_load(*args, **kwargs):
        raise AssertionError("weights were loaded")

    monkeypatch.setattr(WeightLoader, "load", staticmethod(no_load))

    with pytest.raises((ValueError, FileNotFoundError), match="style.safetensors"):
        Flux3Klein(model_config=ModelConfig.flux3_image_klein(), lora_paths=["style.safetensors"])


@pytest.mark.fast
def test_a_repeated_prompt_is_encoded_once(monkeypatch):
    model = _Tiny.model(monkeypatch, ModelConfig.flux3_image_klein())

    model.generate_image(seed=1, prompt="a lighthouse", num_inference_steps=2, height=64, width=64)
    model.generate_image(seed=2, prompt="a lighthouse", num_inference_steps=2, height=64, width=64)

    assert model.text_encoder.calls == 1


@pytest.mark.fast
def test_the_prompt_cache_is_bounded(monkeypatch):
    model = _Tiny.model(monkeypatch, ModelConfig.flux3_image_klein())
    bound = PromptCache.MAX_ENTRIES
    # Stop at the first step: only the prompt encoding matters here.
    model.transformer.interrupt_on_call = 1

    for index in range(bound + 3):
        model.transformer.calls = []
        with pytest.raises(StopImageGenerationException):
            model.generate_image(seed=1, prompt=f"scene {index}", num_inference_steps=2, height=64, width=64)

    assert len(model.prompt_cache) == bound
    assert model.text_encoder.calls == bound + 3


@pytest.mark.fast
def test_references_given_by_path_leave_no_file_open(monkeypatch, tmp_path):
    model = _Tiny.model(monkeypatch, ModelConfig.flux3_image_klein())
    frames = [PIL.Image.fromarray(np.full((64, 48, 3), value, dtype=np.uint8)) for value in (10, 200)]
    path = tmp_path / "two-frames.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:])
    before = _Tiny.open_descriptors()

    image = model.generate_image(seed=3, prompt="the scene", num_inference_steps=2, image_paths=[path])

    assert _Tiny.open_descriptors() == before
    assert image.image.size == (48, 64)


@pytest.mark.fast
def test_an_unreadable_reference_is_named_before_anything_is_encoded(monkeypatch, tmp_path):
    model = _Tiny.model(monkeypatch, ModelConfig.flux3_image_klein())
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not an image")

    with pytest.raises(ValueError, match="not a readable image: .*broken.png"):
        model.generate_image(seed=3, prompt="the scene", num_inference_steps=2, image_paths=[broken])

    assert model.text_encoder.calls == 0
    assert model.vae.encode_calls == 0


@pytest.mark.fast
@pytest.mark.parametrize("model_config", [ModelConfig.flux2_klein_4b(), ModelConfig.dev()])
def test_a_config_that_is_not_flux3_is_refused_before_anything_loads(monkeypatch, model_config):
    def no_load(*args, **kwargs):
        raise AssertionError("weights were loaded")

    monkeypatch.setattr(WeightLoader, "load", staticmethod(no_load))

    with pytest.raises(ModelConfigError, match="is not a FLUX.3 Image Klein model"):
        Flux3Klein(model_config=model_config)
    with pytest.raises(ModelConfigError, match="is not a FLUX.3 Image Klein model"):
        Flux3Klein.validate_request(model_config=model_config)


@pytest.mark.fast
def test_base_accepts_guidance_one_as_no_classifier_free_guidance():
    Flux3Klein.validate_request(model_config=ModelConfig.flux3_image_klein_base(), guidance=1.0)


@pytest.mark.fast
def test_the_cropped_size_recorded_in_metadata_replays_the_edit(monkeypatch, tmp_path):
    model = _Tiny.model(monkeypatch, ModelConfig.flux3_image_klein())
    reference = _Tiny.reference(tmp_path, "street.png", (40, 56))
    first = model.generate_image(seed=3, prompt="the street", num_inference_steps=2, image_paths=[reference])
    first_tokens = model.transformer.calls[0]["hidden_states"]

    replay = model.generate_image(
        seed=3,
        prompt="the street",
        num_inference_steps=2,
        width=first.width,
        height=first.height,
        image_paths=[reference],
    )

    assert (first.width, first.height) == (replay.width, replay.height) == (40, 56)
    assert replay.image.size == (40, 56)
    assert model.transformer.calls[2]["hidden_states"].shape == first_tokens.shape == (1, 16, 128)
    np.testing.assert_array_equal(np.asarray(replay.image), np.asarray(first.image))


@pytest.mark.fast
@pytest.mark.parametrize(
    ("sizes", "width", "height"),
    [([(40, 56)], 40, 64), ([(40, 56)], 56, 40), ([(40, 56), (40, 56)], 40, 56), ([], 40, 56)],
)
def test_any_other_size_off_the_grid_is_refused_before_anything_is_encoded(monkeypatch, tmp_path, sizes, width, height):
    model = _Tiny.model(monkeypatch, ModelConfig.flux3_image_klein())
    references = [_Tiny.reference(tmp_path, f"reference-{index}.png", size) for index, size in enumerate(sizes)]

    with pytest.raises(ValueError, match="multiple of 16"):
        model.generate_image(
            seed=3, prompt="the street", num_inference_steps=2, width=width, height=height, image_paths=references
        )

    assert model.text_encoder.calls == 0
    assert model.vae.encode_calls == 0


@pytest.mark.fast
def test_the_tiled_reference_encode_of_low_ram_gives_the_untiled_tokens(monkeypatch, tmp_path):
    # A reference canvas wider than one 512-pixel tile is encoded in overlapping tiles under --low-ram.
    reference = _Tiny.reference(tmp_path, "wide.png", (600, 520))
    tokens = {}
    for tiling_config in (None, TilingConfig()):
        model = _Tiny.model(monkeypatch, ModelConfig.flux3_image_klein())
        model.tiling_config = tiling_config
        model.transformer.interrupt_on_call = 1
        with pytest.raises(StopImageGenerationException):
            model.generate_image(seed=3, prompt="the scene", num_inference_steps=2, image_paths=[reference])
        tokens[tiling_config is None] = (model.transformer.calls[0]["cond_hidden_states"], model.vae.encode_calls)

    (plain, plain_encodes), (tiled, tiled_encodes) = tokens[True], tokens[False]
    assert plain.shape == tiled.shape == (1, (528 // 16) * (608 // 16), 128)
    assert (plain_encodes, tiled_encodes) == (1, 4)
    assert mx.allclose(tiled.astype(mx.float32), plain.astype(mx.float32), atol=1e-2).item()
