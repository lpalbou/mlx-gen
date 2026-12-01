import math

import mlx.core as mx
import numpy as np
import pytest

from mflux import get_model_capabilities, resolve_generation_plan, resolve_generation_runtime
from mflux.models.common.config import Config, ModelConfig
from mflux.models.common.config.inference_defaults import default_inference_steps
from mflux.models.common.config.model_config import AVAILABLE_MODELS
from mflux.models.common.resolution.config_resolution import ConfigResolution
from mflux.task_inference import (
    CAPABILITIES_SCHEMA_VERSION,
    TaskInferenceError,
    _infer_family,
    _is_flux2,
    _is_flux2_klein_base,
    _model_key,
)
from mflux.utils.exceptions import ModelConfigError

DISTILLED_ID = "black-forest-labs/flux-3-image-klein"
BASE_ID = "black-forest-labs/flux-3-image-klein-base"
FLUX3_KEYS = ("flux3-image-klein", "flux3-image-klein-base")

# (model id, catalog key it must resolve to, identity source)
FLUX3_IDS = [
    (DISTILLED_ID, "flux3-image-klein", "catalog"),
    (BASE_ID, "flux3-image-klein-base", "catalog"),
    ("flux3-image-klein", "flux3-image-klein", "catalog"),
    ("flux3-klein-base", "flux3-image-klein-base", "catalog"),
    ("AbstractFramework/flux-3-image-klein-8bit", "flux3-image-klein", "official_prepared"),
    ("AbstractFramework/flux-3-image-klein-base-8bit", "flux3-image-klein-base", "official_prepared"),
    ("AbstractFramework/flux-3-image-klein-4bit", "flux3-image-klein", "official_prepared"),
    ("AbstractFramework/flux-3-image-klein-base-4bit", "flux3-image-klein-base", "official_prepared"),
    ("AbstractFramework/flux-3-image-klein-bf16", "flux3-image-klein", "official_prepared"),
    ("AbstractFramework/flux-3-image-klein-base-bf16", "flux3-image-klein-base", "official_prepared"),
    ("unsloth/flux-3-image-klein", "flux3-image-klein", "infer_substring"),
    ("/opt/neutral-store/checkpoints/flux-3-image-klein-8bit", "flux3-image-klein", "infer_substring"),
    ("/opt/neutral-store/checkpoints/flux-3-image-klein-base-8bit", "flux3-image-klein-base", "infer_substring"),
]

# Names that resolved before FLUX.3 existed, with the entry they resolve to.
EXISTING_IDS = [
    ("black-forest-labs/FLUX.2-klein-4B", "flux2-klein-4b"),
    ("black-forest-labs/FLUX.2-klein-9B", "flux2-klein-9b"),
    ("black-forest-labs/FLUX.2-klein-base-4B", "flux2-klein-base-4b"),
    ("black-forest-labs/FLUX.2-klein-base-9B", "flux2-klein-base-9b"),
    ("flux2-klein", "flux2-klein-4b"),
    ("AbstractFramework/flux.2-klein-4b-8bit", "flux2-klein-4b"),
    ("AbstractFramework/flux.2-klein-9b-4bit", "flux2-klein-9b"),
    ("AbstractFramework/flux.2-klein-base-4b-8bit", "flux2-klein-base-4b"),
    ("unsloth/FLUX.2-klein-4B", "flux2-klein-4b"),
    ("/opt/neutral-store/checkpoints/flux2-klein-base-9b-8bit", "flux2-klein-base-9b"),
    ("prism-ml/bonsai-image-ternary-4B-mlx-2bit", "bonsai-image-ternary"),
    ("prism-ml/bonsai-image-binary-4B-mlx-1bit", "bonsai-image-binary"),
    ("black-forest-labs/FLUX.1-dev", "dev"),
    ("black-forest-labs/FLUX.1-schnell", "schnell"),
    ("black-forest-labs/FLUX.1-Krea-dev", "krea-dev"),
]

FLUX2_DISTILLED_ROWS = (
    "flux2.text",
    "flux2.latent",
    "flux2.edit",
    "flux2.inpaint",
    "flux2.reframe",
    "flux2.outpaint",
    "flux2.multi-reference",
)


class _Expected:
    @staticmethod
    def shifted_grid(num_steps: int) -> np.ndarray:
        s = np.linspace(1.0, 1.0 / num_steps, num_steps, dtype=np.float64)
        return 6.93 * s / (1.0 + 5.93 * s)

    @staticmethod
    def entry_key(config: ModelConfig) -> str:
        return next(
            key
            for key, entry in AVAILABLE_MODELS.items()
            if entry.model_name == (config.base_model or config.model_name)
        )

    @staticmethod
    def family_of(model: str) -> str | None:
        config = ConfigResolution.resolve(model)
        key = _model_key(config.base_model, *sorted(config.aliases), ConfigResolution.identifying_name(model))
        return _infer_family(set(config.aliases), key)


@pytest.mark.fast
def test_catalog_entries_carry_the_flux3_values():
    distilled = ModelConfig.flux3_image_klein()
    base = ModelConfig.flux3_image_klein_base()

    assert distilled is AVAILABLE_MODELS["flux3-image-klein"]
    assert base is AVAILABLE_MODELS["flux3-image-klein-base"]
    assert distilled.model_name == DISTILLED_ID
    assert base.model_name == BASE_ID
    assert distilled.aliases == ["flux3-image-klein", "flux3-klein", "flux-3-image-klein"]
    assert base.aliases == ["flux3-image-klein-base", "flux3-klein-base", "flux-3-image-klein-base"]
    assert distilled.supports_guidance is False
    assert base.supports_guidance is True
    assert distilled.transformer_overrides == {"flow_map": True}
    assert base.transformer_overrides == {"flow_map": False}
    for entry in (distilled, base):
        assert entry.base_model is None
        assert entry.text_encoder_overrides == {
            "hidden_size": 2560,
            "intermediate_size": 9728,
            "num_hidden_layers": 32,
            "rope_theta": 5000000.0,
        }
        assert entry.max_sequence_length == 8192
        assert entry.requires_sigma_shift is True
        assert entry.sigma_base_shift == entry.sigma_max_shift == math.log(6.93)
        assert entry.sigma_shift_terminal is None
        assert entry.num_train_steps is None
    assert distilled.text_encoder_overrides is not base.text_encoder_overrides


@pytest.mark.fast
def test_catalog_priorities_sit_above_every_other_entry():
    others = [entry.priority for key, entry in AVAILABLE_MODELS.items() if key not in FLUX3_KEYS]
    distilled = ModelConfig.flux3_image_klein()
    base = ModelConfig.flux3_image_klein_base()

    assert distilled.priority > max(others)
    assert base.priority == distilled.priority + 1


@pytest.mark.fast
@pytest.mark.parametrize(("model", "entry_key", "identity_source"), FLUX3_IDS)
def test_flux3_names_resolve_to_their_own_entry(model: str, entry_key: str, identity_source: str):
    resolved = ConfigResolution.resolve_with_source(model)

    assert _Expected.entry_key(resolved.model_config) == entry_key
    assert resolved.identity_source == identity_source
    assert _Expected.family_of(model) == "flux3"


@pytest.mark.fast
@pytest.mark.parametrize(("model", "entry_key"), EXISTING_IDS)
def test_names_that_resolved_before_still_resolve_to_the_same_entry(model: str, entry_key: str):
    config = ConfigResolution.resolve(model)

    assert _Expected.entry_key(config) == entry_key
    assert _Expected.family_of(model) != "flux3"


@pytest.mark.fast
def test_flux3_aliases_and_existing_aliases_do_not_contain_each_other():
    flux3_aliases = {alias.lower() for key in FLUX3_KEYS for alias in AVAILABLE_MODELS[key].inference_aliases}
    existing_names = {
        name.lower()
        for key, entry in AVAILABLE_MODELS.items()
        if key not in FLUX3_KEYS
        for name in (entry.model_name, *entry.aliases, *entry.inference_aliases)
    }
    existing_aliases = {
        alias.lower()
        for key, entry in AVAILABLE_MODELS.items()
        if key not in FLUX3_KEYS
        for alias in entry.inference_aliases
        if alias
    }
    flux3_ids = [
        DISTILLED_ID,
        BASE_ID,
        "AbstractFramework/flux-3-image-klein-8bit",
        "AbstractFramework/flux-3-image-klein-base-8bit",
        "unsloth/flux-3-image-klein",
    ]

    assert not [(alias, name) for alias in flux3_aliases for name in existing_names if alias in name]
    assert not [(alias, name) for alias in existing_aliases for name in flux3_ids if alias in name.lower()]


@pytest.mark.fast
def test_default_steps_are_16_distilled_and_50_base():
    assert default_inference_steps(ModelConfig.flux3_image_klein()) == 16
    assert default_inference_steps(ModelConfig.flux3_image_klein_base()) == 50
    assert default_inference_steps(ModelConfig.from_name("AbstractFramework/flux-3-image-klein-8bit")) == 16
    assert default_inference_steps(ModelConfig.from_name("AbstractFramework/flux-3-image-klein-base-8bit")) == 50
    assert Config(model_config=ModelConfig.flux3_image_klein(), height=256, width=256).num_inference_steps == 16
    assert Config(model_config=ModelConfig.flux3_image_klein_base(), height=256, width=256).num_inference_steps == 50


@pytest.mark.fast
@pytest.mark.parametrize("entry_key", FLUX3_KEYS)
@pytest.mark.parametrize("size", [256, 2048])
def test_sigma_grid_is_the_constant_6_93_shift_at_every_canvas(entry_key: str, size: int):
    config = Config(
        model_config=AVAILABLE_MODELS[entry_key],
        num_inference_steps=16,
        height=size,
        width=size,
        scheduler="flow_match_euler_discrete",
    )
    sigmas = np.array(config.scheduler.sigmas.astype(mx.float32))

    assert sigmas.shape == (17,)
    np.testing.assert_allclose(sigmas[:-1], _Expected.shifted_grid(16), rtol=0, atol=1e-6)
    np.testing.assert_allclose(sigmas[:3], [1.0, 0.99047166, 0.97980207], rtol=0, atol=1e-6)
    assert abs(float(sigmas[15]) - 0.3160055) < 1e-6
    assert float(sigmas[16]) == 0.0


@pytest.mark.fast
@pytest.mark.parametrize(
    "model",
    [
        DISTILLED_ID,
        BASE_ID,
        "AbstractFramework/flux-3-image-klein-8bit",
        "AbstractFramework/flux-3-image-klein-base-8bit",
        "AbstractFramework/flux-3-image-klein-bf16",
        "AbstractFramework/flux-3-image-klein-base-bf16",
        "unsloth/flux-3-image-klein",
    ],
)
def test_capabilities_name_flux3_and_its_three_rows(model: str):
    capabilities = get_model_capabilities(model=model)
    rows = {row.id: row for row in capabilities.capabilities}

    assert capabilities.schema_version == CAPABILITIES_SCHEMA_VERSION == 17
    assert capabilities.family == "flux3"
    assert capabilities.label == "FLUX.3"
    assert list(rows) == ["flux3.text", "flux3.edit", "flux3.multi-reference"]
    assert (rows["flux3.text"].min_images, rows["flux3.text"].max_images) == (0, 0)
    assert (rows["flux3.edit"].min_images, rows["flux3.edit"].max_images) == (1, 1)
    assert (rows["flux3.multi-reference"].min_images, rows["flux3.multi-reference"].max_images) == (2, 10)
    for row in rows.values():
        assert row.handler_id == "flux3.generate"
        assert row.default_for_task is True
        assert row.dimension_multiple == 16
        assert (row.supports_lora, row.lora_status, row.lora_target_roles) == (
            True,
            "mapped-unvalidated",
            ("transformer",),
        )
        assert row.lora_validation_profile is None
        assert not (row.supports_mask or row.supports_image_strength or row.supports_outpaint or row.supports_reframe)
        assert (row.canvas_policies, row.default_canvas_policy, row.resize_modes) == ((), None, ())
        assert (row.min_reference_images, row.max_reference_images) == (0, 0)
        assert row.supports_flow_shift is False


@pytest.mark.fast
@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (DISTILLED_ID, False),
        ("AbstractFramework/flux-3-image-klein-8bit", False),
        ("unsloth/flux-3-image-klein", False),
        (BASE_ID, True),
        ("AbstractFramework/flux-3-image-klein-base-8bit", True),
        ("/opt/neutral-store/checkpoints/flux-3-image-klein-base-8bit", True),
    ],
)
def test_guidance_and_negative_prompt_follow_the_entry(model: str, expected: bool):
    for row in get_model_capabilities(model=model).capabilities:
        assert row.supports_guidance is expected
        assert row.supports_negative_prompt is expected


@pytest.mark.fast
def test_flux2_predicates_decline_a_flux3_identity():
    for key in FLUX3_KEYS:
        entry = AVAILABLE_MODELS[key]
        model_key = _model_key(entry.base_model, *sorted(entry.aliases), entry.model_name)
        assert not _is_flux2(set(entry.aliases), model_key)
        assert not _is_flux2_klein_base(set(entry.aliases), model_key)


@pytest.mark.fast
def test_flux3_is_read_from_the_resolved_aliases_never_from_the_name():
    assert ModelConfig.has_flux3_aliases(AVAILABLE_MODELS["flux3-image-klein"].aliases)
    assert ModelConfig.has_flux3_aliases({"flux-3-image-klein-base"})
    assert not ModelConfig.has_flux3_aliases(set())
    assert not ModelConfig.has_flux3_aliases({"flux2-klein-4b"})
    # An explicit --base-model names the entry, whatever the folder is called.
    assert not ModelConfig.has_flux3_aliases(
        ModelConfig.from_name("/models/flux-3-image-klein-copy", base_model="flux2-klein-4b").aliases
    )
    assert ModelConfig.has_flux3_aliases(
        ModelConfig.from_name("/models/qwen-image-copy", base_model="flux3-image-klein-base").aliases
    )


@pytest.mark.fast
@pytest.mark.parametrize(
    ("model", "base_model", "family"),
    [
        ("/models/klein-flux-3d-finetune", "flux2-klein-4b", "flux2"),
        ("/models/my-flux-32bit-export", "flux2-klein-base-9b", "flux2"),
        ("someone/z-image-turbo-flux-3d-merge", None, "z-image"),
        ("someone/ernie-image-turbo-flux.3-style", None, "ernie-image"),
        ("/models/fibo-flux-3d", "fibo", "fibo"),
    ],
)
def test_flux3_text_in_another_familys_name_keeps_that_family(model: str, base_model: str | None, family: str):
    config = ModelConfig.from_name(model, base_model=base_model)
    key = _model_key(config.base_model, *sorted(config.aliases), ConfigResolution.identifying_name(model))

    assert _infer_family(set(config.aliases), key) == family
    assert get_model_capabilities(model=model, base_model=base_model).family == family
    assert resolve_generation_plan(model=model, base_model=base_model).family == family


@pytest.mark.fast
@pytest.mark.parametrize(
    ("model", "refusal"),
    [
        ("black-forest-labs/flux-3-image-klein-pup", "prompt upsampler, a language model that rewrites prompts"),
        ("unsloth/flux-3-image-klein-pup", "not an image checkpoint"),
        ("black-forest-labs/FLUX.3-dev", "FLUX.3 Dev, which is not released"),
        ("black-forest-labs/flux-3-dev", "FLUX.3 Dev, which is not released"),
    ],
)
def test_flux3_siblings_are_refused_instead_of_resolving_to_another_entry(model: str, refusal: str):
    with pytest.raises(ModelConfigError, match=refusal):
        ModelConfig.from_name(model)
    with pytest.raises(ModelConfigError, match=refusal):
        ModelConfig.from_name(model, base_model="flux3-image-klein")
    with pytest.raises(TaskInferenceError, match=refusal):
        get_model_capabilities(model=model)


@pytest.mark.fast
def test_flux2_capabilities_are_unchanged():
    distilled = get_model_capabilities(model="black-forest-labs/FLUX.2-klein-4B")
    base = get_model_capabilities(model="AbstractFramework/flux.2-klein-base-9b-8bit")

    assert (distilled.family, distilled.label) == ("flux2", "FLUX.2")
    assert tuple(row.id for row in distilled.capabilities) == FLUX2_DISTILLED_ROWS
    assert tuple(row.id for row in base.capabilities) == tuple(
        row for row in FLUX2_DISTILLED_ROWS if row != "flux2.reframe"
    )
    assert not any(row.supports_negative_prompt for row in distilled.capabilities)
    assert all(row.supports_negative_prompt for row in base.capabilities)


@pytest.mark.fast
@pytest.mark.parametrize("model", [DISTILLED_ID, BASE_ID, "unsloth/flux-3-image-klein"])
@pytest.mark.parametrize(
    ("image_count", "capability_id"),
    [(0, "flux3.text"), (1, "flux3.edit"), (3, "flux3.multi-reference"), (10, "flux3.multi-reference")],
)
def test_plan_picks_the_row_by_image_count(model: str, image_count: int, capability_id: str):
    plan = resolve_generation_plan(model=model, image_count=image_count)

    assert (plan.family, plan.capability_id, plan.handler_id) == ("flux3", capability_id, "flux3.generate")
    assert plan.supports_lora is True
    assert plan.dimension_multiple == 16
    with_lora = resolve_generation_plan(model=model, image_count=image_count, has_lora=True)
    assert (with_lora.capability_id, with_lora.supports_lora) == (capability_id, True)


@pytest.mark.fast
def test_plan_refuses_eleven_images_mask_and_strength():
    with pytest.raises(TaskInferenceError, match="at most 10 input images, got 11"):
        resolve_generation_plan(model=DISTILLED_ID, image_count=11)
    with pytest.raises(TaskInferenceError, match="mask"):
        resolve_generation_plan(model=DISTILLED_ID, image_count=1, has_mask=True)
    with pytest.raises(TaskInferenceError, match="image-strength"):
        resolve_generation_plan(model=DISTILLED_ID, image_count=1, has_image_strength=True)
    with pytest.raises(TaskInferenceError, match="outpaint"):
        resolve_generation_plan(model=DISTILLED_ID, image_count=1, has_outpaint=True)


@pytest.mark.fast
@pytest.mark.parametrize(
    ("model", "entry_key"), [(DISTILLED_ID, "flux3-image-klein"), (BASE_ID, "flux3-image-klein-base")]
)
@pytest.mark.parametrize("image_count", [0, 1, 3])
def test_runtime_names_flux3_klein_for_every_row(model: str, entry_key: str, image_count: int):
    runtime = resolve_generation_runtime(model=model, image_count=image_count)

    assert runtime.runtime_id == "flux3.klein"
    assert runtime._definition.import_path == "mflux.models.flux3.variants.flux3_klein.Flux3Klein"
    assert runtime.model_config is AVAILABLE_MODELS[entry_key]
