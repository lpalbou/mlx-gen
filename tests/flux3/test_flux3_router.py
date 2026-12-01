import json

import pytest

from mflux import get_model_capabilities, resolve_generation_plan
from mflux.cli import mlx_gen
from mflux.cli.router_options import ROUTER_OPTIONS
from mflux.models.common.config import ModelConfig
from mflux.models.common.lora.lora_compatibility import LoRACompatibility
from mflux.models.common.lora.mapping.lora_loader import LoRAApplicationError
from mflux.models.common.resolution.config_resolution import ConfigResolution
from mflux.models.fibo.weights.fibo_weight_definition import FIBOWeightDefinition
from mflux.models.flux2.weights.flux2_weight_definition import Flux2KleinWeightDefinition
from mflux.models.z_image.weights.z_image_weight_definition import ZImageWeightDefinition
from mflux.task_inference import TaskInferenceError
from mflux.utils.exceptions import ModelConfigError

FLUX3_NAMES = [
    "black-forest-labs/flux-3-image-klein",
    "black-forest-labs/flux-3-image-klein-base",
    "AbstractFramework/flux-3-image-klein-8bit",
    "AbstractFramework/flux-3-image-klein-base-8bit",
    "unsloth/flux-3-image-klein",
    "flux3-image-klein",
    "flux3-klein-base",
]
FLUX2_NAMES = [
    "flux2-klein-4b",
    "black-forest-labs/FLUX.2-klein-base-9B",
    "AbstractFramework/flux.2-klein-4b-8bit",
]
# Names that carry "flux3", "flux-3" or "flux.3" as text and resolve to another family: (model, --base-model,
# family, routed command, weight definition).
NOT_FLUX3 = [
    ("/models/klein-flux-3d-finetune", "flux2-klein-4b", "flux2", "mflux-generate-flux2", Flux2KleinWeightDefinition),
    (
        "/models/my-flux-32bit-export",
        "flux2-klein-base-9b",
        "flux2",
        "mflux-generate-flux2",
        Flux2KleinWeightDefinition,
    ),
    ("/models/flux3-test", "flux2-klein-4b", "flux2", "mflux-generate-flux2", Flux2KleinWeightDefinition),
    ("someone/z-image-turbo-flux-3d-merge", None, "z-image", "mflux-generate-z-image", ZImageWeightDefinition),
    ("/models/fibo-flux-3d", "fibo", "fibo", "mflux-generate-fibo", FIBOWeightDefinition),
]
FLUX3_TEXT_LORAS = ["/loras/klein-flux-3d-render.safetensors", "artist/Flux-3D-Emoji-LoRA"]


class _Identity:
    @staticmethod
    def family_inputs(model: str, base_model: str | None = None) -> tuple[set[str], str]:
        model_config = ModelConfig.from_name(model, base_model=base_model)
        return set(model_config.aliases), mlx_gen._model_key(model_config.model_name, model_config.base_model, model)

    @staticmethod
    def router_argv(model: str, base_model: str | None) -> list[str]:
        return ["--model", model, "--prompt", "a lighthouse", *(["--base-model", base_model] if base_model else [])]


@pytest.mark.fast
@pytest.mark.parametrize("model", FLUX3_NAMES)
def test_flux3_names_are_flux3_and_never_flux2(model):
    aliases, model_key = _Identity.family_inputs(model)

    assert ModelConfig.has_flux3_aliases(aliases)
    assert not mlx_gen._is_flux2(aliases, model_key)


@pytest.mark.fast
@pytest.mark.parametrize("model", FLUX2_NAMES)
def test_flux2_names_stay_flux2(model):
    aliases, model_key = _Identity.family_inputs(model)

    assert mlx_gen._is_flux2(aliases, model_key)
    assert not ModelConfig.has_flux3_aliases(aliases)


@pytest.mark.fast
@pytest.mark.parametrize(("model", "base_model", "family", "command", "weight_definition"), NOT_FLUX3)
def test_flux3_text_in_another_familys_name_keeps_that_family(model, base_model, family, command, weight_definition):
    model_config = ModelConfig.from_name(model, base_model=base_model)
    aliases, model_key = _Identity.family_inputs(model, base_model)

    assert not ModelConfig.has_flux3_aliases(aliases)
    assert get_model_capabilities(model=model, base_model=base_model).family == family
    assert resolve_generation_plan(model=model, base_model=base_model).family == family
    assert mlx_gen._resolve_invocation(_Identity.router_argv(model, base_model)).target_name == command
    assert mlx_gen._weight_definition_for(aliases, model_key, model_config) is weight_definition
    assert "text_encoder/LICENSE" not in (mlx_gen._download_patterns(model_config, model) or [])
    assert "NOTICE.md" not in (mlx_gen._download_patterns(model_config, model) or [])


@pytest.mark.fast
def test_a_flux3_config_is_flux3_whatever_other_family_its_folder_names():
    from mflux.models.flux3.weights import Flux3WeightDefinition

    model = "/tmp/models/qwen-flux3-klein-9b-zimage"
    model_config = ModelConfig.from_name(model)
    aliases, model_key = _Identity.family_inputs(model)

    assert get_model_capabilities(model=model).family == "flux3"
    assert mlx_gen._weight_definition_for(aliases, model_key, model_config) is Flux3WeightDefinition
    assert not mlx_gen._is_flux2(aliases, model_key)


@pytest.mark.fast
@pytest.mark.parametrize(
    ("model", "refusal"),
    [
        ("black-forest-labs/flux-3-image-klein-pup", "prompt upsampler, a language model"),
        ("black-forest-labs/FLUX.3-dev", "FLUX.3 Dev, which is not released"),
    ],
)
def test_flux3_sibling_repositories_are_refused_by_name(model, refusal, capsys):
    with pytest.raises(ModelConfigError, match=refusal):
        ConfigResolution.resolve(model)
    with pytest.raises(TaskInferenceError, match=refusal):
        get_model_capabilities(model=model)
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(_Identity.router_argv(model, None))

    assert refusal in capsys.readouterr().err


@pytest.mark.fast
def test_text_to_image_routes_to_the_flux3_command_without_an_image_argument():
    invocation = mlx_gen._resolve_invocation(
        ["--model", "black-forest-labs/flux-3-image-klein", "--prompt", "a lighthouse at dusk"]
    )

    assert invocation.target_name == "mlxgen-generate-flux3"
    assert invocation.argv == [
        "mlxgen-generate-flux3",
        "--model",
        "black-forest-labs/flux-3-image-klein",
        "--prompt",
        "a lighthouse at dusk",
    ]


@pytest.mark.fast
def test_one_image_routes_to_the_flux3_command_as_image_paths():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "AbstractFramework/flux-3-image-klein-8bit",
            "--image",
            "input.png",
            "--prompt",
            "paint the door red",
        ]
    )

    assert invocation.target_name == "mlxgen-generate-flux3"
    assert invocation.argv == [
        "mlxgen-generate-flux3",
        "--model",
        "AbstractFramework/flux-3-image-klein-8bit",
        "--image-paths",
        "input.png",
        "--prompt",
        "paint the door red",
    ]


@pytest.mark.fast
def test_several_images_route_to_the_flux3_command_as_image_paths():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "black-forest-labs/flux-3-image-klein-base",
            "--images",
            "a.png",
            "b.png",
            "c.png",
            "--prompt",
            "the cat from the first image on the sofa from the second",
        ]
    )

    assert invocation.target_name == "mlxgen-generate-flux3"
    assert invocation.argv[:7] == [
        "mlxgen-generate-flux3",
        "--model",
        "black-forest-labs/flux-3-image-klein-base",
        "--image-paths",
        "a.png",
        "b.png",
        "c.png",
    ]


@pytest.mark.fast
def test_flux3_route_forwards_base_model():
    assert mlx_gen._route_accepts_base_model(mlx_gen._flux3_route(has_image=False))
    assert mlx_gen._flux3_route(has_image=True).image_argument == "--image-paths"
    assert mlx_gen._flux3_route(has_image=False).image_argument is None


@pytest.mark.fast
def test_family_override_flux3_local_path_forwards_base_model():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "../models/local-folder",
            "--family",
            "flux3",
            "--base-model",
            "flux3-image-klein",
            "--prompt",
            "hello",
        ]
    )

    assert invocation.argv == [
        "mlxgen-generate-flux3",
        "--model",
        "../models/local-folder",
        "--base-model",
        "flux3-image-klein",
        "--prompt",
        "hello",
    ]


@pytest.mark.fast
def test_family_override_flux3_local_path_requires_base_model(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(["--model", "../models/local-folder", "--family", "flux3", "--prompt", "hello"])

    assert "Pass --base-model" in capsys.readouterr().err


@pytest.mark.fast
def test_family_choices_include_flux3_in_generate_and_capabilities(capsys):
    family = next(option for option in ROUTER_OPTIONS if option.dest == "family")
    assert "flux3" in family.kwargs["choices"]

    mlx_gen._show_capabilities(["--model", "black-forest-labs/flux-3-image-klein", "--family", "flux3"])

    assert json.loads(capsys.readouterr().out)["family"] == "flux3"


@pytest.mark.fast
def test_negative_prompt_on_distilled_flux3_names_the_base_checkpoint(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            ["--model", "flux3-image-klein", "--prompt", "a lighthouse", "--negative-prompt", "blurry"]
        )

    error = capsys.readouterr().err
    assert "FLUX.3 Image Klein distilled" in error
    assert "flux3-image-klein-base" in error


@pytest.mark.fast
@pytest.mark.parametrize("model", ["black-forest-labs/flux-3-image-klein", "AbstractFramework/flux-3-image-klein-8bit"])
def test_download_patterns_for_flux3_are_the_flux3_ones(model):
    from mflux.models.flux3.weights import Flux3WeightDefinition

    model_config = ModelConfig.from_name(model)
    expected = list(Flux3WeightDefinition.get_download_patterns())
    for tokenizer in Flux3WeightDefinition.get_tokenizers():
        expected.extend(tokenizer.download_patterns or [f"{tokenizer.hf_subdir}/**"])
    expected.extend(Flux3WeightDefinition.get_optional_download_patterns())

    patterns = mlx_gen._download_patterns(model_config, model)

    assert mlx_gen._weight_definition_for(set(model_config.aliases), model.lower()) is Flux3WeightDefinition
    assert patterns == sorted(set(expected))
    assert not any(pattern.startswith("tokenizer/") for pattern in patterns)


@pytest.mark.fast
@pytest.mark.parametrize(
    "model", ["black-forest-labs/flux-3-image-klein", "AbstractFramework/flux-3-image-klein-base-8bit"]
)
def test_router_forwards_lora_to_the_flux3_command(model):
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            model,
            "--prompt",
            "a lighthouse",
            "--lora-paths",
            "adapter.safetensors",
            "--lora-scales",
            "0.75",
        ]
    )

    assert invocation.target_name == "mlxgen-generate-flux3"
    assert invocation.argv[-4:] == ["--lora-paths", "adapter.safetensors", "--lora-scales", "0.75"]


@pytest.mark.fast
@pytest.mark.parametrize("model", ["flux2-klein-4b", "qwen-image", "z-image-turbo"])
@pytest.mark.parametrize("lora_path", FLUX3_TEXT_LORAS)
def test_lora_with_flux3_text_in_its_name_is_accepted_on_other_families(model, lora_path):
    LoRACompatibility.validate_for_model_config(
        model_config=ModelConfig.from_name(model), selected_model=model, lora_paths=[lora_path]
    )

    assert LoRACompatibility._model_class(lora_path) is None


@pytest.mark.fast
@pytest.mark.parametrize("model", FLUX3_NAMES)
def test_lora_compatibility_puts_every_flux3_name_in_one_class(model):
    model_config = ModelConfig.from_name(model)

    assert LoRACompatibility._model_class(model_config.model_name) == "flux3-klein"


@pytest.mark.fast
@pytest.mark.parametrize("model", ["flux3-image-klein", "flux3-image-klein-base"])
@pytest.mark.parametrize(
    "lora_path",
    [
        "black-forest-labs/flux-3-image-klein-base",
        "black-forest-labs/flux-3-image-klein",
        "ausboss/FLUX-3-Image-Klein-Outpaint-LoRA",
        "/loras/flux-3-image-klein-outpaint.safetensors",
    ],
)
def test_adapters_declared_for_either_flux3_checkpoint_are_accepted_on_both(model, lora_path):
    LoRACompatibility.validate_for_model_config(
        model_config=ModelConfig.from_name(model), selected_model=model, lora_paths=[lora_path]
    )


@pytest.mark.fast
def test_lora_compatibility_keeps_flux2_and_flux3_adapters_apart():
    assert LoRACompatibility._model_class("black-forest-labs/FLUX.2-klein-base-4B") == "flux2-klein-4b"
    with pytest.raises(LoRAApplicationError, match="not compatible"):
        LoRACompatibility.validate_for_model_config(
            model_config=ModelConfig.flux3_image_klein(),
            selected_model="flux3-image-klein",
            lora_paths=["black-forest-labs/FLUX.2-klein-base-4B"],
        )
    with pytest.raises(LoRAApplicationError, match="not compatible"):
        LoRACompatibility.validate_for_model_config(
            model_config=ModelConfig.flux2_klein_4b(),
            selected_model="flux2-klein-4b",
            lora_paths=["ausboss/FLUX-3-Image-Klein-Outpaint-LoRA"],
        )
    with pytest.raises(LoRAApplicationError, match="not compatible"):
        LoRACompatibility.validate_for_model_config(
            model_config=ModelConfig.flux2_klein_4b(),
            selected_model="flux2-klein-4b",
            lora_paths=["Qwen/Qwen-Image-Lightning"],
        )


@pytest.mark.fast
def test_lora_compatibility_without_adapters_accepts_flux3():
    LoRACompatibility.validate_for_model_config(
        model_config=ModelConfig.flux3_image_klein(),
        selected_model="flux3-image-klein",
        lora_paths=[],
    )
