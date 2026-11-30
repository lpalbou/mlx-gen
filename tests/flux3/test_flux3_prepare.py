from unittest.mock import patch

import pytest

from mflux.models.common.cli import save
from mflux.models.common.config import ModelConfig
from mflux.models.fibo.variants.txt2img.fibo import FIBO
from mflux.models.flux.variants.txt2img.flux import Flux1
from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein
from mflux.models.z_image import ZImage


@pytest.mark.fast
@pytest.mark.parametrize(
    "model",
    [
        "flux3-image-klein",
        "flux3-image-klein-base",
        "black-forest-labs/flux-3-image-klein",
        "black-forest-labs/flux-3-image-klein-base",
        "AbstractFramework/flux-3-image-klein-8bit",
        "unsloth/flux-3-image-klein",
    ],
)
def test_prepare_selects_flux3_klein_for_flux3_models(model):
    from mflux.models.flux3.variants.flux3_klein import Flux3Klein

    assert save._model_class_for_config(ModelConfig.from_name(model)) is Flux3Klein


@pytest.mark.fast
def test_prepare_keeps_flux2_and_flux1_classes():
    assert save._model_class_for_config(ModelConfig.flux2_klein_4b()) is Flux2Klein
    assert save._model_class_for_config(ModelConfig.from_name("flux2-klein-base-9b")) is Flux2Klein
    assert save._model_class_for_config(ModelConfig.dev()) is Flux1
    assert save._model_class_for_config(ModelConfig.schnell()) is Flux1


@pytest.mark.fast
@pytest.mark.parametrize(
    ("model", "base_model", "model_class"),
    [
        ("/models/klein-flux-3d-finetune", "flux2-klein-4b", Flux2Klein),
        ("/models/my-flux-32bit-export", "flux2-klein-base-9b", Flux2Klein),
        ("someone/z-image-turbo-flux-3d-merge", None, ZImage),
        ("/models/fibo-flux-3d", "fibo", FIBO),
    ],
)
def test_prepare_keeps_another_familys_class_when_its_name_carries_flux3_text(model, base_model, model_class):
    assert save._model_class_for_config(ModelConfig.from_name(model, base_model=base_model)) is model_class


@pytest.mark.fast
@pytest.mark.parametrize(
    ("model", "base_model"),
    [("/tmp/models/qwen-flux3-klein-9b-zimage", None), ("/models/qwen-image-wan-fibo", "flux3-image-klein-base")],
)
def test_prepare_selects_flux3_klein_whatever_other_family_the_folder_names(model, base_model):
    from mflux.models.flux3.variants.flux3_klein import Flux3Klein

    assert save._model_class_for_config(ModelConfig.from_name(model, base_model=base_model)) is Flux3Klein


@pytest.mark.fast
def test_prepare_local_folder_with_flux3_base_model_selects_flux3_klein(tmp_path):
    from mflux.models.flux3.variants.flux3_klein import Flux3Klein

    model_config = ModelConfig.from_name(str(tmp_path / "my-weights"), base_model="flux3-image-klein-base")

    assert save._model_class_for_config(model_config) is Flux3Klein


@pytest.mark.fast
def test_prepare_constructs_flux3_klein_with_the_resolved_config(tmp_path, monkeypatch):
    from mflux.models.flux3.variants import flux3_klein

    observed = {}

    class FakeFlux3Klein:
        def __init__(self, *, quantize, model_config):
            observed["init"] = {"quantize": quantize, "model_name": model_config.model_name}

        def save_model(self, path):
            observed["path"] = path

    monkeypatch.setattr(flux3_klein, "Flux3Klein", FakeFlux3Klein)

    with patch(
        "sys.argv",
        [
            "mlxgen prepare",
            "--model",
            "black-forest-labs/flux-3-image-klein-base",
            "--path",
            str(tmp_path / "flux-3-image-klein-base-8bit"),
            "--quantize",
            "8",
        ],
    ):
        save.main()

    assert observed == {
        "init": {"quantize": 8, "model_name": "black-forest-labs/flux-3-image-klein-base"},
        "path": str(tmp_path / "flux-3-image-klein-base-8bit"),
    }
