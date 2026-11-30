import pytest

from mflux.models.common.config import ModelConfig
from mflux.models.common.weights.saving.model_card_saver import ModelCardSaver

ATTRIBUTION_NOTICE = (
    "This FLUX Model is licensed by Black Forest Labs Inc. under the FLUX Kommunity License. Copyright Black Forest "
    "Labs Inc. IN NO EVENT SHALL BLACK FOREST LABS INC. BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER "
    "IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH USE OF THIS MODEL."
)
DISTILLED_LICENSE = "https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/main/LICENSE.md"
BASE_LICENSE = "https://huggingface.co/black-forest-labs/flux-3-image-klein-base/blob/main/LICENSE.md"


RIGHTS_GRANT = (
    "Any rights to use the FLUX Model and its Derivatives, the files in this distribution included, are granted "
    "directly by Black Forest Labs Inc. to each recipient under the FLUX Kommunity License"
)
TEXT_ENCODER = (
    "The text encoder is the language tower of Qwen3-VL-4B-Instruct, under the Apache License 2.0 (license text in "
    "`text_encoder/LICENSE`), not the FLUX Kommunity License. It is cut to the 32 layers the image model reads"
)


class Flux3Klein:
    def __init__(self, model: str, base_model: str | None = None):
        self.model_config = ModelConfig.from_name(model, base_model=base_model)


class Flux2Klein:
    def __init__(self, model: str, base_model: str | None = None):
        self.model_config = ModelConfig.from_name(model, base_model=base_model)


class _Card:
    @staticmethod
    def frontmatter(card: str) -> list[str]:
        return card.split("---")[1].strip().splitlines()

    @staticmethod
    def tags(card: str) -> list[str]:
        lines = _Card.frontmatter(card)
        return [line[2:] for line in lines[lines.index("tags:") + 1 :]]

    @staticmethod
    def section(card: str, heading: str) -> str:
        return card.split(f"## {heading}")[1].split("\n## ")[0].strip()


@pytest.mark.fast
@pytest.mark.parametrize(
    ("model", "license_link"),
    [
        ("black-forest-labs/flux-3-image-klein", DISTILLED_LICENSE),
        ("black-forest-labs/flux-3-image-klein-base", BASE_LICENSE),
        ("AbstractFramework/flux-3-image-klein-8bit", DISTILLED_LICENSE),
        ("AbstractFramework/flux-3-image-klein-base-8bit", BASE_LICENSE),
    ],
)
def test_flux3_card_carries_the_kommunity_license_and_attribution_notice(tmp_path, model, license_link):
    card = ModelCardSaver.render_model_card(str(tmp_path / "flux-3-image-klein-8bit"), Flux3Klein(model), 8)
    frontmatter = _Card.frontmatter(card)

    assert "license: other" in frontmatter
    assert "license_name: flux-kommunity-license" in frontmatter
    assert f"license_link: {license_link}" in frontmatter
    assert any(line.startswith("extra_gated_prompt:") for line in frontmatter)
    assert "extra_gated_fields:" in frontmatter
    assert ATTRIBUTION_NOTICE in card
    assert "The weight files here are not the original release: they were converted" in card
    assert "and quantized as described below" in card
    assert "not an official Black Forest Labs release" in card
    assert "Access to this repository is gated" in card


@pytest.mark.fast
@pytest.mark.parametrize(
    "model",
    [
        "black-forest-labs/flux-3-image-klein",
        "black-forest-labs/flux-3-image-klein-base",
        "AbstractFramework/flux-3-image-klein-8bit",
    ],
)
def test_flux3_card_takes_no_flux2_or_apache_text(tmp_path, model):
    card = ModelCardSaver.render_model_card(str(tmp_path / "flux-3-image-klein-4bit"), Flux3Klein(model), 4)

    assert _Card.tags(card) == ["mlx", "mlx-gen", "mflux", "apple-silicon", "4-bit", "flux", "flux3"]
    assert "pipeline_tag: text-to-image" in _Card.frontmatter(card)
    assert "license: apache-2.0" not in card
    assert [line for line in card.splitlines() if "apache" in line.lower()] == [
        f"- **Text encoder.** {TEXT_ENCODER}, and quantized with the rest of this 4-bit package."
    ]
    assert "FLUX.2" not in card
    assert "FLUX Non-Commercial License" not in card
    assert "--steps" not in card


@pytest.mark.fast
def test_flux3_usage_note_follows_the_checkpoint_guidance(tmp_path):
    distilled = ModelCardSaver.render_model_card(
        str(tmp_path / "flux-3-image-klein-8bit"), Flux3Klein("black-forest-labs/flux-3-image-klein"), 8
    )
    base = ModelCardSaver.render_model_card(
        str(tmp_path / "flux-3-image-klein-base-8bit"), Flux3Klein("black-forest-labs/flux-3-image-klein-base"), 8
    )

    assert "This is the distilled checkpoint" in distilled
    assert "This is the base checkpoint" in base


@pytest.mark.fast
def test_unquantized_flux3_card_states_the_conversion_only(tmp_path):
    card = ModelCardSaver.render_model_card(
        str(tmp_path / "flux-3-image-klein-bf16"), Flux3Klein("black-forest-labs/flux-3-image-klein"), None
    )

    assert "This checkpoint is a prepared derivative" in card
    assert "quantized as described below" not in card


@pytest.mark.fast
def test_saving_a_flux3_card_writes_the_notice_file(tmp_path):
    ModelCardSaver.save_model_card(str(tmp_path), Flux3Klein("AbstractFramework/flux-3-image-klein-base-8bit"), 8)

    notice = (tmp_path / "NOTICE.md").read_text(encoding="utf-8")
    assert notice.startswith(ATTRIBUTION_NOTICE)
    assert "modified from `black-forest-labs/flux-3-image-klein-base`" in notice
    assert "and quantized (8-bit package)" in notice
    assert "This is not an official Black Forest Labs release" in notice
    assert f"{RIGHTS_GRANT}, a copy of which is in `LICENSE.md`." in notice
    assert f"{TEXT_ENCODER}, and quantized with the rest of this 8-bit package." in notice
    assert (tmp_path / "README.md").is_file()


@pytest.mark.fast
def test_saving_a_flux2_card_writes_no_notice_file(tmp_path):
    ModelCardSaver.save_model_card(str(tmp_path), Flux2Klein("flux2-klein-4b"), 8)

    assert not (tmp_path / "NOTICE.md").exists()
    card = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "flux3" not in _Card.tags(card)
    assert "flux2" in _Card.tags(card)
    assert "license: apache-2.0" in card


@pytest.mark.fast
@pytest.mark.parametrize("bits", [None, 8, 4])
def test_flux3_card_states_the_rights_grant_and_the_text_encoder_license(tmp_path, bits):
    card = ModelCardSaver.render_model_card(
        str(tmp_path / "flux-3-image-klein"), Flux3Klein("black-forest-labs/flux-3-image-klein"), bits
    )
    quantized = "" if bits is None else f", and quantized with the rest of this {bits}-bit package"

    assert f"- **Rights.** {RIGHTS_GRANT}, a copy of which is in `LICENSE.md`." in card
    assert f"- **Text encoder.** {TEXT_ENCODER}{quantized}." in card


@pytest.mark.fast
@pytest.mark.parametrize(
    ("model", "base_model", "source"),
    [
        ("/tmp/models/qwen-flux3-klein-9b-zimage", None, "black-forest-labs/flux-3-image-klein"),
        ("/tmp/models/ernie-wan-fibo-weights", "flux3-image-klein-base", "black-forest-labs/flux-3-image-klein-base"),
        ("unsloth/flux-3-image-klein", None, "black-forest-labs/flux-3-image-klein"),
    ],
)
@pytest.mark.parametrize("bits", [None, 8, 4])
def test_flux3_card_names_its_catalog_source_and_takes_no_rule_from_the_folder_name(
    tmp_path, model, base_model, source, bits
):
    card = ModelCardSaver.render_model_card(
        str(tmp_path / "flux-3-image-klein-pkg"), Flux3Klein(model, base_model), bits
    )
    body = card.split("## Source Model")[1]

    assert f"base_model: {source}" in _Card.frontmatter(card)
    assert _Card.section(card, "Source Model") == f"Original model: [`{source}`](https://huggingface.co/{source})."
    assert model not in body
    assert _Card.tags(card) == [
        "mlx",
        "mlx-gen",
        "mflux",
        "apple-silicon",
        *([f"{bits}-bit"] if bits else []),
        "flux",
        "flux3",
    ]
    for other in ("Qwen Image", "qwen-image", "mixed", "ERNIE", "Wan", "FIBO", "Z-Image", "SeedVR2", "--steps"):
        assert other not in body


@pytest.mark.fast
@pytest.mark.parametrize("bits", [8, 4])
def test_flux3_quantization_section_names_what_the_predicate_quantizes(tmp_path, bits):
    card = ModelCardSaver.render_model_card(
        str(tmp_path / "flux-3-image-klein-pkg"), Flux3Klein("black-forest-labs/flux-3-image-klein-base"), bits
    )

    assert _Card.section(card, "Quantization") == (
        f"This is an MLX {bits}-bit checkpoint. Every linear layer of the transformer and of the text encoder, the "
        "text encoder's token embedding, and the eight attention projections in the mid blocks of the autoencoder's "
        f"encoder and decoder are stored at {bits} bits; the autoencoder's convolutions and the normalization layers "
        "remain BF16."
    )


@pytest.mark.fast
def test_flux3_quantization_predicate_takes_the_eight_autoencoder_attention_linears():
    from mlx import nn

    from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
    from mflux.models.flux3.weights import Flux3WeightDefinition

    taken = {
        name: module
        for name, module in Flux2VAE().named_modules()
        if Flux3WeightDefinition.quantization_predicate(name, module)
    }

    assert len(taken) == 8
    assert all(".mid_block.attentions.0.to_" in name for name in taken)
    assert all(isinstance(module, nn.Linear) for module in taken.values())


@pytest.mark.fast
@pytest.mark.parametrize(
    ("model", "base_model"),
    [("/models/klein-flux-3d-finetune", "flux2-klein-4b"), ("/models/my-flux-32bit-export", "flux2-klein-base-9b")],
)
def test_flux2_card_with_flux3_text_in_its_name_stays_a_flux2_card(tmp_path, model, base_model):
    ModelCardSaver.save_model_card(str(tmp_path), Flux2Klein(model, base_model), 8)
    card = (tmp_path / "README.md").read_text(encoding="utf-8")

    assert not (tmp_path / "NOTICE.md").exists()
    assert "flux3" not in _Card.tags(card)
    assert "flux2" in _Card.tags(card)
    assert "FLUX Kommunity License" not in card
