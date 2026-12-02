import ast
import inspect
import json
import re
import shlex
import shutil
import sys

import pytest
from mlx import nn

import mflux.task_inference as task_inference
from mflux.models.common.config import ModelConfig
from mflux.models.common.weights.saving.model_card_saver import ModelCardSaver
from mflux.models.common.weights.saving.model_saver import ModelSaver
from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
from mflux.models.flux3 import flux3_initializer as flux3_initializer_module
from mflux.models.flux3.flux3_initializer import Flux3Initializer
from mflux.models.flux3.variants.flux3_klein import Flux3Klein as Flux3Model
from mflux.models.flux3.weights.flux3_weight_definition import Flux3WeightDefinition
from mflux.task_inference import MemoryMeasurement
from mflux.utils.version_util import VersionUtil
from tests.flux3.test_flux3_quantization_policy import _AttentionVAE
from tests.flux3.test_flux3_weights import _Flux3Package, _Packaging

ATTRIBUTION_NOTICE = (
    "This FLUX Model is licensed by Black Forest Labs Inc. under the FLUX Kommunity License. Copyright Black Forest "
    "Labs Inc. IN NO EVENT SHALL BLACK FOREST LABS INC. BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER "
    "IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH USE OF THIS MODEL."
)
DISTILLED = "black-forest-labs/flux-3-image-klein"
BASE = "black-forest-labs/flux-3-image-klein-base"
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
NOT_ENDORSED = "This is not an official Black Forest Labs release, and Black Forest Labs has not endorsed it."
CONVERSION = (
    "converted to the MLX-Gen saved-weight layout, with the Qwen3-VL text encoder cut to the 32 language-model layers "
    "the image model reads (no vision tower, no output head) and the autoencoder converted from float32 to bfloat16"
)
PACKAGES = [(source, bits) for source in (DISTILLED, BASE) for bits in (None, 8, 4)]
SUFFIX = {None: "bf16", 8: "8bit", 4: "4bit"}
MIXED = {"single_ff_in": 8, "te": 8, "edge2": 8}
# (width, peak footprint in bytes, with --low-ram) of the sample text-to-image runs.
SAMPLE_PEAKS = (
    (8, 23_700_000_000, False),
    (8, 9_100_000_000, True),
    (4, 20_500_000_000, False),
    (4, 6_400_000_000, True),
    (None, 31_200_000_000, False),
    (None, 13_300_000_000, True),
)


class Flux3Klein:
    # The modules of a model as it is saved: each at the width `table` gives it for `bits`.
    def __init__(self, model: str, base_model: str | None = None, bits: int | None = None, table=None):
        self.model_config = ModelConfig.from_name(model, base_model=base_model)
        Flux3Initializer._init_models(self)
        if bits is not None:
            predicate = Flux3WeightDefinition.predicate_for_widths(bits, table or {})
            for component in Flux3Initializer.COMPONENTS:
                nn.quantize(getattr(self, component), class_predicate=predicate, bits=bits)


class Flux2Klein:
    def __init__(self, model: str, base_model: str | None = None):
        self.model_config = ModelConfig.from_name(model, base_model=base_model)


@pytest.fixture(autouse=True)
def _small_modules(monkeypatch):
    # The tiny transformer and text encoder of the package tests, and the autoencoder with its attention layers.
    _Flux3Package.install_tiny_modules(monkeypatch)
    monkeypatch.setattr(flux3_initializer_module, "Flux2VAE", Flux2VAE)


class _Card:
    @staticmethod
    def folder(tmp_path, source: str, bits: int | None):
        return tmp_path / f"{source.split('/')[1]}-{SUFFIX[bits]}"

    @staticmethod
    def render(tmp_path, source: str, bits: int | None, table: dict[str, int] | None = None) -> str:
        folder = _Card.folder(tmp_path, source, bits)
        return ModelCardSaver.render_model_card(str(folder), Flux3Klein(source, bits=bits, table=table), bits)

    @staticmethod
    def save(tmp_path, source: str, bits: int | None, table: dict[str, int] | None = None) -> tuple[str, str]:
        folder = _Card.folder(tmp_path, source, bits)
        ModelCardSaver.save_model_card(str(folder), Flux3Klein(source, bits=bits, table=table), bits)
        return _Card.read(folder)

    @staticmethod
    def shipped(bits: int | None) -> dict[str, int]:
        # The widths of the published package of `bits`: the table the weight definition ships.
        return dict(Flux3WeightDefinition.widths(bits))

    @staticmethod
    def unmeasured(monkeypatch) -> None:
        monkeypatch.setattr(task_inference, "FLUX3_MEASURED_RUNS", {})
        monkeypatch.setattr(task_inference, "FLUX3_PACKAGE_WEIGHT_BYTES", {})
        monkeypatch.setattr(ModelCardSaver, "FLUX3_MEASURED_FIDELITY", {})

    @staticmethod
    def measured(monkeypatch) -> dict[int | None, str]:
        # Sample measurements at the three widths; returns the fidelity sentence of each quantized width.
        def run(footprint: int, width: int | None, low_ram: bool = False, height: int = 1024) -> MemoryMeasurement:
            return MemoryMeasurement(
                footprint, "completed", width, 1024, height, 1, 16, low_ram=low_ram, machine_total_ram_bytes=128 << 30
            )

        texts = tuple(run(footprint, width, low) for width, footprint, low in SAMPLE_PEAKS)
        edits = (run(24_000_000_000, 8, height=768), run(21_000_000_000, 4, height=768))
        monkeypatch.setattr(
            task_inference, "FLUX3_MEASURED_RUNS", {DISTILLED: {"flux3.text": texts, "flux3.edit": edits}}
        )
        monkeypatch.setattr(
            task_inference, "FLUX3_PACKAGE_WEIGHT_BYTES", {DISTILLED: {8: 9_908_879_872, 4: 6_712_426_834, None: 1}}
        )
        fidelity = {
            8: "Sample fidelity sentence of the 8-bit package.",
            4: "Sample fidelity sentence of the 4-bit one.",
        }
        monkeypatch.setattr(
            ModelCardSaver, "FLUX3_MEASURED_FIDELITY", {(DISTILLED, width): text for width, text in fidelity.items()}
        )
        return fidelity

    @staticmethod
    def read(folder) -> tuple[str, str]:
        return (folder / "README.md").read_text(encoding="utf-8"), (folder / "NOTICE.md").read_text(encoding="utf-8")

    @staticmethod
    def rows(section: str) -> list[str]:
        return [line for line in section.splitlines() if line.startswith("| ") and "bits |" in line]

    @staticmethod
    def links(card: str) -> list[str]:
        return re.findall(r"\]\(https://huggingface\.co/(AbstractFramework/[^)]+)\)", card)

    @staticmethod
    def frontmatter(card: str) -> list[str]:
        return card.split("---")[1].strip().splitlines()

    @staticmethod
    def metadata(card: str) -> dict:
        yaml = pytest.importorskip("yaml")
        return yaml.safe_load(card.split("---\n")[1])

    @staticmethod
    def tags(card: str) -> list[str]:
        lines = _Card.frontmatter(card)
        return [line[2:] for line in lines[lines.index("tags:") + 1 :]]

    @staticmethod
    def section(card: str, heading: str) -> str:
        return card.split(f"## {heading}")[1].split("\n## ")[0].strip()

    @staticmethod
    def modification(notice: str) -> str:
        return next(paragraph for paragraph in notice.split("\n\n") if paragraph.startswith("Modification notice:"))

    @staticmethod
    def blocks(card: str, language: str) -> list[str]:
        return re.findall(rf"```{language}\n(.*?)```", card, flags=re.DOTALL)

    @staticmethod
    def commands(card: str) -> list[list[str]]:
        joined = "\n".join(_Card.blocks(card, "bash")).replace("\\\n", " ")
        return [shlex.split(line) for line in joined.splitlines() if line.strip()]

    @staticmethod
    def option(command: list[str], flag: str) -> list[str]:
        if flag not in command:
            return []
        values = command[command.index(flag) + 1 :]
        return values[: next((i for i, value in enumerate(values) if value.startswith("--")), len(values))]

    @staticmethod
    def python_seeds(block: str, path: str) -> tuple[set[int], list[int]]:
        # The seeds of the calls whose image is saved to `path`, and of the calls that take `path` as a reference.
        tree = ast.parse(block)
        seeds = {}
        readers = []
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Assign)
                and getattr(getattr(node.value, "func", None), "attr", None) == "generate_image"
            ):
                keywords = {keyword.arg: keyword.value for keyword in node.value.keywords}
                seeds[node.targets[0].id] = keywords["seed"].value
                references = keywords.get("image_paths")
                if references is not None and path in [element.value for element in references.elts]:
                    readers.append(keywords["seed"].value)
        writers = {
            seeds[node.func.value.id]
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "save" and node.args[0].value == path
        }
        return writers, readers


@pytest.mark.fast
@pytest.mark.parametrize(
    ("model", "license_link"),
    [
        (DISTILLED, DISTILLED_LICENSE),
        (BASE, BASE_LICENSE),
        ("AbstractFramework/flux-3-image-klein-8bit", DISTILLED_LICENSE),
        ("AbstractFramework/flux-3-image-klein-base-8bit", BASE_LICENSE),
    ],
)
def test_flux3_card_carries_the_kommunity_license_and_attribution_notice(tmp_path, model, license_link):
    card = ModelCardSaver.render_model_card(str(tmp_path / "flux-3-image-klein-8bit"), Flux3Klein(model, bits=8), 8)
    frontmatter = _Card.frontmatter(card)

    assert "license: other" in frontmatter
    assert "license_name: flux-kommunity-license" in frontmatter
    assert f"license_link: {license_link}" in frontmatter
    assert any(line.startswith("extra_gated_prompt:") for line in frontmatter)
    assert "extra_gated_fields:" in frontmatter
    assert ATTRIBUTION_NOTICE in card
    assert f"The weight files here are not the original release: they were {CONVERSION}" in card
    assert "and quantized as described below" in card
    assert "not an official Black Forest Labs release" in card
    assert "Access to this repository is gated" in card


@pytest.mark.fast
@pytest.mark.parametrize(("source", "bits"), PACKAGES)
def test_every_flux3_package_card_and_notice(tmp_path, monkeypatch, source, bits):
    _Card.unmeasured(monkeypatch)
    card, notice = _Card.save(tmp_path, source, bits)
    metadata = _Card.metadata(card)
    statement = _Card.modification(notice)
    quantized = "" if bits is None else f", and quantized with the rest of this {bits}-bit package"

    assert metadata["base_model_relation"] == "quantized"
    assert metadata["base_model"] == source
    assert metadata["license"] == "other"
    assert metadata["license_name"] == "flux-kommunity-license"
    assert metadata["library_name"] == "mlx-gen"
    assert metadata["pipeline_tag"] == "text-to-image"
    assert metadata["extra_gated_fields"] == {"I have read and agree to the FLUX Kommunity License": "checkbox"}
    assert metadata["tags"] == [
        "mlx",
        "mlx-gen",
        "mflux",
        "apple-silicon",
        *(["bf16"] if bits is None else [f"{bits}-bit"]),
        "flux",
        "flux3",
        "text-to-image",
        "image-to-image",
    ]
    assert notice.startswith(ATTRIBUTION_NOTICE + "\n\n")
    assert f"modified from `{source}`, the official Black Forest Labs release" in statement
    assert CONVERSION in statement
    assert NOT_ENDORSED in statement
    if bits is None:
        assert "quantized" not in statement.lower()
    else:
        assert f"and the transformer and the text encoder quantized to {bits} bits ({bits}-bit package)" in statement
        assert "). The autoencoder is not quantized. This is not an official" in statement
    assert f"{RIGHTS_GRANT}, a copy of which is in `LICENSE.md`." in notice
    assert f"{TEXT_ENCODER}{quantized}." in notice
    assert f"- **Rights.** {RIGHTS_GRANT}, a copy of which is in `LICENSE.md`." in card
    assert f"- **Text encoder.** {TEXT_ENCODER}{quantized}." in card
    assert f"> {ATTRIBUTION_NOTICE}" in card
    assert ("Do not pass `--quantize` when loading this package" in card) is (bits is not None)
    assert f"Requires `mlx-gen >= {VersionUtil.get_mflux_version()}`." in card
    assert f'python -m pip install -U "mlx-gen>={VersionUtil.get_mflux_version()}"' in card
    assert "hf auth login" in _Card.section(card, "Usage")
    assert card.count(ModelCardSaver.FLUX3_ADAPTERS) == 1
    assert "on this package" in ModelCardSaver.FLUX3_ADAPTERS
    assert "### Size and memory" not in card
    assert "Your full scene caption here" not in card
    for claim in ("three packages", "of the three", "smallest", "most layers", "furthest"):
        assert claim not in card.lower()
    eight = f"AbstractFramework/{source.split('/')[1]}-8bit"
    assert _Card.links(card) == ([] if bits == 8 else [eight])


@pytest.mark.fast
@pytest.mark.parametrize("source", [DISTILLED, BASE])
def test_flux3_bf16_card_says_what_is_released_and_what_is_converted(tmp_path, monkeypatch, source):
    _Card.unmeasured(monkeypatch)
    card = _Card.render(tmp_path, source, None)
    section = _Card.section(card, "Quantization")
    sibling = f"AbstractFramework/{source.split('/')[1]}-8bit"

    assert _Card.metadata(card)["base_model_relation"] == "quantized"
    assert _Card.metadata(card)["extra_gated_prompt"].startswith(
        f"This repository is a bfloat16 conversion of the gated Black Forest Labs model {source},"
    )
    assert section.startswith("This package keeps the weights in bfloat16.")
    assert "The transformer and the 32 text-encoder layers hold the released bfloat16 values" in section
    assert "The autoencoder, released in float32, is converted to bfloat16" in section
    assert (
        "Hugging Face lists this package with the quantizations of the source model because it is a converted copy."
        in section
    )
    assert f"([`{sibling}`](https://huggingface.co/{sibling})) needs less disk and memory" in section
    for contradiction in ("not quantized", "unquantized", "without rounding"):
        assert contradiction not in card


@pytest.mark.fast
@pytest.mark.parametrize("bits", [8, 4])
def test_flux3_uniform_quantization_section_names_what_the_predicate_quantizes(tmp_path, bits):
    section = _Card.section(_Card.render(tmp_path, BASE, bits), "Quantization")
    line = (
        f"This is an MLX {bits}-bit checkpoint. The linear layers of the transformer and the linear layers and the "
        f"token embedding of the text encoder are stored at {bits} bits; the normalization layers remain BF16. The "
        "autoencoder, released in float32, is converted to bfloat16 and is not quantized."
    )
    sibling = "AbstractFramework/flux-3-image-klein-base-8bit"

    assert section == (
        line
        if bits == 8
        else f"{line}\n\nFor output closer to the bfloat16 weights, use the 8-bit package "
        f"([`{sibling}`](https://huggingface.co/{sibling}))."
    )


@pytest.mark.fast
@pytest.mark.parametrize("source", [DISTILLED, BASE])
def test_a_mixed_package_card_and_notice_list_the_widths_of_its_tensors(tmp_path, source):
    card, notice = _Card.save(tmp_path, source, 4, MIXED)
    section = _Card.section(card, "Quantization")
    sibling = f"AbstractFramework/{source.split('/')[1]}-8bit"
    edges = "blocks 0, 1, 26 and 27"

    assert "mixed-precision" in _Card.metadata(card)["tags"]
    # 1,601,536 of the 3,616,768 quantized parameters of these modules hold 4 bits, 2,015,232 hold 8.
    assert section.startswith(
        "This is an MLX 4-bit checkpoint stored at mixed widths: of the parameters in its quantized layers, 44% are "
        "stored at 4 bits and 56% at 8 bits. The table lists the width of each part."
    )
    assert _Card.rows(section) == [
        "| Transformer | single-stream attention, query and key projections, blocks 2 to 25 | 4 bits |",
        f"| Transformer | single-stream attention, query and key projections, {edges} | 8 bits |",
        "| Transformer | single-stream attention, value projection, blocks 2 to 25 | 4 bits |",
        f"| Transformer | single-stream attention, value projection, {edges} | 8 bits |",
        "| Transformer | single-stream attention, output projection, blocks 2 to 25 | 4 bits |",
        f"| Transformer | single-stream attention, output projection, {edges} | 8 bits |",
        "| Transformer | single-stream feed-forward, input projection | 8 bits |",
        "| Transformer | single-stream feed-forward, output projection, blocks 2 to 25 | 4 bits |",
        f"| Transformer | single-stream feed-forward, output projection, {edges} | 8 bits |",
        "| Transformer | every other linear layer | 4 bits |",
        "| Text encoder | all linear layers of the 32 layers, and the token embedding | 8 bits |",
    ]
    assert (
        "Outside these layers, the normalization layers remain BF16. The autoencoder, released in float32, is "
        "converted to bfloat16 and is not quantized." in section
    )
    assert f"For output closer to the bfloat16 weights, use the 8-bit package ([`{sibling}`]" in section
    assert _Card.links(card) == [sibling]
    for claim in ("three packages", "of the three", "smallest", "most layers", "furthest"):
        assert claim not in card.lower()
    assert "its weights are stored at the widths listed under Quantization" in card
    assert (
        "and the transformer and the text encoder quantized at mixed widths of 4 bits and 8 bits, as the model card "
        "lists (4-bit package)" in notice
    )
    assert "The autoencoder is not quantized." in notice


@pytest.mark.fast
def test_a_mixed_package_lists_each_part_of_a_component_that_is_not_all_linear(tmp_path):
    mixed = _Card.section(_Card.render(tmp_path, DISTILLED, 4, {"te_embed": 8, "output": 6}), "Quantization")

    assert _Card.rows(mixed) == [
        "| Transformer | output layer (final modulation and projection) | 6 bits |",
        "| Transformer | every other linear layer | 4 bits |",
        "| Text encoder | token embedding | 8 bits |",
        "| Text encoder | attention projections | 4 bits |",
        "| Text encoder | feed-forward projections | 4 bits |",
    ]
    # 12,288 parameters (0.34%) at 6 bits, 32,768 (0.91%) at 8 bits.
    assert "99% are stored at 4 bits, under 1% at 6 bits and 1% at 8 bits" in mixed


@pytest.mark.fast
def test_the_card_and_notice_follow_the_saved_modules_not_the_current_table(tmp_path, monkeypatch):
    monkeypatch.setattr(Flux3WeightDefinition, "WIDE_AT_4", dict(MIXED))
    uniform, _ = _Card.save(tmp_path / "uniform", DISTILLED, 4, {})
    card, notice = _Card.save(tmp_path / "mixed", DISTILLED, 4, {"single_ff_in": 8})

    assert "mixed-precision" not in _Card.tags(uniform)
    assert _Card.section(uniform, "Quantization").startswith("This is an MLX 4-bit checkpoint. The linear layers of")
    assert _Card.rows(_Card.section(card, "Quantization")) == [
        "| Transformer | single-stream feed-forward, input projection | 8 bits |",
        "| Transformer | every other linear layer | 4 bits |",
        "| Text encoder | all linear layers of the 32 layers, and the token embedding | 4 bits |",
    ]
    assert "quantized at mixed widths of 4 bits and 8 bits" in notice


@pytest.mark.fast
def test_a_package_resaved_after_the_table_changed_is_described_by_its_widths(tmp_path, monkeypatch):
    monkeypatch.setattr(Flux3WeightDefinition, "WIDE_AT_4", {"single_ff_in": 8})
    source = _Packaging.source(tmp_path, monkeypatch)
    config = ModelConfig.flux3_image_klein()
    Flux3Model(model_config=config, model_path=str(source), quantize=4).save_model(str(tmp_path / "mixed"))
    monkeypatch.setattr(Flux3WeightDefinition, "WIDE_AT_4", {"te": 8})

    Flux3Model(model_config=config, model_path=str(tmp_path / "mixed")).save_model(str(tmp_path / "mixed-again"))
    card, notice = _Card.read(tmp_path / "mixed-again")
    assert _Card.rows(_Card.section(card, "Quantization")) == [
        "| Transformer | single-stream feed-forward, input projection | 8 bits |",
        "| Transformer | every other linear layer | 4 bits |",
        "| Text encoder | all linear layers of the 32 layers, and the token embedding | 4 bits |",
    ]
    assert "quantized at mixed widths of 4 bits and 8 bits" in notice

    monkeypatch.setattr(Flux3WeightDefinition, "WIDE_AT_4", {})
    Flux3Model(model_config=config, model_path=str(source), quantize=4).save_model(str(tmp_path / "uniform"))
    monkeypatch.setattr(Flux3WeightDefinition, "WIDE_AT_4", {"te": 8, "single_ff_in": 8})
    Flux3Model(model_config=config, model_path=str(tmp_path / "uniform")).save_model(str(tmp_path / "uniform-again"))
    card, notice = _Card.read(tmp_path / "uniform-again")
    assert "mixed-precision" not in _Card.tags(card)
    assert "mixed" not in card.lower()
    assert "and the transformer and the text encoder quantized to 4 bits (4-bit package)" in notice


@pytest.mark.fast
def test_a_quantized_card_needs_quantized_modules(tmp_path):
    model = Flux3Klein(DISTILLED)
    Flux3Initializer._init_models(model)

    with pytest.raises(ValueError, match="The model holds no quantized module"):
        ModelCardSaver.render_model_card(str(tmp_path / "flux-3-image-klein-4bit"), model, 4)


@pytest.mark.fast
@pytest.mark.parametrize("bits", [None, 8, 4])
def test_measured_runs_render_a_size_and_memory_table_of_the_measured_packages(tmp_path, monkeypatch, bits):
    machine = 128 * 1024**3
    text = (
        MemoryMeasurement(23_300_000_000, "completed", 8, 1024, 1024, 1, 16, machine_total_ram_bytes=machine),
        MemoryMeasurement(
            8_900_000_000, "completed", 8, 1024, 1024, 1, 16, low_ram=True, machine_total_ram_bytes=machine
        ),
        MemoryMeasurement(19_700_000_000, "completed", 4, 1024, 1024, 1, 16, machine_total_ram_bytes=machine),
        MemoryMeasurement(31_200_000_000, "completed", None, 1024, 1024, 1, 16, machine_total_ram_bytes=machine),
        MemoryMeasurement(30_000_000_000, "killed", None, 1024, 1024, 1, 16, low_ram=True),
        MemoryMeasurement(25_000_000_000, "completed", None, 1024, 768, 1, 16, low_ram=True),
    )
    # An edit run is published on its own row and never enters the text-to-image table.
    edit = (MemoryMeasurement(40_000_000_000, "completed", None, 1024, 1024, 1, 16, machine_total_ram_bytes=machine),)
    monkeypatch.setattr(task_inference, "FLUX3_MEASURED_RUNS", {DISTILLED: {"flux3.text": text, "flux3.edit": edit}})
    monkeypatch.setattr(task_inference, "FLUX3_PACKAGE_WEIGHT_BYTES", {DISTILLED: {8: 9_908_879_872, None: 1}})
    monkeypatch.setattr(ModelCardSaver, "FLUX3_MEASURED_FIDELITY", {})
    section = _Card.section(_Card.render(tmp_path, DISTILLED, bits, _Card.shipped(bits)), "Quantization")
    table = [line for line in section.split("### Size and memory")[1].splitlines() if line.startswith("| ")]
    mark = {width: " (this package)" if width == bits else "" for width in (None, 8, 4)}

    assert table == [
        "| Package | Weight files | Peak memory | Peak memory with `--low-ram` |",
        "| --- | ---: | ---: | ---: |",
        f"| bfloat16{mark[None]} | 0.0 GB | 31.2 GB | not measured |",
        f"| 8-bit{mark[8]} | 9.9 GB | 23.3 GB | 8.9 GB |",
        f"| 4-bit{mark[4]} | not measured | 19.7 GB | not measured |",
    ]
    assert "Weight files is the total size of the package's `.safetensors` files." in section
    assert (
        "Peak memory is the peak physical footprint of the whole generation process, model load included, as "
        "`/usr/bin/time -l` reports it: the median of three runs, each generating one 1024x1024 image from text in 16 "
        "steps, on a Mac with 128 GB of unified memory." in section
    )
    assert section.endswith(
        f"[FLUX.3 Image Klein quantization]({ModelCardSaver.FLUX3_QUANTIZATION_DOC_URL}) lists "
        "what each package stores, its memory and speed, and how far its images are from those of the "
        "bfloat16 weights."
    )
    base = _Card.render(tmp_path / "base", BASE, bits, _Card.shipped(bits))
    assert "### Size and memory" not in base
    assert ModelCardSaver.FLUX3_QUANTIZATION_DOC_URL not in base
    text = (*text, MemoryMeasurement(9_000_000_000, "completed", 4, 1024, 1024, 1, 8, low_ram=True))
    monkeypatch.setattr(task_inference, "FLUX3_MEASURED_RUNS", {DISTILLED: {"flux3.text": text}})
    two_machines = _Card.render(tmp_path / "two-machines", DISTILLED, bits, _Card.shipped(bits))
    assert "unified memory" not in two_machines
    assert "each generating one 1024x1024 image from text." in two_machines


@pytest.mark.fast
@pytest.mark.parametrize("bits", [None, 8, 4])
def test_a_card_shows_the_table_only_when_its_own_width_was_measured(tmp_path, monkeypatch, bits):
    eight = MemoryMeasurement(23_300_000_000, "completed", 8, 1024, 1024, 1, 16)
    monkeypatch.setattr(task_inference, "FLUX3_MEASURED_RUNS", {DISTILLED: {"flux3.text": (eight,)}})
    monkeypatch.setattr(ModelCardSaver, "FLUX3_MEASURED_FIDELITY", {})
    card = _Card.render(tmp_path, DISTILLED, bits, _Card.shipped(bits))

    assert ("### Size and memory" in card) is (bits == 8)
    assert (ModelCardSaver.FLUX3_QUANTIZATION_DOC_URL in card) is (bits == 8)


@pytest.mark.fast
def test_the_size_column_reads_the_published_weight_bytes(tmp_path, monkeypatch):
    run = MemoryMeasurement(1, "completed", 8, 1024, 1024, 1, 16)
    monkeypatch.setattr(task_inference, "FLUX3_MEASURED_RUNS", {DISTILLED: {"flux3.text": (run,)}})
    weight_bytes = task_inference.FLUX3_PACKAGE_WEIGHT_BYTES[DISTILLED][8]
    section = _Card.section(_Card.render(tmp_path, DISTILLED, 8), "Quantization")

    assert weight_bytes == 9_908_879_872
    assert f"| 8-bit (this package) | {weight_bytes / 1e9:.1f} GB | 0.0 GB | not measured |" in section


@pytest.mark.fast
@pytest.mark.parametrize("bits", [None, 8, 4])
def test_the_published_measurements_render_on_the_published_packages_only(tmp_path, bits):
    # The constants as they ship: whatever they hold, a published package's card shows its widths when its own width
    # was measured, and the base checkpoint shows none.
    runs = task_inference.FLUX3_MEASURED_RUNS.get(DISTILLED, {}).get("flux3.text", ())
    weight_bytes = task_inference.FLUX3_PACKAGE_WEIGHT_BYTES.get(DISTILLED, {})
    section = _Card.section(_Card.render(tmp_path, DISTILLED, bits, _Card.shipped(bits)), "Quantization")
    table = [line for line in section.partition("### Size and memory")[2].splitlines() if line.startswith("| ")]
    widths = {run.quantize for run in runs if run.outcome == "completed" and (run.width, run.height) == (1024, 1024)}

    assert len(table) == (2 + len(widths) if bits in widths else 0)
    for width in widths if bits in widths else ():
        name = "bfloat16" if width is None else f"{width}-bit"
        size = f"{weight_bytes[width] / 1e9:.1f} GB" if width in weight_bytes else "not measured"
        mark = " (this package)" if width == bits else ""
        assert any(row.startswith(f"| {name}{mark} | {size} | ") for row in table)
    fidelity = ModelCardSaver.FLUX3_MEASURED_FIDELITY.get((DISTILLED, bits))
    assert (fidelity in section) if fidelity else True
    base = _Card.section(_Card.render(tmp_path / "base", BASE, bits, _Card.shipped(bits)), "Quantization")
    assert "### Size and memory" not in base
    assert ModelCardSaver.FLUX3_QUANTIZATION_DOC_URL not in base


@pytest.mark.fast
@pytest.mark.parametrize("bits", [None, 8, 4])
def test_the_measurements_render_on_a_package_of_the_published_shape(tmp_path, monkeypatch, bits):
    fidelity = _Card.measured(monkeypatch)
    section = _Card.section(_Card.render(tmp_path, DISTILLED, bits, _Card.shipped(bits)), "Quantization")
    name = "bfloat16" if bits is None else f"{bits}-bit"

    assert f"| {name} (this package) | " in section
    assert section.count(" (this package) | ") == 1
    assert (fidelity[bits] in section) if bits in fidelity else True
    assert ModelCardSaver.FLUX3_QUANTIZATION_DOC_URL in section


class _Unpublished:
    # Packages whose modules or source differ from a published package of the same nominal width.
    @staticmethod
    def kept(monkeypatch, bits: int, components: tuple[str, ...]) -> Flux3Klein:
        # The published shape of `bits` with exactly `components` at bfloat16; none: the autoencoder is quantized too.
        families = {family for component in components for family, _ in Flux3WeightDefinition.FAMILIES[component]}
        table = {family: width for family, width in _Card.shipped(bits).items() if family not in families}
        with monkeypatch.context() as patch:
            patch.setattr(Flux3WeightDefinition, "KEPT_FAMILIES", frozenset(families))
            return Flux3Klein(DISTILLED, bits=bits, table=table)


@pytest.mark.fast
@pytest.mark.parametrize(
    ("shape", "bits"),
    [
        *[
            (shape, bits)
            for shape in ("quantized autoencoder", "bfloat16 text encoder", "bfloat16 transformer", "fine-tune")
            for bits in (8, 4)
        ],
        ("uniform 4 bits", 4),
    ],
)
def test_no_measurement_renders_on_a_package_of_another_shape(tmp_path, monkeypatch, shape, bits):
    fidelity = _Card.measured(monkeypatch)
    model = {
        "quantized autoencoder": lambda: _Unpublished.kept(monkeypatch, bits, ()),
        "bfloat16 text encoder": lambda: _Unpublished.kept(monkeypatch, bits, ("vae", "text_encoder")),
        "bfloat16 transformer": lambda: _Unpublished.kept(monkeypatch, bits, ("vae", "transformer")),
        "fine-tune": lambda: Flux3Klein(
            "/tmp/models/my-klein-finetune", "flux3-image-klein", bits=bits, table=_Card.shipped(bits)
        ),
        "uniform 4 bits": lambda: Flux3Klein(DISTILLED, bits=bits, table={}),
    }[shape]()
    card = ModelCardSaver.render_model_card(str(_Card.folder(tmp_path, DISTILLED, bits)), model, bits)

    assert "### Size and memory" not in card
    assert " GB |" not in card
    assert fidelity[bits] not in card
    assert ModelCardSaver.FLUX3_QUANTIZATION_DOC_URL not in card
    assert "This is an MLX" in _Card.section(card, "Quantization")


@pytest.mark.fast
def test_no_measurement_renders_on_a_bfloat16_fine_tune(tmp_path, monkeypatch):
    _Card.measured(monkeypatch)
    model = Flux3Klein("/tmp/models/my-klein-finetune", "flux3-image-klein")
    card = ModelCardSaver.render_model_card(str(_Card.folder(tmp_path, DISTILLED, None)), model, None)

    assert "### Size and memory" not in card
    assert ModelCardSaver.FLUX3_QUANTIZATION_DOC_URL not in card


@pytest.mark.fast
def test_measured_fidelity_is_rendered_only_for_its_package(tmp_path, monkeypatch):
    sentence = "Measured fidelity sentence."
    monkeypatch.setattr(task_inference, "FLUX3_MEASURED_RUNS", {})
    monkeypatch.setattr(ModelCardSaver, "FLUX3_MEASURED_FIDELITY", {(DISTILLED, 8): sentence})
    link = f"[FLUX.3 Image Klein quantization]({ModelCardSaver.FLUX3_QUANTIZATION_DOC_URL})"

    section = _Card.section(_Card.render(tmp_path, DISTILLED, 8), "Quantization")
    assert f"\n\n{sentence}\n\n{link} lists " in section
    assert section.endswith("from those of the bfloat16 weights.")
    assert sentence not in _Card.render(tmp_path, DISTILLED, 4, _Card.shipped(4))
    assert link not in _Card.render(tmp_path, DISTILLED, 4, _Card.shipped(4))
    assert sentence not in _Card.render(tmp_path, BASE, 8)


class _Quality:
    # Words a quality statement on a card may not use: they claim more than a measurement shows, or narrate how the
    # widths were chosen.
    PHRASES = (
        "8-bit quality",
        "lossless",
        "same images",
        "identical",
        "indistinguishable",
        "no visible difference",
        "equivalent",
        "without loss of quality",
        "validated quality",
        "rule",
        "threshold",
        "candidate",
        "finalist",
        "study",
    )

    @staticmethod
    def ruled_out(text: str) -> list[str]:
        lowered = text.lower()
        found = [phrase for phrase in _Quality.PHRASES if re.search(rf"\b{re.escape(phrase)}", lowered)]
        if "matches the 8-bit package" in lowered and "scores" not in lowered:
            found.append("matches the 8-bit package, without a score")
        if "judge" in lowered and "vision-language model" not in lowered:
            found.append("judges not named as models")
        if "score" in lowered and not re.search(r"\b\d+ (?:text-to-image )?images\b", lowered):
            found.append("a score without its image count")
        return found


@pytest.mark.fast
def test_no_fidelity_sentence_holds_a_phrase_ruled_out(tmp_path):
    for sentence in ModelCardSaver.FLUX3_MEASURED_FIDELITY.values():
        assert _Quality.ruled_out(sentence) == [], sentence
    for bits in (None, 8, 4):
        card = _Card.render(tmp_path / str(bits), DISTILLED, bits, _Card.shipped(bits))
        assert _Quality.ruled_out(_Card.section(card, "Quantization").partition("### Size and memory")[2]) == []

    assert _Quality.ruled_out("This package holds 8-bit quality.") == ["8-bit quality"]
    assert _Quality.ruled_out("Near-lossless: the images are identical.") == ["lossless", "identical"]
    assert _Quality.ruled_out("Two judges rate it level with the 8-bit package.") == ["judges not named as models"]
    assert _Quality.ruled_out("It scores 0.92 in a blind rating by two vision-language models.") == [
        "a score without its image count"
    ]
    assert _Quality.ruled_out("The widths were chosen by a threshold rule.") == ["rule", "threshold"]
    assert (
        _Quality.ruled_out(
            "In a blind rating of 16 text-to-image images per package by two independent judges, both vision-language "
            "models, the 4-bit package scores level with the 8-bit package (0.920 and 0.936 against 0.920 and 0.940; of "
            "16 pairs with the same prompt and seed, 15 are tied and 1 is lower)."
        )
        == []
    )


@pytest.mark.fast
@pytest.mark.parametrize(("source", "bits"), PACKAGES)
def test_every_example_command_parses_with_the_real_cli(tmp_path, monkeypatch, source, bits):
    from mflux.cli import mlx_gen
    from mflux.models.flux3.cli.flux3_generate import Flux3GenerateCommand

    card = _Card.render(tmp_path, source, bits)
    repo_id = f"AbstractFramework/{source.split('/')[1]}-{SUFFIX[bits]}"
    base = source == BASE
    commands = _Card.commands(card)
    generates = [command for command in commands if command[:2] == ["mlxgen", "generate"]]

    assert commands[:3] == [
        ["python", "-m", "pip", "install", "-U", f"mlx-gen>={VersionUtil.get_mflux_version()}"],
        ["hf", "auth", "login"],
        ["mlxgen", "download", "--model", repo_id],
    ]
    assert len(generates) == len(commands) - 3 == 4
    parsed = []
    for command in generates:
        invocation = mlx_gen._resolve_invocation(mlx_gen._normalize_command(command[1:]))
        monkeypatch.setattr(sys, "argv", invocation.argv)
        assert invocation.target_name == "mlxgen-generate-flux3"
        parsed.append(Flux3GenerateCommand.parser().parse_args())
    assert [args.model for args in parsed] == [repo_id] * 4
    assert [args.steps for args in parsed] == [50 if base else 16] * 4
    assert [args.guidance for args in parsed] == [3.5 if base else None] * 4
    assert [args.quantize for args in parsed] == [None] * 4
    assert [len(args.image_paths or []) for args in parsed] == [0, 1, 2, 0]
    assert [args.low_ram for args in parsed] == [False, False, False, True]
    assert "<ref_image_0>" in parsed[1].prompt
    assert "<ref_image_0>" in parsed[2].prompt and "<ref_image_1>" in parsed[2].prompt
    assert parsed[0].prompt == ModelCardSaver.FLUX3_CAPTION
    assert parsed[3].prompt_file is not None


@pytest.mark.fast
@pytest.mark.parametrize(("source", "bits"), PACKAGES)
def test_the_python_example_uses_the_api_with_the_cli_defaults(tmp_path, source, bits):
    from mflux.models.flux3.variants.flux3_klein import Flux3Klein as Model

    (block,) = _Card.blocks(_Card.render(tmp_path, source, bits), "python")
    calls = [node for node in ast.walk(ast.parse(block)) if isinstance(node, ast.Call)]
    generate = [call for call in calls if getattr(call.func, "attr", None) == "generate_image"]
    config = next(call for call in calls if getattr(call.func, "attr", None) == "from_name")
    parameters = set(inspect.signature(Model.generate_image).parameters)
    defaults = {"num_inference_steps": 50, "guidance": 3.5} if source == BASE else {"num_inference_steps": 16}

    assert ModelConfig.from_name(config.args[0].value).base_model == source
    assert config.args[0].value == f"AbstractFramework/{source.split('/')[1]}-{SUFFIX[bits]}"
    assert len(generate) == 2
    for call in generate:
        keywords = {keyword.arg: keyword.value for keyword in call.keywords}
        assert set(keywords) <= parameters
        assert {k: keywords[k].value for k in defaults} == defaults
        assert ("guidance" in keywords) is (source == BASE)
    assert "image_paths" in {keyword.arg for keyword in generate[1].keywords}


@pytest.mark.fast
@pytest.mark.parametrize(("source", "bits"), PACKAGES)
def test_an_edit_of_the_generated_image_uses_another_seed_than_the_one_that_made_it(tmp_path, source, bits):
    card = _Card.render(tmp_path, source, bits)
    generates = [command for command in _Card.commands(card) if command[:2] == ["mlxgen", "generate"]]
    writers = {
        _Card.option(command, "--seed")[0]
        for command in generates
        if _Card.option(command, "--output") == ["harbour.png"]
    }
    readers = [
        _Card.option(command, "--seed")[0]
        for command in generates
        if "harbour.png" in _Card.option(command, "--image") + _Card.option(command, "--images")
    ]
    (block,) = _Card.blocks(card, "python")
    python_writers, python_readers = _Card.python_seeds(block, "harbour.png")

    assert writers and len(readers) == 2
    assert not writers & set(readers)
    assert python_writers and len(python_readers) == 1
    assert not python_writers & set(python_readers)


@pytest.mark.fast
@pytest.mark.parametrize(
    ("model", "base_model", "source"),
    [
        ("/tmp/models/qwen-flux3-klein-9b-zimage", None, DISTILLED),
        ("/tmp/models/ernie-wan-fibo-weights", "flux3-image-klein-base", BASE),
        ("unsloth/flux-3-image-klein", None, DISTILLED),
    ],
)
@pytest.mark.parametrize("bits", [None, 8, 4])
def test_flux3_card_names_its_catalog_source_and_takes_no_rule_from_the_folder_name(
    tmp_path, model, base_model, source, bits
):
    folder = tmp_path / "flux-3-image-klein-pkg"
    card = ModelCardSaver.render_model_card(str(folder), Flux3Klein(model, base_model, bits=bits), bits)
    body = card.split("## Source Model")[1]

    assert f"base_model: {source}" in _Card.frontmatter(card)
    assert _Card.section(card, "Source Model") == f"Original model: [`{source}`](https://huggingface.co/{source})."
    assert model not in card
    assert _Card.tags(card) == [
        "mlx",
        "mlx-gen",
        "mflux",
        "apple-silicon",
        *([f"{bits}-bit"] if bits else ["bf16"]),
        "flux",
        "flux3",
        "text-to-image",
        "image-to-image",
    ]
    for other in ("Qwen Image", "qwen-image", "mixed", "ERNIE", "Wan", "FIBO", "Z-Image", "SeedVR2", "FLUX.2"):
        assert other not in body
    assert "FLUX Non-Commercial License" not in card
    assert "license: apache-2.0" not in card


@pytest.mark.fast
def test_flux3_usage_note_follows_the_checkpoint_guidance(tmp_path):
    distilled = _Card.section(_Card.render(tmp_path, DISTILLED, 8), "Usage")
    base = _Card.section(_Card.render(tmp_path, BASE, 8), "Usage")

    assert "This is the distilled checkpoint: it samples in 16 steps by default and runs without" in distilled
    assert "--guidance 3.5" not in distilled
    assert "This is the base checkpoint: it samples in 50 steps with classifier-free guidance 3.5" in base


@pytest.mark.fast
def test_saving_a_flux2_card_writes_no_notice_file(tmp_path):
    ModelCardSaver.save_model_card(str(tmp_path), Flux2Klein("flux2-klein-4b"), 8)

    assert not (tmp_path / "NOTICE.md").exists()
    card = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "flux3" not in _Card.tags(card)
    assert "flux2" in _Card.tags(card)
    assert "license: apache-2.0" in card
    assert "base_model_relation" not in card
    assert ModelCardSaver.FLUX3_ADAPTERS not in card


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


@pytest.mark.fast
def test_a_package_saved_again_into_its_folder_is_described_by_the_modules_saved_last(tmp_path, monkeypatch):
    def split(weights: dict, max_file_size_gb: int = 2) -> list[dict]:
        shards, size = [{}], 0
        for key, value in weights.items():
            if shards[-1] and size + value.nbytes > 60_000:
                shards, size = [*shards, {}], 0
            shards[-1][key], size = value, size + value.nbytes
        return shards

    monkeypatch.setattr(ModelSaver, "_split_weights", staticmethod(split))
    _Card.unmeasured(monkeypatch)
    source = _Packaging.source(tmp_path, monkeypatch)
    folder = tmp_path / "flux-3-image-klein-4bit"
    config = ModelConfig.flux3_image_klein()
    monkeypatch.setattr(Flux3WeightDefinition, "WIDE_AT_4", {"te": 8, "single_ff_in": 8, "single_attn_v": 8})
    Flux3Model(model_config=config, model_path=str(source), quantize=4).save_model(str(folder))
    monkeypatch.setattr(Flux3WeightDefinition, "WIDE_AT_4", {})
    Flux3Model(model_config=config, model_path=str(source), quantize=4).save_model(str(folder))
    card, notice = _Card.read(folder)
    indexed = set(
        json.loads((folder / "transformer" / "model.safetensors.index.json").read_text())["weight_map"].values()
    )

    assert len(list((folder / "transformer").glob("*.safetensors"))) > len(indexed)
    assert "mixed" not in card.lower() and "mixed" not in notice.lower()
    assert _Card.section(card, "Quantization").startswith(
        "This is an MLX 4-bit checkpoint. The linear layers of the transformer and the linear layers and the token "
        "embedding of the text encoder are stored at 4 bits;"
    )
    assert "and the transformer and the text encoder quantized to 4 bits (4-bit package)" in notice


@pytest.mark.fast
def test_a_package_saved_beside_appledouble_files_gets_its_card_and_notice(tmp_path, monkeypatch):
    source = _Packaging.source(tmp_path, monkeypatch)
    folder = tmp_path / "flux-3-image-klein-8bit"
    for component in Flux3Initializer.COMPONENTS:
        (folder / component).mkdir(parents=True)
        (folder / component / "._0.safetensors").write_bytes(b"\x00\x05\x16\x07\x00\x02\x00\x00Mac OS X" + bytes(4000))

    Flux3Model(model_config=ModelConfig.flux3_image_klein(), model_path=str(source), quantize=8).save_model(str(folder))

    card, notice = _Card.read(folder)
    assert "are stored at 8 bits; the normalization layers remain BF16" in card
    assert "quantized to 8 bits (8-bit package)" in notice


@pytest.mark.fast
def test_a_package_holding_a_quantized_autoencoder_is_described_with_it_when_saved_again(tmp_path, monkeypatch):
    _Card.unmeasured(monkeypatch)
    source = _AttentionVAE.source(tmp_path, monkeypatch)
    config = ModelConfig.flux3_image_klein()
    kept = Flux3WeightDefinition.KEPT_FAMILIES
    monkeypatch.setattr(Flux3WeightDefinition, "KEPT_FAMILIES", frozenset())
    Flux3Model(model_config=config, model_path=str(source), quantize=8).save_model(str(tmp_path / "earlier"))
    monkeypatch.setattr(Flux3WeightDefinition, "KEPT_FAMILIES", kept)

    Flux3Model(model_config=config, model_path=str(tmp_path / "earlier")).save_model(str(tmp_path / "again"))
    card, notice = _Card.read(tmp_path / "again")

    assert _Card.section(card, "Quantization") == (
        "This is an MLX 8-bit checkpoint. The linear layers of the transformer, the linear layers and the token "
        "embedding of the text encoder and the eight attention projections in the mid blocks of the autoencoder's "
        "encoder and decoder are stored at 8 bits; the autoencoder's convolutions and the normalization layers "
        "remain BF16."
    )
    assert (
        "and the transformer, the text encoder and the attention projections of the autoencoder quantized to 8 bits "
        "(8-bit package)" in notice
    )
    assert "not quantized" not in notice


@pytest.mark.fast
@pytest.mark.parametrize(
    "family", [family for families in Flux3WeightDefinition.FAMILIES.values() for family, _ in families]
)
def test_a_family_kept_at_its_precision_is_listed_as_kept_never_as_quantized(tmp_path, monkeypatch, family):
    _Card.unmeasured(monkeypatch)
    monkeypatch.setattr(Flux3WeightDefinition, "KEPT_FAMILIES", frozenset({family}))
    card, notice = _Card.save(tmp_path, DISTILLED, 8)
    section = _Card.section(card, "Quantization")
    component = next(name for name, families in Flux3WeightDefinition.FAMILIES.items() if family in dict(families))
    label = ModelCardSaver.FLUX3_COMPONENT_LABELS[component]

    if len(Flux3WeightDefinition.FAMILIES[component]) == 1:
        assert ModelCardSaver.FLUX3_KEPT_COMPONENTS[component] in section
        assert f"The {label.lower()} is not quantized." in notice
        return
    part = ModelCardSaver.FLUX3_PART_LABELS[family]
    assert section.startswith(
        "This is an MLX 8-bit checkpoint: its quantized layers are stored at 8 bits. The parts marked BF16 keep "
        "bfloat16 and are not quantized. The table lists the width of each part."
    )
    assert f"| {label} | {part} | BF16 |" in section.splitlines()
    assert f"| {label} | {part} | 8 bits |" not in section
    assert ModelCardSaver.FLUX3_QUANTIZED_PARTS[component] not in section
    assert f"part of the {label.lower()}" in notice
    assert "quantized to 8 bits, as the model card lists (8-bit package)" in notice


@pytest.mark.fast
def test_a_family_kept_in_a_mixed_package_is_not_counted_among_the_quantized_parameters(tmp_path, monkeypatch):
    monkeypatch.setattr(Flux3WeightDefinition, "KEPT_FAMILIES", frozenset({"vae", "te_mlp"}))
    card, notice = _Card.save(tmp_path, DISTILLED, 4, {"te_attn": 8})
    section = _Card.section(card, "Quantization")

    assert _Card.rows(section) == [
        "| Transformer | all linear layers | 4 bits |",
        "| Text encoder | token embedding | 4 bits |",
        "| Text encoder | attention projections | 8 bits |",
    ]
    assert "| Text encoder | feed-forward projections | BF16 |" in section.splitlines()
    # 2,437,120 parameters at 4 bits and 393,216 at 8; the 786,432 of the kept feed-forward projections are not counted.
    assert section.startswith(
        "This is an MLX 4-bit checkpoint stored at mixed widths: of the parameters in its quantized layers, 86% are "
        "stored at 4 bits and 14% at 8 bits. The parts marked BF16 keep bfloat16 and are not quantized."
    )
    assert "and the transformer and part of the text encoder quantized at mixed widths of 4 bits and 8 bits" in notice


@pytest.mark.fast
@pytest.mark.parametrize("kept", ["transformer", "text_encoder"])
def test_a_component_with_no_quantized_module_is_described_as_kept_at_its_stored_precision(tmp_path, monkeypatch, kept):
    families = {family for family, _ in Flux3WeightDefinition.FAMILIES[kept]}
    _Card.unmeasured(monkeypatch)
    monkeypatch.setattr(Flux3WeightDefinition, "KEPT_FAMILIES", frozenset({"vae", *families}))
    card, notice = _Card.save(tmp_path, DISTILLED, 8)
    quantized = "text_encoder" if kept == "transformer" else "transformer"
    label = ModelCardSaver.FLUX3_COMPONENT_LABELS[kept].lower()
    rest = "" if kept == "text_encoder" else ", and quantized with the rest of this 8-bit package"

    assert _Card.section(card, "Quantization") == (
        f"This is an MLX 8-bit checkpoint. {ModelCardSaver.FLUX3_QUANTIZED_PARTS[quantized].capitalize()} are stored "
        f"at 8 bits; the normalization layers remain BF16. The {label} keeps its stored precision and is not "
        "quantized. The autoencoder, released in float32, is converted to bfloat16 and is not quantized."
    )
    assert (
        f"and {ModelCardSaver.FLUX3_NOTICE_PARTS[quantized]} quantized to 8 bits (8-bit package), with mlx-gen"
        in notice
    )
    assert f"). The {label} is not quantized. The autoencoder is not quantized. This is not" in notice
    assert f"- **Text encoder.** {TEXT_ENCODER}{rest}." in card
    assert f"{TEXT_ENCODER}{rest}." in notice


@pytest.mark.fast
def test_a_package_assembled_with_a_bfloat16_text_encoder_is_prepared_again_with_its_card(tmp_path, monkeypatch):
    _Card.unmeasured(monkeypatch)
    source = _AttentionVAE.source(tmp_path, monkeypatch)
    config = ModelConfig.flux3_image_klein()
    Flux3Model(model_config=config, model_path=str(source), quantize=8).save_model(str(tmp_path / "eight"))
    Flux3Model(model_config=config, model_path=str(source)).save_model(str(tmp_path / "bf16"))
    assembled = tmp_path / "assembled"
    shutil.copytree(tmp_path / "eight", assembled, ignore=shutil.ignore_patterns("text_encoder"))
    shutil.copytree(tmp_path / "bf16" / "text_encoder", assembled / "text_encoder")

    Flux3Model(model_config=config, model_path=str(assembled)).save_model(str(tmp_path / "again"))
    card, notice = _Card.read(tmp_path / "again")

    assert _Card.section(card, "Quantization") == (
        "This is an MLX 8-bit checkpoint. The linear layers of the transformer are stored at 8 bits; the "
        "normalization layers remain BF16. The text encoder keeps its stored precision and is not quantized. The "
        "autoencoder, released in float32, is converted to bfloat16 and is not quantized."
    )
    assert "and the transformer quantized to 8 bits (8-bit package)" in notice
    assert f"- **Text encoder.** {TEXT_ENCODER}." in card
