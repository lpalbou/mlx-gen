from pathlib import Path
from typing import Any

from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.resolution.config_resolution import ConfigResolution
from mflux.utils.version_util import VersionUtil


class ModelCardSaver:
    CONTRIBUTOR = "[@lpalbou](https://huggingface.co/lpalbou)"
    DEFAULT_NAMESPACE = "AbstractFramework"
    PROJECT_URL = "https://github.com/lpalbou/mlx-gen"
    QUANTIZATION_DOC_URL = "https://github.com/lpalbou/mlx-gen/blob/main/docs/quantization.md"
    FLUX_NON_COMMERCIAL_LICENSE_NAME = "flux-non-commercial-license"
    FLUX_NON_COMMERCIAL_LICENSE_DISPLAY_NAME = "FLUX Non-Commercial License"
    FLUX_NON_COMMERCIAL_LICENSE_LINK = "https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/blob/main/LICENSE.md"
    FLUX_ACCEPTABLE_USE_POLICY_LINK = "https://bfl.ai/legal/usage-policy"
    MINIMAX_H3_LICENSE_NAME = "minimax-h3-community-license-agreement"
    MINIMAX_H3_LICENSE_DISPLAY_NAME = "MiniMax H3 Community License Agreement"
    MINIMAX_H3_LICENSE_LINK = "https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE"
    MINIMAX_H3_DOC_URL = "https://github.com/lpalbou/mlx-gen/blob/main/docs/minimax-h3.md"
    MINIMAX_H3_MEMORY_DOC_URL = "https://github.com/lpalbou/mlx-gen/blob/main/docs/minimax-h3-memory.md"
    # The first release that both loads the published packages and saves their output on a fresh install.
    # The release that reads the conditioner for the length of an encode and can hold the 16-bit weights.
    MINIMAX_H3_MIN_VERSION = "0.40.0"
    # Section III.4 of the license: the text every distribution carries in a `NOTICE` file.
    # What every MiniMax-H3 package changes in the released files, quantized or not.
    MINIMAX_H3_CONVERSION = (
        "converted to the MLX-Gen saved-weight layout: the Qwen3-VL conditioner is kept to the 50 decoder layers "
        "the model reads, and the video VAE is stored in BF16 where the release holds it in fp32"
    )
    MINIMAX_H3_NOTICE = (
        "MiniMax H3 is licensed under the MiniMax H3 Community License Agreement, "
        "Copyright © 2026 MiniMax. All Rights Reserved."
    )
    MINIMAX_H3_EXCLUDED_TERRITORIES = (
        "the European Union, the United Kingdom, the Republic of Korea and the United States of America"
    )
    FLUX3_LICENSE_NAME = "flux-kommunity-license"
    FLUX3_LICENSE_DISPLAY_NAME = "FLUX Kommunity License"
    FLUX3_LICENSE_LINK = "https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/main/LICENSE.md"
    # Section 3.b of the license: the Attribution Notice every distribution displays, word for word.
    FLUX3_ATTRIBUTION_NOTICE = (
        "This FLUX Model is licensed by Black Forest Labs Inc. under the FLUX Kommunity License. "
        "Copyright Black Forest Labs Inc. IN NO EVENT SHALL BLACK FOREST LABS INC. BE LIABLE FOR ANY CLAIM, "
        "DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF "
        "OR IN CONNECTION WITH USE OF THIS MODEL."
    )
    # Section 3.c of the license: what a Derivative changes in the released files, quantized or not.
    FLUX3_CONVERSION = (
        "converted to the MLX-Gen saved-weight layout, with the Qwen3-VL text encoder cut to the 32 language-model "
        "layers the image model reads (no vision tower, no output head)"
    )
    FLUX3_NOTICE_FILE = "NOTICE.md"
    # Section 3.a of the license: the rights a recipient holds come from Black Forest Labs, not from the distributor.
    FLUX3_RIGHTS_GRANT = (
        "Any rights to use the FLUX Model and its Derivatives, the files in this distribution included, are granted "
        "directly by Black Forest Labs Inc. to each recipient under the FLUX Kommunity License, a copy of which is "
        "in `LICENSE.md`."
    )
    FLUX3_TEXT_ENCODER_LICENSE_FILE = "text_encoder/LICENSE"

    @staticmethod
    def save_model_card(base_path: str, model: Any, bits: int | None) -> None:
        path = Path(base_path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "README.md").write_text(
            ModelCardSaver.render_model_card(
                base_path=base_path,
                model=model,
                bits=bits,
            ),
            encoding="utf-8",
        )
        if ModelCardSaver._is_flux3(getattr(model, "model_config", None)):
            (path / ModelCardSaver.FLUX3_NOTICE_FILE).write_text(
                ModelCardSaver.render_flux3_notice(
                    ModelCardSaver._source_model(
                        getattr(model, "model_config", None), ModelCardSaver._model_name(model)
                    ),
                    bits,
                    base_path,
                ),
                encoding="utf-8",
            )

    @staticmethod
    def render_flux3_notice(source_model: str, bits: int | None, base_path: str | None = None) -> str:
        version = (
            VersionUtil.get_mflux_version() if base_path is None else ModelCardSaver._generated_with_version(base_path)
        )
        change = ModelCardSaver.FLUX3_CONVERSION
        if bits is not None:
            change += f", and quantized ({bits}-bit package)"
        return "\n".join(
            [
                ModelCardSaver.FLUX3_ATTRIBUTION_NOTICE,
                "",
                f"Modification notice: the weight files in this distribution are modified from `{source_model}`, "
                f"the official Black Forest Labs release. They were {change}, with mlx-gen {version} "
                f"({ModelCardSaver.PROJECT_URL}). This is not an official Black Forest Labs release, and Black "
                "Forest Labs has not endorsed it.",
                "",
                ModelCardSaver.FLUX3_RIGHTS_GRANT,
                "",
                ModelCardSaver._flux3_text_encoder_statement(bits),
                "",
            ]
        )

    @staticmethod
    def render_minimax_h3_notice(model_name: str, bits: int | None, base_path: str | None = None) -> str:
        # `base_path` names an existing package: its notice states the release that wrote its weights.
        version = (
            VersionUtil.get_mflux_version() if base_path is None else ModelCardSaver._generated_with_version(base_path)
        )
        change = ModelCardSaver.MINIMAX_H3_CONVERSION
        if bits is not None:
            change += f", and the transformer and the conditioner were quantized ({bits}-bit package)"
        return "\n".join(
            [
                ModelCardSaver.MINIMAX_H3_NOTICE,
                "",
                f"Modification notice: the weight files in this distribution are modified from `{model_name}`. "
                f"They were {change}, with mlx-gen {version} "
                f"({ModelCardSaver.PROJECT_URL}). The `LICENSE` file is the unmodified agreement.",
                "",
            ]
        )

    @staticmethod
    def render_model_card(base_path: str, model: Any, bits: int | None) -> str:
        model_name = ModelCardSaver._model_name(model)
        terms = ModelCardSaver._model_terms(model)
        model_config = getattr(model, "model_config", None)
        # A FLUX.3 package names its catalog source, never the local folder or mirror it was prepared from.
        source_name = (
            ModelCardSaver._source_model(model_config, model_name)
            if ModelCardSaver._is_flux3(model_config)
            else model_name
        )
        repo_name = Path(base_path).name or ModelCardSaver._repo_name(model_name)
        repo_id = f"{ModelCardSaver.DEFAULT_NAMESPACE}/{repo_name}"
        pipeline_tag = ModelCardSaver._pipeline_tag(terms, model_config)
        tags = ModelCardSaver._tags(terms, bits, pipeline_tag, model_config)
        frontmatter = ModelCardSaver._frontmatter(source_name, terms, pipeline_tag, tags, bits, model_config)

        sections = [
            frontmatter,
            f"# {repo_name}",
            "",
            (
                f"This repository contains MLX-Gen saved weights for `{model_name}`. "
                "The checkpoint is designed for local Apple Silicon inference with "
                f"[`mlx-gen`]({ModelCardSaver.PROJECT_URL})."
            ),
            "",
            ModelCardSaver._layout_sentence(bits),
            "",
            "## Source Model",
            "",
            ModelCardSaver._source_model_line(source_name),
            "",
            *ModelCardSaver._license_section(model_name, terms, bits, model_config),
            "",
            "## Quantization",
            "",
            ModelCardSaver._quantization_section(terms, bits, model_config),
            "",
            "## Compatibility",
            "",
            *ModelCardSaver._compatibility_lines(base_path, source_name, terms),
            "",
            ModelCardSaver._command_surface_line(terms),
            "",
            "## Usage",
            "",
            *ModelCardSaver._usage_note(terms, bits, model_config),
            *ModelCardSaver._usage_block(repo_id, pipeline_tag, terms, bits, model_config),
            "",
            "## Attribution",
            "",
            "MLX-Gen is based on [mflux](https://github.com/filipstrand/mflux) by "
            "Filip Strand and the original mflux contributors. This model card is "
            "generated by MLX-Gen so derived checkpoints keep that attribution visible.",
            "",
            ModelCardSaver._contributor_line(bits),
            "",
        ]
        return "\n".join(sections)

    @staticmethod
    def _frontmatter(
        model_name: str,
        terms: str,
        pipeline_tag: str,
        tags: list[str],
        bits: int | None = None,
        model_config: Any = None,
    ) -> str:
        lines = [
            "---",
        ]
        lines.extend(ModelCardSaver._license_frontmatter(model_name, terms, bits, model_config))
        lines.extend(
            [
                f"base_model: {model_name}",
                f"pipeline_tag: {pipeline_tag}",
                "library_name: mlx-gen",
                "tags:",
            ]
        )
        lines.extend([f"- {tag}" for tag in tags])
        lines.append("---")
        return "\n".join(lines)

    @staticmethod
    def _license_frontmatter(
        model_name: str, terms: str, bits: int | None = None, model_config: Any = None
    ) -> list[str]:
        if ModelCardSaver._is_flux3(model_config):
            source_model = ModelCardSaver._source_model(model_config, model_name)
            derivative = "an unquantized derivative" if bits is None else "a quantized derivative"
            return [
                "license: other",
                f"license_name: {ModelCardSaver.FLUX3_LICENSE_NAME}",
                f"license_link: {ModelCardSaver._flux3_license_link(source_model)}",
                (
                    f'extra_gated_prompt: "This repository is {derivative} of the gated Black Forest Labs model '
                    f"{source_model}, distributed under the {ModelCardSaver.FLUX3_LICENSE_DISPLAY_NAME}. The license "
                    "allows non-commercial use, and commercial use of outputs by Qualifying Users only. It is not an "
                    'official Black Forest Labs release."'
                ),
                "extra_gated_fields:",
                "  I have read and agree to the FLUX Kommunity License: checkbox",
            ]

        if ModelCardSaver._is_minimax_h3(model_name, terms):
            derivative = "an unquantized derivative" if bits is None else "a quantized derivative"
            return [
                # The Hub lists a quantized package under its source model's quantizations.
                *(["base_model_relation: quantized"] if bits is not None else []),
                "license: other",
                f"license_name: {ModelCardSaver.MINIMAX_H3_LICENSE_NAME}",
                f"license_link: {ModelCardSaver.MINIMAX_H3_LICENSE_LINK}",
                (
                    f'extra_gated_prompt: "This repository is {derivative} of MiniMaxAI/MiniMax-H3, '
                    f"distributed under the {ModelCardSaver.MINIMAX_H3_LICENSE_DISPLAY_NAME}. That license applies "
                    f"only within its Applicable Territory, which excludes {ModelCardSaver.MINIMAX_H3_EXCLUDED_TERRITORIES}, "
                    'and it includes use restrictions and an Acceptable Use Policy."'
                ),
                "extra_gated_fields:",
                "  I have read and agree to the MiniMax H3 Community License Agreement and its Acceptable Use Policy: checkbox",
                "  I will use this model and its outputs only within the Applicable Territory of that license: checkbox",
            ]

        if ModelCardSaver._is_fibo_model(model_name, terms):
            return [
                "license: other",
                "license_name: bria-fibo",
                f"license_link: {ModelCardSaver._fibo_license_link(model_name)}",
                (
                    'extra_gated_prompt: "Access is for non-commercial use under the '
                    "Bria FIBO license. This repository is a quantized derivative of "
                    'the gated briaai/FIBO source model."'
                ),
                "extra_gated_fields:",
                "  I agree to use this model for non-commercial use only: checkbox",
                "  I agree to follow the Bria FIBO license terms: checkbox",
            ]

        if ModelCardSaver._is_flux2_9b(model_name, terms):
            return [
                "license: other",
                f"license_name: {ModelCardSaver.FLUX_NON_COMMERCIAL_LICENSE_NAME}",
                f"license_link: {ModelCardSaver._flux_noncommercial_license_link(model_name)}",
                (
                    'extra_gated_prompt: "Access is for non-commercial use under the '
                    "FLUX Non-Commercial License and Black Forest Labs Acceptable Use Policy. "
                    "This repository is a quantized derivative of a gated Black Forest Labs "
                    'FLUX.2 Klein 9B model."'
                ),
                "extra_gated_fields:",
                "  I agree to use this model for non-commercial use only: checkbox",
                "  I agree to follow the FLUX Non-Commercial License: checkbox",
                "  I acknowledge the Black Forest Labs Acceptable Use Policy: checkbox",
            ]

        if ModelCardSaver._is_apache_model(model_name, terms):
            return ["license: apache-2.0"]

        return []

    @staticmethod
    def _layout_sentence(bits: int | None) -> str:
        sentence = "It uses the mflux/MLX saved-weight layout."
        if bits is not None:
            sentence += " Quantized checkpoints include MLX quantization tensors."
        return sentence + " It is not a Diffusers or Transformers `from_pretrained()` checkpoint."

    @staticmethod
    def _license_section(model_name: str, terms: str, bits: int | None, model_config: Any = None) -> list[str]:
        if ModelCardSaver._is_flux3(model_config):
            return ModelCardSaver._flux3_license_section(ModelCardSaver._source_model(model_config, model_name), bits)

        if ModelCardSaver._is_minimax_h3(model_name, terms):
            derivative = "prepared derivative" if bits is None else "quantized derivative"
            return [
                "## License and Access",
                "",
                (
                    f"This checkpoint is a {derivative} (a Model Derivative) of `MiniMaxAI/MiniMax-H3` and is "
                    f"distributed under the [{ModelCardSaver.MINIMAX_H3_LICENSE_DISPLAY_NAME}]"
                    f"({ModelCardSaver.MINIMAX_H3_LICENSE_LINK}). A copy of the agreement is included as "
                    "`LICENSE`, with the required `NOTICE` file. The agreement governs; the points below are a "
                    "reading aid, not legal advice."
                ),
                "",
                (
                    "- **Territory.** The license applies only within its Applicable Territory: worldwide, "
                    f"excluding {ModelCardSaver.MINIMAX_H3_EXCLUDED_TERRITORIES}. Using, reproducing or "
                    "distributing the model, its derivatives or its outputs there is not covered by the "
                    "agreement; MiniMax offers a separate licensing path for those territories."
                ),
                (
                    "- **Use restrictions.** Section V and the Acceptable Use Policy (Exhibit A) apply to this "
                    "checkpoint and to what it generates, including the rule against using the model or its "
                    "outputs to improve another AI model and the duty to disclose machine-generated content."
                ),
                (
                    '- **Commercial use.** Section IV requires displaying "MiniMax H3" in a commercial product '
                    "that uses it, and prior written authorization from MiniMax above USD 20 million of yearly "
                    "revenue."
                ),
                (
                    "- **Redistribution.** Pass on the `LICENSE` and `NOTICE` files, state your own modifications, "
                    "and bind recipients to the same restrictions."
                ),
                (
                    "- **Modified files.** The weight files here are not the original release: they were "
                    f"{ModelCardSaver.MINIMAX_H3_CONVERSION}"
                    + (", and quantized as described below." if bits is not None else ".")
                ),
                "",
                "The Qwen3-VL-32B conditioner inside MiniMax-H3 is licensed under Apache 2.0. The lightx2v Turbo "
                "adapters are not part of this repository; `mlxgen download` fetches them from "
                "[`lightx2v/Minimax-h3-Turbo`](https://huggingface.co/lightx2v/Minimax-h3-Turbo) under their own terms.",
            ]

        if ModelCardSaver._is_fibo_model(model_name, terms):
            derivative = "prepared derivative" if bits is None else "quantized derivative"
            return [
                "## License and Access",
                "",
                (
                    f"This checkpoint is a {derivative} of the gated `briaai/FIBO` source model "
                    "and follows the source model's `bria-fibo` non-commercial license terms."
                ),
                "",
                "Host this derivative as a gated Hugging Face repository and require users to accept "
                "the upstream FIBO terms before accessing the files.",
            ]

        if ModelCardSaver._is_flux2_9b(model_name, terms):
            return [
                "## License and Access",
                "",
                (
                    "This checkpoint is a quantized derivative of a gated "
                    "Black Forest Labs FLUX.2 Klein 9B source model. The source model is "
                    f"distributed under the [{ModelCardSaver.FLUX_NON_COMMERCIAL_LICENSE_DISPLAY_NAME}]"
                    f"({ModelCardSaver._flux_noncommercial_license_link(model_name)})."
                ),
                "",
                (
                    "Host this derivative as a gated Hugging Face repository and require users "
                    "to accept the same non-commercial license terms and "
                    f"[Black Forest Labs Acceptable Use Policy]({ModelCardSaver.FLUX_ACCEPTABLE_USE_POLICY_LINK}) "
                    "before accessing the files."
                ),
            ]

        if ModelCardSaver._is_apache_model(model_name, terms):
            derivative = "prepared derivative" if bits is None else "quantized derivative"
            return [
                "## License and Access",
                "",
                f"This {derivative} follows the Apache 2.0 license of the source model.",
            ]

        return []

    @staticmethod
    def _flux3_license_section(source_model: str, bits: int | None) -> list[str]:
        derivative = "prepared derivative" if bits is None else "quantized derivative"
        change = ModelCardSaver.FLUX3_CONVERSION + ("" if bits is None else ", and quantized as described below")
        return [
            "## License and Access",
            "",
            (
                f"This checkpoint is a {derivative} (a Derivative, in the license's terms) of the official Black "
                f"Forest Labs release `{source_model}` and is distributed under the "
                f"[{ModelCardSaver.FLUX3_LICENSE_DISPLAY_NAME}]({ModelCardSaver._flux3_license_link(source_model)}). "
                "The license governs; the points below are a reading aid, not legal advice."
            ),
            "",
            (
                "- **Use.** Non-commercial use, and commercial use of outputs by Qualifying Users (gross annualized "
                "revenue under US$5,000,000, affiliates included). Any other use needs a license from Black Forest "
                "Labs."
            ),
            (
                "- **Outputs.** A Qualifying User filters generated content, or reviews it before distributing it, "
                "and discloses it as AI-generated where the law requires."
            ),
            f"- **Modified files.** The weight files here are not the original release: they were {change}.",
            (
                "- **Not official.** This package is not an official Black Forest Labs release, and Black Forest "
                "Labs has not endorsed it."
            ),
            (
                f"- **Redistribution.** Pass on the license and the `{ModelCardSaver.FLUX3_NOTICE_FILE}` file, keep "
                "the Attribution Notice below, and state your own modifications."
            ),
            f"- **Rights.** {ModelCardSaver.FLUX3_RIGHTS_GRANT}",
            f"- **Text encoder.** {ModelCardSaver._flux3_text_encoder_statement(bits)}",
            "",
            "Access to this repository is gated: accept the license on its Hugging Face page, then sign in with "
            "`hf auth login` before `mlxgen download`.",
            "",
            "### Attribution Notice",
            "",
            f"> {ModelCardSaver.FLUX3_ATTRIBUTION_NOTICE}",
        ]

    @staticmethod
    def _flux3_text_encoder_statement(bits: int | None) -> str:
        quantized = "" if bits is None else f", and quantized with the rest of this {bits}-bit package"
        return (
            "The text encoder is the language tower of Qwen3-VL-4B-Instruct, under the Apache License 2.0 "
            f"(license text in `{ModelCardSaver.FLUX3_TEXT_ENCODER_LICENSE_FILE}`), not the FLUX Kommunity "
            f"License. It is cut to the 32 layers the image model reads{quantized}."
        )

    @staticmethod
    def _flux3_quantization_section(bits: int) -> str:
        # Flux3WeightDefinition.quantization_predicate takes every module MLX can quantize.
        return (
            f"This is an MLX {bits}-bit checkpoint. Every linear layer of the transformer and of the text encoder, "
            "the text encoder's token embedding, and the eight attention projections in the mid blocks of the "
            f"autoencoder's encoder and decoder are stored at {bits} bits; the autoencoder's convolutions and the "
            "normalization layers remain BF16."
        )

    @staticmethod
    def _minimax_h3_quantization_section(bits: int | None) -> str:
        from mflux.models.minimax_h3.weights.h3_weight_definition import MiniMaxH3WeightDefinition

        if bits is None:
            return (
                "This checkpoint holds the MiniMax-H3 weights as released, in the MLX-Gen layout and without "
                "quantization: the 16-bit transformer, the 50 Qwen3-VL conditioner layers the model conditions "
                "on with their vision tower, the video VAE converted from the released fp32 to the BF16 it runs at, "
                "and the fp32 audio VAE. It is the reference the "
                "quantized packages are measured against.\n\n"
                f"See the [MLX-Gen quantization docs]({ModelCardSaver.QUANTIZATION_DOC_URL}) for those measurements."
            )
        transformer_bits = MiniMaxH3WeightDefinition.component_bits("transformer", bits)
        conditioner_bits = MiniMaxH3WeightDefinition.component_bits("text_encoder", bits)
        layers = [
            f"- q{transformer_bits} for the transformer attention and feed-forward linears, the text projection, "
            "the token refiner and the per-block AdaLN projections (`adaln_proj`).",
            f"- q{conditioner_bits} for the Qwen3-VL conditioner's 50 decoder layers and token embeddings.",
            "- As released: the conditioner's vision tower, which image-to-video depends on, the transformer's "
            "fp32 input and output heads, timestep MLP and final modulation (`norm_out`), and the fp32 audio VAE.",
            "- The video VAE is stored in the BF16 it runs at; the release holds it in fp32.",
            "",
            f"See the [MLX-Gen quantization docs]({ModelCardSaver.QUANTIZATION_DOC_URL}) for the measurements "
            "behind this policy.",
        ]
        if transformer_bits == conditioner_bits:
            lead = (
                f"This is an MLX {bits}-bit checkpoint for MiniMax-H3 video generation with audio: the two large "
                "components are quantized, the small precision-critical parts are not."
            )
            measured = (
                "Measured against the released 16-bit weights on three clips, its predicted video velocity "
                "differs from the 16-bit prediction 1.2 to 2.0 times as much as a 0.1% change of the prompt "
                "embedding does (audio: 1.3 to 3.0 times), and its clips keep the fine detail of the 16-bit clips "
                "(98 to 101%). Each 8-bit weight takes the nearest level of the grid that is stored, which "
                "lowers a layer's weight error by about a quarter against MLX's default choice at the same size; "
                "on whole clips that difference is within the variation between runs."
            )
            return "\n".join([lead, "", *layers, "", measured])
        lead = (
            "This is the low-memory MLX checkpoint for MiniMax-H3 video generation with audio. It is a "
            f"mixed-width package: a {conditioner_bits}-bit conditioner and a {transformer_bits}-bit transformer."
        )
        why = (
            f"The transformer is {transformer_bits}-bit, not {bits}-bit. No layer family in it tolerates 4-bit "
            "better than another, so a 4-bit/8-bit mix has no sensitive family to protect; the mix measured at "
            f"the same size is about twice as far from the released weights as uniform {transformer_bits}-bit. "
            "Measured against the released 16-bit weights on three clips, this package's predicted video velocity "
            "differs from the 16-bit prediction 2.4 to 5.3 times as much as a 0.1% change of the prompt embedding "
            "does (audio: 3.3 to 6.0 times), and its text-to-video clips keep 80 to 88% of the fine detail of the "
            "16-bit clips. The 8-bit package ([`AbstractFramework/minimax-h3-8bit`]"
            "(https://huggingface.co/AbstractFramework/minimax-h3-8bit)) stays at 1.2 to 2.0 times and keeps the "
            "detail; this one trades fidelity for memory and disk."
        )
        return "\n".join([lead, "", *layers, "", why])

    @staticmethod
    def _minimax_h3_weights_label(bits: int | None) -> str:
        return f"`{ModelCardSaver.DEFAULT_NAMESPACE}/minimax-h3-{'bf16' if bits is None else f'{bits}bit'}`"

    @staticmethod
    def _minimax_h3_memory_note(bits: int | None) -> list[str]:
        from mflux.task_inference import (
            MINIMAX_H3_MEASURED_RUNS,
            MINIMAX_H3_MODES,
            MINIMAX_H3_PACKAGE_WEIGHT_BYTES,
            MINIMAX_H3_SMALLEST_TESTED_MACHINE,
        )

        gib = 1024**3
        if bits not in MINIMAX_H3_PACKAGE_WEIGHT_BYTES:
            return []

        def cell(width: int | None, mode: str) -> str:
            # The reference profile of the published measurements, and the smallest machine that mode ran on.
            run = next(
                (
                    run
                    for run in MINIMAX_H3_MEASURED_RUNS
                    if run.outcome == "completed"
                    and run.quantize == width
                    and (run.low_ram, run.stream_blocks) == (mode != "default", mode == "stream_blocks")
                    and (run.width, run.height, run.frames, run.steps) == (960, 544, 124, 8)
                ),
                None,
            )
            if run is None:
                return "not measured"
            machine = MINIMAX_H3_SMALLEST_TESTED_MACHINE.get(width, {}).get(mode)
            return f"{run.footprint_bytes / gib:.1f} GiB" + (f", ran on {machine} GB" if machine else "")

        # Widest first: the 16-bit package, then 8-bit, then the mixed 4-bit one.
        widths = sorted(MINIMAX_H3_PACKAGE_WEIGHT_BYTES, key=lambda width: -(width or 16))
        rows = [
            f"| {ModelCardSaver._minimax_h3_weights_label(width)}{' (this package)' if width == bits else ''} "
            f"| {MINIMAX_H3_PACKAGE_WEIGHT_BYTES[width] / gib:.1f} GiB | "
            + " | ".join(cell(width, mode) for mode in MINIMAX_H3_MODES)
            + " |"
            for width in widths
        ]
        return [
            "Choose the package and the mode by the unified memory of the Mac. Each cell is the peak memory of a "
            "run and, where it was tested, the smallest Mac memory the run completed on:",
            "",
            "| Package | Disk | Default | `--low-ram` | `--stream-blocks --low-ram` |",
            "| --- | ---: | --- | --- | --- |",
            *rows,
            "",
            "Peak memory is the whole-process footprint of one `960x544`, 124-frame, 8-step clip, measured on an "
            "Apple M5 Max with 128 GB. The smaller sizes are emulations: the same weights at the same widths "
            "ran on that Mac with the difference in RAM locked away for the whole run, not on Macs of those "
            "sizes. `--low-ram` tightens the MLX cache to 1 GB and frees the transformer before the decode. "
            "`--stream-blocks` reads each transformer block from disk for the length of its call instead of "
            "holding the transformer in memory; every step then reads the blocks again, which added about 3% to "
            "a step on average from an internal SSD. The three modes produce the same clip. Close other "
            "memory-heavy applications on a machine at the low end of a range; longer clips and larger canvases "
            "need more.",
            "",
            f"[MiniMax-H3 memory, speed and quantization]({ModelCardSaver.MINIMAX_H3_MEMORY_DOC_URL}) explains "
            "what a run holds in memory, lists every tested machine size, and compares each width with the "
            "16-bit weights.",
            "",
        ]

    @staticmethod
    def _generated_with_version(base_path: str) -> str:
        # A card rewritten for an existing package names the version that wrote its weights.
        from safetensors import safe_open

        for shard in sorted(Path(base_path).glob("*/0.safetensors")):
            with safe_open(str(shard), framework="numpy") as handle:
                stored = (handle.metadata() or {}).get("mflux_version")
            if stored:
                return stored
        return VersionUtil.get_mflux_version()

    @staticmethod
    def _compatibility_lines(base_path: str, model_name: str, terms: str) -> list[str]:
        generated_with = ModelCardSaver._generated_with_version(base_path)
        if ModelCardSaver._is_minimax_h3(model_name, terms):
            required = (
                f"Requires `mlx-gen >= {ModelCardSaver.MINIMAX_H3_MIN_VERSION}`: the memory figures and the "
                "`--stream-blocks` option on this card are those of that release."
            )
        else:
            required = f"Requires `mlx-gen >= {generated_with}`."
        return [required, "", f"Generated with `mlx-gen {generated_with}`."]

    @staticmethod
    def _quantization_section(terms: str, bits: int | None, model_config: Any = None) -> str:
        if bits is not None and ModelCardSaver._is_flux3(model_config):
            return ModelCardSaver._flux3_quantization_section(bits)

        if "minimax-h3" in terms:
            return ModelCardSaver._minimax_h3_quantization_section(bits)

        if bits == 8 and "fibo" in terms:
            return "\n".join(
                [
                    "This is an MLX mixed q8/BF16 checkpoint for base FIBO text-to-image generation:",
                    "",
                    "- q8 for quantizable FIBO transformer and text-encoder linears.",
                    "- BF16 for the FIBO VAE.",
                    "- BF16 for FIBO conditioning, timestep, caption-projection, normalization, "
                    "and output-projection paths that are precision-sensitive in MLX-Gen.",
                    "",
                    f"See the [MLX-Gen quantization docs]({ModelCardSaver.QUANTIZATION_DOC_URL}) "
                    "for compatibility notes and measured FIBO behavior.",
                ]
            )

        if bits == 4 and "fibo" in terms:
            return "\n".join(
                [
                    "This is an MLX mixed q4/BF16 checkpoint for base FIBO text-to-image generation:",
                    "",
                    "- q4 for quantizable FIBO transformer and text-encoder linears.",
                    "- BF16 for the FIBO VAE.",
                    "- BF16 for FIBO conditioning, timestep, caption-projection, normalization, "
                    "and output-projection paths that are precision-sensitive in MLX-Gen.",
                    "",
                    f"See the [MLX-Gen quantization docs]({ModelCardSaver.QUANTIZATION_DOC_URL}) "
                    "for compatibility notes and measured FIBO behavior.",
                ]
            )

        if bits == 4 and "qwen" in terms:
            return "\n".join(
                [
                    "This is a mixed q4/q8 checkpoint for Qwen Image generation and editing. "
                    "Fully q4 Qwen checkpoints can lose coherent generative behavior, so MLX-Gen "
                    "uses a mixed policy:",
                    "",
                    "- q4 for most Qwen transformer attention, feed-forward, and projection linears.",
                    "- q8 for Qwen `*.img_mod_linear` transformer modulation layers.",
                    "- q4 for group64-compatible Qwen text-encoder language linears.",
                    "- q8 for group64-compatible Qwen text-encoder visual linears.",
                    "- BF16 for the VAE, norms, embeddings, and linears that are not MLX group64-compatible.",
                    "",
                    f"See the [MLX-Gen quantization docs]({ModelCardSaver.QUANTIZATION_DOC_URL}) "
                    "for the current mixed q4/q8 policy and compatibility notes.",
                ]
            )

        if bits == 4 and "ernie" in terms:
            return "\n".join(
                [
                    "This is an MLX mixed q4/q8 checkpoint for ERNIE Image Turbo. Fully q4 "
                    "ERNIE checkpoints can drift from BF16/q8 behavior, so MLX-Gen uses a "
                    "model-specific mixed policy:",
                    "",
                    "- q4 for ERNIE transformer Q/K attention projections and feed-forward modules.",
                    "- q8 for ERNIE transformer V/O attention projections.",
                    "- q8 for ERNIE text projection, timestep embedding, AdaLN modulation, final norm, and final projection.",
                    "- q8 for Mistral3 text-encoder and Prompt Enhancer linears.",
                    "- q8 for quantizable ERNIE VAE attention modules.",
                    "- BF16 for norms, convolutions, and other non-quantizable parameters.",
                    "",
                    f"See the [MLX-Gen quantization docs]({ModelCardSaver.QUANTIZATION_DOC_URL}) "
                    "for compatibility notes and measured ERNIE q4/q8 behavior.",
                    "",
                    "Prepared ERNIE folders contain the ordinary text-to-image generation stack. "
                    "ERNIE Prompt Enhancer files are not bundled in this checkpoint.",
                ]
            )

        if bits == 8 and "ernie" in terms:
            return "\n".join(
                [
                    "This is an MLX q8 checkpoint for ERNIE Image Turbo. MLX-Gen uses "
                    "8-bit quantization for ERNIE modules where MLX supports quantization:",
                    "",
                    "- q8 for quantizable ERNIE transformer modules.",
                    "- q8 for quantizable ERNIE text-encoder modules.",
                    "- q8 for quantizable ERNIE VAE attention modules.",
                    "- BF16 for norms, convolutions, and other non-quantizable parameters.",
                    "",
                    "ERNIE q4 uses a model-specific mixed q4/q8 policy because fully q4 "
                    "checkpoints can drift from BF16/q8 behavior.",
                    "",
                    f"See the [MLX-Gen quantization docs]({ModelCardSaver.QUANTIZATION_DOC_URL}) "
                    "for compatibility notes and measured ERNIE q4/q8 behavior.",
                    "",
                    "Prepared ERNIE folders contain the ordinary text-to-image generation stack. "
                    "ERNIE Prompt Enhancer files are not bundled in this checkpoint.",
                ]
            )

        if bits == 8 and "wan" in terms:
            wan_label = ModelCardSaver._wan_model_label(terms)
            return "\n".join(
                [
                    f"This is an MLX q8 checkpoint for {wan_label}. It is a mixed q8/BF16 package: "
                    "MLX-Gen uses 8-bit quantization for Wan modules where MLX supports quantization, "
                    "and preserves runtime-sensitive or unsupported paths at BF16:",
                    "",
                    "- q8 for quantizable Wan transformer attention and feed-forward modules.",
                    "- BF16 for the Wan VAE.",
                    "- BF16 for Wan transformer conditioning/output projection linears, the UMT5 text encoder, "
                    "scheduler metadata, tokenizer files, norms, convolutions, and other non-quantizable parameters.",
                    "",
                    "Wan q4 quality and any possible mixed q4/q8 policy are still under validation. "
                    "Prefer q8 for publishable Wan checkpoints until the q4 policy is documented.",
                    "",
                    f"See the [MLX-Gen quantization docs]({ModelCardSaver.QUANTIZATION_DOC_URL}) "
                    "for compatibility notes.",
                ]
            )

        if bits == 4 and "wan" in terms:
            wan_label = ModelCardSaver._wan_model_label(terms)
            return "\n".join(
                [
                    f"This is an experimental MLX 4-bit checkpoint for {wan_label}. Wan q4 quality is still "
                    "under validation in MLX-Gen; do not treat this checkpoint as equivalent to BF16/q8 unless "
                    "side-by-side video tests confirm acceptable motion and visual quality.",
                    "",
                    "Prefer q8 for publishable Wan checkpoints until the Wan q4 or mixed q4/q8 policy is documented.",
                    "",
                    f"See the [MLX-Gen quantization docs]({ModelCardSaver.QUANTIZATION_DOC_URL}) "
                    "for compatibility notes.",
                ]
            )

        if bits is None and "wan" in terms:
            wan_label = ModelCardSaver._wan_model_label(terms)
            return "\n".join(
                [
                    f"This checkpoint stores MLX-Gen {wan_label} weights without an explicit quantization level.",
                    "",
                    "For Wan checkpoints, MLX-Gen loads transformer and VAE weights at BF16 runtime precision. "
                    "The UMT5 text encoder is preserved from the source model. Wan supports text-to-video and "
                    "selected image-to-video routes depending on the source model.",
                ]
            )

        if bits is None and "ernie" in terms:
            return (
                "This checkpoint stores MLX-Gen ERNIE Image Turbo generation weights without an explicit "
                "quantization level. Prepared ERNIE folders contain the ordinary text-to-image generation "
                "stack; ERNIE Prompt Enhancer files are not bundled in this checkpoint."
            )

        if bits is None and "fibo" in terms:
            return (
                "This checkpoint stores MLX-Gen base FIBO text-to-image weights without an explicit "
                "quantization level. FIBO Edit is a separate source model and is not bundled."
            )

        if bits is not None and "seedvr2" in terms:
            seedvr2_label = ModelCardSaver._seedvr2_model_label(terms)
            return "\n".join(
                [
                    f"This is an MLX {bits}-bit checkpoint for {seedvr2_label} image super-resolution.",
                    "",
                    f"- q{bits} for quantizable SeedVR2 transformer linears and VAE attention linears.",
                    "- BF16 for convolutions, normalization layers, and other non-quantizable parameters.",
                    "- MLX-Gen supplies the static SeedVR2 positive embedding at runtime when the prepared checkpoint does not bundle it.",
                    "",
                    f"See the [MLX-Gen quantization docs]({ModelCardSaver.QUANTIZATION_DOC_URL}) "
                    "for compatibility notes and measured behavior.",
                ]
            )

        if bits is None and "seedvr2" in terms:
            seedvr2_label = ModelCardSaver._seedvr2_model_label(terms)
            return (
                f"This checkpoint stores MLX-Gen {seedvr2_label} image super-resolution weights without "
                "an explicit quantization level."
            )

        if bits == 8:
            section = (
                "This is an MLX q8 checkpoint. Quantizable modules are saved at 8-bit where "
                "the model layout supports MLX quantization; VAE weights and non-quantizable "
                "layers remain BF16."
            )
            if "qwen" in terms:
                section += (
                    " The Qwen-specific mixed q4/q8 policy only applies when preparing Qwen models "
                    f"with `--quantize 4`; see the [MLX-Gen quantization docs]({ModelCardSaver.QUANTIZATION_DOC_URL})."
                )
            return section

        if bits is not None:
            return (
                f"This is an MLX {bits}-bit checkpoint. Model-specific quantization predicates "
                "may keep unsupported layers unquantized or at a different precision. "
                f"See the [MLX-Gen quantization docs]({ModelCardSaver.QUANTIZATION_DOC_URL}) "
                "for compatibility notes."
            )

        return "This checkpoint stores MLX-Gen weights without an explicit quantization level."

    @staticmethod
    def _source_model_line(model_name: str) -> str:
        if ModelCardSaver._is_huggingface_repo_id(model_name):
            return f"Original model: [`{model_name}`](https://huggingface.co/{model_name})."
        return f"Original model reference: `{model_name}`."

    @staticmethod
    def _usage_note(terms: str, bits: int | None, model_config: Any = None) -> list[str]:
        if ModelCardSaver._is_flux3(model_config):
            from mflux.models.flux3.latent_creator.flux3_reference_images import Flux3ReferenceImages

            if getattr(model_config, "supports_guidance", False):
                guidance = (
                    "This is the base checkpoint: it runs classifier-free guidance and accepts `--guidance` and "
                    "`--negative-prompt`."
                )
            else:
                guidance = (
                    "This is the distilled checkpoint: it runs without classifier-free guidance, so leave "
                    "`--guidance` and `--negative-prompt` out."
                )
            return [
                "FLUX.3 Image Klein is trained on full scene captions: describe the subject, the setting, the "
                "composition, the light and the style in whole sentences. Add `--image reference.png` to edit an "
                f"image, or `--images` with up to {Flux3ReferenceImages.MAX_REFERENCES} images to generate from "
                "several references. "
                f"{guidance} The step count defaults to the checkpoint's own.",
                "",
            ]
        if "minimax-h3" in terms:
            return [
                "The package holds the base MiniMax-H3 weights and no adapter. `--base-model` selects the schedule "
                "at run time:",
                "",
                "| `--base-model` | Schedule | Default canvas | Steps |",
                "| --- | --- | --- | --- |",
                "| `minimax-h3-turbo-544p` | lightx2v 8-step Turbo adapter trained at 544p (recommended) | `960x544` | 8 |",
                "| `minimax-h3-turbo` | lightx2v 8-step Turbo adapter trained at 768p | `1344x768` | 8 |",
                "| omitted | Base model, no adapter | `1344x768` | 50 |",
                "",
                "Pass the same `--base-model` to `mlxgen download` so the matching Turbo adapter is cached; "
                "generation never downloads. Do not pass `--quantize` when loading this package. Add "
                "`--image-path keyframe.png` for first-frame image-to-video. Each run writes one MP4 with 24 fps "
                "video and a synchronized stereo AAC track. This repository is gated: accept the license terms on "
                "its Hugging Face page, then sign in with `hf auth login` before `mlxgen download`.",
                "",
                *ModelCardSaver._minimax_h3_memory_note(bits),
                f"See the [MiniMax-H3 guide]({ModelCardSaver.MINIMAX_H3_DOC_URL}) for prompting, sizing, "
                "measured runtime and limits.",
                "",
            ]
        if "wan" in terms and "a14b" in terms and bits == 8:
            return [
                "The q8 A14B example below is intentionally validation-sized. Do not use this card to claim "
                "full-size `1280x720`, 81-frame, 40-step readiness until that exact path has passed video "
                "integrity and quality validation.",
                "",
                "The measured A14B memory rows in the MLX-Gen quantization docs are short low-RAM profiles "
                "on an Apple M5 Max with 128 GiB unified memory. `Physical Peak` is full-process Darwin "
                "physical footprint, `Max RSS` can under-report Apple unified-memory/Metal pressure, and "
                "`MLX Peak` is only the MLX allocator high-water mark.",
                "",
            ]
        if "wan" in terms and "a14b" in terms:
            return [
                "The usage command below is a recommended full-size Wan A14B shape. The measured memory "
                "rows in the MLX-Gen quantization docs are separate short low-RAM validation profiles.",
                "",
                "For memory tables: `Physical Peak` is full-process Darwin physical footprint, `Max RSS` "
                "can under-report Apple unified-memory/Metal pressure, and `MLX Peak` is only the MLX "
                "allocator high-water mark.",
                "",
            ]
        return []

    @staticmethod
    def _command_surface_line(terms: str) -> str:
        if "seedvr2" in terms:
            return "Use `mlxgen download` and `mlxgen upscale` for this SeedVR2 package."
        return "Use the `mlxgen` command and Python import path for new MLX-Gen projects."

    @staticmethod
    def _usage_block(
        repo_id: str, pipeline_tag: str, terms: str, bits: int | None, model_config: Any = None
    ) -> list[str]:
        if "minimax-h3" in terms:
            return [
                "```bash",
                "python -m pip install -U mlx-gen",
                "",
                f"mlxgen download --model {repo_id} --base-model minimax-h3-turbo-544p",
                "",
                "mlxgen generate \\",
                f"  --model {repo_id} \\",
                "  --base-model minimax-h3-turbo-544p \\",
                '  --prompt "A red fox trots through fresh powder snow in a birch forest at dawn. Halfway through '
                'the clip it stops, ears twitching toward the camera, then bounds forward." \\',
                '  --soundscape "Soft crunch of paws in dry snow, a faint wind, two distant crow caws." \\',
                '  --music "Sparse, gentle piano notes, slow tempo." \\',
                "  --seed 42 \\",
                "  --metadata \\",
                "  --output fox.mp4",
                "```",
                "",
                "On a Mac with less memory than the default mode needs, add `--low-ram`, and then `--stream-blocks`.",
            ]
        if "seedvr2" in terms:
            return [
                "```bash",
                "python -m pip install -U mlx-gen",
                "",
                f"mlxgen download --model {repo_id}",
                "",
                "mlxgen upscale \\",
                f"  --model {repo_id} \\",
                "  --image-path input.png \\",
                "  --resolution 2x \\",
                "  --seed 42 \\",
                "  --metadata \\",
                "  --output upscaled.png",
                "```",
            ]
        return [
            "```bash",
            "python -m pip install -U mlx-gen",
            "",
            f"mlxgen download --model {repo_id}",
            "",
            "mlxgen generate \\",
            f"  --model {repo_id} \\",
            *ModelCardSaver._usage_lines(pipeline_tag, terms, bits, model_config),
            "```",
        ]

    @staticmethod
    def _usage_lines(pipeline_tag: str, terms: str, bits: int | None, model_config: Any = None) -> list[str]:
        if ModelCardSaver._is_flux3(model_config):
            return [
                '  --prompt "Your full scene caption here" \\',
                "  --seed 42 \\",
                "  --output image.png",
            ]

        if "wan" in terms:
            if ModelCardSaver._wan_is_i2v_only(terms):
                return [
                    "  --image input.png \\",
                    '  --prompt "Your video prompt here" \\',
                    *(
                        ["  --width 384 \\", "  --height 384 \\"]
                        if bits == 8 and "a14b" in terms
                        else ["  --width 224 \\", "  --height 384 \\"]
                    ),
                    "  --frames 33 \\",
                    "  --steps 12 \\",
                    "  --guidance 3.5 \\",
                    "  --guidance-2 3.5 \\",
                    "  --fps 8 \\",
                    "  --seed 4242 \\",
                    *(["  --low-ram \\"] if bits == 8 and "a14b" in terms else []),
                    "  --metadata \\",
                    "  --output video.mp4",
                ]
            if "a14b" in terms:
                if bits == 8:
                    return [
                        '  --prompt "Your video prompt here" \\',
                        "  --width 384 \\",
                        "  --height 224 \\",
                        "  --frames 33 \\",
                        "  --steps 12 \\",
                        "  --guidance 4 \\",
                        "  --guidance-2 3 \\",
                        "  --fps 8 \\",
                        "  --seed 4242 \\",
                        "  --low-ram \\",
                        "  --metadata \\",
                        "  --output video.mp4",
                    ]
                return [
                    '  --prompt "Your video prompt here" \\',
                    "  --width 1280 \\",
                    "  --height 720 \\",
                    "  --frames 81 \\",
                    "  --steps 40 \\",
                    "  --guidance 4 \\",
                    "  --guidance-2 3 \\",
                    "  --fps 16 \\",
                    "  --seed 42 \\",
                    "  --output video.mp4",
                ]
            return [
                '  --prompt "Your video prompt here" \\',
                "  --width 1280 \\",
                "  --height 704 \\",
                "  --frames 121 \\",
                "  --steps 50 \\",
                "  --guidance 5 \\",
                "  --fps 24 \\",
                "  --seed 42 \\",
                "  --output video.mp4",
            ]

        if pipeline_tag == "image-to-image":
            return [
                "  --image path_to_image.png \\",
                '  --prompt "Your edit prompt here" \\',
                "  --steps 20 \\",
                "  --seed 42 \\",
                "  --output edited.png",
            ]

        if "z-image-turbo" in terms or "zimage-turbo" in terms:
            return [
                '  --prompt "Your prompt here" \\',
                "  --steps 8 \\",
                "  --guidance 0 \\",
                "  --seed 42 \\",
                "  --output image.png",
            ]

        if "ernie-image-turbo" in terms or "ernie" in terms:
            return [
                '  --prompt "Your prompt here" \\',
                "  --width 512 \\",
                "  --height 512 \\",
                "  --steps 8 \\",
                "  --guidance 1 \\",
                "  --seed 42 \\",
                "  --output image.png",
            ]

        if "z-image" in terms or "zimage" in terms:
            return [
                '  --prompt "Your prompt here" \\',
                "  --steps 50 \\",
                "  --guidance 4 \\",
                "  --seed 42 \\",
                "  --output image.png",
            ]

        return [
            '  --prompt "Your prompt here" \\',
            "  --steps 20 \\",
            "  --seed 42 \\",
            "  --output image.png",
        ]

    @staticmethod
    def _tags(terms: str, bits: int | None, pipeline_tag: str, model_config: Any = None) -> list[str]:
        tags = ["mlx", "mlx-gen", "mflux", "apple-silicon"]
        if bits is not None:
            tags.append(f"{bits}-bit")
        if ModelCardSaver._is_flux3(model_config):
            return ModelCardSaver._deduplicate([*tags, "flux", "flux3"])
        if bits == 4 and ("qwen" in terms or "ernie" in terms):
            tags.extend(["mixed-q4", "mixed-q4-q8"])
        if bits == 8 and "wan" in terms:
            tags.append("mixed-q8-bf16")
        if bits == 4 and "fibo" in terms:
            tags.append("mixed-q4-bf16")
        if bits == 8 and "fibo" in terms:
            tags.append("mixed-q8-bf16")
        if "qwen" in terms:
            tags.extend(["qwen", "qwen-image"])
        if ("edit" in terms or pipeline_tag == "image-to-image") and "seedvr2" not in terms:
            tags.append("image-editing")
        if "flux" in terms:
            tags.append("flux")
        if "flux2" in terms or "flux.2" in terms:
            tags.append("flux2")
        if "z-image" in terms or "zimage" in terms:
            tags.append("z-image")
        if "ernie" in terms:
            tags.extend(["ernie", "ernie-image", "ernie-image-turbo"])
        if "minimax-h3" in terms:
            if bits is not None:
                tags.extend(["mixed-q8-bf16"] if bits >= 8 else ["mixed-q4", "mixed-precision"])
            else:
                tags.append("bf16")
            tags.extend(
                [
                    "minimax-h3",
                    "video-generation",
                    "text-to-video",
                    "image-to-video",
                    "audio-video-generation",
                    "synchronized-audio-video",
                ]
            )
        if "wan" in terms:
            tags.extend(["wan", "wan2.2", "video-generation"])
            if ModelCardSaver._wan_supports_text_to_video(terms):
                tags.append("text-to-video")
            if ModelCardSaver._wan_supports_image_to_video(terms):
                tags.append("image-to-video")
            if "a14b" in terms:
                tags.append("wan-a14b")
        if "fibo" in terms:
            tags.append("fibo")
        if "seedvr2" in terms:
            tags.extend(["seedvr2", "image-upscaling", "super-resolution"])
        return ModelCardSaver._deduplicate(tags)

    @staticmethod
    def _pipeline_tag(terms: str, model_config: Any = None) -> str:
        if ModelCardSaver._is_flux3(model_config):
            return "text-to-image"
        if "minimax-h3" in terms:
            return "text-to-video"
        if "wan" in terms:
            if ModelCardSaver._wan_is_i2v_only(terms):
                return "image-to-video"
            return "text-to-video"
        if "seedvr2" in terms:
            return "image-to-image"
        if any(term in terms for term in ("edit", "kontext", "fill", "depth", "controlnet", "redux")):
            return "image-to-image"
        return "text-to-image"

    @staticmethod
    def _model_terms(model: Any) -> str:
        model_config = getattr(model, "model_config", None)
        # The name rules of other families read these terms, so a FLUX.3 package leaves its own folder name out.
        own_name = (
            ""
            if ModelCardSaver._is_flux3(model_config)
            else ConfigResolution.identifying_name(str(getattr(model_config, "model_name", "") or ""))
        )
        values = [
            own_name,
            getattr(model_config, "base_model", ""),
            model.__class__.__name__,
        ]
        values.extend(getattr(model_config, "aliases", []) or [])
        return " ".join(str(value) for value in values if value).lower()

    @staticmethod
    def _wan_model_label(terms: str) -> str:
        if "a14b" in terms:
            return "Wan2.2 A14B"
        if "ti2v" in terms or "5b" in terms:
            return "Wan2.2 TI2V-5B"
        return "Wan2.2"

    @staticmethod
    def _seedvr2_model_label(terms: str) -> str:
        if "7b" in terms:
            return "SeedVR2 7B"
        return "SeedVR2 3B"

    @staticmethod
    def _wan_supports_text_to_video(terms: str) -> bool:
        return not ModelCardSaver._wan_is_i2v_only(terms)

    @staticmethod
    def _wan_supports_image_to_video(terms: str) -> bool:
        return ModelCardSaver._wan_is_ti2v_model(terms) or ModelCardSaver._wan_is_i2v_only(terms)

    @staticmethod
    def _wan_is_i2v_only(terms: str) -> bool:
        if any(token in terms for token in ("i2v-a14b", "i2v_a14b", "a14b-i2v", "a14b_i2v")):
            return True
        return "i2v" in terms and "ti2v" not in terms

    @staticmethod
    def _wan_is_ti2v_model(terms: str) -> bool:
        return any(token in terms for token in ("ti2v-5b", "ti2v_5b", "5b-ti2v", "5b_ti2v"))

    @staticmethod
    def _contributor_line(bits: int | None) -> str:
        action = "Prepared" if bits is None else "Quantized"
        return f"{action} and contributed by {ModelCardSaver.CONTRIBUTOR}."

    @staticmethod
    def _model_name(model: Any) -> str:
        model_config = getattr(model, "model_config", None)
        return str(getattr(model_config, "model_name", "unknown-model"))

    @staticmethod
    def _repo_name(model_name: str) -> str:
        return Path(model_name).name.lower().replace("_", "-")

    @staticmethod
    def _is_huggingface_repo_id(model_name: str) -> bool:
        return "/" in model_name and model_name.count("/") == 1 and not model_name.startswith(("./", "../", "~/"))

    @staticmethod
    def _is_flux2_9b(model_name: str, terms: str) -> bool:
        normalized = f"{ConfigResolution.identifying_name(model_name)} {terms}".lower()
        return "flux.2-klein" in normalized and "9b" in normalized

    @staticmethod
    def _is_flux3(model_config: Any) -> bool:
        return ModelConfig.has_flux3_aliases(getattr(model_config, "aliases", None) or ())

    @staticmethod
    def _source_model(model_config: Any, fallback: str = "") -> str:
        # The catalog model the weights were converted from: a derived config names it as its base model.
        return str(getattr(model_config, "base_model", None) or getattr(model_config, "model_name", None) or fallback)

    @staticmethod
    def _flux3_license_link(source_model: str) -> str:
        if ModelCardSaver._is_huggingface_repo_id(source_model):
            return f"https://huggingface.co/{source_model}/blob/main/LICENSE.md"
        return ModelCardSaver.FLUX3_LICENSE_LINK

    @staticmethod
    def _is_minimax_h3(model_name: str, terms: str) -> bool:
        return "minimax-h3" in f"{ConfigResolution.identifying_name(model_name)} {terms}".lower()

    @staticmethod
    def _is_fibo_model(model_name: str, terms: str) -> bool:
        normalized = f"{ConfigResolution.identifying_name(model_name)} {terms}".lower()
        return "fibo" in normalized

    @staticmethod
    def _flux_noncommercial_license_link(model_name: str) -> str:
        if ModelCardSaver._is_huggingface_repo_id(model_name):
            return f"https://huggingface.co/{model_name}/blob/main/LICENSE.md"
        return ModelCardSaver.FLUX_NON_COMMERCIAL_LICENSE_LINK

    @staticmethod
    def _fibo_license_link(model_name: str) -> str:
        if ModelCardSaver._is_huggingface_repo_id(model_name):
            return f"https://huggingface.co/{model_name}"
        return "https://huggingface.co/briaai/FIBO"

    @staticmethod
    def _is_apache_model(model_name: str, terms: str) -> bool:
        normalized = f"{ConfigResolution.identifying_name(model_name)} {terms}".lower()
        return (
            "qwen" in normalized
            or "z-image" in normalized
            or "zimage" in normalized
            or "ernie" in normalized
            or "wan" in normalized
            or "seedvr2" in normalized
            or ("flux.2-klein" in normalized and "4b" in normalized)
        )

    @staticmethod
    def _deduplicate(values: list[str]) -> list[str]:
        seen = set()
        result = []
        for value in values:
            if value in seen:
                continue
            seen.add(value)
            result.append(value)
        return result
