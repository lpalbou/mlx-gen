import importlib
import json
import sys
from pathlib import Path

import pytest
import toml
from PIL import Image, ImageChops

import mlxgen
from mflux.cli import mlx_gen
from mflux.cli.mlx_gen import RouterInvocation
from mflux.models.common.download_policy import DownloadRequiredError, downloads_enabled
from mflux.utils.outpaint_util import OutpaintUtil


def test_generate_help_renders_padding_examples(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["mlxgen", "generate", "--help"])

    with pytest.raises(SystemExit) as exc:
        mlx_gen.main()

    assert exc.value.code == 0
    help_output = capsys.readouterr().out
    normalized_help = " ".join(help_output.split())
    assert "--reframe-padding" in help_output
    assert "--debug" in help_output
    assert "--mask-path" in help_output
    assert "--video-mask-path" in help_output
    assert "--controlnet-image-path" in help_output
    assert "0,25%,0,25%" in help_output
    assert "localized masked edit or inpaint" in normalized_help


def test_generate_help_scopes_failure_diagnostics_to_wan_only(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["mlxgen", "generate", "--help"])

    with pytest.raises(SystemExit) as exc:
        mlx_gen.main()

    assert exc.value.code == 0
    help_output = capsys.readouterr().out
    # argparse may wrap long option names at hyphens; rejoin before phrase checks.
    normalized_help = " ".join(help_output.replace("-\n", "-").split())
    assert "--json-events" in help_output
    assert "Wan video routes also accept --failure-diagnostics" in normalized_help


def test_top_level_help_reports_version_and_release_date(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["mlxgen", "--help"])
    monkeypatch.setattr(
        mlx_gen.VersionUtil, "format_cli_release_label", staticmethod(lambda: "MLX-Gen 9.9.9 (2099-01-01)")
    )

    mlx_gen.main()

    help_output = capsys.readouterr().out
    assert "MLX-Gen 9.9.9 (2099-01-01)" in help_output
    assert "Prepare local model assets and generate images or videos with MLX-Gen." in help_output
    assert "generate    Generate images or videos, and edit images" in help_output
    assert "upscale     Restore or upscale images and videos with SeedVR2 or SwiftVR." in help_output


def test_generate_help_calls_out_first_frame_image_to_video(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["mlxgen", "generate", "--help"])

    with pytest.raises(SystemExit) as exc:
        mlx_gen.main()

    assert exc.value.code == 0
    help_output = capsys.readouterr().out
    assert "Wan first-frame image-to-video" in help_output
    assert "mlxgen upscale --video-path" in help_output


def test_upscale_help_calls_out_both_restoration_families(monkeypatch, capsys):
    from mflux.models.seedvr2.cli import seedvr2_upscale

    monkeypatch.setattr(sys, "argv", ["mlxgen", "upscale", "--help"])

    with pytest.raises(SystemExit) as exc:
        seedvr2_upscale.main()

    assert exc.value.code == 0
    help_output = capsys.readouterr().out
    assert "Restore or upscale an image or video." in help_output
    # The upscale command hosts two restoration families; both must be discoverable
    # from --help, and SwiftVR must be described as source-resolution only.
    assert "SeedVR2 provides diffusion-based" in help_output
    assert "SwiftVR provides one-step restoration at the source" in help_output
    assert "Restoration model handle" in help_output
    assert "swiftvr" in help_output


@pytest.mark.parametrize(
    "module_name,argv0,preservation_phrases",
    [
        # Each backend's --outpaint-padding help must name the preservation strategy that route
        # actually runs, not the other one's.
        (
            "mflux.models.flux2.cli.flux2_edit_generate",
            "mflux-generate-flux2-edit",
            ("lock the source region in latent space", "transition band"),
        ),
        (
            "mflux.models.qwen.cli.qwen_image_edit_generate",
            "mflux-generate-qwen-edit",
            ("adaptive", "source blend"),
        ),
    ],
)
def test_backend_edit_help_renders_canvas_expansion_options(
    module_name, argv0, preservation_phrases, monkeypatch, capsys
):
    module = importlib.import_module(module_name)
    monkeypatch.setattr(sys, "argv", [argv0, "--help"])

    with pytest.raises(SystemExit) as exc:
        module.main()

    assert exc.value.code == 0
    help_output = " ".join(capsys.readouterr().out.split())
    assert "--reframe-padding" in help_output
    assert "--outpaint-padding" in help_output
    for phrase in preservation_phrases:
        assert phrase in help_output


def test_flux2_legacy_help_calls_out_mlxgen_generate(monkeypatch, capsys):
    from mflux.models.flux2.cli import flux2_edit_generate

    monkeypatch.setattr(sys, "argv", ["mflux-generate-flux2-edit", "--help"])

    with pytest.raises(SystemExit) as exc:
        flux2_edit_generate.main()

    assert exc.value.code == 0
    help_output = capsys.readouterr().out
    assert "Legacy compatibility command" in help_output
    assert "mlxgen generate" in help_output


def test_flux2_legacy_generate_help_calls_out_mlxgen_generate(monkeypatch, capsys):
    from mflux.models.flux2.cli import flux2_generate

    monkeypatch.setattr(sys, "argv", ["mflux-generate-flux2", "--help"])

    with pytest.raises(SystemExit) as exc:
        flux2_generate.main()

    assert exc.value.code == 0
    help_output = capsys.readouterr().out
    assert "Legacy compatibility command" in help_output
    assert "mlxgen generate" in help_output


def test_flux2_edit_backend_runs_distilled_outpaint_at_guidance_one(tmp_path, monkeypatch):
    # Distilled Klein reaches the same latent-locked outpaint model as base Klein. The one thing
    # that must not follow it across is the base guidance default: these weights are
    # step-distilled and CFG above 1.0 is out of distribution.
    from mflux.models.flux2.cli import flux2_edit_generate

    source = tmp_path / "source.png"
    output = tmp_path / "out.png"
    Image.new("RGB", (128, 64), color="white").save(source)
    observed = {}

    class FakeImage:
        def __init__(self, image):
            self.image = image
            self.image_path = None
            self.image_paths = None

        def save(self, **kwargs):
            self.image.save(kwargs["path"])

    class FakeFlux2Outpaint:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_image(self, **kwargs):
            observed["generate"] = kwargs
            return FakeImage(Image.open(kwargs["canvas"].canvas_path).convert("RGB"))

    monkeypatch.setattr(flux2_edit_generate, "Flux2KleinOutpaint", FakeFlux2Outpaint)
    monkeypatch.setattr(flux2_edit_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-flux2-edit",
            "--model",
            "flux2-klein-4b",
            "--image-paths",
            str(source),
            "--outpaint-padding",
            "0,25%,0,25%",
            "--prompt",
            "extend",
            "--output",
            str(output),
        ],
    )

    flux2_edit_generate.main()

    assert observed["generate"]["guidance"] == 1.0
    assert observed["generate"]["canvas"].source_width == 128


def test_flux2_edit_backend_rejects_cfg_on_distilled_outpaint(tmp_path, monkeypatch, capsys):
    from mflux.models.flux2.cli import flux2_edit_generate

    source = tmp_path / "source.png"
    Image.new("RGB", (128, 64), color="white").save(source)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-flux2-edit",
            "--model",
            "flux2-klein-4b",
            "--image-paths",
            str(source),
            "--outpaint-padding",
            "0,25%,0,25%",
            "--guidance",
            "4.0",
            "--prompt",
            "extend",
        ],
    )

    with pytest.raises(SystemExit):
        flux2_edit_generate.main()

    assert "only supported for FLUX.2 base models" in capsys.readouterr().err


def test_flux2_edit_backend_rejects_negative_prompt_with_migration_guidance(monkeypatch, capsys):
    from mflux.models.flux2.cli import flux2_edit_generate

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-flux2-edit",
            "--model",
            "flux2-klein-4b",
            "--image-paths",
            "input.png",
            "--prompt",
            "add sunglasses",
            "--negative-prompt",
            "blurry",
        ],
    )

    with pytest.raises(SystemExit):
        flux2_edit_generate.main()

    error_output = capsys.readouterr().err
    assert "not supported for FLUX.2" in error_output
    assert "mlxgen generate" in error_output
    assert "legacy compatibility command" in error_output


def test_qwen_base_single_image_requires_latent_strength(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "Qwen/Qwen-Image",
                "--image",
                "input.png",
                "--prompt",
                "make it cinematic",
            ]
        )

    assert "image-strength is required for latent image-to-image mode" in capsys.readouterr().err


def test_routes_qwen_single_image_with_strength_to_latent_generation():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "Qwen/Qwen-Image",
            "--image",
            "input.png",
            "--image-strength",
            "0.4",
            "--prompt",
            "make it cinematic",
        ]
    )

    assert invocation.target_name == "mflux-generate-qwen"
    assert invocation.argv == [
        "mflux-generate-qwen",
        "--model",
        "Qwen/Qwen-Image",
        "--image-path",
        "input.png",
        "--image-strength",
        "0.4",
        "--prompt",
        "make it cinematic",
    ]


def test_qwen_backend_defaults_to_flow_match_scheduler(monkeypatch):
    from mflux.models.qwen.cli import qwen_image_generate

    observed = {}

    class FakeImage:
        def save(self, **kwargs):
            observed["save"] = kwargs

    class FakeQwenImage:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_image(self, **kwargs):
            observed["generate"] = kwargs
            return FakeImage()

    monkeypatch.setattr(qwen_image_generate, "QwenImage", FakeQwenImage)
    monkeypatch.setattr(qwen_image_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-qwen",
            "--model",
            "qwen-image",
            "--prompt",
            "a spaceship in the snow",
            "--output",
            "out.png",
        ],
    )

    qwen_image_generate.main()

    assert observed["generate"]["scheduler"] == "flow_match_euler_discrete"


def test_qwen_backend_omitted_negative_prompt_stays_none(monkeypatch):
    from mflux.models.qwen.cli import qwen_image_generate

    observed = {}

    class FakeImage:
        def save(self, **kwargs):
            observed["save"] = kwargs

    class FakeQwenImage:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_image(self, **kwargs):
            observed["generate"] = kwargs
            return FakeImage()

    monkeypatch.setattr(qwen_image_generate, "QwenImage", FakeQwenImage)
    monkeypatch.setattr(qwen_image_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-qwen",
            "--model",
            "qwen-image",
            "--prompt",
            "a spaceship in the snow",
            "--output",
            "out.png",
        ],
    )

    qwen_image_generate.main()

    assert observed["generate"]["negative_prompt"] is None


def test_qwen_backend_explicit_empty_negative_prompt_is_preserved(monkeypatch):
    from mflux.models.qwen.cli import qwen_image_generate

    observed = {}

    class FakeImage:
        def save(self, **kwargs):
            observed["save"] = kwargs

    class FakeQwenImage:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_image(self, **kwargs):
            observed["generate"] = kwargs
            return FakeImage()

    monkeypatch.setattr(qwen_image_generate, "QwenImage", FakeQwenImage)
    monkeypatch.setattr(qwen_image_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-qwen",
            "--model",
            "qwen-image",
            "--prompt",
            "a spaceship in the snow",
            "--negative",
            "",
            "--output",
            "out.png",
        ],
    )

    qwen_image_generate.main()

    assert observed["generate"]["negative_prompt"] == ""


def test_qwen_edit_backend_outpaint_preserves_source_region(monkeypatch, tmp_path, capsys):
    from mflux.models.qwen.cli import qwen_image_edit_generate

    source = tmp_path / "source.png"
    output = tmp_path / "out.png"
    Image.new("RGB", (12, 8), color=(20, 40, 60)).save(source)
    observed = {}

    class FakeImage:
        def __init__(self, image):
            self.image = image
            self.image_paths = None

        def save(self, **kwargs):
            observed["save"] = kwargs
            observed["extra_metadata"] = dict(getattr(self, "extra_metadata", {}))
            self.image.save(kwargs["path"])

    class FakeQwenEdit:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_image(self, **kwargs):
            observed["generate"] = kwargs
            return FakeImage(Image.open(kwargs["image_paths"][0]).convert("RGB"))

    monkeypatch.setattr(qwen_image_edit_generate, "QwenImageEdit", FakeQwenEdit)
    monkeypatch.setattr(qwen_image_edit_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-qwen-edit",
            "--model",
            "qwen-image-edit-2511",
            "--image-paths",
            str(source),
            "--outpaint-padding",
            "2,4,2,4",
            "--prompt",
            "extend the icy canyon",
            "--output",
            str(output),
        ],
    )

    qwen_image_edit_generate.main()

    assert observed["generate"]["width"] == 32
    assert observed["generate"]["height"] == 16
    assert observed["generate"]["canvas_policy"] == "exact-resize"
    assert observed["generate"]["image_path"] == str(source)
    assert Path(observed["generate"]["image_paths"][0]).name == "outpaint_canvas.png"
    # The Qwen route holds the source in latent space through its mask input while the padded
    # area is denoised; the shared layer writes the mask beside the canvas.
    assert Path(observed["generate"]["mask_path"]).name == "outpaint_canvas_mask.png"
    assert observed["generate"]["width"] == 32 and observed["generate"]["height"] == 16
    generated = Image.open(output).convert("RGB")
    source_interior = Image.open(source).convert("RGB").crop((1, 1, 11, 7))
    output_interior = generated.crop((5, 3, 15, 9))
    assert ImageChops.difference(output_interior, source_interior).getbbox() is None
    # The Qwen route reports the same resolved-canvas line and records the same fill metadata as
    # every other outpaint route; its one legal canvas is the fixed edge fill.
    stderr = capsys.readouterr().err
    assert "Outpaint: fill=edge, canvas 32x16 from source 12x8" in stderr
    assert "padding top=2 right=4 bottom=2 left=4." in stderr
    assert "--outpaint-fill auto selected" not in stderr
    metadata = observed["extra_metadata"]
    assert metadata["outpaint_padding"] == "2,4,2,4"
    assert metadata["outpaint_preservation"] == "adaptive-content-aware-source-blend"
    assert metadata["outpaint_source_restore_applied"] is True
    assert metadata["outpaint_fill"] == "edge"
    assert metadata["outpaint_fill_requested"] == "edge"
    assert metadata["outpaint_fill_color"] is None
    assert metadata["outpaint_max_side_padding"] == "right"
    assert metadata["outpaint_edge_fill_reach_px"] == 12


def test_qwen_edit_backend_reframe_uses_expanded_canvas(monkeypatch, tmp_path):
    from mflux.models.qwen.cli import qwen_image_edit_generate

    source = tmp_path / "source.png"
    output = tmp_path / "out.png"
    Image.new("RGB", (12, 8), color=(20, 40, 60)).save(source)
    observed = {}

    class FakeImage:
        def __init__(self, image):
            self.image = image
            self.image_paths = None

        def save(self, **kwargs):
            observed["save"] = kwargs
            observed["extra_metadata"] = dict(getattr(self, "extra_metadata", {}))
            self.image.save(kwargs["path"])

    class FakeQwenEdit:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_image(self, **kwargs):
            observed["generate"] = kwargs
            canvas = Image.open(kwargs["image_paths"][0]).convert("RGB")
            observed["canvas_region"] = canvas.crop((0, 2, 12, 10)).copy()
            return FakeImage(Image.new("RGB", (kwargs["width"], kwargs["height"]), color=(0, 255, 0)))

    monkeypatch.setattr(qwen_image_edit_generate, "QwenImageEdit", FakeQwenEdit)
    monkeypatch.setattr(qwen_image_edit_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-qwen-edit",
            "--model",
            "qwen-image-edit-2511",
            "--image-paths",
            str(source),
            "--reframe-padding",
            "2,4,2,0",
            "--prompt",
            "zoom out to reveal more canyon",
            "--output",
            str(output),
        ],
    )

    qwen_image_edit_generate.main()

    assert observed["generate"]["width"] == 16
    assert observed["generate"]["height"] == 16
    assert observed["generate"]["canvas_policy"] == "exact-resize"
    assert Path(observed["generate"]["image_paths"][0]).name == "reframe_canvas.png"
    assert ImageChops.difference(observed["canvas_region"], Image.open(source).convert("RGB")).getbbox() is None
    assert observed["extra_metadata"]["reframe_padding"] == "2,4,2,0"
    assert observed["extra_metadata"]["reframe_source_paste_left"] == 0
    assert observed["extra_metadata"]["reframe_source_paste_top"] == 2


def test_qwen_edit_backend_canvas_options_reject_explicit_size(monkeypatch, tmp_path, capsys):
    from mflux.models.qwen.cli import qwen_image_edit_generate

    source = tmp_path / "source.png"
    Image.new("RGB", (12, 8), color=(20, 40, 60)).save(source)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-qwen-edit",
            "--model",
            "qwen-image-edit-2511",
            "--image-paths",
            str(source),
            "--outpaint-padding",
            "2,4,2,4",
            "--width",
            "512",
            "--prompt",
            "extend the icy canyon",
            "--output",
            str(tmp_path / "out.png"),
        ],
    )

    with pytest.raises(SystemExit):
        qwen_image_edit_generate.main()

    assert "computes --width and --height" in capsys.readouterr().err


def test_qwen_edit_backend_forwards_mask_path(monkeypatch, tmp_path):
    from mflux.models.qwen.cli import qwen_image_edit_generate

    source = tmp_path / "source.png"
    mask = tmp_path / "mask.png"
    output = tmp_path / "out.png"
    Image.new("RGB", (12, 8), color=(20, 40, 60)).save(source)
    Image.new("L", (12, 8), color=255).save(mask)
    observed = {}

    class FakeImage:
        def __init__(self):
            self.image = Image.new("RGB", (12, 8), color=(0, 255, 0))

        def save(self, **kwargs):
            observed["save"] = kwargs
            self.image.save(kwargs["path"])

    class FakeQwenEdit:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_image(self, **kwargs):
            observed["generate"] = kwargs
            return FakeImage()

    monkeypatch.setattr(qwen_image_edit_generate, "QwenImageEdit", FakeQwenEdit)
    monkeypatch.setattr(qwen_image_edit_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-qwen-edit",
            "--model",
            "qwen-image-edit-2511",
            "--image-paths",
            str(source),
            "--mask-path",
            str(mask),
            "--prompt",
            "repair the cockpit",
            "--output",
            str(output),
        ],
    )

    qwen_image_edit_generate.main()

    assert observed["generate"]["mask_path"] == mask
    assert observed["generate"]["image_paths"] == [str(source)]


def test_qwen_edit_backend_rejects_mask_with_outpaint(monkeypatch, tmp_path, capsys):
    from mflux.models.qwen.cli import qwen_image_edit_generate

    source = tmp_path / "source.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (12, 8), color=(20, 40, 60)).save(source)
    Image.new("L", (12, 8), color=255).save(mask)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-qwen-edit",
            "--model",
            "qwen-image-edit-2511",
            "--image-paths",
            str(source),
            "--mask-path",
            str(mask),
            "--outpaint-padding",
            "2,4,2,4",
            "--prompt",
            "repair the cockpit",
        ],
    )

    with pytest.raises(SystemExit):
        qwen_image_edit_generate.main()

    assert "cannot be combined" in capsys.readouterr().err


def test_qwen_base_multiple_images_requires_edit_model(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "qwen",
                "--images",
                "input.png",
                "style.png",
                "--prompt",
                "apply the second image style",
            ]
        )

    assert "does not support multi-reference image-to-image generation" in capsys.readouterr().err


def test_routes_qwen_edit_model_to_edit_generation():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "AbstractFramework/qwen-image-edit-2511-8bit",
            "--image",
            "input.png",
            "--prompt",
            "turn the room into a pencil sketch",
        ]
    )

    assert invocation.target_name == "mflux-generate-qwen-edit"
    assert invocation.argv == [
        "mflux-generate-qwen-edit",
        "--model",
        "AbstractFramework/qwen-image-edit-2511-8bit",
        "--image-paths",
        "input.png",
        "--prompt",
        "turn the room into a pencil sketch",
    ]


def test_routes_generate_subcommand_form():
    invocation = mlx_gen._resolve_invocation(
        mlx_gen._normalize_command(
            [
                "generate",
                "--model",
                "z-image-turbo",
                "--prompt",
                "a puffin standing on a cliff",
            ]
        )
    )

    assert invocation.target_name == "mflux-generate-z-image-turbo"
    assert invocation.argv == [
        "mflux-generate-z-image-turbo",
        "--model",
        "z-image-turbo",
        "--prompt",
        "a puffin standing on a cliff",
    ]


def test_upscale_subcommand_routes_to_seedvr2_command(monkeypatch):
    from mflux.models.seedvr2.cli import seedvr2_upscale

    observed = {}

    def fake_upscale_main():
        observed["argv"] = list(sys.argv)

    monkeypatch.setattr(seedvr2_upscale, "main", fake_upscale_main)

    mlx_gen._run_model_command(
        [
            "upscale",
            "--model",
            "AbstractFramework/seedvr2-7b-8bit",
            "--image-path",
            "input.png",
            "--resolution",
            "2x",
        ]
    )

    assert observed["argv"] == [
        "mlxgen upscale",
        "--model",
        "AbstractFramework/seedvr2-7b-8bit",
        "--image-path",
        "input.png",
        "--resolution",
        "2x",
    ]


def test_upscale_subcommand_does_not_enable_downloads(monkeypatch):
    from mflux.models.seedvr2.cli import seedvr2_upscale

    observed = {}

    def fake_upscale_main():
        observed["downloads_enabled"] = downloads_enabled()

    monkeypatch.setattr(seedvr2_upscale, "main", fake_upscale_main)

    mlx_gen._run_model_command(["upscale", "--image-path", "input.png"])

    assert observed["downloads_enabled"] is False


def test_capabilities_command_reports_model_modes(capsys):
    mlx_gen._show_capabilities(["--model", "flux2-klein-4b"])

    payload = json.loads(capsys.readouterr().out)
    assert payload["family"] == "flux2"
    modes = {capability["mode"] for capability in payload["capabilities"]}
    assert {"text-only", "latent-img2img", "edit-reference", "multi-reference"}.issubset(modes)
    edit = next(capability for capability in payload["capabilities"] if capability["id"] == "flux2.edit")
    reframe = next(capability for capability in payload["capabilities"] if capability["id"] == "flux2.reframe")
    assert edit["supports_lora"] is True
    assert edit["lora_status"] == "mapped-unvalidated"
    assert edit["supports_reframe"] is False
    assert reframe["supports_reframe"] is True


def test_capabilities_command_reports_wan_a14b_video_to_video(capsys):
    mlx_gen._show_capabilities(["--model", "Wan-AI/Wan2.2-T2V-A14B-Diffusers"])

    payload = json.loads(capsys.readouterr().out)
    assert payload["family"] == "wan"
    v2v = next(capability for capability in payload["capabilities"] if capability["id"] == "wan.video-video")
    assert v2v["public_task"] == "video-to-video"
    assert v2v["min_videos"] == 1
    assert v2v["max_videos"] == 1
    assert v2v["supports_video_strength"] is True
    assert v2v["supports_video_mask"] is True

    mlx_gen._show_capabilities(["--model", "Wan-AI/Wan2.2-TI2V-5B-Diffusers"])
    ti2v_payload = json.loads(capsys.readouterr().out)
    assert all(capability["public_task"] != "video-to-video" for capability in ti2v_payload["capabilities"])


def test_capabilities_command_reports_wan_last_image_on_a14b_i2v_only(capsys):
    # Bracket conditioning (0097) rides the A14B 36-channel concat i2v path;
    # the 5B expand-timesteps first-frame path has no last-frame slot.
    mlx_gen._show_capabilities(["--model", "Wan-AI/Wan2.2-I2V-A14B-Diffusers"])
    i2v_payload = json.loads(capsys.readouterr().out)
    i2v_row = next(capability for capability in i2v_payload["capabilities"] if capability["id"] == "wan.first-frame")
    assert i2v_row["supports_last_image"] is True

    mlx_gen._show_capabilities(["--model", "Wan-AI/Wan2.2-TI2V-5B-Diffusers"])
    ti2v_payload = json.loads(capsys.readouterr().out)
    ti2v_row = next(capability for capability in ti2v_payload["capabilities"] if capability["id"] == "wan.first-frame")
    assert ti2v_row["supports_last_image"] is False


def test_capabilities_command_reports_wan_context_frames_on_a14b_i2v_only(capsys):
    # Multi-frame context conditioning (0102) rides the same A14B 36-channel
    # concat i2v path as the bracket; hosts gate on this additive v6 field.
    mlx_gen._show_capabilities(["--model", "Wan-AI/Wan2.2-I2V-A14B-Diffusers"])
    i2v_payload = json.loads(capsys.readouterr().out)
    assert i2v_payload["schema_version"] == 17
    i2v_row = next(capability for capability in i2v_payload["capabilities"] if capability["id"] == "wan.first-frame")
    assert i2v_row["supports_context_frames"] is True
    assert i2v_row["supports_svi"] is True

    mlx_gen._show_capabilities(["--model", "Wan-AI/Wan2.2-TI2V-5B-Diffusers"])
    ti2v_payload = json.loads(capsys.readouterr().out)
    ti2v_row = next(capability for capability in ti2v_payload["capabilities"] if capability["id"] == "wan.first-frame")
    assert ti2v_row["supports_context_frames"] is False
    assert ti2v_row["supports_svi"] is False


def test_capabilities_command_accepts_base_model_for_local_paths(capsys):
    mlx_gen._show_capabilities(["--model", "../models/local-flux2-folder", "--base-model", "flux2-klein-4b"])

    payload = json.loads(capsys.readouterr().out)
    assert payload["family"] == "flux2"
    assert payload["model_name"] == "../models/local-flux2-folder"


def test_capabilities_command_remote_like_spoofs_stay_conservative(capsys):
    mlx_gen._show_capabilities(["--model", "AbstractFramework/qwen-image-edit-custom"])
    qwen_payload = json.loads(capsys.readouterr().out)
    assert {capability["id"] for capability in qwen_payload["capabilities"]} == {"qwen.text", "qwen.latent"}

    mlx_gen._show_capabilities(["--model", "AbstractFramework/z-image-turbo-custom"])
    z_payload = json.loads(capsys.readouterr().out)
    assert {capability["id"] for capability in z_payload["capabilities"]} == {"z-image.text", "z-image.latent"}


def test_unified_router_rejects_lora_scales_without_paths(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "flux2-klein-4b",
                "--prompt",
                "test",
                "--lora-scales",
                "0.9",
            ]
        )

    assert "--lora-scales requires --lora-paths" in capsys.readouterr().err


def test_unified_router_rejects_lora_for_unsupported_family(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "bonsai-image-ternary",
                "--prompt",
                "test",
                "--lora-paths",
                "adapter.safetensors",
            ]
        )

    assert "LoRA mapping" in capsys.readouterr().err


def test_unified_router_rejects_flux2_dev_lora_for_flux2_klein(monkeypatch, capsys):
    from mflux.models.common.lora.lora_compatibility import LoRACompatibility

    monkeypatch.setattr(
        LoRACompatibility,
        "_cached_base_models",
        staticmethod(lambda repo_id: ("black-forest-labs/FLUX.2-dev",)),
    )

    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "flux2-klein-4b",
                "--prompt",
                "<sks> back view eye-level shot medium shot",
                "--lora-paths",
                "lovis93/Flux-2-Multi-Angles-LoRA-v2:flux-multi-angles-v2-72poses-comfy.safetensors",
            ]
        )

    error = capsys.readouterr().err
    assert "targets black-forest-labs/FLUX.2-dev" in error
    assert "FLUX.2 Klein" in error


def test_validation_command_reports_model_specific_status(capsys):
    mlx_gen._show_validation(["--model", "briaai/Fibo-Edit"])

    payload = json.loads(capsys.readouterr().out)
    assert payload["model"] == "briaai/Fibo-Edit"
    assert payload["status"] == "FAIL"
    assert {record["mode"] for record in payload["records"]} == {"edit-reference"}


def test_validation_command_defaults_to_first_matching_model_profile(capsys):
    mlx_gen._show_validation(["--model", "AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit"])

    payload = json.loads(capsys.readouterr().out)
    assert payload["model"] == "AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit"
    assert payload["profile_id"].startswith("lora_wan_a14b_q8_")
    assert payload["profile_id"].endswith("_i2v_2026_06_11") or payload["profile_id"].endswith("_i2v_2026_06_12")
    assert payload["status"] == "PASS"
    assert len(payload["records"]) == 1
    assert payload["records"][0]["public_task"] == "image-to-video"


def test_validation_command_lists_profiles(capsys):
    mlx_gen._show_validation(["--list"])

    payload = json.loads(capsys.readouterr().out)
    profile_ids = [profile["id"] for profile in payload["profiles"]]
    assert profile_ids[:3] == [
        "i2i_edit_5x4_2026_06_05",
        "reframe_outpaint_2026_06_08",
        "flux2_klein_base_starship_2026_06_10",
    ]
    assert "lora_qwen_edit_q8_ghibli_edit_2026_06_11" in profile_ids
    assert "lora_qwen2511_q8_inpaint_lightning_2026_06_15" in profile_ids
    assert "lora_wan_a14b_q8_lightx2v_4step_i2v_2026_06_12" in profile_ids
    assert "lora_wan_a14b_q8_lightx2v_4step_t2v_2026_06_12" in profile_ids


def test_validation_command_reports_reframe_outpaint_profile(capsys):
    mlx_gen._show_validation(
        [
            "--profile",
            "reframe_outpaint_2026_06_08",
            "--model",
            "AbstractFramework/qwen-image-edit-2511-8bit",
        ]
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["model"] == "AbstractFramework/qwen-image-edit-2511-8bit"
    assert payload["status"] == "PASS"
    assert {record["step"] for record in payload["records"]} == {"RF", "OP"}
    assert {record["mode"] for record in payload["records"]} == {"edit-reference"}


def test_generate_with_path_reports_prepare_command(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "generate",
                "--model",
                "black-forest-labs/FLUX.2-klein-4B",
                "-q",
                "4",
                "--path",
                "models/flux.2-klein-4b-4bit",
            ]
        )

    error_output = capsys.readouterr().err
    assert "--path prepares a local model folder" in error_output
    assert (
        "mlxgen prepare --model black-forest-labs/FLUX.2-klein-4B --path models/flux.2-klein-4b-4bit --quantize 4"
    ) in error_output
    assert "--output" in error_output


def test_routes_flux2_with_image_to_image_generation():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "AbstractFramework/flux.2-klein-4b-8bit",
            "--image",
            "input.png",
            "--prompt",
            "add sunglasses",
        ]
    )

    assert invocation.target_name == "mflux-generate-flux2-edit"
    assert invocation.argv == [
        "mflux-generate-flux2-edit",
        "--model",
        "AbstractFramework/flux.2-klein-4b-8bit",
        "--image-paths",
        "input.png",
        "--prompt",
        "add sunglasses",
    ]


def test_flux2_edit_backend_outpaint_preserves_source_region(monkeypatch, tmp_path):
    from mflux.models.flux2.cli import flux2_edit_generate

    source = tmp_path / "source.png"
    output = tmp_path / "out.png"
    Image.new("RGB", (12, 8), color=(80, 20, 10)).save(source)
    observed = {}

    class FakeImage:
        def __init__(self, image):
            self.image = image
            self.image_path = None
            self.image_paths = None

        def save(self, **kwargs):
            observed["save"] = kwargs
            observed["extra_metadata"] = dict(getattr(self, "extra_metadata", {}))
            self.image.save(kwargs["path"])

    class FakeFlux2Outpaint:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_image(self, **kwargs):
            observed["generate"] = kwargs
            observed["canvas_background"] = Image.open(kwargs["canvas"].canvas_path).convert("RGB").getpixel((1, 1))
            return FakeImage(Image.open(kwargs["canvas"].canvas_path).convert("RGB"))

    original_composite_source_region = OutpaintUtil.composite_source_region

    def capturing_composite_source_region(
        *, generated_image, canvas, feather_px=None, restore_threshold=12.0, preserve_source=None
    ):
        observed["restore_threshold"] = restore_threshold
        observed["preserve_source"] = preserve_source
        return original_composite_source_region(
            generated_image=generated_image,
            canvas=canvas,
            feather_px=feather_px,
            restore_threshold=restore_threshold,
            preserve_source=preserve_source,
        )

    monkeypatch.setattr(flux2_edit_generate, "Flux2KleinOutpaint", FakeFlux2Outpaint)
    monkeypatch.setattr(flux2_edit_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        OutpaintUtil,
        "composite_source_region",
        staticmethod(capturing_composite_source_region),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-flux2-edit",
            "--model",
            "flux2-klein-base-4b",
            "--image-paths",
            str(source),
            "--outpaint-padding",
            "2,4,2,4",
            "--prompt",
            "extend the icy canyon",
            "--output",
            str(output),
        ],
    )

    flux2_edit_generate.main()

    assert observed["generate"]["canvas"].target_width == 32
    assert observed["generate"]["canvas"].target_height == 16
    assert Path(observed["generate"]["canvas"].canvas_path).name == "outpaint_canvas.png"
    # The route locks the source in latent space and the shared layer then pastes the original
    # back adaptively, the same strategy the Qwen route publishes.
    assert observed["preserve_source"] is None
    assert observed["restore_threshold"] == 24.0
    assert observed["extra_metadata"]["outpaint_preservation"] == "adaptive-content-aware-source-blend"
    assert observed["extra_metadata"]["outpaint_source_restore_applied"] is True
    generated = Image.open(output).convert("RGB")
    source_interior = Image.open(source).convert("RGB").crop((1, 1, 11, 7))
    output_interior = generated.crop((5, 3, 15, 9))
    assert ImageChops.difference(output_interior, source_interior).getbbox() is None


def test_flux2_edit_backend_outpaint_uses_green_border_canvas_for_exact_outpaint_lora(monkeypatch, tmp_path):
    from mflux.cli.parser import parsers
    from mflux.models.flux2.cli import flux2_edit_generate

    source = tmp_path / "source.png"
    output = tmp_path / "out.png"
    Image.new("RGB", (12, 8), color=(80, 20, 10)).save(source)
    observed = {}

    # The repo:file LoRA reference resolves through the local LoRA/HF caches, which fresh CI
    # runners do not have; stub resolution so the test pins routing, not cache state. The
    # resolved filename is preserved because the green-border detection matches on it.
    fake_lora = tmp_path / "flux-outpaint-lora.safetensors"
    fake_lora.write_bytes(b"stub")
    monkeypatch.setattr(
        parsers.LoraResolution,
        "resolve",
        staticmethod(lambda path: str(fake_lora)),
    )

    class FakeImage:
        def __init__(self, image):
            self.image = image
            self.image_path = None
            self.image_paths = None

        def save(self, **kwargs):
            observed["save"] = kwargs
            self.image.save(kwargs["path"])

    class FakeFlux2Outpaint:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_image(self, **kwargs):
            observed["generate"] = kwargs
            observed["canvas_background"] = Image.open(kwargs["canvas"].canvas_path).convert("RGB").getpixel((1, 1))
            return FakeImage(Image.open(kwargs["canvas"].canvas_path).convert("RGB"))

    monkeypatch.setattr(flux2_edit_generate, "Flux2KleinOutpaint", FakeFlux2Outpaint)
    monkeypatch.setattr(flux2_edit_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-flux2-edit",
            "--model",
            "flux2-klein-base-4b",
            "--image-paths",
            str(source),
            "--outpaint-padding",
            "2,4,2,4",
            "--prompt",
            "fill the green spaces according to the image",
            "--lora-paths",
            "fal/flux-2-klein-4B-outpaint-lora:flux-outpaint-lora.safetensors",
            "--output",
            str(output),
        ],
    )

    flux2_edit_generate.main()

    assert observed["canvas_background"] == (0, 255, 0)
    assert Path(observed["init"]["lora_paths"][0]).name == "flux-outpaint-lora.safetensors"


def test_flux2_edit_backend_reframe_uses_expanded_canvas(monkeypatch, tmp_path):
    from mflux.models.flux2.cli import flux2_edit_generate

    source = tmp_path / "source.png"
    output = tmp_path / "out.png"
    Image.new("RGB", (12, 8), color=(80, 20, 10)).save(source)
    observed = {}

    class FakeImage:
        def __init__(self, image):
            self.image = image
            self.image_path = None
            self.image_paths = None

        def save(self, **kwargs):
            observed["save"] = kwargs
            observed["extra_metadata"] = dict(getattr(self, "extra_metadata", {}))
            self.image.save(kwargs["path"])

    class FakeFlux2Edit:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_image(self, **kwargs):
            observed["generate"] = kwargs
            canvas = Image.open(kwargs["image_paths"][0]).convert("RGB")
            observed["canvas_region"] = canvas.crop((0, 2, 12, 10)).copy()
            return FakeImage(Image.new("RGB", (kwargs["width"], kwargs["height"]), color=(0, 255, 0)))

    monkeypatch.setattr(flux2_edit_generate, "Flux2KleinEdit", FakeFlux2Edit)
    monkeypatch.setattr(flux2_edit_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-flux2-edit",
            "--model",
            "flux2-klein-4b",
            "--image-paths",
            str(source),
            "--reframe-padding",
            "2,4,2,0",
            "--prompt",
            "zoom out to reveal more canyon",
            "--output",
            str(output),
        ],
    )

    flux2_edit_generate.main()

    assert observed["generate"]["width"] == 16
    assert observed["generate"]["height"] == 16
    assert observed["generate"]["canvas_policy"] == "exact-resize"
    assert Path(observed["generate"]["image_paths"][0]).name == "reframe_canvas.png"
    assert ImageChops.difference(observed["canvas_region"], Image.open(source).convert("RGB")).getbbox() is None
    assert observed["extra_metadata"]["reframe_padding"] == "2,4,2,0"
    assert observed["extra_metadata"]["reframe_source_paste_left"] == 0
    assert observed["extra_metadata"]["reframe_source_paste_top"] == 2


def test_flux2_edit_backend_canvas_options_reject_explicit_size(monkeypatch, tmp_path, capsys):
    from mflux.models.flux2.cli import flux2_edit_generate

    source = tmp_path / "source.png"
    Image.new("RGB", (12, 8), color=(80, 20, 10)).save(source)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-flux2-edit",
            "--model",
            "flux2-klein-base-4b",
            "--image-paths",
            str(source),
            "--outpaint-padding",
            "2,4,2,4",
            "--width",
            "512",
            "--prompt",
            "extend the icy canyon",
            "--output",
            str(tmp_path / "out.png"),
        ],
    )

    with pytest.raises(SystemExit):
        flux2_edit_generate.main()

    assert "computes --width and --height" in capsys.readouterr().err


def test_flux2_edit_backend_forwards_mask_path_to_masked_edit(monkeypatch, tmp_path):
    from mflux.models.flux2.cli import flux2_edit_generate

    source = tmp_path / "source.png"
    reference = tmp_path / "reference.png"
    mask = tmp_path / "mask.png"
    output = tmp_path / "out.png"
    Image.new("RGB", (12, 8), color=(20, 40, 60)).save(source)
    Image.new("RGB", (12, 8), color=(120, 40, 60)).save(reference)
    Image.new("L", (12, 8), color=255).save(mask)
    observed = {}

    class FakeImage:
        def __init__(self):
            self.image = Image.new("RGB", (12, 8), color=(0, 255, 0))

        def save(self, **kwargs):
            observed["save"] = kwargs
            self.image.save(kwargs["path"])

    class FakeFlux2Inpaint:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_image(self, **kwargs):
            observed["generate"] = kwargs
            return FakeImage()

    monkeypatch.setattr(flux2_edit_generate, "Flux2KleinInpaint", FakeFlux2Inpaint)
    monkeypatch.setattr(flux2_edit_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-flux2-edit",
            "--model",
            "flux2-klein-4b",
            "--image-paths",
            str(source),
            str(reference),
            "--mask-path",
            str(mask),
            "--prompt",
            "replace the masked area with the reference object",
            "--output",
            str(output),
        ],
    )

    flux2_edit_generate.main()

    assert observed["generate"]["mask_path"] == mask
    assert observed["generate"]["image_path"] == source
    assert observed["generate"]["reference_image_paths"] == [reference]
    assert observed["generate"]["guidance"] == 1.0


def test_flux2_edit_backend_masked_edit_defaults_to_cfg_guidance_on_base_model(monkeypatch, tmp_path):
    from mflux.models.flux2.cli import flux2_edit_generate

    source = tmp_path / "source.png"
    mask = tmp_path / "mask.png"
    output = tmp_path / "out.png"
    Image.new("RGB", (12, 8), color=(20, 40, 60)).save(source)
    Image.new("L", (12, 8), color=255).save(mask)
    observed = {}

    class FakeImage:
        def __init__(self):
            self.image = Image.new("RGB", (12, 8), color=(0, 255, 0))

        def save(self, **kwargs):
            self.image.save(kwargs["path"])

    class FakeFlux2Inpaint:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_image(self, **kwargs):
            observed["generate"] = kwargs
            return FakeImage()

    monkeypatch.setattr(flux2_edit_generate, "Flux2KleinInpaint", FakeFlux2Inpaint)
    monkeypatch.setattr(flux2_edit_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-flux2-edit",
            "--model",
            "flux2-klein-base-9b",
            "--image-paths",
            str(source),
            "--mask-path",
            str(mask),
            "--prompt",
            "repair the masked area",
            "--output",
            str(output),
        ],
    )

    flux2_edit_generate.main()

    assert observed["generate"]["guidance"] == 4.0
    assert observed["generate"]["reference_image_paths"] is None


def test_flux2_edit_backend_rejects_mask_with_outpaint(monkeypatch, tmp_path, capsys):
    from mflux.models.flux2.cli import flux2_edit_generate

    source = tmp_path / "source.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (12, 8), color=(20, 40, 60)).save(source)
    Image.new("L", (12, 8), color=255).save(mask)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-flux2-edit",
            "--model",
            "flux2-klein-base-4b",
            "--image-paths",
            str(source),
            "--mask-path",
            str(mask),
            "--outpaint-padding",
            "2,4,2,4",
            "--prompt",
            "repair the cockpit",
        ],
    )

    with pytest.raises(SystemExit):
        flux2_edit_generate.main()

    assert "cannot be combined" in capsys.readouterr().err


def test_routes_flux2_explicit_edit_with_image_to_edit_generation():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "AbstractFramework/flux.2-klein-4b-8bit",
            "--task",
            "edit",
            "--image",
            "input.png",
            "--prompt",
            "add sunglasses",
        ]
    )

    assert invocation.target_name == "mflux-generate-flux2-edit"
    assert invocation.argv == [
        "mflux-generate-flux2-edit",
        "--model",
        "AbstractFramework/flux.2-klein-4b-8bit",
        "--image-paths",
        "input.png",
        "--prompt",
        "add sunglasses",
    ]


def test_routes_flux2_multiple_images_to_edit_generation():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "AbstractFramework/flux.2-klein-4b-8bit",
            "--images",
            "input.png",
            "style.png",
            "--prompt",
            "combine the source and style",
        ]
    )

    assert invocation.target_name == "mflux-generate-flux2-edit"
    assert invocation.argv == [
        "mflux-generate-flux2-edit",
        "--model",
        "AbstractFramework/flux.2-klein-4b-8bit",
        "--image-paths",
        "input.png",
        "style.png",
        "--prompt",
        "combine the source and style",
    ]


def test_routes_flux2_with_image_strength_to_image_to_image_generation():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "AbstractFramework/flux.2-klein-4b-8bit",
            "--image",
            "input.png",
            "--image-strength",
            "0.4",
            "--prompt",
            "make it cinematic",
        ]
    )

    assert invocation.target_name == "mflux-generate-flux2"
    assert invocation.argv == [
        "mflux-generate-flux2",
        "--model",
        "AbstractFramework/flux.2-klein-4b-8bit",
        "--image-path",
        "input.png",
        "--image-strength",
        "0.4",
        "--prompt",
        "make it cinematic",
    ]


def test_flux2_metadata_image_strength_routes_to_latent_i2i(tmp_path):
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "model": "AbstractFramework/flux.2-klein-4b-8bit",
                "image_path": "input.png",
                "image_strength": 0.4,
                "prompt": "make it cinematic",
            }
        )
    )

    invocation = mlx_gen._resolve_invocation(["--config-from-metadata", str(metadata_path)])

    assert invocation.target_name == "mflux-generate-flux2"
    assert invocation.argv == [
        "mflux-generate-flux2",
        "--model",
        "AbstractFramework/flux.2-klein-4b-8bit",
        "--image-path",
        "input.png",
        "--config-from-metadata",
        str(metadata_path),
    ]


def test_routes_flux2_explicit_latent_i2i_mode_to_image_to_image_generation():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "AbstractFramework/flux.2-klein-4b-8bit",
            "--image",
            "input.png",
            "--i2i-mode",
            "latent",
            "--image-strength",
            "0.4",
            "--prompt",
            "make it cinematic",
        ]
    )

    assert invocation.target_name == "mflux-generate-flux2"
    assert invocation.argv == [
        "mflux-generate-flux2",
        "--model",
        "AbstractFramework/flux.2-klein-4b-8bit",
        "--image-path",
        "input.png",
        "--image-strength",
        "0.4",
        "--prompt",
        "make it cinematic",
    ]


def test_latent_i2i_requires_image_strength(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "AbstractFramework/flux.2-klein-4b-8bit",
                "--image",
                "input.png",
                "--i2i-mode",
                "latent",
                "--prompt",
                "make it cinematic",
            ]
        )

    assert "image-strength is required for latent image-to-image mode" in capsys.readouterr().err


def test_routes_canvas_policy_to_selected_i2i_backend():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "AbstractFramework/flux.2-klein-4b-8bit",
            "--image",
            "input.png",
            "--i2i-mode",
            "latent",
            "--image-strength",
            "0.4",
            "--canvas-policy",
            "exact-resize",
            "--prompt",
            "make it cinematic",
        ]
    )

    assert invocation.target_name == "mflux-generate-flux2"
    assert "--canvas-policy" in invocation.argv
    assert invocation.argv[invocation.argv.index("--canvas-policy") + 1] == "exact-resize"


def test_image_strength_is_rejected_for_flux2_edit_mode(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "AbstractFramework/flux.2-klein-4b-8bit",
                "--image",
                "input.png",
                "--i2i-mode",
                "edit",
                "--image-strength",
                "0.4",
                "--prompt",
                "make it cinematic",
            ]
        )

    assert "image-strength is only supported for latent image-to-image mode" in capsys.readouterr().err


def test_mask_path_routes_flux2_klein_masked_edit():
    for model in [
        "AbstractFramework/flux.2-klein-4b-8bit",
        "AbstractFramework/flux.2-klein-base-9b-8bit",
        "flux2-klein-4b",
    ]:
        invocation = mlx_gen._resolve_invocation(
            [
                "--model",
                model,
                "--image",
                "input.png",
                "--mask-path",
                "mask.png",
                "--prompt",
                "repair the hull",
            ]
        )

        assert invocation.target_name == "mflux-generate-flux2-edit"
        assert invocation.argv == [
            "mflux-generate-flux2-edit",
            "--model",
            model,
            "--image-paths",
            "input.png",
            "--mask-path",
            "mask.png",
            "--prompt",
            "repair the hull",
        ]


def test_mask_path_with_multiple_images_is_rejected_for_flux2(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "AbstractFramework/flux.2-klein-4b-8bit",
                "--image",
                "input.png",
                "--image",
                "reference.png",
                "--mask-path",
                "mask.png",
                "--prompt",
                "replace the masked object with the reference",
            ]
        )

    assert "mask-path is only supported" in capsys.readouterr().err


def test_mask_path_is_rejected_with_image_strength_for_flux2(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "AbstractFramework/flux.2-klein-4b-8bit",
                "--image",
                "input.png",
                "--mask-path",
                "mask.png",
                "--image-strength",
                "0.4",
                "--prompt",
                "make it cinematic",
            ]
        )

    assert "cannot be combined with --mask-path" in capsys.readouterr().err


def test_mask_path_routes_qwen_edit_inpaint():
    for model in [
        "AbstractFramework/qwen-image-edit-8bit",
        "AbstractFramework/qwen-image-edit-2509-8bit",
        "AbstractFramework/qwen-image-edit-2511-8bit",
    ]:
        invocation = mlx_gen._resolve_invocation(
            [
                "--model",
                model,
                "--image",
                "input.png",
                "--mask-path",
                "mask.png",
                "--prompt",
                "repair the hull",
            ]
        )

        assert invocation.target_name == "mflux-generate-qwen-edit"
        assert invocation.argv == [
            "mflux-generate-qwen-edit",
            "--model",
            model,
            "--image-paths",
            "input.png",
            "--mask-path",
            "mask.png",
            "--prompt",
            "repair the hull",
        ]


def test_mask_path_routes_qwen_base_control_inpaint():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "AbstractFramework/qwen-image-8bit",
            "--image",
            "input.png",
            "--mask-path",
            "mask.png",
            "--prompt",
            "repair the hull",
        ]
    )

    assert invocation.target_name == "mflux-generate-qwen"
    assert invocation.argv == [
        "mflux-generate-qwen",
        "--model",
        "AbstractFramework/qwen-image-8bit",
        "--controlnet-model",
        "InstantX/Qwen-Image-ControlNet-Inpainting:diffusion_pytorch_model.safetensors",
        "--image-path",
        "input.png",
        "--mask-path",
        "mask.png",
        "--prompt",
        "repair the hull",
    ]


def test_mask_path_routes_qwen_base_native_inpaint_without_sidecar():
    for model in [
        "AbstractFramework/qwen-image-4bit",
        "AbstractFramework/qwen-image-2512-8bit",
        "qwen-image",
    ]:
        invocation = mlx_gen._resolve_invocation(
            [
                "--model",
                model,
                "--image",
                "input.png",
                "--mask-path",
                "mask.png",
                "--prompt",
                "repair the hull",
            ]
        )

        assert invocation.target_name == "mflux-generate-qwen"
        assert invocation.argv == [
            "mflux-generate-qwen",
            "--model",
            model,
            "--image-path",
            "input.png",
            "--mask-path",
            "mask.png",
            "--prompt",
            "repair the hull",
        ]


def test_native_masked_metadata_replays_without_sidecar_injection(tmp_path):
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "model": "AbstractFramework/qwen-image-2512-8bit",
                "image_path": "input.png",
                "masked_image_path": "mask.png",
                "image_strength": None,
                "prompt": "repair the hull",
            }
        )
    )

    invocation = mlx_gen._resolve_invocation(["--config-from-metadata", str(metadata_path)])

    assert invocation.target_name == "mflux-generate-qwen"
    assert invocation.argv == [
        "mflux-generate-qwen",
        "--model",
        "AbstractFramework/qwen-image-2512-8bit",
        "--image-path",
        "input.png",
        "--config-from-metadata",
        str(metadata_path),
    ]
    assert "--controlnet-model" not in invocation.argv


def test_mask_path_is_rejected_for_unproven_untrusted_qwen_base_row(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "AbstractFramework/qwen-image-2512-4bit",
                "--image",
                "input.png",
                "--mask-path",
                "mask.png",
                "--prompt",
                "repair the hull",
            ]
        )

    assert "mask-path is only supported" in capsys.readouterr().err


def test_mask_path_routes_zimage_turbo_native_inpaint():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "z-image-turbo",
            "--image",
            "input.png",
            "--mask-path",
            "mask.png",
            "--prompt",
            "replace the broken sign",
        ]
    )

    assert invocation.target_name == "mflux-generate-z-image-turbo"
    assert invocation.argv == [
        "mflux-generate-z-image-turbo",
        "--model",
        "z-image-turbo",
        "--image-path",
        "input.png",
        "--mask-path",
        "mask.png",
        "--prompt",
        "replace the broken sign",
    ]


def test_mask_path_is_rejected_for_zimage_non_turbo(capsys):
    # Non-turbo masked edit is withdrawn for the moment (matrix-measured geometry artifacts).
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "z-image",
                "--image",
                "input.png",
                "--mask-path",
                "mask.png",
                "--prompt",
                "replace the broken sign",
            ]
        )

    assert "mask-path is only supported" in capsys.readouterr().err


def test_controlnet_image_routes_base_qwen_structured_control():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "AbstractFramework/qwen-image-8bit",
            "--controlnet-image-path",
            "control.png",
            "--controlnet-strength",
            "0.85",
            "--prompt",
            "a tiger cub portrait",
        ]
    )

    assert invocation.target_name == "mflux-generate-qwen"
    assert invocation.argv == [
        "mflux-generate-qwen",
        "--model",
        "AbstractFramework/qwen-image-8bit",
        "--controlnet-model",
        "InstantX/Qwen-Image-ControlNet-Union:diffusion_pytorch_model.safetensors",
        "--controlnet-image-path",
        "control.png",
        "--controlnet-strength",
        "0.85",
        "--prompt",
        "a tiger cub portrait",
    ]


def test_controlnet_image_rejects_conflicting_exact_sidecar(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "AbstractFramework/qwen-image-8bit",
                "--controlnet-image-path",
                "control.png",
                "--controlnet-model",
                "other/repo:model.safetensors",
                "--prompt",
                "a tiger cub portrait",
            ]
        )

    assert "conflicts with the exact ControlNet route selected by mlxgen generate" in capsys.readouterr().err


def test_controlnet_image_is_rejected_for_qwen_edit_route(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "AbstractFramework/qwen-image-edit-2511-8bit",
                "--controlnet-image-path",
                "control.png",
                "--prompt",
                "repair the hull",
            ]
        )

    assert "controlnet-image-path is only supported" in capsys.readouterr().err


def test_controlnet_image_is_rejected_for_unvalidated_source_qwen_route(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "Qwen/Qwen-Image",
                "--controlnet-image-path",
                "control.png",
                "--prompt",
                "a tiger cub portrait",
            ]
        )

    assert "controlnet-image-path is only supported" in capsys.readouterr().err


def test_controlnet_model_requires_control_image(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "AbstractFramework/qwen-image-8bit",
                "--controlnet-model",
                "InstantX/Qwen-Image-ControlNet-Union:diffusion_pytorch_model.safetensors",
                "--prompt",
                "a tiger cub portrait",
            ]
        )

    assert (
        "controlnet-model is only supported on exact ControlNet routes selected by mlxgen generate"
        in capsys.readouterr().err
    )


def test_controlnet_strength_requires_control_image(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "AbstractFramework/qwen-image-2512-8bit",
                "--controlnet-strength",
                "0.85",
                "--prompt",
                "a tiger cub portrait",
            ]
        )

    assert (
        "controlnet-strength is only supported on exact ControlNet routes selected by mlxgen generate"
        in capsys.readouterr().err
    )


def test_controlnet_strength_routes_qwen_base_control_inpaint():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "AbstractFramework/qwen-image-8bit",
            "--image",
            "input.png",
            "--mask-path",
            "mask.png",
            "--controlnet-strength",
            "0.4",
            "--prompt",
            "repair the hull",
        ]
    )

    assert invocation.target_name == "mflux-generate-qwen"
    assert invocation.argv == [
        "mflux-generate-qwen",
        "--model",
        "AbstractFramework/qwen-image-8bit",
        "--controlnet-model",
        "InstantX/Qwen-Image-ControlNet-Inpainting:diffusion_pytorch_model.safetensors",
        "--image-path",
        "input.png",
        "--mask-path",
        "mask.png",
        "--controlnet-strength",
        "0.4",
        "--prompt",
        "repair the hull",
    ]


def test_controlnet_model_accepts_exact_qwen_base_control_inpaint_sidecar():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "AbstractFramework/qwen-image-8bit",
            "--image",
            "input.png",
            "--mask-path",
            "mask.png",
            "--controlnet-model",
            "InstantX/Qwen-Image-ControlNet-Inpainting:diffusion_pytorch_model.safetensors",
            "--prompt",
            "repair the hull",
        ]
    )

    assert invocation.target_name == "mflux-generate-qwen"
    assert invocation.argv == [
        "mflux-generate-qwen",
        "--model",
        "AbstractFramework/qwen-image-8bit",
        "--image-path",
        "input.png",
        "--mask-path",
        "mask.png",
        "--controlnet-model",
        "InstantX/Qwen-Image-ControlNet-Inpainting:diffusion_pytorch_model.safetensors",
        "--prompt",
        "repair the hull",
    ]


def test_controlnet_model_rejects_conflicting_qwen_base_control_inpaint_sidecar(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "AbstractFramework/qwen-image-8bit",
                "--image",
                "input.png",
                "--mask-path",
                "mask.png",
                "--controlnet-model",
                "other/repo:model.safetensors",
                "--prompt",
                "repair the hull",
            ]
        )

    assert "conflicts with the exact ControlNet route selected by mlxgen generate" in capsys.readouterr().err


def test_controlnet_strength_is_rejected_for_zimage_native_inpaint(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "z-image-turbo",
                "--image",
                "input.png",
                "--mask-path",
                "mask.png",
                "--controlnet-strength",
                "0.4",
                "--prompt",
                "repair the hull",
            ]
        )

    assert (
        "controlnet-strength is only supported on exact ControlNet routes selected by mlxgen generate"
        in capsys.readouterr().err
    )


def test_controlnet_strength_routes_qwen_base_control_inpaint_from_metadata(tmp_path):
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "model": "AbstractFramework/qwen-image-8bit",
                "image_path": "input.png",
                "mask_path": "mask.png",
                "controlnet_strength": 0.4,
                "prompt": "repair the hull",
            }
        )
    )

    invocation = mlx_gen._resolve_invocation(["--config-from-metadata", str(metadata_path)])

    assert invocation.target_name == "mflux-generate-qwen"
    assert invocation.argv == [
        "mflux-generate-qwen",
        "--model",
        "AbstractFramework/qwen-image-8bit",
        "--controlnet-model",
        "InstantX/Qwen-Image-ControlNet-Inpainting:diffusion_pytorch_model.safetensors",
        "--image-path",
        "input.png",
        "--config-from-metadata",
        str(metadata_path),
    ]


def test_controlnet_model_rejects_conflicting_qwen_base_control_inpaint_sidecar_from_metadata(tmp_path, capsys):
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "model": "AbstractFramework/qwen-image-8bit",
                "image_path": "input.png",
                "mask_path": "mask.png",
                "controlnet_model": "other/repo:model.safetensors",
                "prompt": "repair the hull",
            }
        )
    )

    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(["--config-from-metadata", str(metadata_path)])

    assert "conflicts with the exact ControlNet route selected by mlxgen generate" in capsys.readouterr().err


def test_controlnet_strength_is_rejected_for_non_control_route_from_metadata(tmp_path, capsys):
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "model": "AbstractFramework/qwen-image-edit-2511-8bit",
                "image_path": "input.png",
                "mask_path": "mask.png",
                "controlnet_strength": 0.4,
                "prompt": "repair the hull",
            }
        )
    )

    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(["--config-from-metadata", str(metadata_path)])

    assert (
        "controlnet-strength is only supported on exact ControlNet routes selected by mlxgen generate"
        in capsys.readouterr().err
    )


def test_qwen_backend_controlnet_model_requires_control_image(monkeypatch, capsys):
    from mflux.models.qwen.cli import qwen_image_generate

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-qwen",
            "--model",
            "AbstractFramework/qwen-image-8bit",
            "--controlnet-model",
            "InstantX/Qwen-Image-ControlNet-Union:diffusion_pytorch_model.safetensors",
            "--prompt",
            "a tiger cub portrait",
            "--output",
            "out.png",
        ],
    )

    with pytest.raises(SystemExit):
        qwen_image_generate.main()

    assert "controlnet-model requires --controlnet-image-path" in capsys.readouterr().err


def test_qwen_backend_rejects_unvalidated_control_model_identity(monkeypatch, capsys):
    from mflux.models.qwen.cli import qwen_image_generate

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-qwen",
            "--model",
            "AbstractFramework/qwen-image-2512-8bit",
            "--controlnet-image-path",
            "control.png",
            "--controlnet-model",
            "InstantX/Qwen-Image-ControlNet-Union:diffusion_pytorch_model.safetensors",
            "--prompt",
            "a tiger cub portrait",
            "--output",
            "out.png",
        ],
    )

    with pytest.raises(SystemExit):
        qwen_image_generate.main()

    assert "controlnet-image-path is only supported" in capsys.readouterr().err


def test_qwen_backend_forwards_mask_path_to_control_inpaint(monkeypatch, tmp_path):
    from mflux.models.qwen.cli import qwen_image_generate

    source = tmp_path / "source.png"
    mask = tmp_path / "mask.png"
    output = tmp_path / "out.png"
    Image.new("RGB", (12, 8), color=(20, 40, 60)).save(source)
    Image.new("L", (12, 8), color=255).save(mask)
    observed = {}

    class FakeImage:
        def __init__(self):
            self.image = Image.new("RGB", (12, 8), color=(0, 255, 0))

        def save(self, **kwargs):
            observed["save"] = kwargs
            self.image.save(kwargs["path"])

    class FakeQwenControlNet:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_image(self, **kwargs):
            observed["generate"] = kwargs
            return FakeImage()

    monkeypatch.setattr(qwen_image_generate, "QwenImageControlNet", FakeQwenControlNet)
    monkeypatch.setattr(qwen_image_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-qwen",
            "--model",
            "AbstractFramework/qwen-image-8bit",
            "--image-path",
            str(source),
            "--mask-path",
            str(mask),
            "--prompt",
            "repair the cockpit",
            "--output",
            str(output),
        ],
    )

    qwen_image_generate.main()

    assert observed["init"]["controlnet_model"] == (
        "InstantX/Qwen-Image-ControlNet-Inpainting:diffusion_pytorch_model.safetensors"
    )
    assert observed["generate"]["image_path"] == source
    assert observed["generate"]["mask_path"] == mask
    assert observed["generate"]["controlnet_image_path"] is None


def test_qwen_backend_forwards_mask_path_to_native_inpaint(monkeypatch, tmp_path):
    from mflux.models.qwen.cli import qwen_image_generate

    source = tmp_path / "source.png"
    mask = tmp_path / "mask.png"
    output = tmp_path / "out.png"
    Image.new("RGB", (12, 8), color=(20, 40, 60)).save(source)
    Image.new("L", (12, 8), color=255).save(mask)
    observed = {}

    class FakeImage:
        def __init__(self):
            self.image = Image.new("RGB", (12, 8), color=(0, 255, 0))

        def save(self, **kwargs):
            observed["save"] = kwargs
            self.image.save(kwargs["path"])

    class FakeQwenImage:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_image(self, **kwargs):
            observed["generate"] = kwargs
            return FakeImage()

    def fail_controlnet_construction(**kwargs):
        raise AssertionError("native masked edit must not construct the ControlNet runtime")

    monkeypatch.setattr(qwen_image_generate, "QwenImage", FakeQwenImage)
    monkeypatch.setattr(qwen_image_generate, "QwenImageControlNet", fail_controlnet_construction)
    monkeypatch.setattr(qwen_image_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-qwen",
            "--model",
            "AbstractFramework/qwen-image-4bit",
            "--image-path",
            str(source),
            "--mask-path",
            str(mask),
            "--prompt",
            "repair the cockpit",
            "--output",
            str(output),
        ],
    )

    qwen_image_generate.main()

    assert observed["generate"]["image_path"] == source
    assert observed["generate"]["mask_path"] == mask
    assert observed["generate"]["mask_strength"] is None
    assert "controlnet_image_path" not in observed["generate"]
    assert "controlnet_strength" not in observed["generate"]


def test_qwen_backend_forwards_mask_strength_and_rejects_it_on_sidecar_row(monkeypatch, tmp_path, capsys):
    from mflux.models.qwen.cli import qwen_image_generate

    source = tmp_path / "source.png"
    mask = tmp_path / "mask.png"
    output = tmp_path / "out.png"
    Image.new("RGB", (12, 8), color=(20, 40, 60)).save(source)
    Image.new("L", (12, 8), color=255).save(mask)
    observed = {}

    class FakeImage:
        def __init__(self):
            self.image = Image.new("RGB", (12, 8), color=(0, 255, 0))

        def save(self, **kwargs):
            self.image.save(kwargs["path"])

    class FakeQwenImage:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_image(self, **kwargs):
            observed["generate"] = kwargs
            return FakeImage()

    monkeypatch.setattr(qwen_image_generate, "QwenImage", FakeQwenImage)
    monkeypatch.setattr(qwen_image_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-qwen",
            "--model",
            "AbstractFramework/qwen-image-4bit",
            "--image-path",
            str(source),
            "--mask-path",
            str(mask),
            "--mask-strength",
            "0.95",
            "--prompt",
            "recolor the masked lens",
            "--output",
            str(output),
        ],
    )

    qwen_image_generate.main()
    assert observed["generate"]["mask_strength"] == 0.95

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-qwen",
            "--model",
            "AbstractFramework/qwen-image-8bit",
            "--image-path",
            str(source),
            "--mask-path",
            str(mask),
            "--mask-strength",
            "0.95",
            "--prompt",
            "recolor the masked lens",
        ],
    )
    with pytest.raises(SystemExit):
        qwen_image_generate.main()
    assert "not supported on the control-inpaint sidecar row" in capsys.readouterr().err


def test_qwen_backend_replays_mask_strength_from_metadata(monkeypatch, tmp_path):
    from mflux.models.qwen.cli import qwen_image_generate

    source = tmp_path / "source.png"
    mask = tmp_path / "mask.png"
    output = tmp_path / "out.png"
    Image.new("RGB", (12, 8), color=(20, 40, 60)).save(source)
    Image.new("L", (12, 8), color=255).save(mask)
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "model": "AbstractFramework/qwen-image-4bit",
                "image_path": str(source),
                "masked_image_path": str(mask),
                "mask_strength": 0.95,
                "image_strength": None,
                "prompt": "recolor the masked lens",
            }
        )
    )
    observed = {}

    class FakeImage:
        def __init__(self):
            self.image = Image.new("RGB", (12, 8), color=(0, 255, 0))

        def save(self, **kwargs):
            self.image.save(kwargs["path"])

    class FakeQwenImage:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_image(self, **kwargs):
            observed["generate"] = kwargs
            return FakeImage()

    monkeypatch.setattr(qwen_image_generate, "QwenImage", FakeQwenImage)
    monkeypatch.setattr(qwen_image_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-qwen",
            "--config-from-metadata",
            str(metadata_path),
            "--output",
            str(output),
        ],
    )

    qwen_image_generate.main()

    # Metadata-backfilled paths arrive as strings; the runtime accepts Path | str.
    assert Path(observed["generate"]["mask_path"]) == mask
    assert observed["generate"]["mask_strength"] == 0.95
    assert "image_strength" not in observed["generate"]


def test_qwen_backend_replays_legacy_masked_warm_start_strength_key(monkeypatch, tmp_path):
    # 0.21.0 sidecars recorded the warm start as `masked_warm_start_strength`; replay must
    # honor the legacy spelling (metadata schema v2 renamed it to `mask_strength`).
    from mflux.models.qwen.cli import qwen_image_generate

    source = tmp_path / "source.png"
    mask = tmp_path / "mask.png"
    output = tmp_path / "out.png"
    Image.new("RGB", (12, 8), color=(20, 40, 60)).save(source)
    Image.new("L", (12, 8), color=255).save(mask)
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "model": "AbstractFramework/qwen-image-4bit",
                "image_path": str(source),
                "masked_image_path": str(mask),
                "masked_warm_start_strength": 0.7,
                "prompt": "recolor the masked lens",
            }
        )
    )
    observed = {}

    class FakeImage:
        def __init__(self):
            self.image = Image.new("RGB", (12, 8), color=(0, 255, 0))

        def save(self, **kwargs):
            self.image.save(kwargs["path"])

    class FakeQwenImage:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_image(self, **kwargs):
            observed["generate"] = kwargs
            return FakeImage()

    monkeypatch.setattr(qwen_image_generate, "QwenImage", FakeQwenImage)
    monkeypatch.setattr(qwen_image_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-qwen",
            "--config-from-metadata",
            str(metadata_path),
            "--output",
            str(output),
        ],
    )

    qwen_image_generate.main()

    assert observed["generate"]["mask_strength"] == 0.7


def test_qwen_backend_rejects_metadata_mask_strength_on_sidecar_row(monkeypatch, tmp_path, capsys):
    from mflux.models.qwen.cli import qwen_image_generate

    source = tmp_path / "source.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (12, 8), color=(20, 40, 60)).save(source)
    Image.new("L", (12, 8), color=255).save(mask)
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "model": "AbstractFramework/qwen-image-8bit",
                "image_path": str(source),
                "masked_image_path": str(mask),
                "mask_strength": 0.95,
                "prompt": "recolor the masked lens",
            }
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-qwen",
            "--config-from-metadata",
            str(metadata_path),
        ],
    )

    with pytest.raises(SystemExit):
        qwen_image_generate.main()

    assert "not supported on the control-inpaint sidecar row" in capsys.readouterr().err


def test_qwen_backend_rejects_mask_strength_without_mask(monkeypatch, tmp_path, capsys):
    from mflux.models.qwen.cli import qwen_image_generate

    source = tmp_path / "source.png"
    Image.new("RGB", (12, 8), color=(20, 40, 60)).save(source)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-qwen",
            "--model",
            "AbstractFramework/qwen-image-4bit",
            "--image-path",
            str(source),
            "--mask-strength",
            "0.95",
            "--prompt",
            "recolor the lens",
        ],
    )

    with pytest.raises(SystemExit):
        qwen_image_generate.main()

    assert "--mask-strength requires --mask-path" in capsys.readouterr().err


def test_qwen_backend_rejects_controlnet_model_on_native_inpaint_route(monkeypatch, tmp_path, capsys):
    from mflux.models.qwen.cli import qwen_image_generate

    source = tmp_path / "source.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (12, 8), color=(20, 40, 60)).save(source)
    Image.new("L", (12, 8), color=255).save(mask)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-qwen",
            "--model",
            "AbstractFramework/qwen-image-4bit",
            "--image-path",
            str(source),
            "--mask-path",
            str(mask),
            "--controlnet-model",
            "InstantX/Qwen-Image-ControlNet-Inpainting:diffusion_pytorch_model.safetensors",
            "--prompt",
            "repair the cockpit",
        ],
    )

    with pytest.raises(SystemExit):
        qwen_image_generate.main()

    assert "not supported on the native base-Qwen masked edit route" in capsys.readouterr().err


def test_zimage_base_backend_rejects_mask_path_before_model_init(monkeypatch, tmp_path, capsys):
    from mflux.models.z_image.cli import z_image_generate

    source = tmp_path / "source.png"
    mask = tmp_path / "mask.png"
    Image.new("RGB", (12, 8), color=(20, 40, 60)).save(source)
    Image.new("L", (12, 8), color=255).save(mask)
    observed = {}

    class FakeZImage:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

    monkeypatch.setattr(z_image_generate, "ZImage", FakeZImage)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-z-image",
            "--model",
            "z-image",
            "--image-path",
            str(source),
            "--mask-path",
            str(mask),
            "--prompt",
            "replace the broken sign",
        ],
    )

    with pytest.raises(SystemExit):
        z_image_generate.main()

    assert "mask-path is only supported" in capsys.readouterr().err
    assert "init" not in observed


def test_qwen_backend_forwards_controlnet_strength_to_control_inpaint(monkeypatch, tmp_path):
    from mflux.models.qwen.cli import qwen_image_generate

    source = tmp_path / "source.png"
    mask = tmp_path / "mask.png"
    output = tmp_path / "out.png"
    Image.new("RGB", (12, 8), color=(20, 40, 60)).save(source)
    Image.new("L", (12, 8), color=255).save(mask)
    observed = {}

    class FakeImage:
        def __init__(self):
            self.image = Image.new("RGB", (12, 8), color=(0, 255, 0))

        def save(self, **kwargs):
            observed["save"] = kwargs
            self.image.save(kwargs["path"])

    class FakeQwenControlNet:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_image(self, **kwargs):
            observed["generate"] = kwargs
            return FakeImage()

    monkeypatch.setattr(qwen_image_generate, "QwenImageControlNet", FakeQwenControlNet)
    monkeypatch.setattr(qwen_image_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-qwen",
            "--model",
            "AbstractFramework/qwen-image-8bit",
            "--image-path",
            str(source),
            "--mask-path",
            str(mask),
            "--controlnet-strength",
            "0.4",
            "--prompt",
            "repair the cockpit",
            "--output",
            str(output),
        ],
    )

    qwen_image_generate.main()

    assert observed["generate"]["controlnet_strength"] == 0.4


def test_qwen_backend_rejects_mask_with_image_strength(monkeypatch, capsys):
    from mflux.models.qwen.cli import qwen_image_generate

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-qwen",
            "--model",
            "AbstractFramework/qwen-image-8bit",
            "--image-path",
            "input.png",
            "--mask-path",
            "mask.png",
            "--image-strength",
            "0.4",
            "--prompt",
            "repair the cockpit",
        ],
    )

    with pytest.raises(SystemExit):
        qwen_image_generate.main()

    assert "cannot be combined with --mask-path" in capsys.readouterr().err


def test_z_image_turbo_backend_forwards_mask_path(monkeypatch, tmp_path):
    from mflux.models.z_image.cli import z_image_turbo_generate

    source = tmp_path / "source.png"
    mask = tmp_path / "mask.png"
    output = tmp_path / "out.png"
    Image.new("RGB", (12, 8), color=(20, 40, 60)).save(source)
    Image.new("L", (12, 8), color=255).save(mask)
    observed = {}

    class FakeImage:
        def __init__(self):
            self.image = Image.new("RGB", (12, 8), color=(0, 255, 0))

        def save(self, **kwargs):
            observed["save"] = kwargs
            self.image.save(kwargs["path"])

    class FakeZImage:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_image(self, **kwargs):
            observed["generate"] = kwargs
            return FakeImage()

    monkeypatch.setattr(z_image_turbo_generate, "ZImage", FakeZImage)
    monkeypatch.setattr(z_image_turbo_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-z-image-turbo",
            "--model",
            "z-image-turbo",
            "--image-path",
            str(source),
            "--mask-path",
            str(mask),
            "--prompt",
            "replace the broken sign",
            "--output",
            str(output),
        ],
    )

    z_image_turbo_generate.main()

    assert observed["generate"]["image_path"] == source
    assert observed["generate"]["mask_path"] == mask


def test_z_image_backend_rejects_mask_with_image_strength_before_model_init(monkeypatch, capsys):
    from mflux.models.z_image.cli import z_image_generate

    observed = {}

    class FakeZImage:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

    monkeypatch.setattr(
        z_image_generate,
        "ZImage",
        FakeZImage,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-z-image",
            "--model",
            "z-image",
            "--image-path",
            "input.png",
            "--mask-path",
            "mask.png",
            "--image-strength",
            "0.5",
            "--prompt",
            "repair the sign",
        ],
    )

    with pytest.raises(SystemExit):
        z_image_generate.main()

    assert "cannot be combined with --mask-path" in capsys.readouterr().err
    assert "init" not in observed


def test_z_image_turbo_backend_rejects_mask_with_image_strength(monkeypatch, capsys):
    from mflux.models.z_image.cli import z_image_turbo_generate

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-z-image-turbo",
            "--model",
            "z-image-turbo",
            "--image-path",
            "input.png",
            "--mask-path",
            "mask.png",
            "--image-strength",
            "0.6",
            "--prompt",
            "replace the broken sign",
        ],
    )

    with pytest.raises(SystemExit):
        z_image_turbo_generate.main()

    assert "cannot be combined with --mask-path" in capsys.readouterr().err


def test_outpaint_padding_routes_flux2_edit():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "AbstractFramework/flux.2-klein-base-9b-8bit",
            "--image",
            "input.png",
            "--outpaint-padding",
            "0,25%,0,25%",
            "--prompt",
            "extend the room",
        ]
    )

    assert invocation.target_name == "mflux-generate-flux2-edit"
    assert invocation.argv == [
        "mflux-generate-flux2-edit",
        "--model",
        "AbstractFramework/flux.2-klein-base-9b-8bit",
        "--image-paths",
        "input.png",
        "--prompt",
        "extend the room",
        "--outpaint-padding",
        "0,25%,0,25%",
    ]


def test_outpaint_padding_routes_qwen_edit():
    for model in [
        "AbstractFramework/qwen-image-edit-8bit",
        "AbstractFramework/qwen-image-edit-2509-8bit",
        "AbstractFramework/qwen-image-edit-2511-8bit",
    ]:
        invocation = mlx_gen._resolve_invocation(
            [
                "--model",
                model,
                "--image",
                "input.png",
                "--image-outpaint-padding",
                "25%,0,25%,0",
                "--prompt",
                "extend the room",
            ]
        )

        assert invocation.target_name == "mflux-generate-qwen-edit"
        assert invocation.argv == [
            "mflux-generate-qwen-edit",
            "--model",
            model,
            "--image-paths",
            "input.png",
            "--prompt",
            "extend the room",
            "--outpaint-padding",
            "25%,0,25%,0",
        ]


def test_outpaint_fill_is_rejected_with_the_route_message_on_a_fixed_canvas_route(capsys):
    # `mlxgen generate` declares --outpaint-fill for every model, but only routes publishing
    # supports_outpaint_fill have a backend option behind it. Without the router check the flag
    # reached mflux-generate-qwen-edit and argparse answered "unrecognized arguments" under a
    # program name the caller never typed.
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "AbstractFramework/qwen-image-edit-2511-8bit",
                "--image",
                "input.png",
                "--outpaint-padding",
                "0,64,0,0",
                "--outpaint-fill",
                "neutral",
                "--prompt",
                "extend the room",
            ]
        )

    error = capsys.readouterr().err
    assert "qwen.outpaint has a fixed 'edge' conditioning canvas" in error
    assert "does not accept an outpaint fill mode ('neutral' was requested)" in error
    assert "unrecognized arguments" not in error
    assert "mflux-generate-qwen-edit" not in error


def test_outpaint_fill_color_is_rejected_on_a_fixed_canvas_route(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "AbstractFramework/qwen-image-edit-2511-8bit",
                "--image",
                "input.png",
                "--outpaint-padding",
                "0,64,0,0",
                "--outpaint-fill-color",
                "0,255,0",
                "--prompt",
                "extend the room",
            ]
        )

    error = capsys.readouterr().err
    assert "qwen.outpaint has a fixed 'edge' conditioning canvas" in error
    assert "does not accept an outpaint fill color" in error
    assert "unrecognized arguments" not in error


@pytest.mark.parametrize("fill", ["edge", "auto"])
def test_outpaint_fill_naming_the_fixed_canvas_is_accepted_and_not_forwarded(fill):
    # `edge` is the route's one legal canvas and `auto` names the run-time policy, so both are
    # satisfiable. The backend has no option to receive them, so they must not be re-emitted.
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "AbstractFramework/qwen-image-edit-2511-8bit",
            "--image",
            "input.png",
            "--outpaint-padding",
            "0,64,0,0",
            "--outpaint-fill",
            fill,
            "--prompt",
            "extend the room",
        ]
    )

    assert invocation.target_name == "mflux-generate-qwen-edit"
    assert "--outpaint-fill" not in invocation.argv
    assert invocation.argv[-2:] == ["--outpaint-padding", "0,64,0,0"]


def test_outpaint_fill_is_forwarded_to_routes_that_publish_the_fill_contract():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "AbstractFramework/flux.2-klein-base-4b-8bit",
            "--image",
            "input.png",
            "--outpaint-padding",
            "0,64,0,0",
            "--outpaint-fill",
            "solid",
            "--outpaint-fill-color",
            "0,255,0",
            "--prompt",
            "extend the room",
        ]
    )

    assert invocation.target_name == "mflux-generate-flux2-edit"
    assert invocation.argv[-4:] == ["--outpaint-fill", "solid", "--outpaint-fill-color", "0,255,0"]


def test_outpaint_fill_without_outpaint_padding_is_rejected_by_the_router(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "AbstractFramework/flux.2-klein-base-4b-8bit",
                "--image",
                "input.png",
                "--outpaint-fill",
                "neutral",
                "--prompt",
                "extend the room",
            ]
        )

    error = capsys.readouterr().err
    assert "configure the --outpaint-padding conditioning canvas" in error


def test_outpaint_padding_routes_distilled_flux2_edit():
    for model in ["AbstractFramework/flux.2-klein-4b-8bit", "AbstractFramework/flux.2-klein-9b-8bit"]:
        invocation = mlx_gen._resolve_invocation(
            [
                "--model",
                model,
                "--image",
                "input.png",
                "--outpaint-padding",
                "5%,80%,5%,60%",
                "--prompt",
                "extend the room",
            ]
        )

        assert invocation.target_name == "mflux-generate-flux2-edit"
        assert "--outpaint-padding" in invocation.argv


def test_outpaint_padding_is_rejected_for_latent_only_models(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "z-image-turbo",
                "--image",
                "input.png",
                "--outpaint-padding",
                "0,25%,0,25%",
                "--prompt",
                "extend the room",
            ]
        )

    assert "outpaint-padding is only supported" in capsys.readouterr().err


def test_outpaint_padding_rejects_conflicting_canvas_options(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "flux2-klein-base-4b",
                "--image",
                "input.png",
                "--outpaint-padding",
                "0,25%,0,25%",
                "--height",
                "512",
                "--prompt",
                "extend the room",
            ]
        )

    assert "computes --width and --height" in capsys.readouterr().err


def test_reframe_padding_routes_flux2_edit_with_computed_canvas(tmp_path):
    source = tmp_path / "source.png"
    Image.new("RGB", (100, 50), color="white").save(source)

    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "AbstractFramework/flux.2-klein-4b-8bit",
            "--image",
            str(source),
            "--reframe-padding",
            "0,50%,0,0",
            "--prompt",
            "zoom out to reveal more background",
        ]
    )

    assert invocation.target_name == "mflux-generate-flux2-edit"
    assert invocation.argv == [
        "mflux-generate-flux2-edit",
        "--model",
        "AbstractFramework/flux.2-klein-4b-8bit",
        "--image-paths",
        str(source),
        "--prompt",
        "zoom out to reveal more background",
        "--reframe-padding",
        "0,50%,0,0",
    ]


def test_reframe_padding_routes_qwen_edit_with_computed_canvas(tmp_path):
    source = tmp_path / "source.png"
    Image.new("RGB", (128, 64), color="white").save(source)

    for model in [
        "AbstractFramework/qwen-image-edit-8bit",
        "AbstractFramework/qwen-image-edit-2509-8bit",
        "AbstractFramework/qwen-image-edit-2511-8bit",
    ]:
        invocation = mlx_gen._resolve_invocation(
            [
                "--model",
                model,
                "--image",
                str(source),
                "--reframe-padding",
                "25%,0,25%,0",
                "--prompt",
                "zoom out vertically",
            ]
        )

        assert invocation.target_name == "mflux-generate-qwen-edit"
        assert invocation.argv == [
            "mflux-generate-qwen-edit",
            "--model",
            model,
            "--image-paths",
            str(source),
            "--prompt",
            "zoom out vertically",
            "--reframe-padding",
            "25%,0,25%,0",
        ]


def test_reframe_outpaint_validation_profile_records_route_to_supported_backends(tmp_path):
    source = tmp_path / "source.png"
    Image.new("RGB", (128, 64), color="white").save(source)
    profile = mlxgen.get_validation_profile(mlxgen.REFRAME_OUTPAINT_PROFILE_ID)

    expected_targets = {
        "FLUX.2 Klein 4B": "mflux-generate-flux2-edit",
        "FLUX.2 Klein 9B": "mflux-generate-flux2-edit",
        "Qwen Image Edit": "mflux-generate-qwen-edit",
        "Qwen Image Edit 2509": "mflux-generate-qwen-edit",
        "Qwen Image Edit 2511": "mflux-generate-qwen-edit",
    }
    for record in profile.records:
        option = "--reframe-padding" if record.step == "RF" else "--outpaint-padding"
        invocation = mlx_gen._resolve_invocation(
            [
                "--model",
                record.model,
                "--image",
                str(source),
                option,
                "0,25%,0,25%",
                "--prompt",
                "expand the image",
            ]
        )

        assert invocation.target_name == expected_targets[record.family]
        assert option in invocation.argv


def test_reframe_padding_is_rejected_for_latent_only_models(tmp_path, capsys):
    source = tmp_path / "source.png"
    Image.new("RGB", (128, 64), color="white").save(source)

    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "z-image-turbo",
                "--image",
                str(source),
                "--reframe-padding",
                "0,25%,0,25%",
                "--prompt",
                "zoom out",
            ]
        )

    assert "reframe-padding is only supported" in capsys.readouterr().err


def test_flux2_klein_base_accepts_outpaint(tmp_path):
    source = tmp_path / "source.png"
    Image.new("RGB", (128, 64), color="white").save(source)

    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "flux2-klein-base-4b",
            "--image",
            str(source),
            "--outpaint-padding",
            "0,25%,0,25%",
            "--prompt",
            "extend the room",
        ]
    )

    assert invocation.target_name == "mflux-generate-flux2-edit"
    assert "--outpaint-padding" in invocation.argv


def test_flux2_klein_base_rejects_reframe(tmp_path, capsys):
    source = tmp_path / "source.png"
    Image.new("RGB", (128, 64), color="white").save(source)

    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "flux2-klein-base-4b",
                "--image",
                str(source),
                "--reframe-padding",
                "0,25%,0,25%",
                "--prompt",
                "zoom out",
            ]
        )

    assert "reframe-padding is only supported" in capsys.readouterr().err


def test_reframe_padding_rejects_conflicting_canvas_options(tmp_path, capsys):
    source = tmp_path / "source.png"
    Image.new("RGB", (128, 64), color="white").save(source)

    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "flux2-klein-4b",
                "--image",
                str(source),
                "--reframe-padding",
                "0,25%,0,25%",
                "--width",
                "512",
                "--prompt",
                "zoom out",
            ]
        )

    assert "computes --width and --height" in capsys.readouterr().err


def test_reframe_padding_rejects_noop_and_negative_values(tmp_path, capsys):
    source = tmp_path / "source.png"
    Image.new("RGB", (128, 64), color="white").save(source)

    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "flux2-klein-4b",
                "--image",
                str(source),
                "--reframe-padding",
                "0,0,0,0",
                "--prompt",
                "zoom out",
            ]
        )
    assert "must add pixels on at least one side" in capsys.readouterr().err

    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "flux2-klein-4b",
                "--image",
                str(source),
                "--reframe-padding=-1,0,0,0",
                "--prompt",
                "zoom out",
            ]
        )
    assert "must be zero or positive" in capsys.readouterr().err

    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "flux2-klein-4b",
                "--image",
                str(source),
                "--reframe-padding=abc%,0,0,0",
                "--prompt",
                "zoom out",
            ]
        )
    assert "Invalid padding value: abc%" in capsys.readouterr().err


def test_reframe_padding_rejects_multi_reference_inputs(tmp_path, capsys):
    source = tmp_path / "source.png"
    reference = tmp_path / "reference.png"
    Image.new("RGB", (128, 64), color="white").save(source)
    Image.new("RGB", (128, 64), color="black").save(reference)

    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "flux2-klein-4b",
                "--image",
                str(source),
                "--image",
                str(reference),
                "--reframe-padding",
                "0,25%,0,25%",
                "--prompt",
                "zoom out",
            ]
        )

    assert "reframe-padding is only supported" in capsys.readouterr().err


def test_routes_flux2_without_image_to_text_generation():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "flux2-klein-9b",
            "--prompt",
            "a glass building in soft morning light",
        ]
    )

    assert invocation.target_name == "mflux-generate-flux2"
    assert invocation.argv == [
        "mflux-generate-flux2",
        "--model",
        "flux2-klein-9b",
        "--prompt",
        "a glass building in soft morning light",
    ]


def test_routes_bonsai_to_text_generation():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "prism-ml/bonsai-image-ternary-4B-mlx-2bit",
            "--prompt",
            "a bonsai tree in a ceramic studio",
        ]
    )

    assert invocation.target_name == "mflux-generate-bonsai"
    assert invocation.argv == [
        "mflux-generate-bonsai",
        "--model",
        "prism-ml/bonsai-image-ternary-4B-mlx-2bit",
        "--prompt",
        "a bonsai tree in a ceramic studio",
    ]


def test_bonsai_rejects_image_inputs(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "bonsai-image-ternary",
                "--image",
                "input.png",
                "--prompt",
                "make it cinematic",
            ]
        )

    assert "Bonsai Image supports text-to-image only" in capsys.readouterr().err


def test_qwen_image_to_image_task_requires_an_image(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "Qwen/Qwen-Image",
                "--task",
                "image-to-image",
                "--prompt",
                "make it cinematic",
            ]
        )

    assert "image-to-image requires --image" in capsys.readouterr().err


def test_qwen_text_to_image_rejects_image(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "Qwen/Qwen-Image",
                "--task",
                "text-to-image",
                "--image",
                "input.png",
                "--prompt",
                "make it cinematic",
            ]
        )

    assert "text-to-image cannot be combined with --image" in capsys.readouterr().err


def test_task_edit_does_not_silently_swap_qwen_base_to_edit_model(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "Qwen/Qwen-Image",
                "--task",
                "edit",
                "--images",
                "input.png",
                "style.png",
                "--prompt",
                "apply the style from the second image",
            ]
        )

    assert "does not support multi-reference image-to-image generation" in capsys.readouterr().err


def test_family_override_routes_unidentifiable_local_path():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "../models/local-edit-checkpoint",
            "--family",
            "qwen",
            "--base-model",
            "qwen-image-edit-2511",
            "--task",
            "edit",
            "--image",
            "input.png",
            "--prompt",
            "replace the chair",
        ]
    )

    assert invocation.target_name == "mflux-generate-qwen-edit"
    assert invocation.argv == [
        "mflux-generate-qwen-edit",
        "--model",
        "../models/local-edit-checkpoint",
        "--base-model",
        "qwen-image-edit-2511",
        "--image-paths",
        "input.png",
        "--prompt",
        "replace the chair",
    ]


def test_family_override_flux2_local_path_requires_base_model(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "../models/local-flux2-folder",
                "--family",
                "flux2",
                "--prompt",
                "hello",
            ]
        )

    assert "Pass --base-model" in capsys.readouterr().err


def test_family_override_flux2_local_path_forwards_base_model():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "../models/local-flux2-folder",
            "--family",
            "flux2",
            "--base-model",
            "flux2-klein-4b",
            "--prompt",
            "hello",
        ]
    )

    assert invocation.target_name == "mflux-generate-flux2"
    assert invocation.argv == [
        "mflux-generate-flux2",
        "--model",
        "../models/local-flux2-folder",
        "--base-model",
        "flux2-klein-4b",
        "--prompt",
        "hello",
    ]


def test_family_override_rejects_conflicting_known_model(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "qwen-image",
                "--family",
                "flux2",
                "--prompt",
                "hello",
            ]
        )

    assert "conflicts with model" in capsys.readouterr().err


def test_family_override_fibo_local_path_requires_base_model(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "../models/local-image-folder",
                "--family",
                "fibo",
                "--prompt",
                "hello",
            ]
        )

    assert "Pass --base-model" in capsys.readouterr().err


def test_family_override_fibo_local_path_forwards_base_model():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "../models/local-fibo-folder",
            "--family",
            "fibo",
            "--base-model",
            "fibo",
            "--prompt",
            "hello",
        ]
    )

    assert invocation.target_name == "mflux-generate-fibo"
    assert invocation.argv == [
        "mflux-generate-fibo",
        "--model",
        "../models/local-fibo-folder",
        "--base-model",
        "fibo",
        "--prompt",
        "hello",
    ]


def test_unified_router_rejects_fibo_edit_until_visual_parity_passes(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "briaai/Fibo-Edit",
                "--image",
                "input.png",
                "--prompt",
                '{"short_description":"ship","edit_instruction":"Turn the ship into a pencil sketch"}',
            ]
        )

    assert "does not expose unified generation capabilities" in capsys.readouterr().err


def test_fibo_edit_mask_path_is_not_advertised_by_unified_router(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "briaai/Fibo-Edit",
                "--image",
                "input.png",
                "--mask-path",
                "mask.png",
                "--prompt",
                "replace the selected object",
            ]
        )

    assert "does not expose unified generation capabilities" in capsys.readouterr().err


def test_fibo_edit_masked_image_path_alias_is_not_advertised_by_unified_router(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "briaai/Fibo-Edit",
                "--image",
                "input.png",
                "--masked-image-path",
                "mask.png",
                "--prompt",
                "replace the selected object",
            ]
        )

    assert "does not expose unified generation capabilities" in capsys.readouterr().err


def test_metadata_can_supply_model_and_images(tmp_path):
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "model": "AbstractFramework/qwen-image-edit-2511-8bit",
                "image_paths": ["input.png", "style.png"],
                "prompt": "apply the second image style",
            }
        )
    )

    invocation = mlx_gen._resolve_invocation(["--config-from-metadata", str(metadata_path)])

    assert invocation.target_name == "mflux-generate-qwen-edit"
    assert invocation.argv == [
        "mflux-generate-qwen-edit",
        "--model",
        "AbstractFramework/qwen-image-edit-2511-8bit",
        "--image-paths",
        "input.png",
        "style.png",
        "--config-from-metadata",
        str(metadata_path),
    ]


def test_edit_model_requires_input_image():
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(["--model", "qwen-image-edit", "--prompt", "change the scene"])


def test_unknown_model_requires_supported_family():
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(["--model", "unknown/model", "--prompt", "hello"])


def test_routes_ernie_image_turbo_to_ernie_generation():
    invocation = mlx_gen._resolve_invocation(["--model", "baidu/ERNIE-Image-Turbo", "--prompt", "hello"])

    assert invocation.target_name == "mflux-generate-ernie-image"
    assert invocation.argv == [
        "mflux-generate-ernie-image",
        "--model",
        "baidu/ERNIE-Image-Turbo",
        "--prompt",
        "hello",
    ]


def test_ernie_family_override_local_folder_requires_base_model(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "../models/custom-folder",
                "--family",
                "ernie-image",
                "--prompt",
                "hello",
            ]
        )

    assert "Pass --base-model with a supported model alias" in capsys.readouterr().err


def test_ernie_family_override_routes_local_folder():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "../models/custom-ernie-folder",
            "--family",
            "ernie-image",
            "--base-model",
            "ernie-image-turbo",
            "--prompt",
            "hello",
        ]
    )

    assert invocation.target_name == "mflux-generate-ernie-image"
    assert invocation.argv == [
        "mflux-generate-ernie-image",
        "--model",
        "../models/custom-ernie-folder",
        "--base-model",
        "ernie-image-turbo",
        "--prompt",
        "hello",
    ]


def test_ernie_family_override_routes_local_folder_with_image():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "../models/custom-folder",
            "--family",
            "ernie-image",
            "--base-model",
            "ernie-image-turbo",
            "--image",
            "input.png",
            "--image-strength",
            "0.4",
            "--prompt",
            "make it cinematic",
        ]
    )

    assert invocation.target_name == "mflux-generate-ernie-image"
    assert invocation.argv == [
        "mflux-generate-ernie-image",
        "--model",
        "../models/custom-folder",
        "--base-model",
        "ernie-image-turbo",
        "--image-path",
        "input.png",
        "--image-strength",
        "0.4",
        "--prompt",
        "make it cinematic",
    ]


def test_routes_ernie_image_input_to_image_to_image_generation():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "baidu/ERNIE-Image-Turbo",
            "--image",
            "input.png",
            "--image-strength",
            "0.4",
            "--prompt",
            "make it cinematic",
        ]
    )

    assert invocation.target_name == "mflux-generate-ernie-image"
    assert invocation.argv == [
        "mflux-generate-ernie-image",
        "--model",
        "baidu/ERNIE-Image-Turbo",
        "--image-path",
        "input.png",
        "--image-strength",
        "0.4",
        "--prompt",
        "make it cinematic",
    ]


def test_ernie_image_to_image_task_requires_an_image(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "baidu/ERNIE-Image-Turbo",
                "--task",
                "image-to-image",
                "--prompt",
                "make it cinematic",
            ]
        )

    assert "image-to-image requires --image" in capsys.readouterr().err


def test_ernie_rejects_multiple_image_inputs(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "baidu/ERNIE-Image-Turbo",
                "--images",
                "input.png",
                "style.png",
                "--prompt",
                "make it cinematic",
            ]
        )

    assert "does not support multi-reference image-to-image generation" in capsys.readouterr().err


def test_ernie_rejects_edit_task(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "baidu/ERNIE-Image-Turbo",
                "--task",
                "edit",
                "--image",
                "input.png",
                "--prompt",
                "replace the mug",
            ]
        )

    assert "does not support edit-reference image-to-image generation" in capsys.readouterr().err


def test_ernie_cli_passes_prompt_enhancer_options(monkeypatch):
    from mflux.models.ernie_image.cli import ernie_image_generate

    observed = {}

    class FakeImage:
        def save(self, **kwargs):
            observed["save"] = kwargs

    class FakeErnieImageTurbo:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_image(self, **kwargs):
            observed["generate"] = kwargs
            return FakeImage()

    monkeypatch.setattr(ernie_image_generate, "ErnieImageTurbo", FakeErnieImageTurbo)
    monkeypatch.setattr(ernie_image_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-ernie-image",
            "--model",
            "baidu/ERNIE-Image-Turbo",
            "--prompt",
            "hello",
            "--image-path",
            "input.png",
            "--image-strength",
            "0.6",
            "--width",
            "512",
            "--height",
            "512",
            "--use-prompt-enhancer",
            "--prompt-enhancer-temperature",
            "0.7",
            "--prompt-enhancer-top-p",
            "0.9",
            "--prompt-enhancer-max-new-tokens",
            "12",
        ],
    )

    ernie_image_generate.main()

    assert observed["generate"]["use_pe"] is True
    assert observed["generate"]["image_path"].as_posix() == "input.png"
    assert observed["generate"]["image_strength"] == 0.6
    assert observed["generate"]["pe_temperature"] == 0.7
    assert observed["generate"]["pe_top_p"] == 0.9
    assert observed["generate"]["pe_max_new_tokens"] == 12


def test_ernie_cli_uses_selected_prepared_model_config(monkeypatch):
    from mflux.models.ernie_image.cli import ernie_image_generate

    observed = {}

    class FakeImage:
        def save(self, **kwargs):
            observed["save"] = kwargs

    class FakeErnieImageTurbo:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_image(self, **kwargs):
            observed["generate"] = kwargs
            return FakeImage()

    monkeypatch.setattr(ernie_image_generate, "ErnieImageTurbo", FakeErnieImageTurbo)
    monkeypatch.setattr(ernie_image_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-ernie-image",
            "--model",
            "AbstractFramework/ernie-image-turbo-8bit",
            "--prompt",
            "make it cinematic",
            "--image-path",
            "input.png",
            "--image-strength",
            "0.4",
            "--output",
            "out.png",
        ],
    )

    ernie_image_generate.main()

    model_config = observed["init"]["model_config"]
    assert model_config.model_name == "AbstractFramework/ernie-image-turbo-8bit"
    assert model_config.base_model == "baidu/ERNIE-Image-Turbo"
    assert observed["init"]["model_path"] is None


def test_z_image_turbo_cli_uses_selected_prepared_model_config(monkeypatch):
    from mflux.models.z_image.cli import z_image_turbo_generate

    observed = {}

    class FakeImage:
        def save(self, **kwargs):
            observed["save"] = kwargs

    class FakeZImage:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_image(self, **kwargs):
            observed["generate"] = kwargs
            return FakeImage()

    monkeypatch.setattr(z_image_turbo_generate, "ZImage", FakeZImage)
    monkeypatch.setattr(z_image_turbo_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-z-image-turbo",
            "--model",
            "AbstractFramework/z-image-turbo-8bit",
            "--prompt",
            "make it cinematic",
            "--image-path",
            "input.png",
            "--image-strength",
            "0.4",
            "--output",
            "out.png",
        ],
    )

    z_image_turbo_generate.main()

    model_config = observed["init"]["model_config"]
    assert model_config.model_name == "AbstractFramework/z-image-turbo-8bit"
    assert model_config.base_model == "Tongyi-MAI/Z-Image-Turbo"
    assert observed["init"]["model_path"] is None


def test_qwen_edit_backend_accepts_local_path_with_2511_base_model(monkeypatch):
    from mflux.models.qwen.cli import qwen_image_edit_generate

    observed = {}

    class FakeImage:
        def save(self, **kwargs):
            observed["save"] = kwargs

    class FakeQwenImageEdit:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_image(self, **kwargs):
            observed["generate"] = kwargs
            return FakeImage()

    monkeypatch.setattr(qwen_image_edit_generate, "QwenImageEdit", FakeQwenImageEdit)
    monkeypatch.setattr(qwen_image_edit_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-qwen-edit",
            "--model",
            "../models/local-qwen-edit",
            "--base-model",
            "qwen-image-edit-2511",
            "--prompt",
            "replace the chair",
            "--image-paths",
            "input.png",
            "style.png",
            "--output",
            "out.png",
        ],
    )

    qwen_image_edit_generate.main()

    model_config = observed["init"]["model_config"]
    assert model_config.model_name == "../models/local-qwen-edit"
    assert model_config.base_model == "Qwen/Qwen-Image-Edit-2511"
    assert observed["init"]["model_path"] == "../models/local-qwen-edit"
    assert observed["generate"]["image_paths"] == ["input.png", "style.png"]
    assert observed["generate"]["negative_prompt"] is None
    assert observed["generate"]["guidance"] == 4.0
    assert observed["generate"]["scheduler"] == "flow_match_euler_discrete"
    assert observed["generate"]["num_inference_steps"] == 40
    assert observed["save"]["path"] == Path("out.png")


def test_qwen_edit_backend_preserves_explicit_scheduler(monkeypatch):
    from mflux.models.qwen.cli import qwen_image_edit_generate

    observed = {}

    class FakeImage:
        def save(self, **kwargs):
            observed["save"] = kwargs

    class FakeQwenImageEdit:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_image(self, **kwargs):
            observed["generate"] = kwargs
            return FakeImage()

    monkeypatch.setattr(qwen_image_edit_generate, "QwenImageEdit", FakeQwenImageEdit)
    monkeypatch.setattr(qwen_image_edit_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-qwen-edit",
            "--model",
            "qwen-image-edit",
            "--prompt",
            "replace the chair",
            "--image-paths",
            "input.png",
            "--scheduler",
            "linear",
            "--output",
            "out.png",
        ],
    )

    qwen_image_edit_generate.main()

    assert observed["generate"]["scheduler"] == "linear"


def test_qwen_edit_backend_accepts_negative_alias(monkeypatch):
    from mflux.models.qwen.cli import qwen_image_edit_generate

    observed = {}

    class FakeImage:
        def save(self, **kwargs):
            observed["save"] = kwargs

    class FakeQwenImageEdit:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_image(self, **kwargs):
            observed["generate"] = kwargs
            return FakeImage()

    monkeypatch.setattr(qwen_image_edit_generate, "QwenImageEdit", FakeQwenImageEdit)
    monkeypatch.setattr(qwen_image_edit_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-qwen-edit",
            "--model",
            "qwen-image-edit",
            "--prompt",
            "replace the chair",
            "--image-paths",
            "input.png",
            "--negative",
            "cropped, blurry",
            "--output",
            "out.png",
        ],
    )

    qwen_image_edit_generate.main()

    assert observed["generate"]["negative_prompt"] == "cropped, blurry"


def test_qwen_edit_backend_rejects_multi_reference_without_edit_plus(monkeypatch, capsys):
    from mflux.models.qwen.cli import qwen_image_edit_generate

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-qwen-edit",
            "--model",
            "qwen-image-edit",
            "--prompt",
            "combine these references",
            "--image-paths",
            "input.png",
            "style.png",
            "--output",
            "out.png",
        ],
    )

    with pytest.raises(SystemExit):
        qwen_image_edit_generate.main()

    assert "Multiple Qwen edit reference images require an Edit-Plus model" in capsys.readouterr().err


def test_routes_wan_text_to_video_generation():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--frames",
            "5",
            "--fps",
            "8",
            "--flow-shift",
            "3",
        ]
    )

    assert invocation.target_name == "mlxgen-generate-wan"
    assert invocation.argv == [
        "mlxgen-generate-wan",
        "--model",
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        "--prompt",
        "a city timelapse",
        "--frames",
        "5",
        "--fps",
        "8",
        "--flow-shift",
        "3",
    ]


def test_routes_wan_image_to_video_generation():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "wan2.2-ti2v-5b",
            "--image",
            "input.png",
            "--prompt",
            "make the room slowly brighten",
        ]
    )

    assert invocation.target_name == "mlxgen-generate-wan"
    assert "--image-path" in invocation.argv
    assert "input.png" in invocation.argv


def test_routes_wan_video_to_video_generation(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "wan2.2-ti2v-5b",
                "--video-path",
                "input.mp4",
                "--prompt",
                "change the ship silhouette",
            ]
        )

    assert "does not support video-to-video latent editing" in capsys.readouterr().err


def test_routes_wan_a14b_video_to_video_generation():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--video-path",
            "input.mp4",
            "--prompt",
            "change the ship silhouette",
        ]
    )

    assert invocation.target_name == "mlxgen-generate-wan"
    assert "--video-path" in invocation.argv
    assert "input.mp4" in invocation.argv


def test_router_forwards_video_strength_to_wan_backend():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--video-path",
            "input.mp4",
            "--video-strength",
            "0.7",
            "--prompt",
            "change the ship silhouette",
        ]
    )

    strength_index = invocation.argv.index("--video-strength")
    assert invocation.argv[strength_index + 1] == "0.7"


def test_router_forwards_video_mask_path_to_wan_backend(tmp_path):
    mask_file = tmp_path / "mask.png"
    mask_file.write_bytes(b"png")
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--video-path",
            "input.mp4",
            "--video-mask-path",
            str(mask_file),
            "--prompt",
            "change only the speaker",
        ]
    )

    mask_index = invocation.argv.index("--video-mask-path")
    assert invocation.argv[mask_index + 1] == str(mask_file)


def test_router_rejects_video_mask_without_video(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
                "--video-mask-path",
                "mask.png",
                "--prompt",
                "change only the speaker",
            ]
        )

    assert "--video-mask-path requires --video or --video-path" in capsys.readouterr().err


def test_router_rejects_video_mask_on_image_route(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "z-image-turbo",
                "--image",
                "input.png",
                "--video-mask-path",
                "mask.png",
                "--prompt",
                "change only the subject",
            ]
        )

    assert "--video-mask-path" in capsys.readouterr().err


def test_router_rejects_video_strength_above_one(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
                "--video-path",
                "input.mp4",
                "--video-strength",
                "1.5",
                "--prompt",
                "change the ship silhouette",
            ]
        )

    assert "must be <= 1" in capsys.readouterr().err


def test_wan_i2v_a14b_requires_image_before_model_load(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
                "--prompt",
                "make a video",
            ]
        )

    assert "image-to-video model requires --image" in capsys.readouterr().err


def test_wan_i2v_a14b_rejects_video_before_model_load(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
                "--video-path",
                "input.mp4",
                "--prompt",
                "repaint the scene",
            ]
        )

    assert "does not support video-to-video latent editing" in capsys.readouterr().err


def test_wan_t2v_a14b_rejects_image_before_model_load(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
                "--image",
                "input.png",
                "--prompt",
                "make a video",
            ]
        )

    assert "text-to-video model does not accept input images" in capsys.readouterr().err


def test_wan_router_rejects_generic_local_wan_name_before_backend_load(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "models/my-wan-video-folder",
                "--image",
                "input.png",
                "--prompt",
                "make a video",
            ]
        )

    assert "Cannot infer a supported Wan model config" in capsys.readouterr().err


def test_wan_rejects_multiple_images(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "wan2.2-ti2v-5b",
                "--images",
                "input.png",
                "style.png",
                "--prompt",
                "make a video",
            ]
        )

    assert "accepts exactly one input image" in capsys.readouterr().err


def test_wan_cli_generates_video_and_respects_replace(monkeypatch, tmp_path):
    from mflux.models.wan.cli import wan_generate

    observed = {}
    image_path = tmp_path / "input.png"
    image_path.write_bytes(b"fake")
    existing_output = tmp_path / "out.mp4"
    existing_output.write_bytes(b"existing")

    class FakeVideo:
        def save(self, **kwargs):
            observed["save"] = kwargs

    class FakeWan:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_video(self, **kwargs):
            observed["generate"] = kwargs
            return FakeVideo()

    monkeypatch.setattr(wan_generate, "Wan2_2_TI2V", FakeWan)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--width",
            "128",
            "--height",
            "128",
            "--frames",
            "5",
            "--fps",
            "8",
            "--steps",
            "2",
            "--guidance-2",
            "1.5",
            "--flow-shift",
            "3",
            "--solver",
            "euler",
            "--seed",
            "123",
            "--image-path",
            str(image_path),
            "--replace",
            "false",
            "--output",
            str(existing_output),
        ],
    )

    wan_generate.main()

    assert observed["init"]["quantize"] is None
    assert observed["init"]["model_config"] is wan_generate.ModelConfig.wan2_2_i2v_a14b()
    assert observed["generate"]["prompt"] == "a city timelapse"
    assert observed["generate"]["width"] == 128
    assert observed["generate"]["height"] == 128
    assert observed["generate"]["num_frames"] == 5
    assert observed["generate"]["fps"] == 8
    assert observed["generate"]["num_inference_steps"] == 2
    assert observed["generate"]["guidance_2"] == 1.5
    assert observed["generate"]["flow_shift"] == 3.0
    assert observed["generate"]["solver"] == "euler"
    assert observed["generate"]["seed"] == 123
    assert observed["generate"]["image_path"] == str(image_path)
    assert callable(observed["generate"]["progress_callback"])
    # None = model-owned auto release default (0089 e4); the CLI forwards
    # explicit user intent only via --release-inactive-denoiser/--no-....
    # Single-seed dual-expert CLI runs forward True (pre-0089 rule restored
    # by the cycle-2 review: the process exits after one item, so releasing
    # costs nothing regardless of checkpoint quantization).
    assert observed["generate"]["release_inactive_denoiser"] is True
    assert observed["generate"]["clear_cache_each_step"] is False
    assert observed["generate"]["clear_cache_each_transformer_block"] is False
    assert observed["generate"]["tensor_health_check_interval"] is None
    # Compiled denoisers are opt-in and non-bitwise; default stays eager (0090 d12).
    assert observed["generate"]["compile_transformer"] is False
    assert observed["save"]["path"] == tmp_path / "out_1.mp4"
    assert observed["save"]["overwrite"] is True
    # The post-save health re-decode stays ON by default (0087).
    assert observed["save"]["validate_health"] is True
    # Prompt-encoding cost controls default to per-encode release + disk cache ON (0086).
    assert observed["init"]["keep_text_encoder_resident"] is False
    assert observed["init"]["prompt_embed_disk_cache"] is True


def test_wan_cli_kwargs_bind_to_both_variant_signatures(monkeypatch, tmp_path):
    # The CLI passes ONE kwarg set unconditionally to whichever variant it
    # instantiates; a kwarg missing from either signature TypeErrors AFTER
    # the full weight load (cycle-2 critical: compile_transformer was absent
    # from WanVace). Capture the kwargs the REAL wan_generate.main() builds
    # (drift-proof — a newly added CLI kwarg is captured automatically) and
    # bind them against both real variant signatures.
    import inspect

    from mflux.models.wan.cli import wan_generate
    from mflux.models.wan.variants.wan2_2_ti2v import Wan2_2_TI2V
    from mflux.models.wan.variants.wan_vace import WanVace

    captured = {}
    image_path = tmp_path / "input.png"
    image_path.write_bytes(b"fake")

    class FakeVideo:
        def save(self, **kwargs):
            return tmp_path / "out_1.mp4"

    class FakeWan:
        def __init__(self, **kwargs):
            pass

        def generate_video(self, **kwargs):
            captured["generate"] = kwargs
            return FakeVideo()

    monkeypatch.setattr(wan_generate, "Wan2_2_TI2V", FakeWan)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--width",
            "128",
            "--height",
            "128",
            "--frames",
            "5",
            "--steps",
            "2",
            "--seed",
            "123",
            "--image-path",
            str(image_path),
            "--output",
            str(tmp_path / "out.mp4"),
            "--no-progress",
        ],
    )
    wan_generate.main()
    cli_kwargs = captured["generate"]

    # The is_vace branch adds these on top of the same base dict.
    vace_extras = {
        "reference_image_paths": [],
        "conditioning_scale": 1.0,
        "masked_region_mode": "generate",
    }

    inspect.signature(Wan2_2_TI2V.generate_video).bind(object(), **cli_kwargs)
    inspect.signature(WanVace.generate_video).bind(object(), **cli_kwargs, **vace_extras)


def _run_fake_wan_cli(monkeypatch, argv):
    from mflux.models.wan.cli import wan_generate

    observed = {}

    class FakeVideo:
        def save(self, **kwargs):
            observed["save"] = kwargs
            return "out_1.mp4"

    class FakeWan:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_video(self, **kwargs):
            observed["generate"] = kwargs
            return FakeVideo()

    monkeypatch.setattr(wan_generate, "Wan2_2_TI2V", FakeWan)
    monkeypatch.setattr(sys, "argv", ["mlxgen-generate-wan", *argv])
    wan_generate.main()
    return observed


def test_wan_cli_last_image_forwards_to_generate(monkeypatch, tmp_path):
    from PIL import Image as PILImage

    image_path = tmp_path / "first.png"
    last_path = tmp_path / "last.png"
    image_path.write_bytes(b"fake")
    PILImage.new("RGB", (8, 8), "white").save(last_path)

    observed = _run_fake_wan_cli(
        monkeypatch,
        [
            "--model",
            "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--width",
            "128",
            "--height",
            "128",
            "--frames",
            "5",
            "--steps",
            "2",
            "--seed",
            "123",
            "--image-path",
            str(image_path),
            "--last-image",
            str(last_path),
            "--output",
            str(tmp_path / "out.mp4"),
            "--no-progress",
        ],
    )

    assert observed["generate"]["last_image_path"] == str(last_path)
    assert observed["generate"]["image_path"] == str(image_path)


def test_wan_cli_last_image_requires_image_path(monkeypatch, tmp_path, capsys):
    from PIL import Image as PILImage

    from mflux.models.wan.cli import wan_generate

    last_path = tmp_path / "last.png"
    PILImage.new("RGB", (8, 8), "white").save(last_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--last-image",
            str(last_path),
        ],
    )

    with pytest.raises(SystemExit):
        wan_generate.main()

    assert "--last-image requires --image-path" in capsys.readouterr().err


def test_wan_cli_last_image_rejected_on_expand_timesteps_model_before_load(monkeypatch, tmp_path, capsys):
    from PIL import Image as PILImage

    from mflux.models.wan.cli import wan_generate

    image_path = tmp_path / "first.png"
    last_path = tmp_path / "last.png"
    PILImage.new("RGB", (8, 8), "white").save(image_path)
    PILImage.new("RGB", (8, 8), "black").save(last_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--image-path",
            str(image_path),
            "--last-image",
            str(last_path),
        ],
    )

    with pytest.raises(SystemExit):
        wan_generate.main()

    assert "does not support --last-image" in capsys.readouterr().err


def test_wan_cli_last_image_replays_from_metadata(monkeypatch, tmp_path):
    from PIL import Image as PILImage

    image_path = tmp_path / "first.png"
    last_path = tmp_path / "last.png"
    image_path.write_bytes(b"fake")
    PILImage.new("RGB", (8, 8), "white").save(last_path)
    metadata_path = tmp_path / "run.metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "prompt": "a city timelapse",
                "seed": 7,
                "image_path": str(image_path),
                "last_image_path": str(last_path),
            }
        )
    )

    observed = _run_fake_wan_cli(
        monkeypatch,
        [
            "--model",
            "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
            "--config-from-metadata",
            str(metadata_path),
            "--output",
            str(tmp_path / "out.mp4"),
            "--no-progress",
        ],
    )

    assert observed["generate"]["last_image_path"] == str(last_path)
    assert observed["generate"]["seed"] == 7


def _context_frame_files(tmp_path, count):
    from PIL import Image as PILImage

    paths = []
    for index in range(count):
        path = tmp_path / f"ctx_{index}.png"
        PILImage.new("RGB", (8, 8), (index * 31 % 256, 64, 128)).save(path)
        paths.append(str(path))
    return paths


def test_wan_cli_context_frames_forward_to_generate(monkeypatch, tmp_path):
    from PIL import Image as PILImage

    image_path = tmp_path / "first.png"
    PILImage.new("RGB", (8, 8), "white").save(image_path)
    context_paths = _context_frame_files(tmp_path, 4)

    observed = _run_fake_wan_cli(
        monkeypatch,
        [
            "--model",
            "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
            "--prompt",
            "the starship keeps rising",
            "--frames",
            "13",
            "--steps",
            "2",
            "--seed",
            "123",
            "--image-path",
            str(image_path),
            "--context-frames",
            *context_paths,
            "--context-noise",
            "20",
            "--output",
            str(tmp_path / "out.mp4"),
            "--no-progress",
        ],
    )

    assert observed["generate"]["context_image_paths"] == context_paths
    assert observed["generate"]["context_noise"] == 20.0
    assert observed["generate"]["image_path"] == str(image_path)


def test_wan_cli_context_frames_require_image_path(monkeypatch, tmp_path, capsys):
    from mflux.models.wan.cli import wan_generate

    context_paths = _context_frame_files(tmp_path, 4)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--context-frames",
            *context_paths,
        ],
    )

    with pytest.raises(SystemExit):
        wan_generate.main()

    assert "--context-frames requires --image-path" in capsys.readouterr().err


def test_wan_cli_context_frames_count_misuse_fails_at_parse_time(monkeypatch, tmp_path, capsys):
    # Passing all 5 head frames to --context-frames (instead of moving the
    # first to --image-path) must fail loudly on the mod-4 contract.
    from PIL import Image as PILImage

    from mflux.models.wan.cli import wan_generate

    image_path = tmp_path / "first.png"
    PILImage.new("RGB", (8, 8), "white").save(image_path)
    context_paths = _context_frame_files(tmp_path, 5)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--image-path",
            str(image_path),
            "--context-frames",
            *context_paths,
        ],
    )

    with pytest.raises(SystemExit):
        wan_generate.main()

    assert "multiple of 4" in capsys.readouterr().err


def test_wan_cli_context_frames_rejected_on_expand_timesteps_model_before_load(monkeypatch, tmp_path, capsys):
    from PIL import Image as PILImage

    from mflux.models.wan.cli import wan_generate

    image_path = tmp_path / "first.png"
    PILImage.new("RGB", (8, 8), "white").save(image_path)
    context_paths = _context_frame_files(tmp_path, 4)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--image-path",
            str(image_path),
            "--context-frames",
            *context_paths,
        ],
    )

    with pytest.raises(SystemExit):
        wan_generate.main()

    assert "does not support --context-frames" in capsys.readouterr().err


def test_wan_cli_context_frames_replay_from_metadata(monkeypatch, tmp_path):
    from PIL import Image as PILImage

    image_path = tmp_path / "first.png"
    PILImage.new("RGB", (8, 8), "white").save(image_path)
    context_paths = _context_frame_files(tmp_path, 4)
    metadata_path = tmp_path / "run.metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "prompt": "the starship keeps rising",
                "seed": 7,
                "image_path": str(image_path),
                "context_image_paths": context_paths,
                "context_noise": 20.0,
            }
        )
    )

    observed = _run_fake_wan_cli(
        monkeypatch,
        [
            "--model",
            "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
            "--config-from-metadata",
            str(metadata_path),
            "--output",
            str(tmp_path / "out.mp4"),
            "--no-progress",
        ],
    )

    assert observed["generate"]["context_image_paths"] == context_paths
    assert observed["generate"]["context_noise"] == 20.0
    assert observed["generate"]["seed"] == 7


def test_wan_cli_denoising_step_list_forwards_and_disables_count_flags(monkeypatch, tmp_path):
    observed = _run_fake_wan_cli(
        monkeypatch,
        [
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--seed",
            "123",
            "--denoising-step-list",
            "1000",
            "750",
            "500",
            "250",
            "--output",
            str(tmp_path / "out.mp4"),
            "--no-progress",
        ],
    )

    assert observed["generate"]["denoising_step_list"] == [1000, 750, 500, 250]
    # Grid mode never consults the parsed count/shift; the CLI forwards None
    # so the model-side mutual exclusion stays satisfied.
    assert observed["generate"]["num_inference_steps"] is None
    assert observed["generate"]["flow_shift"] is None


def test_wan_cli_denoising_step_list_mutually_exclusive_flags(monkeypatch, tmp_path, capsys):
    from mflux.models.wan.cli import wan_generate

    for conflicting in (["--steps", "4"], ["--flow-shift", "5.0"]):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "mlxgen-generate-wan",
                "--model",
                "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
                "--prompt",
                "a city timelapse",
                "--denoising-step-list",
                "1000",
                "750",
                *conflicting,
            ],
        )
        with pytest.raises(SystemExit):
            wan_generate.main()
        assert "--denoising-step-list" in capsys.readouterr().err


def test_wan_cli_denoising_step_list_rejects_video_path(monkeypatch, tmp_path, capsys):
    from mflux.models.wan.cli import wan_generate

    video_path = tmp_path / "input.mp4"
    video_path.write_bytes(b"fake")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--video-path",
            str(video_path),
            "--denoising-step-list",
            "1000",
            "750",
        ],
    )

    with pytest.raises(SystemExit):
        wan_generate.main()

    assert "not supported for video-to-video" in capsys.readouterr().err


def test_wan_cli_denoising_step_list_replays_from_metadata(monkeypatch, tmp_path):
    # A grid run records steps=len(grid) and flow_shift=None; replay must
    # restore the grid and NOT re-apply the recorded steps as a count.
    metadata_path = tmp_path / "run.metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "prompt": "a city timelapse",
                "seed": 7,
                "steps": 4,
                "flow_shift": None,
                "denoising_step_list": [1000, 750, 500, 250],
            }
        )
    )

    observed = _run_fake_wan_cli(
        monkeypatch,
        [
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--config-from-metadata",
            str(metadata_path),
            "--output",
            str(tmp_path / "out.mp4"),
            "--no-progress",
        ],
    )

    assert observed["generate"]["denoising_step_list"] == [1000, 750, 500, 250]
    assert observed["generate"]["num_inference_steps"] is None
    assert observed["generate"]["flow_shift"] is None


def test_wan_cli_metadata_grid_beats_hand_edited_numeric_flow_shift(monkeypatch, tmp_path):
    # Cycle-2 review pin: a hand-edited sidecar carrying BOTH a grid and a
    # numeric flow_shift (a combination no real run records - grid runs write
    # flow_shift null) replays the grid and drops the contradictory shift;
    # the model must not receive a grid+flow_shift conflict.
    metadata_path = tmp_path / "run.metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "prompt": "a city timelapse",
                "seed": 7,
                "steps": 4,
                "flow_shift": 5.0,
                "denoising_step_list": [1000, 750, 500, 250],
            }
        )
    )

    observed = _run_fake_wan_cli(
        monkeypatch,
        [
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--config-from-metadata",
            str(metadata_path),
            "--output",
            str(tmp_path / "out.mp4"),
            "--no-progress",
        ],
    )

    assert observed["generate"]["denoising_step_list"] == [1000, 750, 500, 250]
    assert observed["generate"]["num_inference_steps"] is None
    assert observed["generate"]["flow_shift"] is None


def test_wan_cli_explicit_steps_wins_over_metadata_grid(monkeypatch, tmp_path):
    # Explicit argv beats metadata (the metadata-defaults convention): a user
    # passing --steps replays the run in count mode without the recorded grid.
    metadata_path = tmp_path / "run.metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "prompt": "a city timelapse",
                "seed": 7,
                "steps": 4,
                "denoising_step_list": [1000, 750, 500, 250],
            }
        )
    )

    observed = _run_fake_wan_cli(
        monkeypatch,
        [
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--config-from-metadata",
            str(metadata_path),
            "--steps",
            "6",
            "--output",
            str(tmp_path / "out.mp4"),
            "--no-progress",
        ],
    )

    assert observed["generate"]["denoising_step_list"] is None
    assert observed["generate"]["num_inference_steps"] == 6


def test_wan_cli_prompt_encoder_flags_reach_model_constructor(monkeypatch, tmp_path):
    from mflux.models.wan.cli import wan_generate

    observed = {}
    image_path = tmp_path / "input.png"
    image_path.write_bytes(b"fake")

    class FakeVideo:
        def save(self, **kwargs):
            observed["save"] = kwargs

    class FakeWan:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_video(self, **kwargs):
            observed["generate"] = kwargs
            return FakeVideo()

    monkeypatch.setattr(wan_generate, "Wan2_2_TI2V", FakeWan)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--width",
            "128",
            "--height",
            "128",
            "--frames",
            "5",
            "--steps",
            "2",
            "--seed",
            "123",
            "--image-path",
            str(image_path),
            "--output",
            str(tmp_path / "out.mp4"),
            "--keep-text-encoder",
            "--no-prompt-cache",
            "--no-progress",
        ],
    )

    wan_generate.main()

    assert observed["init"]["keep_text_encoder_resident"] is True
    assert observed["init"]["prompt_embed_disk_cache"] is False


def test_wan_cli_no_validate_health_skips_recheck_and_marks_save_event(monkeypatch, tmp_path, capsys):
    from mflux.models.wan.cli import wan_generate

    observed = {}
    image_path = tmp_path / "input.png"
    image_path.write_bytes(b"fake")

    class FakeVideo:
        task = "image-to-video"
        fps = 8
        width = 128
        height = 128
        num_frames = 5

        def save(self, **kwargs):
            observed["save"] = kwargs
            return tmp_path / "out_1.mp4"

    class FakeWan:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_video(self, **kwargs):
            observed["generate"] = kwargs
            return FakeVideo()

    monkeypatch.setattr(wan_generate, "Wan2_2_TI2V", FakeWan)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--width",
            "128",
            "--height",
            "128",
            "--frames",
            "5",
            "--fps",
            "8",
            "--steps",
            "2",
            "--seed",
            "123",
            "--image-path",
            str(image_path),
            "--output",
            str(tmp_path / "out.mp4"),
            "--json-events",
            "--no-validate-health",
            "--no-progress",
        ],
    )

    wan_generate.main()

    assert observed["save"]["validate_health"] is False

    captured = capsys.readouterr()
    save_events = [
        json.loads(line)
        for line in captured.out.splitlines()
        if line.strip().startswith("{") and '"phase": "save"' in line
    ]
    assert len(save_events) == 1
    save_event = save_events[0]
    # The skip is visible to subscribers, and the save event carries the
    # output facts hosts previously had to re-decode the file for.
    assert save_event["health_check"] == "skipped"
    assert save_event["fps"] == 8
    assert save_event["width"] == 128
    assert save_event["height"] == 128
    assert save_event["total_frames"] == 5


def test_wan_cli_rejects_video_to_video_without_explicit_model_support(monkeypatch, tmp_path, capsys):
    from mflux.models.wan.cli import wan_generate

    input_path = tmp_path / "input.mp4"
    input_path.write_bytes(b"mp4")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            "--video-path",
            str(input_path),
            "--prompt",
            "change the hair color to dark brown",
            "--output",
            str(tmp_path / "out.mp4"),
        ],
    )

    with pytest.raises(SystemExit):
        wan_generate.main()

    assert "does not support video-to-video input" in capsys.readouterr().err


def test_wan_cli_generates_a14b_video_to_video(monkeypatch, tmp_path):
    from mflux.models.wan.cli import wan_generate

    observed = {}
    input_path = tmp_path / "input.mp4"
    input_path.write_bytes(b"mp4")

    class FakeVideo:
        def save(self, **kwargs):
            observed["save"] = kwargs

    class FakeWan:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_video(self, **kwargs):
            observed["generate"] = kwargs
            return FakeVideo()

    monkeypatch.setattr(wan_generate, "Wan2_2_TI2V", FakeWan)
    monkeypatch.setattr(wan_generate, "_probe_source_video", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--video-path",
            str(input_path),
            "--prompt",
            "change the ship silhouette",
            "--width",
            "128",
            "--height",
            "128",
            "--frames",
            "5",
            "--steps",
            "2",
            "--seed",
            "123",
            "--output",
            str(tmp_path / "out.mp4"),
        ],
    )

    wan_generate.main()

    assert observed["init"]["model_config"] is wan_generate.ModelConfig.wan2_2_t2v_a14b()
    assert observed["generate"]["video_path"] == str(input_path)
    assert observed["generate"]["video_strength"] == 0.8
    assert observed["generate"]["solver"] == "unipc"
    assert observed["save"]["path"] == tmp_path / "out.mp4"
    assert observed["save"]["overwrite"] is True


def test_wan_cli_rejects_all_black_video_mask_before_model_load(monkeypatch, tmp_path, capsys):
    from PIL import Image

    from mflux.models.wan.cli import wan_generate

    observed = {}

    class FakeWan:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

    monkeypatch.setattr(wan_generate, "Wan2_2_TI2V", FakeWan)
    monkeypatch.setattr(wan_generate, "_probe_source_video", lambda **kwargs: None)
    input_path = tmp_path / "input.mp4"
    input_path.write_bytes(b"mp4")
    mask_path = tmp_path / "all_black.png"
    Image.new("L", (64, 64), 0).save(mask_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--video-path",
            str(input_path),
            "--video-mask-path",
            str(mask_path),
            "--prompt",
            "change only the speaker",
            "--output",
            str(tmp_path / "out.mp4"),
        ],
    )

    with pytest.raises(SystemExit):
        wan_generate.main()

    assert "no editable (white) region" in capsys.readouterr().err
    assert "init" not in observed


def test_wan_cli_rejects_video_mask_without_video_path(monkeypatch, tmp_path, capsys):
    from PIL import Image

    from mflux.models.wan.cli import wan_generate

    mask_path = tmp_path / "mask.png"
    Image.new("L", (64, 64), 255).save(mask_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--video-mask-path",
            str(mask_path),
            "--prompt",
            "change only the speaker",
            "--output",
            str(tmp_path / "out.mp4"),
        ],
    )

    with pytest.raises(SystemExit):
        wan_generate.main()

    assert "--video-mask-path requires --video-path" in capsys.readouterr().err


def test_wan_cli_forwards_video_mask_and_replays_it_from_metadata(monkeypatch, tmp_path):
    import json as json_module

    from PIL import Image

    from mflux.models.wan.cli import wan_generate

    observed = {}
    input_path = tmp_path / "input.mp4"
    input_path.write_bytes(b"mp4")
    mask_path = tmp_path / "mask.png"
    Image.new("L", (64, 64), 255).save(mask_path)

    class FakeVideo:
        def save(self, **kwargs):
            observed["save"] = kwargs

    class FakeWan:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_video(self, **kwargs):
            observed["generate"] = kwargs
            return FakeVideo()

    monkeypatch.setattr(wan_generate, "Wan2_2_TI2V", FakeWan)
    monkeypatch.setattr(wan_generate, "_probe_source_video", lambda **kwargs: None)
    metadata_path = tmp_path / "run.metadata.json"
    metadata_path.write_text(
        json_module.dumps(
            {
                "model": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
                "prompt": "change only the speaker",
                "video_path": str(input_path),
                "video_mask_path": str(mask_path),
                "seed": 123,
            }
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--config-from-metadata",
            str(metadata_path),
            "--frames",
            "5",
            "--steps",
            "2",
            "--output",
            str(tmp_path / "out.mp4"),
        ],
    )

    wan_generate.main()

    assert observed["generate"]["video_mask_path"] == str(mask_path)


def test_wan_metadata_defaults_mark_video_mask_as_provided_option(tmp_path):
    from mflux.models.wan.cli import wan_generate

    metadata_path = tmp_path / "run.metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "prompt": "change only the speaker",
                "video_path": "input.mp4",
                "video_mask_path": "mask.png",
            }
        )
    )

    args = wan_generate._parser().parse_args(
        [
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--config-from-metadata",
            str(metadata_path),
        ]
    )

    provided = wan_generate._apply_metadata_defaults(args)

    assert "--video-mask-path" in provided
    assert "--video-strength" not in provided


def test_wan_cli_rejects_unreadable_source_video_before_model_load(monkeypatch, tmp_path, capsys):
    from mflux.models.wan.cli import wan_generate

    observed = {}

    class FakeWan:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

    monkeypatch.setattr(wan_generate, "Wan2_2_TI2V", FakeWan)
    input_path = tmp_path / "corrupt.mp4"
    input_path.write_bytes(b"not a real video")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--video-path",
            str(input_path),
            "--prompt",
            "change the ship silhouette",
            "--output",
            str(tmp_path / "out.mp4"),
        ],
    )

    with pytest.raises(SystemExit):
        wan_generate.main()

    assert "not a readable video" in capsys.readouterr().err
    assert "init" not in observed


def test_wan_cli_rejects_short_source_video_before_model_load(monkeypatch, tmp_path, capsys):
    from types import SimpleNamespace

    from mflux.models.wan.cli import wan_generate

    observed = {}

    class FakeWan:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

    monkeypatch.setattr(wan_generate, "Wan2_2_TI2V", FakeWan)
    monkeypatch.setattr(
        "mflux.utils.video_util.VideoUtil.inspect_video",
        staticmethod(lambda path: SimpleNamespace(source_frame_count=5, source_duration_seconds=0.31, fps=16.0)),
    )
    input_path = tmp_path / "short.mp4"
    input_path.write_bytes(b"mp4")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--video-path",
            str(input_path),
            "--frames",
            "17",
            "--prompt",
            "change the ship silhouette",
            "--output",
            str(tmp_path / "out.mp4"),
        ],
    )

    with pytest.raises(SystemExit):
        wan_generate.main()

    assert "needs 1.06s of source video" in capsys.readouterr().err
    assert "init" not in observed


def test_wan_cli_rejects_euler_for_video_to_video(monkeypatch, tmp_path, capsys):
    from mflux.models.wan.cli import wan_generate

    input_path = tmp_path / "input.mp4"
    input_path.write_bytes(b"mp4")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--video-path",
            str(input_path),
            "--solver",
            "euler",
            "--prompt",
            "change the ship silhouette",
            "--output",
            str(tmp_path / "out.mp4"),
        ],
    )

    with pytest.raises(SystemExit):
        wan_generate.main()

    assert "requires --solver unipc" in capsys.readouterr().err


def test_wan_cli_can_disable_progress(monkeypatch):
    from mflux.models.wan.cli import wan_generate

    observed = {}

    class FakeVideo:
        def save(self, **kwargs):
            observed["save"] = kwargs

    class FakeWan:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_video(self, **kwargs):
            observed["generate"] = kwargs
            return FakeVideo()

    monkeypatch.setattr(wan_generate, "Wan2_2_TI2V", FakeWan)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--seed",
            "123",
            "--no-progress",
        ],
    )

    wan_generate.main()

    assert observed["generate"]["progress_callback"] is None


def test_wan_cli_rejects_disabled_tensor_health_checks(monkeypatch):
    from mflux.models.wan.cli import wan_generate

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--seed",
            "123",
            "--tensor-health-check-interval",
            "0",
        ],
    )

    with pytest.raises(SystemExit):
        wan_generate.main()


def test_wan_cli_writes_failure_manifest(monkeypatch, tmp_path):
    from mflux.models.wan.cli import wan_generate

    output_path = tmp_path / "failed.mp4"

    class FakeWan:
        def __init__(self, **kwargs):
            pass

        def generate_video(self, **kwargs):
            raise ValueError("synthetic tensor failure")

    monkeypatch.setattr(wan_generate, "Wan2_2_TI2V", FakeWan)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--seed",
            "123",
            "--output",
            str(output_path),
            "--failure-diagnostics",
            "--no-progress",
        ],
    )

    with pytest.raises(SystemExit):
        wan_generate.main()

    manifest = json.loads(output_path.with_suffix(".failure.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["error_type"] == "ValueError"
    assert manifest["error"] == "synthetic tensor failure"
    assert manifest["run"]["prompt"] == "a city timelapse"
    assert manifest["run"]["seed"] == 123
    assert manifest["run"]["output"] == str(output_path)
    assert manifest["run"]["failure_diagnostics"] is True
    assert "runtime_diagnostics" in manifest
    assert "mlx_peak_memory_bytes" in manifest["runtime_diagnostics"]


def test_wan_cli_json_events_emit_failed_with_diagnostics_path(monkeypatch, tmp_path, capsys):
    from mflux.models.wan.cli import wan_generate

    output_path = tmp_path / "failed.mp4"

    class FakeWan:
        def __init__(self, **kwargs):
            pass

        def generate_video(self, **kwargs):
            raise ValueError("synthetic tensor failure")

    monkeypatch.setattr(wan_generate, "Wan2_2_TI2V", FakeWan)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen",
            "generate",
            "--model",
            "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--seed",
            "123",
            "--output",
            str(output_path),
            "--failure-diagnostics",
            "--json-events",
            "--no-progress",
        ],
    )

    with pytest.raises(SystemExit):
        mlx_gen.main()

    stdout_lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines() if line.strip()]
    assert stdout_lines[-1]["phase"] == "failed"
    assert stdout_lines[-1]["task"] == "text-to-video"
    assert stdout_lines[-1]["diagnostics_path"] == str(output_path.with_suffix(".failure.json"))


def test_routed_generate_json_events_emit_structured_remediation_for_download_required(monkeypatch, tmp_path, capsys):
    from mflux.models.z_image.cli import z_image_turbo_generate

    output_path = tmp_path / "missing.png"

    class MissingZImageTurbo:
        def __init__(self, **kwargs):
            raise DownloadRequiredError("Tongyi-MAI/Z-Image-Turbo")

    monkeypatch.setattr(z_image_turbo_generate, "ZImage", MissingZImageTurbo)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen",
            "generate",
            "--model",
            "z-image-turbo",
            "--prompt",
            "test",
            "--json-events",
            "--output",
            str(output_path),
        ],
    )

    with pytest.raises(SystemExit) as exc:
        mlx_gen.main()

    assert exc.value.code == 1
    captured = capsys.readouterr()
    events = [json.loads(line) for line in captured.out.strip().splitlines() if line.strip()]
    assert events[-1]["phase"] == "failed"
    assert events[-1]["command"] == "mlxgen generate"
    assert events[-1]["model"] == "z-image-turbo"
    assert events[-1]["output_path"] == str(output_path)
    assert events[-1]["error_type"] == "DownloadRequiredError"
    assert events[-1]["remediation"]["kind"] == "download-required"
    assert events[-1]["remediation"]["repo_id"] == "Tongyi-MAI/Z-Image-Turbo"
    assert events[-1]["remediation"]["download_command"] == "mlxgen download --model Tongyi-MAI/Z-Image-Turbo"
    assert "prepare_command" in events[-1]["remediation"]
    assert "MLX-Gen will not download model files during generation" in captured.err


def test_routed_generate_json_events_emit_failed_for_backend_parser_errors(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen",
            "generate",
            "--model",
            "qwen-image",
            "--prompt",
            "test",
            "--failure-diagnostics",
            "--json-events",
        ],
    )

    with pytest.raises(SystemExit) as exc:
        mlx_gen.main()

    assert exc.value.code == 2
    captured = capsys.readouterr()
    events = [json.loads(line) for line in captured.out.strip().splitlines() if line.strip()]
    assert events[-1]["phase"] == "failed"
    assert events[-1]["command"] == "mlxgen generate"
    assert events[-1]["model"] == "qwen-image"
    assert events[-1]["error_type"] == "CliArgumentError"
    assert events[-1]["remediation"]["kind"] == "cli-usage"
    assert "usage: mflux-generate-qwen" in events[-1]["remediation"]["usage"]
    assert "unrecognized arguments: --failure-diagnostics" in events[-1]["error"]
    assert "usage: mflux-generate-qwen" in captured.err


def test_routes_wan_failure_diagnostics_to_backend():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--failure-diagnostics",
        ]
    )

    assert invocation.target_name == "mlxgen-generate-wan"
    assert "--failure-diagnostics" in invocation.argv


def test_qwen_cli_rejects_failure_diagnostics_flag(monkeypatch):
    from mflux.models.qwen.cli import qwen_image_generate

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-qwen",
            "--model",
            "qwen-image",
            "--prompt",
            "test",
            "--failure-diagnostics",
        ],
    )

    with pytest.raises(SystemExit) as exc:
        qwen_image_generate.main()

    assert exc.value.code == 2


def test_wan_cli_low_ram_releases_denoisers_before_decode_and_sets_cache_limit(monkeypatch):
    from mflux.models.wan.cli import wan_generate

    observed = {"cache_limit": None, "cache_cleared": False, "peak_reset": False}

    class FakeVideo:
        def save(self, **kwargs):
            observed["save"] = kwargs

    class FakeWan:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_video(self, **kwargs):
            observed["generate"] = kwargs
            return FakeVideo()

    monkeypatch.setattr(wan_generate, "Wan2_2_TI2V", FakeWan)
    monkeypatch.setattr(wan_generate.mx, "set_cache_limit", lambda value: observed.update(cache_limit=value))
    monkeypatch.setattr(wan_generate.mx, "clear_cache", lambda: observed.update(cache_cleared=True))
    monkeypatch.setattr(wan_generate.mx, "reset_peak_memory", lambda: observed.update(peak_reset=True))
    monkeypatch.setattr(wan_generate, "_probe_source_video", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--seed",
            "123",
            "--image-path",
            "input.png",
            "--low-ram",
            "--mlx-cache-limit-gb",
            "2.5",
            "--no-progress",
        ],
    )
    monkeypatch.setattr(wan_generate.Path, "exists", lambda self: True)

    wan_generate.main()

    assert observed["cache_limit"] == int(2.5 * (1000**3))
    assert observed["cache_cleared"] is True
    assert observed["peak_reset"] is True
    # Mid-run release is model-owned (0089 e4): --low-ram no longer implies it.
    # Single-seed dual-expert CLI runs forward True (pre-0089 rule restored
    # by the cycle-2 review: the process exits after one item, so releasing
    # costs nothing regardless of checkpoint quantization).
    assert observed["generate"]["release_inactive_denoiser"] is True
    assert observed["generate"]["release_denoisers_before_decode"] is True
    assert observed["generate"]["clear_cache_each_step"] is True
    assert observed["generate"]["clear_cache_each_transformer_block"] is True


def test_bernini_cli_low_ram_uses_step_cache_without_block_flush(monkeypatch):
    from mflux.models.wan.cli import wan_generate

    observed = {"cache_limit": None, "cache_cleared": False, "peak_reset": False}

    class FakeVideo:
        def save(self, **kwargs):
            observed["save"] = kwargs

    class FakeBernini:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_video(self, **kwargs):
            observed["generate"] = kwargs
            return FakeVideo()

    monkeypatch.setattr(wan_generate, "BerniniRenderer", FakeBernini)
    monkeypatch.setattr(
        wan_generate,
        "_resolve_model",
        lambda _model: (wan_generate.ModelConfig.bernini_r_1_3b(), Path("/tmp/bernini-r-1.3b")),
    )
    monkeypatch.setattr(wan_generate.mx, "set_cache_limit", lambda value: observed.update(cache_limit=value))
    monkeypatch.setattr(wan_generate.mx, "clear_cache", lambda: observed.update(cache_cleared=True))
    monkeypatch.setattr(wan_generate.mx, "reset_peak_memory", lambda: observed.update(peak_reset=True))
    monkeypatch.setattr(wan_generate, "_probe_source_video", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "bernini-r-1.3b",
            "--prompt",
            "make the person crouch down beside the dog",
            "--seed",
            "123",
            "--video-path",
            "input.mp4",
            "--low-ram",
            "--no-progress",
        ],
    )
    monkeypatch.setattr(wan_generate.Path, "exists", lambda self: True)

    wan_generate.main()

    assert observed["cache_cleared"] is True
    assert observed["peak_reset"] is True
    assert observed["generate"]["release_denoisers_before_decode"] is True
    assert observed["generate"]["clear_cache_each_step"] is True
    assert observed["generate"]["clear_cache_each_transformer_block"] is False


def test_wan_cli_cache_limit_without_low_ram_sets_allocator_only(monkeypatch):
    from mflux.models.wan.cli import wan_generate

    observed = {"cache_limit": None, "cache_cleared": False, "peak_reset": False}

    class FakeVideo:
        def save(self, **kwargs):
            observed["save"] = kwargs

    class FakeWan:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_video(self, **kwargs):
            observed["generate"] = kwargs
            return FakeVideo()

    monkeypatch.setattr(wan_generate, "Wan2_2_TI2V", FakeWan)
    monkeypatch.setattr(wan_generate.mx, "set_cache_limit", lambda value: observed.update(cache_limit=value))
    monkeypatch.setattr(wan_generate.mx, "clear_cache", lambda: observed.update(cache_cleared=True))
    monkeypatch.setattr(wan_generate.mx, "reset_peak_memory", lambda: observed.update(peak_reset=True))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--seed",
            "123",
            "--mlx-cache-limit-gb",
            "2.5",
            "--no-progress",
        ],
    )

    wan_generate.main()

    assert observed["cache_limit"] == int(2.5 * (1000**3))
    assert observed["cache_cleared"] is True
    assert observed["peak_reset"] is True
    # None = model-owned auto release default (0089 e4).
    # Single-seed dual-expert CLI runs forward True (pre-0089 rule restored
    # by the cycle-2 review: the process exits after one item, so releasing
    # costs nothing regardless of checkpoint quantization).
    assert observed["generate"]["release_inactive_denoiser"] is True
    assert observed["generate"]["release_denoisers_before_decode"] is False
    assert observed["generate"]["clear_cache_each_step"] is False
    assert observed["generate"]["clear_cache_each_transformer_block"] is False


def test_wan_cli_compile_transformer_flag_reaches_generate_video(monkeypatch):
    from mflux.models.wan.cli import wan_generate

    observed = {}

    class FakeVideo:
        def save(self, **kwargs):
            observed["save"] = kwargs

    class FakeWan:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_video(self, **kwargs):
            observed["generate"] = kwargs
            return FakeVideo()

    monkeypatch.setattr(wan_generate, "Wan2_2_TI2V", FakeWan)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--seed",
            "123",
            "--compile-transformer",
            "--no-progress",
        ],
    )

    wan_generate.main()

    # Opt-in only (0090 d12): the flag must reach generate_video verbatim.
    assert observed["generate"]["compile_transformer"] is True


def test_wan_cli_low_ram_defaults_cache_limit(monkeypatch):
    from mflux.models.wan.cli import wan_generate

    observed = {}

    class FakeVideo:
        def save(self, **kwargs):
            observed["save"] = kwargs

    class FakeWan:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_video(self, **kwargs):
            observed["generate"] = kwargs
            return FakeVideo()

    monkeypatch.setattr(wan_generate, "Wan2_2_TI2V", FakeWan)
    monkeypatch.setattr(wan_generate.mx, "set_cache_limit", lambda value: observed.update(cache_limit=value))
    monkeypatch.setattr(wan_generate.mx, "clear_cache", lambda: None)
    monkeypatch.setattr(wan_generate.mx, "reset_peak_memory", lambda: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--seed",
            "123",
            "--image-path",
            "input.png",
            "--low-ram",
            "--no-progress",
        ],
    )
    monkeypatch.setattr(wan_generate.Path, "exists", lambda self: True)

    wan_generate.main()

    assert observed["cache_limit"] == 1000**3


def test_wan_cli_multiple_seeds_forward_model_owned_release_default(monkeypatch):
    # Multi-seed batches no longer pin both A14B experts from the CLI (0089 e4):
    # each item forwards None, and the model releases/reloads the high expert
    # per item when the checkpoint is disk-prequantized.
    from mflux.models.wan.cli import wan_generate

    observed = {"generate": []}

    class FakeVideo:
        def save(self, **kwargs):
            observed["save"] = kwargs

    class FakeWan:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_video(self, **kwargs):
            observed["generate"].append(kwargs)
            return FakeVideo()

    monkeypatch.setattr(wan_generate, "Wan2_2_TI2V", FakeWan)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--seed",
            "123",
            "456",
            "--image-path",
            "input.png",
            "--no-progress",
        ],
    )
    monkeypatch.setattr(wan_generate.Path, "exists", lambda self: True)

    wan_generate.main()

    assert len(observed["generate"]) == 2
    assert all(call["release_inactive_denoiser"] is None for call in observed["generate"])
    assert all(call["release_denoisers_before_decode"] is False for call in observed["generate"])
    assert all(call["clear_cache_each_transformer_block"] is False for call in observed["generate"])


def test_wan_cli_release_inactive_denoiser_flags_forward_explicit_intent(monkeypatch):
    from mflux.models.wan.cli import wan_generate

    def run_with(extra_flag: str | None):
        observed = {}

        class FakeVideo:
            def save(self, **kwargs):
                observed["save"] = kwargs

        class FakeWan:
            def __init__(self, **kwargs):
                observed["init"] = kwargs

            def generate_video(self, **kwargs):
                observed["generate"] = kwargs
                return FakeVideo()

        monkeypatch.setattr(wan_generate, "Wan2_2_TI2V", FakeWan)
        argv = [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--seed",
            "123",
            "--no-progress",
        ]
        if extra_flag is not None:
            argv.append(extra_flag)
        monkeypatch.setattr(sys, "argv", argv)
        wan_generate.main()
        return observed["generate"]["release_inactive_denoiser"]

    # Default on a SINGLE-seed dual-expert run is the restored pre-0089 CLI
    # rule (True — release costs nothing when the process exits after one
    # item); explicit flags always win.
    assert run_with(None) is True
    assert run_with("--release-inactive-denoiser") is True
    assert run_with("--no-release-inactive-denoiser") is False


def test_wan_cli_progress_advances_by_denoise_steps(monkeypatch):
    from mflux.callbacks import ProgressEvent
    from mflux.models.wan.cli import wan_generate

    bars = []

    class FakeTqdm:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.updates = []
            self.postfixes = []
            self.closed = False
            bars.append(self)

        def update(self, delta):
            self.updates.append(delta)

        def set_postfix_str(self, text):
            self.postfixes.append(text)

        def close(self):
            self.closed = True

        @staticmethod
        def set_lock(lock):
            pass

    monkeypatch.setattr(wan_generate, "tqdm", FakeTqdm)
    wan_generate._WanCliProgress._lock_configured = False
    try:
        progress = wan_generate._WanCliProgress(enabled=True)
        progress(ProgressEvent(phase="start", frame=0, total_frames=81, step=0, total_steps=20))
        progress(ProgressEvent(phase="denoise", frame=24, total_frames=81, step=6, total_steps=20))
        progress(ProgressEvent(phase="denoise", frame=28, total_frames=81, step=7, total_steps=20))
        progress(ProgressEvent(phase="generated", frame=81, total_frames=81, step=20, total_steps=20))
        assert bars[0].closed is False
        progress(ProgressEvent(phase="save", frame=81, total_frames=81, step=20, total_steps=20))
        assert bars[0].closed is False
        progress(ProgressEvent(phase="complete", frame=81, total_frames=81, step=20, total_steps=20))
    finally:
        wan_generate._WanCliProgress._lock_configured = False

    assert bars[0].kwargs == {"total": 20, "desc": "Denoising video", "unit": "step"}
    assert bars[0].updates == [6, 1, 13]
    assert bars[0].postfixes[-1] == "complete; 81 frames"
    assert bars[0].closed is True


def test_wan_progress_uses_thread_only_tqdm_lock(monkeypatch):
    from mflux.models.wan.cli import wan_generate

    locks = []
    monkeypatch.setattr(wan_generate.tqdm, "set_lock", locks.append)
    wan_generate._WanCliProgress._lock_configured = False
    try:
        wan_generate._WanCliProgress(enabled=True)
    finally:
        wan_generate._WanCliProgress._lock_configured = False

    assert len(locks) == 1
    assert hasattr(locks[0], "acquire")
    assert hasattr(locks[0], "release")


def test_wan_cli_applies_a14b_defaults(monkeypatch):
    from mflux.models.wan.cli import wan_generate

    observed = {}

    class FakeVideo:
        def save(self, **kwargs):
            observed["save"] = kwargs

    class FakeWan:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_video(self, **kwargs):
            observed["generate"] = kwargs
            return FakeVideo()

    monkeypatch.setattr(wan_generate, "Wan2_2_TI2V", FakeWan)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--prompt",
            "a cinematic wave",
            "--seed",
            "123",
            "--no-progress",
        ],
    )

    wan_generate.main()

    assert observed["init"]["model_config"] is wan_generate.ModelConfig.wan2_2_t2v_a14b()
    assert observed["init"]["model_path"] is None
    assert observed["generate"]["width"] == 1280
    assert observed["generate"]["height"] == 720
    assert observed["generate"]["num_frames"] == 81
    assert observed["generate"]["fps"] == 16
    assert observed["generate"]["num_inference_steps"] == 40
    assert observed["generate"]["guidance"] == 4.0
    assert observed["generate"]["guidance_2"] == 3.0
    assert "低质量" in observed["generate"]["negative_prompt"]


def test_wan_cli_applies_ti2v_5b_defaults(monkeypatch):
    from mflux.models.wan.cli import wan_generate

    observed = {}

    class FakeVideo:
        def save(self, **kwargs):
            observed["save"] = kwargs

    class FakeWan:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_video(self, **kwargs):
            observed["generate"] = kwargs
            return FakeVideo()

    monkeypatch.setattr(wan_generate, "Wan2_2_TI2V", FakeWan)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--seed",
            "123",
            "--no-progress",
        ],
    )

    wan_generate.main()

    assert observed["init"]["model_config"] is wan_generate.ModelConfig.wan2_2_ti2v_5b()
    assert observed["generate"]["width"] == 1280
    assert observed["generate"]["height"] == 704
    # 81 is the family-wide default shot length (A14B trains at 81 frames and
    # ping-pongs beyond it); TI2V-5B's native 121 stays reachable via --frames.
    assert observed["generate"]["num_frames"] == 81
    assert observed["generate"]["fps"] == 24
    assert observed["generate"]["num_inference_steps"] == 50
    assert observed["generate"]["guidance"] == 5.0
    assert observed["generate"]["guidance_2"] is None
    assert "低质量" in observed["generate"]["negative_prompt"]


def test_wan_cli_forwards_lora_args_to_model_init(monkeypatch):
    from mflux.models.wan.cli import wan_generate

    observed = {}

    class FakeVideo:
        def save(self, **kwargs):
            observed["save"] = kwargs

    class FakeWan:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_video(self, **kwargs):
            observed["generate"] = kwargs
            return FakeVideo()

    monkeypatch.setattr(wan_generate, "Wan2_2_TI2V", FakeWan)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--prompt",
            "a cinematic wave",
            "--seed",
            "123",
            "--lora-paths",
            "high.safetensors",
            "low.safetensors",
            "--lora-scales",
            "1.0",
            "0.8",
            "--lora-target-roles",
            "high_noise_transformer",
            "low_noise_transformer",
            "--no-progress",
        ],
    )

    wan_generate.main()

    assert observed["init"]["lora_paths"] == ["high.safetensors", "low.safetensors"]
    assert observed["init"]["lora_scales"] == [1.0, 0.8]
    assert observed["init"]["lora_target_roles"] == ["high_noise_transformer", "low_noise_transformer"]


def test_router_forwards_wan_lora_target_roles():
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "wan2.2-t2v-a14b",
            "--prompt",
            "a cinematic wave",
            "--lora-paths",
            "high.safetensors",
            "low.safetensors",
            "--lora-target-roles",
            "high_noise_transformer",
            "low_noise_transformer",
        ]
    )

    assert invocation.target_name == "mlxgen-generate-wan"
    assert "--lora-target-roles" in invocation.argv
    assert invocation.argv[-2:] == ["high_noise_transformer", "low_noise_transformer"]


def test_wan_cli_explicit_guidance_keeps_guidance_2_diffusers_default(monkeypatch):
    from mflux.models.wan.cli import wan_generate

    observed = {}

    class FakeVideo:
        def save(self, **kwargs):
            observed["save"] = kwargs

    class FakeWan:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_video(self, **kwargs):
            observed["generate"] = kwargs
            return FakeVideo()

    monkeypatch.setattr(wan_generate, "Wan2_2_TI2V", FakeWan)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--prompt",
            "a cinematic wave",
            "--guidance",
            "4.5",
            "--seed",
            "123",
            "--no-progress",
        ],
    )

    wan_generate.main()

    assert observed["generate"]["guidance"] == 4.5
    assert observed["generate"]["guidance_2"] is None


def test_wan_cli_negative_alias_disables_default_negative_prompt(monkeypatch):
    from mflux.models.wan.cli import wan_generate

    observed = {}

    class FakeVideo:
        def save(self, **kwargs):
            observed["save"] = kwargs

    class FakeWan:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_video(self, **kwargs):
            observed["generate"] = kwargs
            return FakeVideo()

    monkeypatch.setattr(wan_generate, "Wan2_2_TI2V", FakeWan)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen-generate-wan",
            "--model",
            "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--negative",
            "",
            "--seed",
            "123",
            "--no-progress",
        ],
    )

    wan_generate.main()

    assert observed["generate"]["negative_prompt"] == ""


def test_wan_cli_rejects_unrecognized_remote_wan_repo():
    from mflux.models.wan.cli import wan_generate

    with pytest.raises(wan_generate.ModelConfigError, match="Cannot infer a supported Wan model config"):
        wan_generate._resolve_model("Wan-AI/Wan2.2-Unknown-14B-Diffusers")


def test_wan_cli_rejects_generic_local_wan_inference():
    from mflux.models.wan.cli import wan_generate

    with pytest.raises(wan_generate.ModelConfigError, match="Cannot infer a supported Wan model config"):
        wan_generate._resolve_model("models/my-wan-video-folder")


def test_wan_cli_accepts_specific_local_wan_alias():
    from mflux.models.wan.cli import wan_generate

    model_config, model_path = wan_generate._resolve_model("models/wan2.2-ti2v-5b-8bit")

    assert model_config.base_model == "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    assert model_path == "models/wan2.2-ti2v-5b-8bit"


def test_wan_router_target_has_console_scripts():
    pyproject = toml.load(Path(__file__).parents[2] / "pyproject.toml")
    scripts = pyproject["project"]["scripts"]

    assert scripts["mlxgen-generate-wan"] == "mflux.models.wan.cli.wan_generate:main"
    assert scripts["mflux-generate-wan"] == "mflux.models.wan.cli.wan_generate:main"


def test_main_without_args_prints_top_level_help(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["mlxgen"])

    mlx_gen.main()

    output = capsys.readouterr().out
    assert "usage: mlxgen" in output
    assert "mlxgen generate" in output
    assert "mlxgen upscale" in output
    assert "mlxgen capabilities" in output
    assert "mlxgen download" in output
    assert "mlxgen prepare" in output


def test_main_restores_sys_argv(monkeypatch):
    observed = []
    original_argv = ["mlx-gen", "--model", "qwen-image", "--prompt", "x"]
    routed_argv = ["mflux-generate-qwen", "--model", "qwen-image", "--prompt", "x"]

    def fake_main():
        observed.append(sys.argv[:])

    monkeypatch.setattr(
        mlx_gen,
        "_resolve_invocation",
        lambda argv: RouterInvocation("mflux-generate-qwen", fake_main, routed_argv),
    )

    monkeypatch.setattr(sys, "argv", original_argv[:])
    mlx_gen.main()

    assert observed == [routed_argv]
    assert sys.argv == original_argv


def test_main_prints_download_hint_without_traceback(monkeypatch, capsys):
    def fake_main():
        raise FileNotFoundError("MLX-Gen will not download model files during generation.")

    monkeypatch.setattr(
        mlx_gen,
        "_resolve_invocation",
        lambda argv: RouterInvocation("mflux-generate-qwen", fake_main, ["mflux-generate-qwen"]),
    )
    monkeypatch.setattr(sys, "argv", ["mlxgen", "generate", "--model", "Qwen/Qwen-Image"])

    with pytest.raises(SystemExit) as exc_info:
        mlx_gen.main()

    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert "MLX-Gen will not download model files during generation" in captured.err
    assert "Traceback" not in captured.err


def test_download_command_enables_downloads_temporarily(monkeypatch, capsys):
    calls = []

    def fake_snapshot_download(*, repo_id, allow_patterns):
        calls.append((repo_id, allow_patterns, downloads_enabled()))
        return "/tmp/hf-cache/snapshot"

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)

    mlx_gen._download_model(["--model", "Qwen/Qwen-Image"])

    assert calls
    assert calls[0][0] == "Qwen/Qwen-Image"
    assert calls[0][1] is not None
    assert calls[0][2] is True
    assert downloads_enabled() is False
    assert "mlxgen generate --model" in capsys.readouterr().out


def test_download_command_uses_ernie_source_patterns(monkeypatch):
    calls = []

    def fake_snapshot_download(*, repo_id, allow_patterns):
        calls.append((repo_id, allow_patterns, downloads_enabled()))
        return "/tmp/hf-cache/ernie"

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)

    mlx_gen._download_model(["--model", "baidu/ERNIE-Image-Turbo"])

    assert calls[0][0] == "baidu/ERNIE-Image-Turbo"
    assert calls[0][2] is True
    assert {
        "README.md",
        "tokenizer/*",
        "text_encoder/*.safetensors",
        "transformer/*.safetensors",
        "vae/*.safetensors",
    }.issubset(set(calls[0][1]))
    assert "pe/*.safetensors" not in calls[0][1]


def test_download_command_uses_a14b_wan_patterns(monkeypatch):
    calls = []

    def fake_snapshot_download(*, repo_id, allow_patterns):
        calls.append((repo_id, allow_patterns, downloads_enabled()))
        return "/tmp/hf-cache/wan-a14b"

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)

    mlx_gen._download_model(["--model", "Wan-AI/Wan2.2-T2V-A14B-Diffusers"])

    assert calls[0][0] == "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
    assert calls[0][2] is True
    assert "transformer_2/*.safetensors" in calls[0][1]
    assert "transformer_2/*.json" in calls[0][1]


def test_download_command_for_a_minimax_h3_package_fetches_the_license_and_names_the_package(monkeypatch, capsys):
    calls = []

    def fake_snapshot_download(*, repo_id, allow_patterns):
        calls.append((repo_id, allow_patterns))
        return "/tmp/hf-cache/minimax-h3"

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(
        "mflux.models.common.resolution.lora_resolution.LoraResolution.resolve",
        staticmethod(lambda path: f"/tmp/loras/{path.rsplit('/', 1)[-1]}"),
    )

    mlx_gen._download_model(["--model", "AbstractFramework/minimax-h3-4bit", "--base-model", "minimax-h3-turbo-544p"])

    assert calls[0][0] == "AbstractFramework/minimax-h3-4bit"
    assert {
        "LICENSE",
        "NOTICE",
        "tokenizer/*",
        "text_encoder/*.safetensors",
        "transformer/*.safetensors",
        "audio_vae/*.safetensors",
    }.issubset(set(calls[0][1]))
    out = capsys.readouterr().out
    assert "minimax_h3_fl2v_turbo_8step_v1.0_bf16.safetensors" in out
    # The package is addressed by its own repo id; the schedule alias alone would load the 196 GB source.
    assert "mlxgen generate --model AbstractFramework/minimax-h3-4bit --base-model minimax-h3-turbo-544p " in out

    mlx_gen._download_model(["--model", "minimax-h3-turbo-544p"])

    assert calls[1][0] == "MiniMaxAI/MiniMax-H3"
    assert "mlxgen generate --model minimax-h3-turbo-544p --prompt" in capsys.readouterr().out


@pytest.mark.parametrize(
    "repo_id",
    ["prism-ml/bonsai-image-binary-4B-mlx-1bit", "prism-ml/bonsai-image-ternary-4B-mlx-2bit"],
)
def test_download_command_for_bonsai_fetches_the_license_and_card_with_the_weights(repo_id, monkeypatch):
    calls = []

    def fake_snapshot_download(*, repo_id, allow_patterns):
        calls.append((repo_id, allow_patterns))
        return "/tmp/hf-cache/bonsai"

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)

    mlx_gen._download_model(["--model", repo_id])

    assert calls[0][0] == repo_id
    assert {
        "LICENSE",
        "NOTICE.md",
        "README.md",
        "manifest.json",
        "tokenizer/**",
        "text_encoder-mlx-4bit/*.safetensors",
        "transformer-packed-mflux/*.safetensors",
        "vae/*.safetensors",
    }.issubset(set(calls[0][1]))


def test_download_required_for_a_published_package_does_not_suggest_preparing_it():
    from mflux.models.common.download_policy import DownloadRequiredError

    package = DownloadRequiredError("AbstractFramework/minimax-h3-8bit")
    assert package.download_command == "mlxgen download --model AbstractFramework/minimax-h3-8bit"
    assert package.prepare_command is None and "mlxgen prepare" not in str(package)
    assert "with the same --base-model" in str(package)

    source = DownloadRequiredError("MiniMaxAI/MiniMax-H3")
    assert source.prepare_command is not None and "mlxgen prepare --model MiniMaxAI/MiniMax-H3" in str(source)


def test_bernini_bf16_package_alias_routes_like_the_source_alias():
    for model in ("bernini-r-1.3b-bf16", "bernini-r-1.3b"):
        invocation = mlx_gen._resolve_invocation(
            ["--model", model, "--reference-image", "reference.png", "--prompt", "x", "--output", "out.mp4"]
        )
        assert invocation.target_name == "mlxgen-generate-wan"


def test_download_command_uses_pinned_factored_bernini_sources(monkeypatch):
    calls = []

    def fake_snapshot_download(*, repo_id, allow_patterns, revision=None):
        calls.append((repo_id, allow_patterns, revision, downloads_enabled()))
        return f"/tmp/hf-cache/{repo_id.split('/')[-1]}"

    # A cold cache on a disk with room for it: neither this Mac's cache nor its free space decides the route.
    # The refusal on a disk that is too small is test_download_command_rejects_cold_bernini_install_without_headroom.
    disk_usage = type("DiskUsage", (), {"free": 1024 * 1024**3})()
    monkeypatch.setattr(
        "mflux.models.common.resolution.path_resolution.PathResolution._find_complete_cached_snapshot",
        staticmethod(lambda *args, **kwargs: None),
    )
    monkeypatch.setattr(mlx_gen.shutil, "disk_usage", lambda path: disk_usage)
    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)

    mlx_gen._download_model(["--model", "bernini-r-1.3b"])

    assert [call[0] for call in calls] == ["ByteDance/Bernini-R-1.3B-Diffusers"]
    assert calls[0][2] == "ff4c5d4d2d31365c2ffeb30e9753065ee18f58ce"
    assert "text_encoder/*.safetensors" in calls[0][1]
    assert "transformer/*.safetensors" in calls[0][1]
    assert "vae/*.safetensors" in calls[0][1]
    assert all(call[3] is True for call in calls)


def test_download_command_rejects_all_files_for_factored_bernini(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **kwargs: calls.append(kwargs))

    with pytest.raises(SystemExit) as exc:
        mlx_gen._download_model(["--model", "bernini-r-1.3b", "--all-files"])

    assert exc.value.code == 2
    assert calls == []
    error = capsys.readouterr().err
    assert "pinned component subset" in error
    assert "Omit --all-files" in error


def test_download_command_rejects_cold_bernini_install_without_headroom(monkeypatch, capsys):
    disk_usage = type("DiskUsage", (), {"free": 1})()
    monkeypatch.setattr(
        "mflux.models.common.resolution.path_resolution.PathResolution._find_complete_cached_snapshot",
        staticmethod(lambda *args, **kwargs: None),
    )
    monkeypatch.setattr(mlx_gen.shutil, "disk_usage", lambda path: disk_usage)

    with pytest.raises(SystemExit) as exc:
        mlx_gen._download_model(["--model", "bernini-r-1.3b"])

    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "Insufficient free space" in error
    assert "28.94 GiB" in error
    assert "Already complete pinned sources are not counted" in error


def test_download_command_skips_cached_bernini_sources_in_space_preflight(monkeypatch):
    calls = []
    disk_usage = type("DiskUsage", (), {"free": 10 * 1024**3})()

    def fake_find(repo_id, patterns, revision=None):
        if repo_id == "ByteDance/Bernini-R-1.3B-Diffusers":
            return Path("/cached/bernini")
        return None

    def fake_snapshot_download(*, repo_id, allow_patterns, revision=None):
        calls.append(repo_id)
        return f"/tmp/hf-cache/{repo_id.split('/')[-1]}"

    monkeypatch.setattr(
        "mflux.models.common.resolution.path_resolution.PathResolution._find_complete_cached_snapshot",
        staticmethod(fake_find),
    )
    monkeypatch.setattr(mlx_gen.shutil, "disk_usage", lambda path: disk_usage)
    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)

    mlx_gen._download_model(["--model", "bernini-r-1.3b"])

    assert calls == ["ByteDance/Bernini-R-1.3B-Diffusers"]


def test_prepare_command_routes_to_save_with_downloads_enabled(monkeypatch):
    observed = []

    def fake_save_main():
        observed.append((sys.argv[:], downloads_enabled()))

    monkeypatch.setattr("mflux.models.common.cli.save.main", fake_save_main)

    mlx_gen._prepare_model(["--model", "Qwen/Qwen-Image", "--path", "../models/qwen-image-8bit", "-q", "8"])

    assert observed == [
        (
            ["mlxgen prepare", "--model", "Qwen/Qwen-Image", "--path", "../models/qwen-image-8bit", "-q", "8"],
            True,
        )
    ]
    assert downloads_enabled() is False


def test_prepare_ernie_routes_to_save_with_downloads_enabled(monkeypatch, tmp_path):
    observed = []

    def fake_save_main():
        observed.append((sys.argv[:], downloads_enabled()))

    monkeypatch.setattr("mflux.models.common.cli.save.main", fake_save_main)

    mlx_gen._prepare_model(["--model", "baidu/ERNIE-Image-Turbo", "--path", str(tmp_path / "ernie-image-turbo")])

    assert observed == [
        (
            ["mlxgen prepare", "--model", "baidu/ERNIE-Image-Turbo", "--path", str(tmp_path / "ernie-image-turbo")],
            True,
        )
    ]
    assert downloads_enabled() is False


def test_depth_pro_download_command_enables_direct_url_download(monkeypatch, capsys, tmp_path):
    calls = []

    def fake_download_from_url(url, component_name):
        calls.append((url, component_name, downloads_enabled()))
        return tmp_path / component_name / "depth_pro.pt"

    monkeypatch.setattr(
        "mflux.models.common.weights.loading.weight_loader.WeightLoader._download_from_url", fake_download_from_url
    )

    mlx_gen._download_model(["--model", "depth-pro"])

    assert calls == [
        (
            "https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt",
            "depth_pro",
            True,
        )
    ]
    assert downloads_enabled() is False
    assert "Downloaded Depth Pro weights" in capsys.readouterr().out


def test_routed_generate_json_events_are_machine_readable(monkeypatch, tmp_path, capsys):
    import mlx.core as mx
    from PIL import Image

    from mflux.callbacks import ProgressEvent
    from mflux.callbacks.callback_registry import CallbackRegistry
    from mflux.models.qwen.cli import qwen_image_generate
    from mflux.utils.generated_image import GeneratedImage

    output_path = tmp_path / "generated.png"

    class FakeQwen:
        def __init__(self, **kwargs):
            self.callbacks = CallbackRegistry()
            self.model_config = kwargs["model_config"]

        def generate_image(self, **kwargs):
            self.callbacks.emit_progress(ProgressEvent(task="text-to-image", phase="start", step=0, total_steps=4))
            self.callbacks.emit_progress(ProgressEvent(task="text-to-image", phase="denoise", step=2, total_steps=4))
            self.callbacks.emit_progress(ProgressEvent(task="text-to-image", phase="complete", step=4, total_steps=4))
            return GeneratedImage(
                image=Image.new("RGB", (16, 16), "white"),
                model_config=self.model_config,
                seed=kwargs["seed"],
                prompt=kwargs["prompt"],
                steps=4,
                guidance=kwargs["guidance"],
                precision=mx.bfloat16,
                quantization=8,
                generation_time=0.1,
                height=16,
                width=16,
            )

    monkeypatch.setattr(qwen_image_generate, "QwenImage", FakeQwen)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen",
            "generate",
            "--model",
            "qwen-image",
            "--prompt",
            "test prompt",
            "--width",
            "16",
            "--height",
            "16",
            "--steps",
            "4",
            "--guidance",
            "1",
            "--seed",
            "123",
            "--json-events",
            "--output",
            str(output_path),
        ],
    )

    mlx_gen.main()

    events = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines() if line.strip()]
    assert [event["phase"] for event in events] == ["start", "denoise", "generated", "save", "complete"]
    assert events[-1]["output_path"] == str(output_path)
    assert output_path.exists()


def test_routed_generate_multi_seed_outputs_are_unique_for_images(monkeypatch, tmp_path):
    import mlx.core as mx

    from mflux.models.qwen.cli import qwen_image_generate
    from mflux.utils.generated_image import GeneratedImage

    class FakeQwen:
        def __init__(self, **kwargs):
            self.model_config = kwargs["model_config"]

        def generate_image(self, **kwargs):
            return GeneratedImage(
                image=Image.new("RGB", (16, 16), "white"),
                model_config=self.model_config,
                seed=kwargs["seed"],
                prompt=kwargs["prompt"],
                steps=4,
                guidance=kwargs["guidance"],
                precision=mx.bfloat16,
                quantization=8,
                generation_time=0.1,
                height=16,
                width=16,
            )

    monkeypatch.setattr(qwen_image_generate, "QwenImage", FakeQwen)
    monkeypatch.setattr(qwen_image_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen",
            "generate",
            "--model",
            "qwen-image",
            "--prompt",
            "test prompt",
            "--width",
            "16",
            "--height",
            "16",
            "--steps",
            "4",
            "--guidance",
            "1",
            "--seed",
            "123",
            "456",
            "--output",
            str(tmp_path / "image.png"),
        ],
    )

    mlx_gen.main()

    assert (tmp_path / "image_seed_123.png").exists()
    assert (tmp_path / "image_seed_456.png").exists()


def test_routed_upscale_json_events_are_machine_readable(monkeypatch, tmp_path, capsys):
    import mlx.core as mx
    from PIL import Image

    from mflux.callbacks import ProgressEvent
    from mflux.callbacks.callback_registry import CallbackRegistry
    from mflux.models.common.config import ModelConfig
    from mflux.models.seedvr2.cli import seedvr2_upscale
    from mflux.utils.generated_image import GeneratedImage

    source_path = tmp_path / "source.png"
    output_path = tmp_path / "upscaled.png"
    Image.new("RGB", (8, 8), "white").save(source_path)

    class FakeSeedVR2:
        def __init__(self):
            self.callbacks = CallbackRegistry()
            self.model_config = ModelConfig.seedvr2_3b()
            self.tiling_config = None

        def generate_image(self, **kwargs):
            self.callbacks.emit_progress(ProgressEvent(task="image-to-image", phase="start", step=0, total_steps=1))
            self.callbacks.emit_progress(ProgressEvent(task="image-to-image", phase="denoise", step=1, total_steps=1))
            self.callbacks.emit_progress(ProgressEvent(task="image-to-image", phase="complete", step=1, total_steps=1))
            return GeneratedImage(
                image=Image.new("RGB", (16, 16), "white"),
                model_config=self.model_config,
                seed=kwargs["seed"],
                prompt="",
                steps=1,
                guidance=1.0,
                precision=mx.bfloat16,
                quantization=8,
                generation_time=0.1,
                height=16,
                width=16,
                image_path=str(source_path),
                image_strength=1.0,
                source_image_width=8,
                source_image_height=8,
            )

    monkeypatch.setattr(seedvr2_upscale, "_load_seedvr2_model", lambda **kwargs: FakeSeedVR2())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen",
            "upscale",
            "--model",
            "seedvr2-3b",
            "--image-path",
            str(source_path),
            "--seed",
            "123",
            "--json-events",
            "--output",
            str(output_path),
        ],
    )

    mlx_gen.main()

    events = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines() if line.strip()]
    assert [event["phase"] for event in events] == ["start", "denoise", "generated", "save", "complete"]
    assert events[-1]["output_path"] == str(output_path)
    assert output_path.exists()


def test_routed_generate_multi_seed_outputs_are_unique_for_wan_videos(monkeypatch, tmp_path):
    from mflux.models.wan.cli import wan_generate

    class FakeVideo:
        def __init__(self, seed: int):
            self.seed = seed

        def save(self, **kwargs):
            path = kwargs["path"]
            path.write_bytes(f"seed:{self.seed}".encode("utf-8"))
            return path

    class FakeWan:
        def __init__(self, **kwargs):
            pass

        def generate_video(self, **kwargs):
            return FakeVideo(kwargs["seed"])

    monkeypatch.setattr(wan_generate, "Wan2_2_TI2V", FakeWan)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen",
            "generate",
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--width",
            "128",
            "--height",
            "128",
            "--frames",
            "5",
            "--fps",
            "8",
            "--steps",
            "2",
            "--seed",
            "123",
            "456",
            "--output",
            str(tmp_path / "video.mp4"),
            "--no-progress",
        ],
    )

    mlx_gen.main()

    assert (tmp_path / "video_seed_123.mp4").exists()
    assert (tmp_path / "video_seed_456.mp4").exists()


def test_routed_generate_rejects_duplicate_wan_seeds(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen",
            "generate",
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--width",
            "128",
            "--height",
            "128",
            "--frames",
            "5",
            "--fps",
            "8",
            "--steps",
            "2",
            "--seed",
            "7",
            "7",
            "--no-progress",
        ],
    )

    with pytest.raises(SystemExit) as exc:
        mlx_gen.main()

    assert exc.value.code == 2


def test_routed_generate_rejects_nonpositive_wan_auto_seeds(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen",
            "generate",
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--prompt",
            "a city timelapse",
            "--width",
            "128",
            "--height",
            "128",
            "--frames",
            "5",
            "--fps",
            "8",
            "--steps",
            "2",
            "--auto-seeds",
            "0",
            "--no-progress",
        ],
    )

    with pytest.raises(SystemExit) as exc:
        mlx_gen.main()

    assert exc.value.code == 2


def test_routed_generate_wan_auto_seeds_override_metadata_seed(monkeypatch, tmp_path):
    from mflux.models.wan.cli import wan_generate

    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps({"prompt": "a city timelapse", "seed": 24}))
    observed_seeds: list[int] = []

    class FakeVideo:
        def __init__(self, seed: int):
            self.seed = seed

        def save(self, **kwargs):
            path = kwargs["path"]
            path.write_bytes(f"seed:{self.seed}".encode("utf-8"))
            return path

    class FakeWan:
        def __init__(self, **kwargs):
            pass

        def generate_video(self, **kwargs):
            observed_seeds.append(kwargs["seed"])
            return FakeVideo(kwargs["seed"])

    monkeypatch.setattr(wan_generate, "Wan2_2_TI2V", FakeWan)
    monkeypatch.setattr("mflux.cli.seed_values.random.sample", lambda population, k: [101, 202])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen",
            "generate",
            "--model",
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            "--config-from-metadata",
            str(metadata_path),
            "--width",
            "128",
            "--height",
            "128",
            "--frames",
            "5",
            "--fps",
            "8",
            "--steps",
            "2",
            "--auto-seeds",
            "2",
            "--output",
            str(tmp_path / "video.mp4"),
            "--no-progress",
        ],
    )

    mlx_gen.main()

    assert observed_seeds == [101, 202]
    assert (tmp_path / "video_seed_101.mp4").exists()
    assert (tmp_path / "video_seed_202.mp4").exists()


def test_routed_upscale_auto_seeds_are_unique_for_images(monkeypatch, tmp_path):
    import mlx.core as mx

    from mflux.callbacks.callback_registry import CallbackRegistry
    from mflux.models.common.config import ModelConfig
    from mflux.models.seedvr2.cli import seedvr2_upscale
    from mflux.utils.generated_image import GeneratedImage

    source_path = tmp_path / "source.png"
    Image.new("RGB", (8, 8), "white").save(source_path)

    class FakeSeedVR2:
        def __init__(self):
            self.callbacks = CallbackRegistry()
            self.model_config = ModelConfig.seedvr2_3b()
            self.tiling_config = None

        def generate_image(self, **kwargs):
            return GeneratedImage(
                image=Image.new("RGB", (16, 16), "white"),
                model_config=self.model_config,
                seed=kwargs["seed"],
                prompt="",
                steps=1,
                guidance=1.0,
                precision=mx.bfloat16,
                quantization=8,
                generation_time=0.1,
                height=16,
                width=16,
                image_path=str(source_path),
                image_strength=1.0,
                source_image_width=8,
                source_image_height=8,
            )

    monkeypatch.setattr(seedvr2_upscale, "_load_seedvr2_model", lambda **kwargs: FakeSeedVR2())
    monkeypatch.setattr(seedvr2_upscale.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr("mflux.cli.seed_values.random.sample", lambda population, k: [101, 202])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen",
            "upscale",
            "--model",
            "seedvr2-3b",
            "--image-path",
            str(source_path),
            "--auto-seeds",
            "2",
            "--output",
            str(tmp_path / "upscaled.png"),
        ],
    )

    mlx_gen.main()

    assert (tmp_path / "upscaled_seed_101.png").exists()
    assert (tmp_path / "upscaled_seed_202.png").exists()


def test_routed_upscale_json_events_emit_structured_remediation_for_download_required(monkeypatch, tmp_path, capsys):
    from mflux.models.seedvr2.cli import seedvr2_upscale

    source_path = tmp_path / "source.png"
    Image.new("RGB", (8, 8), "white").save(source_path)

    class MissingPackageSeedVR2:
        def __init__(self, *, quantize, model_path, model_config):
            raise DownloadRequiredError("AbstractFramework/seedvr2-7b-8bit")

    monkeypatch.setattr(seedvr2_upscale, "SeedVR2", MissingPackageSeedVR2)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mlxgen",
            "upscale",
            "--model",
            "AbstractFramework/seedvr2-7b-8bit",
            "--image-path",
            str(source_path),
            "--json-events",
        ],
    )

    with pytest.raises(SystemExit) as exc:
        mlx_gen.main()

    assert exc.value.code == 1
    captured = capsys.readouterr()
    events = [json.loads(line) for line in captured.out.strip().splitlines() if line.strip()]
    assert events[-1]["phase"] == "failed"
    assert events[-1]["command"] == "mlxgen upscale"
    assert events[-1]["model"] == "AbstractFramework/seedvr2-7b-8bit"
    assert events[-1]["error_type"] == "DownloadRequiredError"
    assert events[-1]["remediation"]["kind"] == "download-required"
    assert events[-1]["remediation"]["repo_id"] == "AbstractFramework/seedvr2-7b-8bit"
    assert "mlxgen download --model AbstractFramework/seedvr2-7b-8bit" in captured.err


def test_outpaint_passes_is_forwarded_to_every_outpaint_route():
    # The pass planner is the shared layer's, so the option reaches the fixed-canvas Qwen backend
    # too, unlike --outpaint-fill which only the FLUX.2 backend declares.
    for model, target in (
        ("AbstractFramework/flux.2-klein-base-4b-8bit", "mflux-generate-flux2-edit"),
        ("AbstractFramework/qwen-image-edit-2511-8bit", "mflux-generate-qwen-edit"),
    ):
        invocation = mlx_gen._resolve_invocation(
            [
                "--model",
                model,
                "--image",
                "input.png",
                "--outpaint-padding",
                "40%",
                "--outpaint-passes",
                "2",
                "--prompt",
                "extend the room",
            ]
        )

        assert invocation.target_name == target
        assert invocation.argv[-2:] == ["--outpaint-passes", "2"]


def test_outpaint_passes_without_outpaint_padding_is_rejected_by_the_router(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "AbstractFramework/flux.2-klein-base-4b-8bit",
                "--image",
                "input.png",
                "--outpaint-passes",
                "2",
                "--prompt",
                "extend the room",
            ]
        )

    assert "--outpaint-passes configures the --outpaint-padding run" in capsys.readouterr().err


def test_outpaint_passes_rejects_an_unknown_count_before_dispatch(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "AbstractFramework/flux.2-klein-base-4b-8bit",
                "--image",
                "input.png",
                "--outpaint-padding",
                "40%",
                "--outpaint-passes",
                "3",
                "--prompt",
                "extend the room",
            ]
        )

    assert "invalid choice: '3'" in capsys.readouterr().err


def _fake_flux2_outpaint_run(monkeypatch, tmp_path, *, model: str, extra_argv: list[str]) -> dict:
    from mflux.models.flux2.cli import flux2_edit_generate

    source = tmp_path / "source.png"
    output = tmp_path / "out.png"
    Image.new("RGB", (128, 64), color="white").save(source)
    observed: dict = {}

    class FakeImage:
        def __init__(self, image):
            self.image = image
            self.image_path = None
            self.image_paths = None

        def save(self, **kwargs):
            self.image.save(kwargs["path"])

    class FakeFlux2Outpaint:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_image(self, **kwargs):
            observed["generate"] = kwargs
            return FakeImage(Image.open(kwargs["canvas"].canvas_path).convert("RGB"))

    monkeypatch.setattr(flux2_edit_generate, "Flux2KleinOutpaint", FakeFlux2Outpaint)
    monkeypatch.setattr(flux2_edit_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-flux2-edit",
            "--model",
            model,
            "--image-paths",
            str(source),
            "--outpaint-padding",
            "0,25%,0,25%",
            "--prompt",
            "extend",
            "--output",
            str(output),
            *extra_argv,
        ],
    )
    flux2_edit_generate.main()
    return observed


def test_flux2_edit_backend_accepts_negative_prompt_on_base_weights(monkeypatch, tmp_path):
    observed = _fake_flux2_outpaint_run(
        monkeypatch, tmp_path, model="flux2-klein-base-4b", extra_argv=["--negative", "duplicate spacecraft"]
    )

    # Base Klein runs true CFG: the negative reaches the model and guidance takes the base default.
    assert observed["generate"]["negative_prompt"] == "duplicate spacecraft"
    assert observed["generate"]["guidance"] == 4.0


def test_flux2_edit_backend_omitted_negative_prompt_stays_empty_on_base_weights(monkeypatch, tmp_path):
    observed = _fake_flux2_outpaint_run(monkeypatch, tmp_path, model="flux2-klein-base-4b", extra_argv=[])

    # The recorded base behaviour: CFG against an empty negative, never None.
    assert observed["generate"]["negative_prompt"] == ""
    assert observed["generate"]["guidance"] == 4.0


def test_flux2_edit_backend_rejects_negative_prompt_at_guidance_one_on_base_weights(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit):
        _fake_flux2_outpaint_run(
            monkeypatch, tmp_path, model="flux2-klein-base-4b", extra_argv=["--negative", "blurry", "--guidance", "1.0"]
        )

    assert "needs --guidance above 1.0" in capsys.readouterr().err


def test_flux2_edit_backend_rejects_negative_prompt_on_distilled_outpaint(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit):
        _fake_flux2_outpaint_run(monkeypatch, tmp_path, model="flux2-klein-4b", extra_argv=["--negative", "blurry"])

    error = capsys.readouterr().err
    assert "not supported for FLUX.2 Klein distilled weights" in error
    assert "base models accept it with --guidance above 1.0" in error


def test_router_rejects_negative_prompt_on_distilled_flux2_before_dispatch(capsys):
    with pytest.raises(SystemExit):
        mlx_gen._resolve_invocation(
            [
                "--model",
                "AbstractFramework/flux.2-klein-9b-8bit",
                "--image",
                "input.png",
                "--outpaint-padding",
                "0,25%,0,25%",
                "--negative",
                "blurry",
                "--prompt",
                "extend",
            ]
        )

    error = capsys.readouterr().err
    assert "--negative-prompt is not supported on flux2.outpaint" in error
    assert "base models accept it with --guidance above 1.0" in error


def test_router_forwards_negative_prompt_to_base_flux2(capsys):
    invocation = mlx_gen._resolve_invocation(
        [
            "--model",
            "AbstractFramework/flux.2-klein-base-4b-8bit",
            "--image",
            "input.png",
            "--negative",
            "blurry",
            "--prompt",
            "add sunglasses",
        ]
    )

    assert invocation.target_name == "mflux-generate-flux2-edit"
    assert "--negative" in invocation.argv
    assert invocation.argv[invocation.argv.index("--negative") + 1] == "blurry"


def test_flux2_text_backend_accepts_negative_prompt_on_base_weights(monkeypatch, tmp_path):
    from mflux.models.flux2.cli import flux2_generate

    observed: dict = {}

    class FakeImage:
        def save(self, **kwargs):
            Path(kwargs["path"]).touch()

    class FakeFlux2Klein:
        def __init__(self, **kwargs):
            observed["init"] = kwargs

        def generate_image(self, **kwargs):
            observed["generate"] = kwargs
            return FakeImage()

    monkeypatch.setattr(flux2_generate, "Flux2Klein", FakeFlux2Klein)
    monkeypatch.setattr(flux2_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mflux-generate-flux2",
            "--model",
            "flux2-klein-base-4b",
            "--prompt",
            "a lighthouse",
            "--negative-prompt",
            "blurry",
            "--output",
            str(tmp_path / "out.png"),
        ],
    )

    flux2_generate.main()

    assert observed["generate"]["negative_prompt"] == "blurry"
    assert observed["generate"]["guidance"] == 4.0


def test_minimax_h3_local_path_forwards_base_model():
    """A prepared MiniMax-H3 package picks its schedule through --base-model; the flag must reach the backend."""
    invocation = mlx_gen._resolve_invocation(
        ["--model", "models/minimax-h3-8bit", "--base-model", "minimax-h3-turbo-544p", "--prompt", "hello"]
    )

    assert invocation.target_name == "mlxgen-generate-minimax-h3"
    assert invocation.argv[:5] == [
        "mlxgen-generate-minimax-h3",
        "--model",
        "models/minimax-h3-8bit",
        "--base-model",
        "minimax-h3-turbo-544p",
    ]
    assert invocation.argv[-2:] == ["--prompt", "hello"]
