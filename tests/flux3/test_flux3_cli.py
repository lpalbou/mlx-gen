import json
import sys

import numpy as np
import PIL.Image
import pytest

from mflux.callbacks.callback_registry import CallbackRegistry
from mflux.models.flux3.cli import flux3_generate
from mflux.models.flux3.latent_creator.flux3_latent_creator import Flux3LatentCreator
from mflux.models.flux3.variants.flux3_klein import Flux3Klein
from mflux.utils.exceptions import ModelConfigError, StopImageGenerationException
from tests.flux3.test_flux3_klein import _Tiny


class _FakeImage:
    def __init__(self, saves: list):
        self._saves = saves

    def save(self, **kwargs):
        self._saves.append(kwargs)


class _FakeFlux3Klein:
    SCHEDULER = Flux3Klein.SCHEDULER
    validate_request = staticmethod(Flux3Klein.validate_request)
    validate_size = staticmethod(Flux3Klein.validate_size)
    constructed: list = []
    generated: list = []
    saves: list = []

    def __init__(self, **kwargs):
        _FakeFlux3Klein.constructed.append(kwargs)
        self.callbacks = CallbackRegistry()
        self.tiling_config = None

    def generate_image(self, **kwargs):
        _FakeFlux3Klein.generated.append(kwargs)
        return _FakeImage(_FakeFlux3Klein.saves)


class _RefusingFlux3Klein:
    SCHEDULER = Flux3Klein.SCHEDULER
    validate_request = staticmethod(Flux3Klein.validate_request)
    validate_size = staticmethod(Flux3Klein.validate_size)

    def __init__(self, **kwargs):
        raise ModelConfigError("The FLUX.3 Image Klein transformer weights at 'x' do not match the model.")


class _Cli:
    @staticmethod
    def run(monkeypatch, tmp_path, *arguments: str, model_class: type = _FakeFlux3Klein) -> None:
        _FakeFlux3Klein.constructed = []
        _FakeFlux3Klein.generated = []
        _FakeFlux3Klein.saves = []
        monkeypatch.setattr(flux3_generate, "Flux3Klein", model_class)
        argv = ["mlxgen-generate-flux3", "--prompt", "a lighthouse at dusk", "--seed", "7", "--output"]
        monkeypatch.setattr(sys, "argv", [*argv, str(tmp_path / "out.png"), *arguments])
        flux3_generate.main()

    @staticmethod
    def run_tiny(monkeypatch, tmp_path, *arguments: str) -> PIL.Image.Image:
        # The real command and Flux3Klein on tiny stand-in components.
        _Tiny.install(monkeypatch)
        output = tmp_path / "out.png"
        argv = ["mlxgen-generate-flux3", "--prompt", "the street at night", "--steps", "2", "--seed", "5"]
        monkeypatch.setattr(sys, "argv", [*argv, "--no-progress", "--output", str(output), *arguments])
        flux3_generate.main()
        with PIL.Image.open(output) as image:
            return image.copy()

    @staticmethod
    def images(tmp_path, count: int, size: tuple[int, int] = (40, 24)) -> list[str]:
        paths = []
        for index in range(count):
            path = tmp_path / f"reference-{index}.png"
            PIL.Image.fromarray(np.full((size[1], size[0], 3), 20 * index, dtype=np.uint8)).save(path)
            paths.append(str(path))
        return paths


@pytest.mark.fast
def test_without_image_paths_the_default_model_generates_from_text(monkeypatch, tmp_path):
    _Cli.run(monkeypatch, tmp_path)

    (constructed,) = _FakeFlux3Klein.constructed
    assert constructed["model_config"].model_name == "black-forest-labs/flux-3-image-klein"
    assert constructed["model_path"] is None
    (generated,) = _FakeFlux3Klein.generated
    assert generated["image_paths"] is None
    assert generated["num_inference_steps"] == 16
    assert generated["guidance"] is None
    assert generated["negative_prompt"] is None
    assert (generated["width"], generated["height"]) == (None, None)
    assert generated["seed"] == 7
    assert len(_FakeFlux3Klein.saves) == 1


@pytest.mark.fast
def test_three_image_paths_are_passed_as_references(monkeypatch, tmp_path):
    references = _Cli.images(tmp_path, 3)

    _Cli.run(monkeypatch, tmp_path, "--image-paths", *references)

    (generated,) = _FakeFlux3Klein.generated
    assert [str(path) for path in generated["image_paths"]] == references
    assert (generated["width"], generated["height"]) == (None, None)


@pytest.mark.fast
def test_base_defaults_to_50_steps_and_accepts_a_negative_prompt(monkeypatch, tmp_path):
    _Cli.run(monkeypatch, tmp_path, "--model", "flux3-image-klein-base", "--negative-prompt", "fog")

    (generated,) = _FakeFlux3Klein.generated
    assert generated["num_inference_steps"] == 50
    assert generated["negative_prompt"] == "fog"
    assert generated["guidance"] is None


@pytest.mark.fast
def test_explicit_size_and_guidance_one_on_distilled_are_accepted(monkeypatch, tmp_path):
    _Cli.run(monkeypatch, tmp_path, "--width", "768", "--height", "512", "--guidance", "1.0", "--steps", "4")

    (generated,) = _FakeFlux3Klein.generated
    assert (generated["width"], generated["height"]) == (768, 512)
    assert generated["num_inference_steps"] == 4


@pytest.mark.fast
@pytest.mark.parametrize(
    "arguments",
    [
        ("--guidance", "3.5"),
        ("--negative-prompt", "fog"),
        ("--width", "1000"),
        ("--height", "520"),
        ("--steps", "1"),
        ("--model", "flux3-image-klein-base", "--negative-prompt", "fog", "--guidance", "1.0"),
        ("--model", "not-a-flux3-model"),
        ("--image-paths", "missing.png"),
        ("--image-paths",),
        ("--lora-paths", "missing-style.safetensors"),
        ("--lora-style", "storyboard"),
        ("--scheduler", "some_package.module.CustomScheduler"),
        ("--scheduler", "linear", "--canvas-policy", "exact-resize"),
        ("--model", "flux3-image-klein-base", "--guidance", "0.5"),
        ("--model", "flux3-image-klein-base", "--guidance", "-2"),
        ("--model", "flux2-klein-4b"),
        ("--model", "dev"),
    ],
)
def test_refused_requests_exit_before_the_model_is_built(monkeypatch, tmp_path, arguments):
    with pytest.raises(SystemExit):
        _Cli.run(monkeypatch, tmp_path, *arguments)

    assert _FakeFlux3Klein.constructed == []


@pytest.mark.fast
def test_eleven_image_paths_are_refused_before_the_model_is_built(monkeypatch, tmp_path, capsys):
    references = _Cli.images(tmp_path, 11)

    with pytest.raises(SystemExit):
        _Cli.run(monkeypatch, tmp_path, "--image-paths", *references)

    assert _FakeFlux3Klein.constructed == []
    assert "at most 10 reference images" in capsys.readouterr().err


@pytest.mark.fast
def test_an_edit_without_size_flags_leaves_the_canvas_to_the_first_reference(monkeypatch, tmp_path):
    (reference,) = _Cli.images(tmp_path, 1)

    _Cli.run(monkeypatch, tmp_path, "--image-paths", reference)

    (generated,) = _FakeFlux3Klein.generated
    assert (generated["width"], generated["height"]) == (None, None)


@pytest.mark.fast
@pytest.mark.parametrize(("reference_size", "canvas"), [(None, (1024, 1024)), ((40, 24), (64, 64))])
def test_without_size_flags_the_model_gets_no_size_and_starts_on_its_default_canvas(
    monkeypatch, tmp_path, reference_size, canvas
):
    # The real Flux3Klein on tiny stand-in components: 1024 x 1024 without references, the reference canvas with one.
    _Tiny.install(monkeypatch)
    received, canvases = [], []
    generate_image = Flux3Klein.generate_image

    def recording_generate_image(self, **kwargs):
        received.append(kwargs)
        return generate_image(self, **kwargs)

    def first_noise(seed, height, width):
        canvases.append((width, height))
        raise StopImageGenerationException("stopped once the canvas is known")

    monkeypatch.setattr(Flux3Klein, "generate_image", recording_generate_image)
    monkeypatch.setattr(Flux3LatentCreator, "create_noise", staticmethod(first_noise))
    references = _Cli.images(tmp_path, 1, size=reference_size) if reference_size else []
    argv = ["mlxgen-generate-flux3", "--prompt", "a lighthouse at dusk", "--output", str(tmp_path / "out.png")]
    monkeypatch.setattr(sys, "argv", [*argv, *(["--image-paths", *references] if references else [])])

    flux3_generate.main()

    (kwargs,) = received
    assert (kwargs["width"], kwargs["height"]) == (None, None)
    assert canvases == [canvas]


@pytest.mark.fast
@pytest.mark.parametrize(
    "arguments",
    [
        ("--width", "2x"),
        ("--height", "0.5x"),
        ("--width", "2x", "--height", "512"),
        ("--width", "2x", "--height", "2x"),
    ],
)
def test_a_scale_factor_without_a_reference_is_refused_before_the_model_is_built(
    monkeypatch, tmp_path, capsys, arguments
):
    with pytest.raises(SystemExit):
        _Cli.run(monkeypatch, tmp_path, *arguments)

    assert _FakeFlux3Klein.constructed == []
    assert "scale factor" in capsys.readouterr().err


@pytest.mark.fast
@pytest.mark.parametrize(
    ("arguments", "size"),
    [
        (("--width", "2x", "--height", "2x"), (800, 480)),
        (("--width", "2x"), (800, 240)),
        (("--width", "0.5x", "--height", "96"), (192, 96)),
    ],
)
def test_a_scale_factor_sizes_both_sides_from_the_first_reference(monkeypatch, tmp_path, arguments, size):
    first, second = _Cli.images(tmp_path, 2, size=(400, 240))

    _Cli.run(monkeypatch, tmp_path, "--image-paths", first, second, *arguments)

    (generated,) = _FakeFlux3Klein.generated
    assert (generated["width"], generated["height"]) == size


@pytest.mark.fast
def test_a_pixel_size_with_a_reference_is_passed_as_given(monkeypatch, tmp_path):
    (reference,) = _Cli.images(tmp_path, 1)

    _Cli.run(monkeypatch, tmp_path, "--image-paths", reference, "--width", "512")

    (generated,) = _FakeFlux3Klein.generated
    assert (generated["width"], generated["height"]) == (512, None)


@pytest.mark.fast
@pytest.mark.parametrize(("content", "message"), [(None, "not found"), (b"not an image", "not a readable image")])
def test_a_missing_or_unreadable_reference_is_named_before_the_model_is_built(
    monkeypatch, tmp_path, capsys, content, message
):
    path = tmp_path / "reference.png"
    if content is not None:
        path.write_bytes(content)

    with pytest.raises(SystemExit):
        _Cli.run(monkeypatch, tmp_path, "--image-paths", str(path))

    assert _FakeFlux3Klein.constructed == []
    error = capsys.readouterr().err
    assert message in error and "reference.png" in error


@pytest.mark.fast
@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("--scheduler", "some_package.module.CustomScheduler"), "one schedule (flow_match_euler_discrete)"),
        (("--canvas-policy", "exact-resize"), "follows the first reference's canvas"),
        (("--model", "flux3-image-klein-base", "--guidance", "0.5"), "at least 1.0"),
        (("--model", "flux2-klein-4b"), "is not a FLUX.3 Image Klein model"),
    ],
)
def test_each_refusal_says_why_in_one_sentence(monkeypatch, tmp_path, capsys, arguments, message):
    with pytest.raises(SystemExit):
        _Cli.run(monkeypatch, tmp_path, *arguments)

    assert message in capsys.readouterr().err


@pytest.mark.fast
@pytest.mark.parametrize(
    "arguments",
    [
        ("--scheduler", "flow_match_euler_discrete"),
        ("--scheduler", "linear"),
        ("--canvas-policy", "source-aspect"),
        ("--model", "flux3-image-klein-base", "--guidance", "1.0"),
    ],
)
def test_the_default_options_and_the_flux3_schedule_are_accepted(monkeypatch, tmp_path, arguments):
    _Cli.run(monkeypatch, tmp_path, *arguments)

    assert len(_FakeFlux3Klein.generated) == 1


@pytest.mark.fast
def test_a_model_build_error_is_a_cli_error_with_a_failure_event(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit) as stopped:
        _Cli.run(monkeypatch, tmp_path, "--json-events", model_class=_RefusingFlux3Klein)

    captured = capsys.readouterr()
    assert stopped.value.code == 1
    assert "do not match the model" in captured.err
    (event,) = [json.loads(line) for line in captured.out.splitlines() if line.strip()]
    assert event["phase"] == "failed"
    assert "do not match the model" in json.dumps(event)


@pytest.mark.fast
def test_a_model_build_error_without_events_exits_with_the_message(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit) as stopped:
        _Cli.run(monkeypatch, tmp_path, model_class=_RefusingFlux3Klein)

    assert stopped.value.code == 1
    assert "do not match the model" in capsys.readouterr().err


@pytest.mark.fast
def test_the_cropped_size_of_one_reference_is_accepted_and_passed_on(monkeypatch, tmp_path):
    (reference,) = _Cli.images(tmp_path, 1, size=(40, 56))

    _Cli.run(monkeypatch, tmp_path, "--image-paths", reference, "--width", "40", "--height", "56")

    (generated,) = _FakeFlux3Klein.generated
    assert (generated["width"], generated["height"]) == (40, 56)


@pytest.mark.fast
@pytest.mark.parametrize("arguments", [("--width", "40", "--height", "64"), ("--width", "40")])
def test_any_other_size_off_the_grid_is_refused_with_a_reference(monkeypatch, tmp_path, capsys, arguments):
    (reference,) = _Cli.images(tmp_path, 1, size=(40, 56))

    with pytest.raises(SystemExit):
        _Cli.run(monkeypatch, tmp_path, "--image-paths", reference, *arguments)

    assert _FakeFlux3Klein.constructed == []
    assert "multiple of 16" in capsys.readouterr().err


@pytest.mark.fast
@pytest.mark.parametrize("arguments", [(), ("--width", "40", "--height", "56")])
def test_an_edit_with_no_size_or_its_cropped_size_writes_the_reference_size(monkeypatch, tmp_path, arguments):
    (reference,) = _Cli.images(tmp_path, 1, size=(40, 56))

    image = _Cli.run_tiny(monkeypatch, tmp_path, "--image-paths", reference, *arguments)

    assert image.size == (40, 56)


@pytest.mark.fast
def test_a_replay_of_an_edit_record_with_its_canvas_policy_runs(monkeypatch, tmp_path):
    # An edit record stores the canvas policy of the run; restoring it is not a --canvas-policy typed by the user.
    (reference,) = _Cli.images(tmp_path, 1, size=(40, 56))
    record = tmp_path / "edit.metadata.json"
    record.write_text(json.dumps({"image_paths": [reference], "canvas_policy": "exact-resize", "steps": 2}))

    _Cli.run(monkeypatch, tmp_path, "-C", str(record))

    (generated,) = _FakeFlux3Klein.generated
    assert [str(path) for path in generated["image_paths"]] == [reference]
