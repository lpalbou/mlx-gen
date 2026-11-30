import json
import sys
from pathlib import Path

import pytest

from mflux.models.flux3.cli import flux3_generate
from mflux.models.flux3.cli.flux3_generate import Flux3GenerateCommand
from tests.flux3.test_flux3_cli import _Cli, _FakeFlux3Klein


class _Replay:
    @staticmethod
    def metadata(tmp_path: Path, image_paths: list[str], negative_prompt: str | None = "fog") -> Path:
        path = tmp_path / "edit.metadata.json"
        record = {
            "model": "black-forest-labs/flux-3-image-klein-base",
            "base_model": None,
            "prompt": "the harbour at noon, boats moored along the quay",
            "negative_prompt": negative_prompt,
            "seed": 11,
            "steps": 4,
            "guidance": None,
            "image_paths": image_paths,
            "image_path": None,
        }
        path.write_text(json.dumps(record))
        return path

    @staticmethod
    def parse(monkeypatch, *arguments: str):
        monkeypatch.setattr(sys, "argv", ["mlxgen-generate-flux3", *arguments])
        return Flux3GenerateCommand.parser().parse_args()

    @staticmethod
    def run(monkeypatch, tmp_path: Path, *arguments: str) -> None:
        _FakeFlux3Klein.constructed = []
        _FakeFlux3Klein.generated = []
        _FakeFlux3Klein.saves = []
        monkeypatch.setattr(flux3_generate, "Flux3Klein", _FakeFlux3Klein)
        monkeypatch.setattr(sys, "argv", ["mlxgen-generate-flux3", "--output", str(tmp_path / "out.png"), *arguments])
        flux3_generate.main()


@pytest.mark.fast
def test_a_replay_restores_the_references_and_the_negative_prompt(monkeypatch, tmp_path):
    references = _Cli.images(tmp_path, 2)
    metadata = _Replay.metadata(tmp_path, references)

    args = _Replay.parse(monkeypatch, "-C", str(metadata))

    assert args.image_paths == [Path(reference) for reference in references]
    assert args.negative_prompt == "fog"
    assert args.prompt == "the harbour at noon, boats moored along the quay"


@pytest.mark.fast
def test_explicit_image_paths_and_negative_prompt_win_over_the_metadata(monkeypatch, tmp_path):
    recorded = _Cli.images(tmp_path, 2)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (replacement,) = _Cli.images(elsewhere, 1)
    metadata = _Replay.metadata(tmp_path, recorded)

    args = _Replay.parse(monkeypatch, "-C", str(metadata), "--image-paths", replacement, "--negative-prompt", "")

    assert args.image_paths == [Path(replacement)]
    assert args.negative_prompt == ""


@pytest.mark.fast
def test_a_text_to_image_record_replays_without_references(monkeypatch, tmp_path):
    metadata = _Replay.metadata(tmp_path, image_paths=None, negative_prompt=None)

    args = _Replay.parse(monkeypatch, "-C", str(metadata))

    assert args.image_paths is None
    assert args.negative_prompt == ""


@pytest.mark.fast
def test_the_replayed_edit_reaches_the_model_with_its_references(monkeypatch, tmp_path):
    references = _Cli.images(tmp_path, 2)
    metadata = _Replay.metadata(tmp_path, references)

    _Replay.run(monkeypatch, tmp_path, "-C", str(metadata))

    (generated,) = _FakeFlux3Klein.generated
    assert generated["image_paths"] == [Path(reference) for reference in references]
    assert generated["negative_prompt"] == "fog"
    assert generated["seed"] == 11
    assert generated["num_inference_steps"] == 4
