import importlib.util
import json
import sys
from pathlib import Path

import mlx.core as mx
import pytest

from mflux.models.common.config.model_config import ModelConfig
from mflux.models.flux3 import flux3_initializer
from mflux.models.flux3.variants.flux3_klein import Flux3Klein
from tests.flux3 import test_flux3_weights as fixtures

MODULE_PATH = Path(__file__).resolve().parents[2] / "tools" / "flux3_quant_probe.py"
CAPTURE = "S1.step01.cond.npz"


class _Probe:
    @staticmethod
    def load(monkeypatch):
        spec = importlib.util.spec_from_file_location("flux3_quant_probe", MODULE_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        fixtures._Flux3Package.install_tiny_modules(monkeypatch)
        monkeypatch.setattr(module, "Flux3Transformer", flux3_initializer.Flux3Transformer)
        monkeypatch.setattr(module, "Qwen3TextEncoder", flux3_initializer.Qwen3TextEncoder)
        monkeypatch.setattr(module, "Flux2VAE", fixtures._TinyVAE)
        return module

    @staticmethod
    def study(probe, root: Path) -> list[str]:
        # A tiny source and one capture of its bfloat16 transformer, signed as the capture stage signs it.
        fixtures._Flux3Package.write(root / "source", distilled=True)
        model_args = ["--model", str(root / "source"), "--base-model", "flux3-image-klein", "--out", str(root / "out")]
        transformer, _, _ = probe.Source(str(root / "source"), "flux3-image-klein").component(
            "transformer", probe.Variant.parse("bf16")
        )
        inputs = {
            "hidden_states": mx.random.normal((1, 4, fixtures.TINY_TRANSFORMER["in_channels"]), key=mx.random.key(1)),
            "img_ids": mx.zeros((4, 4)),
            "encoder_hidden_states": mx.random.normal(
                (1, 3, fixtures.TINY_TRANSFORMER["joint_attention_dim"]), key=mx.random.key(2)
            ),
            "txt_ids": mx.zeros((3, 4)),
            "timestep": mx.array([0.5]),
            "target_timestep": mx.array([0.25]),
        }
        captures = root / "out" / "captures"
        captures.mkdir(parents=True)
        probe.Probe.save_arrays(captures / CAPTURE, {**inputs, "velocity": transformer(**inputs)})
        record = {"file": CAPTURE, "step": 1, "kind": "cond", "prompt": "a cube"}
        (captures / "S1.json").write_text(json.dumps({"id": "S1", "captures": [record], "signature": "s"}))
        return model_args

    @staticmethod
    def run(probe, monkeypatch, *argv: str) -> None:
        monkeypatch.setattr(sys, "argv", ["flux3_quant_probe.py", *argv])
        probe.main()

    @staticmethod
    def report(root: Path) -> dict:
        return json.loads((root / "out" / "transformer_report.json").read_text())

    @staticmethod
    def count_loads(probe, monkeypatch) -> list[str]:
        loads = []
        component = probe.Source.component
        monkeypatch.setattr(
            probe.Source, "component", lambda self, name, variant: loads.append(name) or component(self, name, variant)
        )
        return loads


@pytest.mark.fast
def test_a_result_is_measured_again_when_its_variant_spec_changes(monkeypatch, tmp_path):
    probe = _Probe.load(monkeypatch)
    model_args = _Probe.study(probe, tmp_path)
    variants = tmp_path / "variants.txt"
    variants.write_text("cand q8\n")
    _Probe.run(probe, monkeypatch, "transformer", *model_args, "--variants", str(variants), "--no-floor")
    measured_at_8 = _Probe.report(tmp_path)["cand"]

    variants.write_text("cand q4\n")
    _Probe.run(probe, monkeypatch, "transformer", *model_args, "--variants", str(variants), "--no-floor")
    measured_at_4 = _Probe.report(tmp_path)["cand"]

    assert measured_at_4["spec"] == "q4" and measured_at_4["computed_from"]["variant"]["bits"] == 4
    assert measured_at_4["mean_relative_rms"] > measured_at_8["mean_relative_rms"]
    loads = _Probe.count_loads(probe, monkeypatch)
    _Probe.run(probe, monkeypatch, "transformer", *model_args, "--variants", str(variants), "--no-floor")
    assert loads == []


@pytest.mark.fast
def test_a_policy_variant_is_measured_again_when_the_widths_table_changes(monkeypatch, tmp_path):
    probe = _Probe.load(monkeypatch)
    model_args = _Probe.study(probe, tmp_path)
    _Probe.run(probe, monkeypatch, "transformer", *model_args, "--variants", "policy:4", "--no-floor")
    table = {"single_ff_in": 8, "txt_blocks": 8}
    monkeypatch.setattr(probe.Flux3WeightDefinition, "WIDE_AT_4", table)

    _Probe.run(probe, monkeypatch, "transformer", *model_args, "--variants", "policy:4", "--no-floor")

    assert _Probe.report(tmp_path)["policy4"]["widths"] == table


@pytest.mark.fast
@pytest.mark.parametrize("flags", [["--no-floor"], []])
def test_the_stage_fails_when_the_bfloat16_model_does_not_reproduce_a_capture(monkeypatch, tmp_path, flags):
    probe = _Probe.load(monkeypatch)
    model_args = _Probe.study(probe, tmp_path)
    path = tmp_path / "out" / "captures" / CAPTURE
    arrays = probe.Probe.load_arrays(path)
    probe.Probe.save_arrays(path, {**arrays, "velocity": arrays["velocity"] * 1.01})

    with pytest.raises(SystemExit, match="does not reproduce the captured velocity of S1.step01.cond.npz"):
        _Probe.run(probe, monkeypatch, "transformer", *model_args, "--variants", "q8", *flags)

    report = _Probe.report(tmp_path)
    assert report["replay"]["max_relative_rms"] > probe.Probe.REPLAY_TOLERANCE
    assert "q8" not in report and "floor" not in report


@pytest.mark.fast
def test_a_quantized_source_is_refused_unless_the_variant_runs_it_as_stored(monkeypatch, tmp_path):
    probe = _Probe.load(monkeypatch)
    fixtures._Flux3Package.write(tmp_path / "source", distilled=True)
    fixtures._Flux3Package.write_licenses(tmp_path / "source")
    package = tmp_path / "package"
    Flux3Klein(
        model_config=ModelConfig.flux3_image_klein(), model_path=str(tmp_path / "source"), quantize=8
    ).save_model(str(package))
    source = probe.Source(str(package), "flux3-image-klein")
    prompt = tmp_path / "T01.txt"
    prompt.write_text("a cube")
    loads = _Probe.count_loads(probe, monkeypatch)

    with pytest.raises(SystemExit, match="holds 8-bit weights; only the variant `stored`"):
        source.pipeline(probe.Variant.parse("q4"))
    with pytest.raises(SystemExit, match=r"refused: q4\)"):
        _Probe.run(
            probe, monkeypatch, "e2e", "--model", str(package), "--base-model", "flux3-image-klein",
            "--out", str(tmp_path / "e2e"), "--variants", "q4", "--prompts", str(prompt), "--seeds", "1",
        )  # fmt: skip
    with pytest.raises(SystemExit, match="the transformer stage measures against the bfloat16 source"):
        source.component("transformer", probe.Variant.parse("bf16"))
    assert source.bits == 8 and loads == ["transformer"] and not (tmp_path / "e2e").exists()


@pytest.mark.fast
def test_unsigned_results_are_measured_again_unless_a_matching_request_stamps_them(monkeypatch, tmp_path):
    probe = _Probe.load(monkeypatch)
    model_args = _Probe.study(probe, tmp_path)
    unsigned = {
        "floor": {"variant": "floor", "noise": 0.001, "captures": {CAPTURE: 0.01}, "bf16_replay_max": 0.0},
        "q8": {"variant": "q8", "spec": "q8", "bits": 8, "widths": {}, "captures": {CAPTURE: 0.5}},
    }
    report_path = tmp_path / "out" / "transformer_report.json"
    report_path.write_text(json.dumps(unsigned))
    loads = _Probe.count_loads(probe, monkeypatch)

    _Probe.run(probe, monkeypatch, "transformer", *model_args, "--variants", "q8", "--no-floor")
    assert loads == ["transformer", "transformer"] and _Probe.report(tmp_path)["q8"]["captures"][CAPTURE] != 0.5

    report_path.write_text(json.dumps(unsigned))
    mismatched = tmp_path / "mismatched.txt"
    mismatched.write_text("q8 q6\n")
    with pytest.raises(SystemExit, match="q8: spec is 'q8', the request gives 'q6'"):
        _Probe.run(probe, monkeypatch, "stamp", "transformer", *model_args, "--variants", str(mismatched))
    assert json.loads(report_path.read_text()) == unsigned

    loads.clear()
    _Probe.run(probe, monkeypatch, "stamp", "transformer", *model_args, "--variants", "q8")
    _Probe.run(probe, monkeypatch, "transformer", *model_args, "--variants", "q8")
    stamped = _Probe.report(tmp_path)
    assert loads == [] and stamped["q8"]["captures"] == {CAPTURE: 0.5}
    assert stamped["q8"]["computed_from"]["variant"]["spec"] == "q8" and stamped["floor"]["signature"]


@pytest.mark.fast
def test_a_result_is_measured_again_when_a_family_it_names_covers_other_modules(monkeypatch, tmp_path):
    probe = _Probe.load(monkeypatch)
    model_args = _Probe.study(probe, tmp_path)
    request = ["transformer", *model_args, "--variants", "q4:single_ff_in=8", "--no-floor"]
    _Probe.run(probe, monkeypatch, *request)
    first = _Probe.report(tmp_path)["q4_single_ff_in8"]
    families = dict(probe.Flux3WeightDefinition.FAMILIES)
    families["transformer"] = (
        *((name, r"single_transformer_blocks\.0\.ff\.linear_in" if name == "single_ff_in" else pattern)
          for name, pattern in families["transformer"]),
        ("single_ff_in_rest", r"single_transformer_blocks\.[1-9]\d*\.ff\.linear_in"),
    )  # fmt: skip
    monkeypatch.setattr(probe.Flux3WeightDefinition, "FAMILIES", families)
    loads = _Probe.count_loads(probe, monkeypatch)

    _Probe.run(probe, monkeypatch, *request)

    again = _Probe.report(tmp_path)["q4_single_ff_in8"]
    assert loads == ["transformer", "transformer"]
    assert again["bytes"] < first["bytes"] and again["signature"] != first["signature"]


@pytest.mark.fast
def test_a_result_signed_without_its_module_widths_is_stamped_again_by_the_same_request(monkeypatch, tmp_path):
    probe = _Probe.load(monkeypatch)
    model_args = _Probe.study(probe, tmp_path)
    _Probe.run(probe, monkeypatch, "transformer", *model_args, "--variants", "q8", "--no-floor")
    report_path = tmp_path / "out" / "transformer_report.json"
    report = json.loads(report_path.read_text())
    previous = {key: value for key, value in report["q8"]["computed_from"].items() if key != "module_widths"}
    report["q8"].update(computed_from=previous, signature=probe.Signature.of(previous))
    report["floor"] = {"bf16_replay_max": 0.0, "captures": {CAPTURE: 0.1}}
    report_path.write_text(json.dumps(report))
    loads = _Probe.count_loads(probe, monkeypatch)

    _Probe.run(probe, monkeypatch, "stamp", "transformer", *model_args, "--variants", "q8", "--no-floor")
    _Probe.run(probe, monkeypatch, "transformer", *model_args, "--variants", "q8", "--no-floor")

    stamped = _Probe.report(tmp_path)["q8"]
    assert loads == [] and stamped["captures"] == report["q8"]["captures"]
    assert "module_widths" in stamped["computed_from"]
    report["q8"].update(signature="another")
    report_path.write_text(json.dumps(report))
    with pytest.raises(SystemExit, match="q8: signed for another request"):
        _Probe.run(probe, monkeypatch, "stamp", "transformer", *model_args, "--variants", "q8", "--no-floor")


@pytest.mark.fast
def test_an_unsigned_result_is_not_stamped_for_a_request_that_keeps_a_family_it_quantized(monkeypatch, tmp_path):
    probe = _Probe.load(monkeypatch)
    model_args = _Probe.study(probe, tmp_path)
    unsigned = {"q8": {"variant": "q8", "spec": "q8", "bits": 8, "widths": {}, "captures": {CAPTURE: 0.5}}}
    report_path = tmp_path / "out" / "transformer_report.json"
    report_path.write_text(json.dumps({**unsigned, "floor": {"bf16_replay_max": 0.0, "captures": {CAPTURE: 0.1}}}))
    monkeypatch.setattr(probe.Flux3WeightDefinition, "KEPT_FAMILIES", frozenset({"vae", "output"}))

    with pytest.raises(SystemExit, match="q8: module widths unchanged since measured is False"):
        _Probe.run(probe, monkeypatch, "stamp", "transformer", *model_args, "--variants", "q8", "--no-floor")
    assert "signature" not in _Probe.report(tmp_path)["q8"]
