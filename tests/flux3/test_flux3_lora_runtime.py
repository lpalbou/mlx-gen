import json
import sys
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn
from mlx.utils import tree_map

from mflux.callbacks.instances.memory_saver import MemorySaver
from mflux.models.common.cli import save
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.lora.layer.fused_linear_lora_layer import FusedLoRALinear
from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear
from mflux.models.common.lora.mapping.lora_loader import LoRAApplicationError, LoRALoader
from mflux.models.common.weights.loading.weight_loader import WeightLoader
from mflux.models.flux3.flux3_initializer import Flux3Initializer
from mflux.models.flux3.variants.flux3_klein import Flux3Klein
from mflux.models.flux3.weights.flux3_lora_mapping import Flux3LoRAMapping
from tests.flux3.test_flux3_cli import _Cli, _FakeFlux3Klein
from tests.flux3.test_flux3_klein import _Tiny
from tests.flux3.test_flux3_lora_mapping import _Adapter, _Names
from tests.flux3.test_flux3_metadata_replay import _Replay
from tests.flux3.test_flux3_weights import _Flux3Package, _Model, _Packaging

RANK = 4
LAYERS = (
    "single_transformer_blocks.3.attn.to_q",
    "txt_mode_blocks.1.ff.linear_in",
    "mode_blocks.image_cond.4.ff.linear_out",
    "context_embedder",
    "norm_out.linear",
)


class _Source:
    # How a file declares its alpha: (layout, per-layer alpha tensor, metadata, alpha / rank factor). Alpha != rank.
    KINDS = {
        "alpha tensor": ("bfl", 6.0, None, 1.5),
        "peft metadata": (
            "diffusers",
            None,
            {"lora_adapter_metadata": json.dumps({"transformer.r": RANK, "transformer.lora_alpha": 2})},
            0.5,
        ),
        "peft metadata without r": (
            "diffusers",
            None,
            {"lora_adapter_metadata": json.dumps({"transformer.lora_alpha": 12})},
            3.0,
        ),
    }

    @staticmethod
    def write(tmp_path: Path, transformer: nn.Module, kind: str, seed: int) -> tuple[str, dict, float]:
        layout, alpha, metadata, factor = _Source.KINDS[kind]
        modules = dict(transformer.named_modules())
        tensors, deltas = {}, {}
        for index, path in enumerate(LAYERS):
            down, up = _Adapter.matrices(modules[path], rank=RANK, seed=seed * 100 + index)
            if layout == "bfl":
                name, prefix, suffixes = _Names.bfl(path), "diffusion_model.", ("lora_down", "lora_up")
            else:
                name, prefix, suffixes = _Names.diffusers(path), "transformer.", ("lora_A", "lora_B")
            tensors.update(_Adapter.tensors(name, down, up, prefix=prefix, suffixes=suffixes, alpha=alpha))
            with np.errstate(all="ignore"):
                deltas[path] = _Names.model_delta(name, down, up)
        adapter = _Adapter.write(tmp_path / f"{kind.replace(' ', '-')}-{seed}.safetensors", tensors, metadata)
        return adapter, deltas, factor

    @staticmethod
    def base_weight(module: nn.Module) -> np.ndarray:
        if isinstance(module, nn.QuantizedLinear):
            weight = mx.dequantize(
                module.weight, module.scales, module.biases, group_size=module.group_size, bits=module.bits
            )
        else:
            weight = module.weight
        return np.array(weight.astype(mx.float32)).astype(np.float64)


class _Velocity:
    @staticmethod
    def of(transformer: nn.Module, flow_map: bool, dtype: mx.Dtype = mx.bfloat16) -> mx.array:
        inputs = mx.random.normal((1, 4, 64), key=mx.random.key(1)).astype(dtype)
        text = mx.random.normal((1, 3, 64), key=mx.random.key(2)).astype(dtype)
        return transformer(
            hidden_states=inputs,
            img_ids=mx.zeros((4, 4)),
            encoder_hidden_states=text,
            txt_ids=mx.zeros((3, 4)),
            timestep=mx.array([0.5]),
            target_timestep=mx.array([0.25]) if flow_map else None,
        )


@pytest.mark.fast
@pytest.mark.parametrize("bits", [None, 8, 4])
@pytest.mark.parametrize(
    ("kinds", "scales"),
    [
        (("alpha tensor",), [0.75]),
        (("peft metadata",), [1.25]),
        (("peft metadata without r",), [-0.5]),
        (("alpha tensor", "peft metadata", "peft metadata without r"), [0.75, 1.25, -0.5]),
    ],
)
def test_adapted_layers_compute_the_weight_plus_scaled_low_rank_delta(tmp_path, bits, kinds, scales):
    transformer = _Adapter.transformer(flow_map=True)
    if bits is not None:
        nn.quantize(transformer, group_size=64, bits=bits)
    modules = dict(transformer.named_modules())
    bases = {path: _Source.base_weight(modules[path]) for path in LAYERS}
    files = [_Source.write(tmp_path, transformer, kind, seed) for seed, kind in enumerate(kinds)]

    _Adapter.apply(transformer, True, [adapter for adapter, _, _ in files], scales)

    adapted = dict(transformer.named_modules())
    for path in LAYERS:
        layer = adapted[path]
        assert isinstance(layer, LoRALinear if len(files) == 1 else FusedLoRALinear)
        base = layer.linear if isinstance(layer, LoRALinear) else layer.base_linear
        assert isinstance(base, nn.Linear if bits is None else nn.QuantizedLinear)
        expected_weight = bases[path] + sum(
            scale * factor * deltas[path] for scale, (_, deltas, factor) in zip(scales, files)
        )
        x = np.random.default_rng(7).normal(size=(3, bases[path].shape[1])).astype(np.float32)
        # The CPU stream computes float32 products in full float32 precision.
        with mx.stream(mx.cpu):
            output = np.array(layer(mx.array(x)))
        with np.errstate(all="ignore"):
            expected = x.astype(np.float64) @ expected_weight.T
        np.testing.assert_allclose(output, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.fast
def test_adapter_matrices_take_the_model_precision_so_a_bfloat16_pass_stays_bfloat16(tmp_path):
    transformer = _Adapter.transformer(flow_map=True)
    transformer.update(tree_map(lambda value: value.astype(mx.bfloat16), transformer.parameters()))
    adapter, _, _ = _Source.write(tmp_path, transformer, "alpha tensor", seed=1)

    _Adapter.apply(transformer, True, [adapter])

    layer = transformer.single_transformer_blocks[3].attn.to_q
    assert (layer.lora_A.dtype, layer.lora_B.dtype) == (mx.bfloat16, mx.bfloat16)
    assert layer(mx.ones((1, 64), dtype=mx.bfloat16)).dtype == mx.bfloat16
    assert _Velocity.of(transformer, flow_map=True).dtype == mx.bfloat16

    # The same float32 file without the cast turns the stream to float32.
    uncast = _Adapter.transformer(flow_map=True)
    uncast.update(tree_map(lambda value: value.astype(mx.bfloat16), uncast.parameters()))
    LoRALoader.load_and_apply_lora_detailed(
        lora_mapping=Flux3LoRAMapping.get_mapping(), transformer=uncast, lora_paths=[adapter], strict=True
    )
    assert _Velocity.of(uncast, flow_map=True).dtype == mx.float32


class _Init:
    # The file's metadata factor is 0.5: the scale asked for is 0.5, the scale applied 0.25.
    REQUESTED, APPLIED = 0.5, 0.25

    @staticmethod
    def adapter(tmp_path: Path, distilled: bool) -> str:
        transformer = _Adapter.transformer(flow_map=distilled)
        adapter, _, _ = _Source.write(tmp_path, transformer, "peft metadata", seed=2)
        return adapter

    @staticmethod
    def assert_adapted(model, adapter: str, quantized: bool) -> None:
        assert model.lora_paths == [adapter]
        assert model.lora_scales == [_Init.REQUESTED]
        (report,) = model.lora_application_result.reports
        assert report.applied_target_count == len(LAYERS)
        assert report.scale == _Init.APPLIED
        layer = model.transformer.single_transformer_blocks[3].attn.to_q
        assert isinstance(layer, LoRALinear)
        assert layer.scale == _Init.APPLIED
        assert isinstance(layer.linear, nn.QuantizedLinear if quantized else nn.Linear)


@pytest.mark.fast
@pytest.mark.parametrize("distilled", [True, False])
@pytest.mark.parametrize("quantize", [None, 8, 4])
def test_init_applies_the_adapter_after_the_completeness_check(tmp_path, monkeypatch, distilled, quantize):
    _Flux3Package.install_tiny_modules(monkeypatch)
    config = ModelConfig.flux3_image_klein() if distilled else ModelConfig.flux3_image_klein_base()
    source = tmp_path / "source"
    _Flux3Package.write(source, distilled)
    adapter = _Init.adapter(tmp_path, distilled)
    plain = _Model()
    Flux3Initializer.init(plain, config, quantize=quantize, model_path=str(source))

    model = _Model()
    Flux3Initializer.init(
        model, config, quantize=quantize, model_path=str(source), lora_paths=[adapter], lora_scales=[_Init.REQUESTED]
    )

    _Init.assert_adapted(model, adapter, quantized=quantize is not None)
    assert (plain.lora_paths, plain.lora_scales, plain.lora_application_result.reports) == ([], [], ())
    adapted, reference = _Velocity.of(model.transformer, distilled), _Velocity.of(plain.transformer, distilled)
    assert adapted.dtype == reference.dtype == mx.bfloat16
    assert bool(mx.all(mx.isfinite(adapted))) and not mx.array_equal(adapted, reference)


@pytest.mark.fast
@pytest.mark.parametrize("quantize", [None, 4])
def test_a_prepared_package_takes_the_adapter(tmp_path, monkeypatch, quantize):
    source = _Packaging.source(tmp_path, monkeypatch)
    package = tmp_path / "package"
    Flux3Klein(model_config=ModelConfig.flux3_image_klein(), model_path=str(source), quantize=quantize).save_model(
        str(package)
    )
    adapter = _Init.adapter(tmp_path, distilled=True)

    model = Flux3Klein(
        model_config=ModelConfig.flux3_image_klein(),
        model_path=str(package),
        lora_paths=[adapter],
        lora_scales=[_Init.REQUESTED],
    )

    _Init.assert_adapted(model, adapter, quantized=quantize is not None)


@pytest.mark.fast
def test_a_replay_of_the_recorded_scales_applies_the_metadata_factor_once(tmp_path, monkeypatch):
    source = _Packaging.source(tmp_path, monkeypatch)
    adapter = _Init.adapter(tmp_path, distilled=True)
    first = Flux3Klein(
        model_config=ModelConfig.flux3_image_klein(),
        model_path=str(source),
        lora_paths=[adapter],
        lora_scales=[_Init.REQUESTED],
    )

    # A metadata replay builds the model again from the recorded paths and scales.
    replay = Flux3Klein(
        model_config=ModelConfig.flux3_image_klein(),
        model_path=str(source),
        lora_paths=first.lora_paths,
        lora_scales=first.lora_scales,
    )

    _Init.assert_adapted(first, adapter, quantized=False)
    _Init.assert_adapted(replay, adapter, quantized=False)
    assert mx.array_equal(_Velocity.of(replay.transformer, True), _Velocity.of(first.transformer, True))


@pytest.mark.fast
def test_a_model_with_adapters_is_not_saved(tmp_path, monkeypatch):
    source = _Packaging.source(tmp_path, monkeypatch)
    adapter = _Init.adapter(tmp_path, distilled=True)
    model = Flux3Klein(
        model_config=ModelConfig.flux3_image_klein(),
        model_path=str(source),
        lora_paths=[adapter],
        lora_scales=[_Init.REQUESTED],
    )
    package = tmp_path / "package"

    with pytest.raises(ValueError, match="save the model without adapters, then load the adapters at run time"):
        model.save_model(str(package))

    assert not package.exists()
    assert isinstance(model.transformer.single_transformer_blocks[3].attn.to_q, LoRALinear)


@pytest.mark.fast
def test_low_ram_drops_the_text_encoder_and_keeps_the_adapted_transformer(tmp_path, monkeypatch):
    source = _Packaging.source(tmp_path, monkeypatch)
    adapter = _Init.adapter(tmp_path, distilled=True)
    model = Flux3Klein(
        model_config=ModelConfig.flux3_image_klein(),
        model_path=str(source),
        lora_paths=[adapter],
        lora_scales=[_Init.REQUESTED],
    )
    before = _Velocity.of(model.transformer, flow_map=True)

    MemorySaver(model=model, keep_transformer=True).call_before_loop(
        seed=1, prompt="a lighthouse", latents=mx.zeros((1, 4, 64)), config=None
    )

    assert model.text_encoder is None
    assert isinstance(model.transformer.single_transformer_blocks[3].attn.to_q, LoRALinear)
    assert mx.array_equal(_Velocity.of(model.transformer, flow_map=True), before)


@pytest.mark.fast
@pytest.mark.parametrize(
    ("tensors", "message"),
    [
        ({"pdd.heads": mx.ones((2, 2, 4))}, "few-step adapter"),
        ({"diffusion_model.single_blocks.0.norm.query_norm.diff": mx.ones((4,))}, "distillation extract"),
    ],
)
def test_a_refused_file_stops_init_before_any_weight_loads(tmp_path, monkeypatch, tensors, message):
    def no_load(**kwargs):
        raise AssertionError("weights were loaded")

    monkeypatch.setattr(WeightLoader, "load", staticmethod(no_load))
    adapter = _Adapter.write(tmp_path / "refused.safetensors", tensors)

    with pytest.raises(LoRAApplicationError, match=message):
        Flux3Klein(model_config=ModelConfig.flux3_image_klein(), model_path="x", lora_paths=[adapter])


@pytest.mark.fast
def test_the_target_time_embedder_is_refused_on_base_before_any_weight_loads(tmp_path, monkeypatch):
    monkeypatch.setattr(WeightLoader, "load", staticmethod(lambda **kwargs: pytest.fail("weights were loaded")))
    down, up = np.ones((2, 64), np.float32), np.ones((64, 2), np.float32)
    adapter = _Adapter.write(
        tmp_path / "flow-map.safetensors", _Adapter.tensors("diffusion_model.ref_time_in.out_layer", down, up)
    )

    with pytest.raises(LoRAApplicationError, match="run it on flux3-image-klein"):
        Flux3Klein(model_config=ModelConfig.flux3_image_klein_base(), model_path="x", lora_paths=[adapter])


@pytest.mark.fast
@pytest.mark.parametrize(
    ("paths", "scales", "message"),
    [([], [1.0], "--lora-scales requires --lora-paths"), (["a", "b"], [1.0], "must match number of LoRA paths")],
)
def test_scales_that_do_not_fit_the_paths_are_refused(tmp_path, monkeypatch, paths, scales, message):
    monkeypatch.setattr(WeightLoader, "load", staticmethod(lambda **kwargs: pytest.fail("weights were loaded")))
    files = [_Adapter.write(tmp_path / f"{name}.safetensors", {"x": mx.ones((1,))}) for name in paths]

    with pytest.raises(LoRAApplicationError, match=message):
        Flux3Klein(model_config=ModelConfig.flux3_image_klein(), model_path="x", lora_paths=files, lora_scales=scales)


@pytest.mark.fast
def test_the_image_metadata_records_the_adapters_and_their_scales(monkeypatch):
    _Tiny.install(monkeypatch)
    model = Flux3Klein(
        model_config=ModelConfig.flux3_image_klein(), lora_paths=["/loras/a.safetensors"], lora_scales=[0.6]
    )

    image = model.generate_image(seed=3, prompt="a lighthouse at dusk", num_inference_steps=2, height=64, width=64)

    metadata = image._get_metadata()
    assert (metadata["lora_paths"], metadata["lora_scales"]) == (["/loras/a.safetensors"], [0.6])


@pytest.mark.fast
def test_the_image_metadata_records_what_each_adapter_file_applied(tmp_path, monkeypatch):
    _Tiny.install(monkeypatch)
    model = Flux3Klein(model_config=ModelConfig.flux3_image_klein())
    recording = model.transformer
    # The adapter is applied as the initializer applies it, to the transformer the tiny model runs.
    model.transformer = recording.inner
    layers = ("single_transformer_blocks.0.attn.to_q", "proj_out")
    modules = dict(model.transformer.named_modules())
    tensors = {}
    for index, path in enumerate(layers):
        down, up = _Adapter.matrices(modules[path], rank=2, seed=index)
        tensors.update(_Adapter.tensors(path, down, up, prefix="transformer."))
    metadata = {"lora_adapter_metadata": json.dumps({"transformer.r": 2, "transformer.lora_alpha": 1})}
    adapter = _Adapter.write(tmp_path / "style.safetensors", tensors, metadata)
    scales, adapter_scales = Flux3Initializer.check_lora(model.model_config, "x", [adapter], [0.6])
    Flux3Initializer.apply_lora(model, [adapter], scales, adapter_scales)
    model.transformer = recording

    image = model.generate_image(seed=3, prompt="a lighthouse at dusk", num_inference_steps=2, height=64, width=64)

    recorded = image._get_metadata()
    assert (recorded["lora_paths"], recorded["lora_scales"]) == ([adapter], [0.6])
    assert recorded["lora_application_reports"] == [
        {
            "requested_path": adapter,
            "resolved_path": adapter,
            "scale": 0.3,
            "role": None,
            "total_key_count": 4,
            "matched_key_count": 4,
            "unmatched_key_count": 0,
            "applied_target_count": 2,
        }
    ]
    assert (recorded["lora_applied_file_count"], recorded["lora_applied_target_count"]) == (1, 2)


@pytest.mark.fast
def test_the_cli_passes_the_adapters_to_the_model(monkeypatch, tmp_path):
    first = _Adapter.write(tmp_path / "first.safetensors", {"x": mx.ones((1,))})
    second = _Adapter.write(tmp_path / "second.safetensors", {"x": mx.ones((1,))})

    _Cli.run(monkeypatch, tmp_path, "--lora-paths", first, second, "--lora-scales", "0.5", "1.5")

    (constructed,) = _FakeFlux3Klein.constructed
    assert (constructed["lora_paths"], constructed["lora_scales"]) == ([first, second], [0.5, 1.5])


@pytest.mark.fast
def test_the_cli_refuses_lora_style(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit):
        _Cli.run(monkeypatch, tmp_path, "--lora-style", "storyboard")

    assert _FakeFlux3Klein.constructed == []
    assert "--lora-style" in capsys.readouterr().err


@pytest.mark.fast
def test_the_cli_reports_a_refused_adapter_and_exits(monkeypatch, tmp_path, capsys):
    class RefusingModel(_FakeFlux3Klein):
        def __init__(self, **kwargs):
            raise LoRAApplicationError("LoRA file x was not loaded: LoKr / DoRA adapters are not supported.")

    adapter = _Adapter.write(tmp_path / "lokr.safetensors", {"x": mx.ones((1,))})

    with pytest.raises(SystemExit) as exited:
        _Cli.run(monkeypatch, tmp_path, "--lora-paths", adapter, model_class=RefusingModel)

    assert exited.value.code == 1
    assert "LoKr / DoRA adapters are not supported" in capsys.readouterr().err


@pytest.mark.fast
def test_a_replay_restores_the_adapters_and_their_scales(monkeypatch, tmp_path):
    adapter = _Adapter.write(tmp_path / "style.safetensors", {"x": mx.ones((1,))})
    metadata = _Replay.metadata(tmp_path, image_paths=None, negative_prompt=None)
    record = json.loads(metadata.read_text())
    metadata.write_text(json.dumps({**record, "lora_paths": [adapter], "lora_scales": [0.6]}))

    args = _Replay.parse(monkeypatch, "-C", str(metadata))
    assert (args.lora_paths, args.lora_scales) == ([adapter], [0.6])

    _Replay.run(monkeypatch, tmp_path, "-C", str(metadata))
    (constructed,) = _FakeFlux3Klein.constructed
    assert (constructed["lora_paths"], constructed["lora_scales"]) == ([adapter], [0.6])


@pytest.mark.fast
@pytest.mark.parametrize("option", [["--lora-paths", "style.safetensors"], ["--lora-scales", "0.5"]])
def test_prepare_still_refuses_lora_for_flux3(tmp_path, monkeypatch, option):
    from mflux.models.flux3.variants import flux3_klein

    monkeypatch.setattr(flux3_klein, "Flux3Klein", lambda **kwargs: pytest.fail("the model was built"))
    adapter = tmp_path / "style.safetensors"
    mx.save_safetensors(str(adapter), {"x": mx.ones((1,))})
    if option[0] == "--lora-paths":
        option = ["--lora-paths", str(adapter)]
    argv = ["mlxgen prepare", "--model", "flux3-image-klein", "--path", str(tmp_path / "out"), *option]

    with patch.object(sys, "argv", argv), pytest.raises(SystemExit):
        save.main()
