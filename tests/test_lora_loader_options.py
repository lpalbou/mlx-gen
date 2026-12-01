import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from mflux.models.common.lora.layer.fused_linear_lora_layer import FusedLoRALinear
from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear
from mflux.models.common.lora.mapping.lora_loader import LoRAApplicationError, LoRALoader, LoRAStrictLoadError
from mflux.models.common.lora.mapping.lora_mapping import LoRATarget
from mflux.models.common.lora.mapping.lora_transforms import LoraTransforms
from mflux.models.minimax_h3.weights.h3_lora_mapping import MiniMaxH3LoRAMapping

DIM = 64
RANK = 4

# `__metadata__` of three published FLUX.3 adapters (Diffusers/PEFT layout), copied verbatim from their headers,
# with the shapes of their first down/up pair.
_REAL_HEADERS = {
    "relight": (
        {
            "format": "pt",
            "lora_adapter_metadata": '{\n  "transformer.alora_invocation_tokens": null,\n  "transformer.alpha_pattern": {},\n  "transformer.arrow_config": null,\n  "transformer.auto_mapping": null,\n  "transformer.base_model_name_or_path": null,\n  "transformer.bias": "none",\n  "transformer.corda_config": null,\n  "transformer.ensure_weight_tying": false,\n  "transformer.eva_config": null,\n  "transformer.exclude_modules": null,\n  "transformer.fan_in_fan_out": false,\n  "transformer.inference_mode": false,\n  "transformer.init_lora_weights": "gaussian",\n  "transformer.kasa_config": null,\n  "transformer.layer_replication": null,\n  "transformer.layers_pattern": null,\n  "transformer.layers_to_transform": null,\n  "transformer.loftq_config": {},\n  "transformer.lora_alpha": 32,\n  "transformer.lora_bias": false,\n  "transformer.lora_dropout": 0.0,\n  "transformer.lora_ga_config": null,\n  "transformer.megatron_config": null,\n  "transformer.megatron_core": "megatron.core",\n  "transformer.modules_to_save": null,\n  "transformer.monteclora_config": null,\n  "transformer.peft_type": "LORA",\n  "transformer.peft_version": "0.21.2",\n  "transformer.qalora_group_size": 16,\n  "transformer.r": 32,\n  "transformer.rank_pattern": {},\n  "transformer.revision": null,\n  "transformer.target_modules": [\n    "to_q",\n    "to_v",\n    "to_k",\n    "ff.linear_in",\n    "ff.linear_out",\n    "to_out.0"\n  ],\n  "transformer.target_parameters": null,\n  "transformer.task_type": null,\n  "transformer.trainable_token_indices": null,\n  "transformer.use_bdlora": null,\n  "transformer.use_dora": false,\n  "transformer.use_qalora": false,\n  "transformer.use_rslora": false,\n  "transformer.velora_config": null\n}',
        },
        {
            "transformer.mode_blocks.image.0.attn.to_k.lora_A.weight": (32, 3072),
            "transformer.mode_blocks.image.0.attn.to_k.lora_B.weight": (3072, 32),
        },
    ),
    "akhaliq": (
        {
            "lora_adapter_metadata": '{\n  "transformer.alora_invocation_tokens": null,\n  "transformer.alpha_pattern": {},\n  "transformer.arrow_config": null,\n  "transformer.auto_mapping": null,\n  "transformer.base_model_name_or_path": null,\n  "transformer.bias": "none",\n  "transformer.corda_config": null,\n  "transformer.ensure_weight_tying": false,\n  "transformer.eva_config": null,\n  "transformer.exclude_modules": null,\n  "transformer.fan_in_fan_out": false,\n  "transformer.inference_mode": false,\n  "transformer.init_lora_weights": "gaussian",\n  "transformer.kasa_config": null,\n  "transformer.layer_replication": null,\n  "transformer.layers_pattern": null,\n  "transformer.layers_to_transform": null,\n  "transformer.loftq_config": {},\n  "transformer.lora_alpha": 16,\n  "transformer.lora_bias": false,\n  "transformer.lora_dropout": 0.0,\n  "transformer.lora_ga_config": null,\n  "transformer.megatron_config": null,\n  "transformer.megatron_core": "megatron.core",\n  "transformer.modules_to_save": null,\n  "transformer.monteclora_config": null,\n  "transformer.peft_type": "LORA",\n  "transformer.peft_version": "0.21.2",\n  "transformer.qalora_group_size": 16,\n  "transformer.r": 16,\n  "transformer.rank_pattern": {},\n  "transformer.revision": null,\n  "transformer.target_modules": [\n    "to_q",\n    "to_out.0",\n    "to_v",\n    "ff.linear_out",\n    "ff.linear_in",\n    "to_k"\n  ],\n  "transformer.target_parameters": null,\n  "transformer.task_type": null,\n  "transformer.trainable_token_indices": null,\n  "transformer.use_bdlora": null,\n  "transformer.use_dora": false,\n  "transformer.use_qalora": false,\n  "transformer.use_rslora": false,\n  "transformer.velora_config": null\n}',
            "format": "pt",
        },
        {
            "transformer.mode_blocks.image.0.attn.to_k.lora_A.weight": (16, 3072),
            "transformer.mode_blocks.image.0.attn.to_k.lora_B.weight": (3072, 16),
        },
    ),
    "tarot": (
        {
            "lora_adapter_metadata": '{\n  "transformer.alora_invocation_tokens": null,\n  "transformer.alpha_pattern": {},\n  "transformer.arrow_config": null,\n  "transformer.auto_mapping": null,\n  "transformer.base_model_name_or_path": null,\n  "transformer.bias": "none",\n  "transformer.corda_config": null,\n  "transformer.ensure_weight_tying": false,\n  "transformer.eva_config": null,\n  "transformer.exclude_modules": null,\n  "transformer.fan_in_fan_out": false,\n  "transformer.inference_mode": false,\n  "transformer.init_lora_weights": "gaussian",\n  "transformer.layer_replication": null,\n  "transformer.layers_pattern": null,\n  "transformer.layers_to_transform": null,\n  "transformer.loftq_config": {},\n  "transformer.lora_alpha": 16,\n  "transformer.lora_bias": false,\n  "transformer.lora_dropout": 0.0,\n  "transformer.megatron_config": null,\n  "transformer.megatron_core": "megatron.core",\n  "transformer.modules_to_save": null,\n  "transformer.peft_type": "LORA",\n  "transformer.peft_version": "0.18.1",\n  "transformer.qalora_group_size": 16,\n  "transformer.r": 16,\n  "transformer.rank_pattern": {},\n  "transformer.revision": null,\n  "transformer.target_modules": [\n    "ff.linear_out",\n    "to_q",\n    "to_out.0",\n    "to_v",\n    "ff.linear_in",\n    "to_k"\n  ],\n  "transformer.target_parameters": null,\n  "transformer.task_type": null,\n  "transformer.trainable_token_indices": null,\n  "transformer.use_dora": false,\n  "transformer.use_qalora": false,\n  "transformer.use_rslora": false\n}',
            "format": "pt",
        },
        {
            "transformer.mode_blocks.image.0.attn.to_k.lora_A.weight": (16, 3072),
            "transformer.mode_blocks.image.0.attn.to_k.lora_B.weight": (3072, 16),
        },
    ),
}


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(DIM, DIM, bias=False)


class _TinyModel(nn.Module):
    def __init__(self, quantized: bool = False, dtype: mx.Dtype = mx.float32):
        super().__init__()
        self.blocks = [_Block(), _Block()]
        self.head = nn.Linear(DIM, DIM // 2, bias=False)
        if dtype != mx.float32:
            self.set_dtype(dtype)
        if quantized:
            nn.quantize(self, group_size=32, bits=4)

    def __call__(self, x: mx.array) -> mx.array:
        for block in self.blocks:
            x = x + block.proj(x)
        return self.head(x)


def _mapping() -> list[LoRATarget]:
    return [
        LoRATarget(
            model_path="blocks.{block}.proj",
            possible_up_patterns=["blocks.{block}.proj.lora_B.weight", "blocks.{block}.proj.lora_up.weight"],
            possible_down_patterns=["blocks.{block}.proj.lora_A.weight", "blocks.{block}.proj.lora_down.weight"],
            possible_alpha_patterns=["blocks.{block}.proj.alpha"],
        ),
        LoRATarget(
            model_path="head",
            possible_up_patterns=["head.lora_B.weight"],
            possible_down_patterns=["head.lora_A.weight"],
        ),
        LoRATarget(
            model_path="ghost",
            possible_up_patterns=["ghost.lora_B.weight"],
            possible_down_patterns=["ghost.lora_A.weight"],
        ),
    ]


def _pair(name: str, out_dims: int = DIM, in_dims: int = DIM, rank: int = RANK, seed: int = 0) -> dict:
    key = mx.random.key(seed)
    down_key, up_key = mx.random.split(key)
    return {
        f"{name}.lora_A.weight": mx.random.normal((rank, in_dims), key=down_key) * 0.1,
        f"{name}.lora_B.weight": mx.random.normal((out_dims, rank), key=up_key) * 0.1,
    }


def _clean_weights(seed: int = 0) -> dict:
    weights = {**_pair("blocks.0.proj", seed=seed), **_pair("blocks.1.proj", seed=seed + 1)}
    weights.update(_pair("head", out_dims=DIM // 2, seed=seed + 2))
    weights["blocks.1.proj.alpha"] = mx.array(2.0)
    return weights


def _save(path: Path, weights: dict, metadata: dict | None = None) -> str:
    mx.save_safetensors(str(path), weights, metadata=metadata or {})
    return str(path)


def _twin_models(quantized: bool, dtype: mx.Dtype = mx.float32) -> tuple[_TinyModel, _TinyModel]:
    mx.random.seed(7)
    first = _TinyModel(quantized=quantized, dtype=dtype)
    second = _TinyModel(quantized=quantized, dtype=dtype)
    second.update(first.parameters())
    mx.eval(first.parameters(), second.parameters())
    return first, second


def _snapshot(model: nn.Module) -> tuple[dict, dict]:
    modules = {"blocks.0.proj": model.blocks[0].proj, "blocks.1.proj": model.blocks[1].proj, "head": model.head}
    arrays = {name: np.array(value.astype(mx.float32)) for name, value in tree_flatten(model.parameters())}
    return modules, arrays


def _assert_untouched(model: nn.Module, before: tuple[dict, dict]) -> None:
    modules, arrays = _snapshot(model)
    for name, module in before[0].items():
        assert modules[name] is module, name
        assert not isinstance(module, (LoRALinear, FusedLoRALinear)), name
    assert arrays.keys() == before[1].keys()
    for name, value in arrays.items():
        assert np.array_equal(value, before[1][name]), name


def _load(model: nn.Module, paths: list[str], **options):
    return LoRALoader.load_and_apply_lora_detailed(
        lora_mapping=_mapping(), transformer=model, lora_paths=paths, lora_scales=[0.8] * len(paths), **options
    )


def _bad_files() -> dict[str, tuple[str, dict]]:
    duplicate = _clean_weights()
    duplicate["blocks.0.proj.lora_down.weight"] = duplicate["blocks.0.proj.lora_A.weight"] * 2
    incomplete = _clean_weights()
    del incomplete["blocks.1.proj.lora_B.weight"]
    misfit = _clean_weights()
    misfit["head.lora_A.weight"] = mx.zeros((RANK, DIM + 32))
    prefixed = _clean_weights()
    prefixed["base_model.model.blocks.0.proj.lora_A.weight"] = prefixed["blocks.0.proj.lora_A.weight"] * 2
    named = _clean_weights()
    named["blocks.0.proj.lora_A.other.weight"] = named.pop("blocks.0.proj.lora_A.weight")
    named["blocks.0.proj.lora_A.default.weight"] = named["blocks.0.proj.lora_A.other.weight"] * 2
    return {
        "unmatched": (
            LoRAStrictLoadError.UNMATCHED,
            {**_clean_weights(), "blocks.0.norm.lora_A.weight": mx.zeros((1,))},
        ),
        "duplicate": (LoRAStrictLoadError.DUPLICATE_SLOT, duplicate),
        "incomplete": (LoRAStrictLoadError.INCOMPLETE_PAIR, incomplete),
        "missing": (LoRAStrictLoadError.MISSING_TARGET, {**_clean_weights(), **_pair("ghost")}),
        "misfit": (LoRAStrictLoadError.SHAPE_MISMATCH, misfit),
        "prefixed": (LoRAStrictLoadError.DUPLICATE_SLOT, prefixed),
        "named": (LoRAStrictLoadError.DUPLICATE_SLOT, named),
        "alpha of two numbers": (
            LoRAStrictLoadError.BAD_ALPHA,
            {**_clean_weights(), "blocks.1.proj.alpha": mx.ones((2,))},
        ),
        "alpha zero": (LoRAStrictLoadError.BAD_ALPHA, {**_clean_weights(), "blocks.1.proj.alpha": mx.array(0.0)}),
        "alpha not a number": (
            LoRAStrictLoadError.BAD_ALPHA,
            {**_clean_weights(), "blocks.1.proj.alpha": mx.array(float("nan"))},
        ),
    }


@pytest.mark.fast
@pytest.mark.parametrize("quantized", [False, True], ids=["float", "quantized"])
@pytest.mark.parametrize("case", list(_bad_files()))
def test_strict_refusal_leaves_the_model_untouched(tmp_path, quantized, case):
    kind, weights = _bad_files()[case]
    clean = _save(tmp_path / "clean.safetensors", _clean_weights(seed=10))
    bad = _save(tmp_path / "bad.safetensors", weights)
    model, _ = _twin_models(quantized)
    before = _snapshot(model)

    # The clean file comes first: strict loading must not apply it either.
    with pytest.raises(LoRAStrictLoadError) as refusal:
        _load(model, [clean, bad], strict=True)

    assert refusal.value.kind == kind
    assert refusal.value.path == bad
    assert bad in str(refusal.value)
    assert isinstance(refusal.value, ValueError)
    _assert_untouched(model, before)


@pytest.mark.fast
def test_strict_refusal_names_count_and_first_five_keys(tmp_path):
    weights = _clean_weights()
    extra = [f"blocks.0.extra{index}.lora_A.weight" for index in range(7)]
    weights.update({key: mx.zeros((1,)) for key in extra})
    path = _save(tmp_path / "extra.safetensors", weights)

    with pytest.raises(LoRAStrictLoadError) as refusal:
        _load(_TinyModel(), [path], strict=True)

    message = str(refusal.value)
    assert message.startswith(f"LoRA file {path} was not loaded: 7 key(s) match no layer of this model: ")
    assert ", ".join(sorted(extra)[:5]) in message
    assert message.endswith(", and 2 more.")


@pytest.mark.fast
def test_strict_refusal_lists_both_keys_of_a_duplicated_slot(tmp_path):
    _, weights = _bad_files()["duplicate"]
    path = _save(tmp_path / "duplicate.safetensors", weights)

    with pytest.raises(LoRAStrictLoadError) as refusal:
        _load(_TinyModel(), [path], strict=True)

    message = str(refusal.value)
    assert "2 key(s) give the same layer matrix" in message
    assert "blocks.0.proj.lora_A.weight" in message and "blocks.0.proj.lora_down.weight" in message


@pytest.mark.fast
@pytest.mark.parametrize(
    ("case", "keys"),
    [
        ("prefixed", {"blocks.0.proj.lora_A.weight", "base_model.model.blocks.0.proj.lora_A.weight"}),
        ("named", {"blocks.0.proj.lora_A.default.weight", "blocks.0.proj.lora_A.other.weight"}),
    ],
)
def test_strict_refusal_names_the_file_keys_that_meet_on_one_slot(tmp_path, case, keys):
    _, weights = _bad_files()[case]
    path = _save(tmp_path / f"{case}.safetensors", weights)

    with pytest.raises(LoRAStrictLoadError) as refusal:
        _load(_TinyModel(), [path], strict=True)

    message = str(refusal.value)
    assert f"{len(keys)} key(s) give the same layer matrix" in message
    assert all(key in message for key in keys)


@pytest.mark.fast
def test_default_load_keeps_reading_keys_that_meet_on_one_slot(tmp_path):
    _, weights = _bad_files()["prefixed"]
    path = _save(tmp_path / "prefixed.safetensors", weights)
    model = _TinyModel()

    result = _load(model, [path])

    assert result.reports[0].applied_target_count == 3


@pytest.mark.fast
@pytest.mark.parametrize("quantized", [False, True], ids=["float", "quantized"])
def test_strict_success_equals_the_default_load(tmp_path, quantized):
    first = _save(tmp_path / "first.safetensors", _clean_weights(seed=0))
    second = _save(tmp_path / "second.safetensors", _clean_weights(seed=20))
    default_model, strict_model = _twin_models(quantized)

    default_result = _load(default_model, [first, second])
    strict_result = _load(strict_model, [first, second], strict=True)

    assert strict_result == default_result
    assert isinstance(strict_model.blocks[0].proj, FusedLoRALinear)
    x = mx.random.normal((3, DIM), key=mx.random.key(3))
    assert np.array_equal(np.array(strict_model(x)), np.array(default_model(x)))


@pytest.mark.fast
def test_default_load_keeps_warning_and_last_key_wins(tmp_path, capsys):
    _, duplicate = _bad_files()["duplicate"]
    duplicate["blocks.0.unknown.lora_A.weight"] = mx.zeros((1,))
    path = _save(tmp_path / "loose.safetensors", duplicate)
    model = _TinyModel()

    result = _load(model, [path])

    assert result.reports[0].unmatched_key_count == 1
    assert "1 unmatched keys in LoRA file" in capsys.readouterr().out
    # The key read last for the slot silently replaces the other one.
    order = [key for key in mx.load(path) if key.startswith("blocks.0.proj.lora_")]
    last = [key for key in order if key in ("blocks.0.proj.lora_A.weight", "blocks.0.proj.lora_down.weight")][-1]
    assert np.array_equal(np.array(model.blocks[0].proj.lora_A), np.array(duplicate[last].T))


@pytest.mark.fast
def test_strict_mode_runs_the_state_dict_transform(tmp_path):
    renamed = {key.replace("blocks.0.", "layers.0."): value for key, value in _clean_weights().items()}
    path = _save(tmp_path / "renamed.safetensors", renamed)
    seen = []

    def rename(weights, transformer):
        seen.append(transformer)
        return {key.replace("layers.0.", "blocks.0."): value for key, value in weights.items()}

    model = _TinyModel()
    result = _load(model, [path], strict=True, state_dict_transform=rename)

    assert seen == [model]
    assert result.reports[0].applied_target_count == 3
    assert isinstance(model.blocks[0].proj, LoRALinear)


@pytest.mark.fast
def test_strict_mode_refusal_from_the_state_dict_transform_leaves_the_model_untouched(tmp_path):
    clean = _save(tmp_path / "clean.safetensors", _clean_weights())
    refused = _save(tmp_path / "refused.safetensors", {**_clean_weights(), "pdd.heads.0": mx.zeros((2,))})

    def refuse_heads(weights, transformer):
        if any(key.startswith("pdd.") for key in weights):
            raise LoRAApplicationError("A few-step adapter with its own output heads is not a LoRA.")
        return weights

    model = _TinyModel()
    before = _snapshot(model)
    with pytest.raises(LoRAApplicationError, match="own output heads"):
        _load(model, [clean, refused], strict=True, state_dict_transform=refuse_heads)
    _assert_untouched(model, before)


@pytest.mark.fast
@pytest.mark.parametrize("strict", [True, False], ids=["strict", "default"])
@pytest.mark.parametrize("alpha", [None, 2.0], ids=["no-alpha", "alpha"])
def test_matrices_of_rank_zero_are_refused_before_any_layer_changes(tmp_path, strict, alpha):
    weights = {**_pair("blocks.0.proj"), **_pair("blocks.1.proj", rank=0)}
    if alpha is not None:
        weights["blocks.1.proj.alpha"] = mx.array(alpha)
    path = _save(tmp_path / "rank0.safetensors", weights)
    model = _TinyModel()
    before = _snapshot(model)

    with pytest.raises(LoRAApplicationError, match="blocks.1.proj") as refusal:
        _load(model, [path], strict=strict)
    if strict:
        assert refusal.value.kind == LoRAStrictLoadError.SHAPE_MISMATCH
        _assert_untouched(model, before)


@pytest.mark.fast
@pytest.mark.parametrize("quantized", [False, True], ids=["float", "quantized"])
def test_adapter_dtype_keeps_a_bfloat16_layer_bfloat16(tmp_path, quantized):
    path = _save(tmp_path / "f32.safetensors", _clean_weights())
    promoted, kept = _twin_models(quantized, dtype=mx.bfloat16)
    x = mx.random.normal((2, DIM), key=mx.random.key(5)).astype(mx.bfloat16)

    _load(promoted, [path])
    _load(kept, [path], adapter_dtype=mx.bfloat16)

    assert promoted(x).dtype == mx.float32
    assert kept(x).dtype == mx.bfloat16
    layer = kept.blocks[1].proj
    assert layer.lora_A.dtype == mx.bfloat16 and layer.lora_B.dtype == mx.bfloat16
    assert np.allclose(np.array(kept(x).astype(mx.float32)), np.array(promoted(x)), atol=0.1, rtol=0.05)


@pytest.mark.fast
def test_adapter_dtype_keeps_the_alpha_factor(tmp_path):
    path = _save(tmp_path / "alpha.safetensors", _clean_weights())
    model = _TinyModel()

    _load(model, [path], adapter_dtype=mx.float16)

    stored = _clean_weights()["blocks.1.proj.lora_B.weight"].T * (2.0 / RANK)
    assert model.blocks[1].proj.lora_B.dtype == mx.float16
    assert np.allclose(np.array(model.blocks[1].proj.lora_B.astype(mx.float32)), np.array(stored), atol=1e-3)


@pytest.mark.fast
@pytest.mark.parametrize("rows", [2, 6, 64])
def test_swap_row_halves_matches_numpy(rows):
    matrix = np.random.default_rng(rows).standard_normal((rows, 5)).astype(np.float32)

    swapped = LoraTransforms.swap_row_halves(mx.array(matrix))

    assert np.array_equal(np.array(swapped), np.concatenate([matrix[rows // 2 :], matrix[: rows // 2]], axis=0))


@pytest.mark.fast
def test_swap_row_halves_refuses_an_odd_row_count():
    with pytest.raises(LoRAApplicationError, match="even row count, got 5"):
        LoraTransforms.swap_row_halves(mx.zeros((5, 2)))


@pytest.mark.fast
def test_minimax_h3_swap_keeps_its_result_and_message():
    matrix = mx.arange(24, dtype=mx.float32).reshape(8, 3)

    assert np.array_equal(
        np.array(MiniMaxH3LoRAMapping.swap_row_halves(matrix)), np.array(LoraTransforms.swap_row_halves(matrix))
    )
    with pytest.raises(LoRAApplicationError, match="MiniMax-H3 SwiGLU LoRA up-projection needs an even row count"):
        MiniMaxH3LoRAMapping.swap_row_halves(mx.zeros((3, 2)))


def _peft(fields: dict, component: str = "transformer") -> dict:
    prefix = f"{component}." if component else ""
    return {"format": "pt", "lora_adapter_metadata": json.dumps({f"{prefix}{k}": v for k, v in fields.items()})}


def _alpha_scale(path: str) -> float:
    metadata, tensor_shapes, _ = LoRALoader.read_header(path)
    return LoRALoader.alpha_scale_from_header(metadata, tensor_shapes, source=path)


_PEFT_DEFAULTS = {"alpha_pattern": {}, "rank_pattern": {}, "use_rslora": False, "use_dora": False}


@pytest.mark.fast
@pytest.mark.parametrize(
    ("metadata", "extra", "expected"),
    [
        ({}, {}, 1.0),
        ({"format": "pt"}, {}, 1.0),
        ({"alpha": "8"}, {}, 1.0),
        (_peft({**_PEFT_DEFAULTS, "lora_alpha": 16, "r": 4}), {}, 4.0),
        (_peft({**_PEFT_DEFAULTS, "lora_alpha": 2, "r": 4}, component=""), {}, 0.5),
        (_peft({**_PEFT_DEFAULTS, "lora_alpha": 16}), {}, 4.0),
        (_peft({**_PEFT_DEFAULTS, "r": 4}), {}, 1.0),
        (_peft({**_PEFT_DEFAULTS, "lora_alpha": 2, "r": 4}, component="unet"), {}, 1.0),
        (_peft({**_PEFT_DEFAULTS, "lora_alpha": 16, "r": 4}, component="text_encoder"), {}, 1.0),
        (_peft({**_PEFT_DEFAULTS, "lora_alpha": 16, "r": 4}), {"blocks.0.proj.alpha": mx.array(4.0)}, 1.0),
        ({"lora_adapter_metadata": "{not json"}, {"blocks.0.proj.alpha": mx.array(4.0)}, 1.0),
    ],
    ids=[
        "none",
        "format-only",
        "flat-alpha",
        "peft-transformer",
        "peft-bare",
        "peft-alpha-over-tensor-rank",
        "peft-rank-only",
        "peft-unet",
        "peft-other-component",
        "peft-with-alpha-tensors",
        "malformed-with-alpha-tensors",
    ],
)
def test_alpha_scale_from_header(tmp_path, metadata, extra, expected):
    weights = {**_pair("blocks.0.proj"), **_pair("head", out_dims=DIM // 2), **extra}
    path = _save(tmp_path / "adapter.safetensors", weights, metadata)

    assert _alpha_scale(path) == pytest.approx(expected)


@pytest.mark.fast
@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"alpha_pattern": {"blocks.0.proj": 8}}, "alpha_pattern"),
        ({"rank_pattern": {"blocks.0.proj": 8}}, "rank_pattern"),
        ({"use_rslora": True}, "use_rslora"),
        ({"use_dora": True}, "use_dora"),
        ({"r": 8}, "declares r = 8 in lora_adapter_metadata, but its down matrices have rank 4"),
        ({"lora_alpha": 0}, "lora_alpha = 0 in lora_adapter_metadata; it must be a finite positive number"),
        ({"lora_alpha": -4}, "lora_alpha = -4 in lora_adapter_metadata; it must be a finite positive number"),
        ({"lora_alpha": "many"}, "lora_alpha = 'many' in lora_adapter_metadata; it must be a finite positive number"),
    ],
)
def test_alpha_scale_from_header_refuses(tmp_path, fields, message):
    metadata = _peft({**_PEFT_DEFAULTS, "lora_alpha": 16, "r": 4, **fields})
    path = _save(tmp_path / "adapter.safetensors", _pair("blocks.0.proj"), metadata)

    with pytest.raises(LoRAApplicationError, match=message):
        _alpha_scale(path)


@pytest.mark.fast
def test_alpha_scale_from_header_refuses_one_lora_alpha_over_mixed_ranks(tmp_path):
    weights = {**_pair("blocks.0.proj", rank=4), **_pair("blocks.1.proj", rank=8)}
    path = _save(tmp_path / "mixed.safetensors", weights, _peft({**_PEFT_DEFAULTS, "lora_alpha": 8}))

    with pytest.raises(LoRAApplicationError, match="needs one rank for all its down matrices; found rank"):
        _alpha_scale(path)


@pytest.mark.fast
def test_alpha_scale_from_header_refuses_malformed_metadata(tmp_path):
    path = _save(tmp_path / "broken.safetensors", _pair("blocks.0.proj"), {"lora_adapter_metadata": "{not json"})

    with pytest.raises(LoRAApplicationError, match="not valid JSON"):
        _alpha_scale(path)


@pytest.mark.fast
@pytest.mark.parametrize(
    "metadata",
    [{}, _peft({"lora_alpha": 8}), _peft({"lora_alpha": 8, "r": 0})],
    ids=["none", "peft-alpha", "peft-alpha-and-r"],
)
def test_alpha_scale_from_header_refuses_matrices_of_rank_zero_by_their_keys(tmp_path, metadata):
    path = _save(tmp_path / "rank0.safetensors", {**_pair("blocks.0.proj", rank=0), **_pair("head")}, metadata)

    with pytest.raises(LoRAStrictLoadError, match=r"2 key\(s\) hold matrices whose shapes do not fit") as refusal:
        _alpha_scale(path)
    assert refusal.value.kind == LoRAStrictLoadError.SHAPE_MISMATCH
    assert str(refusal.value).endswith(": blocks.0.proj.lora_A.weight, blocks.0.proj.lora_B.weight.")


@pytest.mark.fast
@pytest.mark.parametrize("name", ["relight", "akhaliq", "tarot"])
def test_alpha_scale_of_published_peft_headers(name):
    metadata, tensor_shapes = _REAL_HEADERS[name]
    config = {key.rpartition(".")[2]: value for key, value in json.loads(metadata["lora_adapter_metadata"]).items()}

    scale = LoRALoader.alpha_scale_from_header(metadata, tensor_shapes, source=name)

    assert scale == pytest.approx(config["lora_alpha"] / config["r"])
    assert scale == 1.0
