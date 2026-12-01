import json
import re
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn
from mlx.utils import tree_flatten
from safetensors.numpy import save_file

from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.lora.layer.fused_linear_lora_layer import FusedLoRALinear
from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear
from mflux.models.common.lora.mapping.lora_loader import LoRAApplicationError, LoRALoader, LoRAStrictLoadError
from mflux.models.flux3.flux3_initializer import Flux3Initializer
from mflux.models.flux3.model.flux3_transformer.flux3_transformer import Flux3Transformer
from mflux.models.flux3.weights.flux3_lora_mapping import Flux3LoRAMapping
from tests.flux3.test_flux3_weights import TINY_TRANSFORMER

FIXTURES = Path(__file__).resolve().parents[1] / "resources" / "flux3_lora_keys"
CASES = json.loads((FIXTURES / "flux3_lora_cases.txt").read_text(encoding="utf-8"))["cases"]
FEW_STEP = "few-step adapter with its own output heads and schedule, not a plain LoRA"
EXTRACT = "distillation extract: use the distilled model flux3-image-klein instead"
# (file, targets read on distilled, targets read on base, or the refusal on both)
FIXTURE_RESULTS = [
    ("ausboss__FLUX-3-Image-Klein-Outpaint-LoRA.keys.txt", 258, 258, None),
    ("pandacooming__FLUX-3-Image-Klein-TrueRelight-LoRA.keys.txt", 258, 258, None),
    ("Muinez__flux3-klein-distil-4step.keys.txt", 271, 271, None),
    ("NoiseToNova__Flux-3-Klein-turbo-pdd-4_8-steps.comfy.keys.txt", None, None, FEW_STEP),
    ("terminusresearch__flux-3-klein-image-distilled-lora-extract.comfy.keys.txt", None, None, EXTRACT),
]


class _Names:
    # An oracle written from the published layouts, independent of the mapping tables.
    BFL_GROUPS = {
        "mode_blocks.image": "content_mode_blocks.image",
        "mode_blocks.image_cond": "content_mode_blocks.image_cond",
        "txt_mode_blocks": "txt_mode_blocks",
        "single_transformer_blocks": "single_blocks",
    }
    BFL_PARTS = {
        "attn.to_q": "q_proj",
        "attn.to_k": "k_proj",
        "attn.to_v": "v_proj",
        "attn.to_out": "attn_out",
        "ff.linear_in": "mlp_in",
        "ff.linear_out": "mlp_out",
    }
    BFL_GLOBALS = {
        "context_embedder": "txt_in",
        "timestep_embedder.linear_1": "time_in.in_layer",
        "timestep_embedder.linear_2": "time_in.out_layer",
        "target_timestep_embedder.linear_1": "ref_time_in.in_layer",
        "target_timestep_embedder.linear_2": "ref_time_in.out_layer",
        "x_embedders.image": "emb_in.image",
        "x_embedders.image_cond": "emb_in.image_cond",
        "early_stream_modulations.image.linear": "early_stream_modulations.image.lin",
        "early_stream_modulations.image_cond.linear": "early_stream_modulations.image_cond.lin",
        "early_stream_modulations.txt.linear": "early_stream_modulations.txt.lin",
        "single_stream_modulations.image.linear": "single_stream_modulations.image.lin",
        "single_stream_modulations.image_cond.linear": "single_stream_modulations.image_cond.lin",
        "single_stream_modulations.txt.linear": "single_stream_modulations.txt.lin",
        "proj_out": "final_layer.image.linear",
        "norm_out.linear": "final_layer.image.adaLN_modulation.1",
    }
    # Black Forest Labs stores this layer's output rows as [shift; scale]; the model holds [scale; shift].
    BFL_SWAPPED = "final_layer.image.adaLN_modulation.1"

    @staticmethod
    def bfl(path: str) -> str:
        if path in _Names.BFL_GLOBALS:
            return _Names.BFL_GLOBALS[path]
        (part,) = [part for part in _Names.BFL_PARTS if path.endswith(f".{part}")]
        group, _, block = path[: -len(part) - 1].rpartition(".")
        return f"{_Names.BFL_GROUPS[group]}.{block}.{_Names.BFL_PARTS[part]}"

    @staticmethod
    def diffusers(path: str) -> str:
        return path.replace(".attn.to_out", ".attn.to_out.0")

    @staticmethod
    def layer_of(transformer: nn.Module) -> dict[str, str]:
        paths = _Adapter.linear_paths(transformer)
        return {**{_Names.diffusers(path): path for path in paths}, **{_Names.bfl(path): path for path in paths}}

    @staticmethod
    def model_delta(name: str, down: np.ndarray, up: np.ndarray) -> np.ndarray:
        up = up.astype(np.float64)
        if name == _Names.BFL_SWAPPED:
            half = up.shape[0] // 2
            up = np.concatenate([up[half:], up[:half]])
        return up @ down.astype(np.float64)


class _Adapter:
    @staticmethod
    def transformer(flow_map: bool) -> Flux3Transformer:
        mx.random.seed(0)
        return Flux3Transformer(**TINY_TRANSFORMER, flow_map=flow_map)

    @staticmethod
    def linear_paths(transformer: nn.Module) -> list[str]:
        return [
            path for path, module in transformer.named_modules() if isinstance(module, (nn.Linear, nn.QuantizedLinear))
        ]

    @staticmethod
    def dims(module: nn.Module) -> tuple[int, int]:
        outputs, inputs = module.weight.shape
        if isinstance(module, nn.QuantizedLinear):
            inputs = inputs * 32 // module.bits
        return outputs, inputs

    @staticmethod
    def matrices(module: nn.Module, rank: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        # Multiples of 1/16 in [-0.25, 0.25]: exact in bfloat16, so the adapter cast loses nothing.
        rng = np.random.default_rng(seed)
        outputs, inputs = _Adapter.dims(module)
        down = rng.integers(-4, 5, size=(rank, inputs)) / 16.0
        up = rng.integers(-4, 5, size=(outputs, rank)) / 16.0
        return down.astype(np.float32), up.astype(np.float32)

    @staticmethod
    def tensors(
        name: str,
        down: np.ndarray,
        up: np.ndarray,
        prefix: str = "",
        suffixes: tuple[str, str] = ("lora_A", "lora_B"),
        alpha: float | None = None,
    ) -> dict[str, mx.array]:
        tensors = {
            f"{prefix}{name}.{suffixes[0]}.weight": mx.array(down),
            f"{prefix}{name}.{suffixes[1]}.weight": mx.array(up),
        }
        if alpha is not None:
            tensors[f"{prefix}{name}.alpha"] = mx.array(alpha, dtype=mx.float32)
        return tensors

    @staticmethod
    def write(path: Path, tensors: dict[str, mx.array], metadata: dict[str, str] | None = None) -> str:
        mx.save_safetensors(str(path), tensors, metadata=metadata or {})
        return str(path)

    @staticmethod
    def apply(transformer: nn.Module, flow_map: bool, paths: list[str], scales: list[float] | None = None):
        holder = type("Holder", (), {})()
        holder.transformer = transformer
        config = ModelConfig.flux3_image_klein() if flow_map else ModelConfig.flux3_image_klein_base()
        scales, adapter_scales = Flux3Initializer.check_lora(config, config.model_name, paths, scales)
        Flux3Initializer.apply_lora(holder, paths, scales, adapter_scales)
        return holder

    @staticmethod
    def delta(layer: nn.Module) -> np.ndarray:
        # The change an adapted layer adds to its base layer's output, as an (outputs, inputs) weight.
        base = layer.linear if isinstance(layer, LoRALinear) else layer.base_linear
        _, inputs = _Adapter.dims(base)
        eye = mx.eye(inputs)
        with mx.stream(mx.cpu):
            change = (layer(eye) - base(eye)).astype(mx.float32)
        return np.array(change).astype(np.float64).T

    @staticmethod
    def adapted(transformer: nn.Module) -> dict[str, nn.Module]:
        return {
            path: module
            for path, module in transformer.named_modules()
            if isinstance(module, (LoRALinear, FusedLoRALinear))
        }

    @staticmethod
    def snapshot(transformer: nn.Module) -> dict[str, np.ndarray]:
        return {key: np.array(value.astype(mx.float32)) for key, value in tree_flatten(transformer.parameters())}

    @staticmethod
    def assert_untouched(transformer: nn.Module, before: dict[str, np.ndarray]) -> None:
        assert not any(isinstance(m, (LoRALinear, FusedLoRALinear)) for _, m in transformer.named_modules())
        after = _Adapter.snapshot(transformer)
        assert after.keys() == before.keys()
        assert all(np.array_equal(after[key], value) for key, value in before.items())


class _Fixture:
    @staticmethod
    def entries(name: str) -> list[tuple[str, tuple[int, ...]]]:
        entries = []
        for line in (FIXTURES / name).read_text(encoding="utf-8").splitlines():
            if not line or line.startswith(("#", " ")) or " " not in line:
                continue
            key, _, rest = line.partition(" ")
            if not rest.split(" ")[0].isupper():
                continue
            shape_text = rest.partition(" ")[2].strip()
            shape = tuple(int(size) for size in shape_text.split("x")) if shape_text else ()
            entries.append((key, shape))
        return entries

    @staticmethod
    def write(path: Path, name: str, transformer: nn.Module, rank: int = 4) -> str:
        # The fixture's keys, with matrices sized for the tiny model; other tensors keep their rank of dimensions.
        entries = _Fixture.entries(name)
        placeholders = {key: mx.zeros((2,) * len(shape)) for key, shape in entries}
        patterns = LoRALoader._build_pattern_mappings(Flux3LoRAMapping.get_mapping())
        _, keys_by_slot, _ = LoRALoader._match_weights(placeholders, patterns)
        slots = {key: slot for slot, keys in keys_by_slot.items() for key in keys}
        modules = dict(transformer.named_modules())
        tensors = {}
        for key, shape in entries:
            if key not in slots or slots[key][1] == "alpha":
                tensors[key] = mx.ones(tuple(min(size, 4) for size in shape)) if shape else mx.array(8.0)
                continue
            target, matrix = slots[key]
            module = modules.get(target)
            outputs, inputs = _Adapter.dims(module) if module is not None else (8, 8)
            tensors[key] = mx.ones((rank, inputs) if matrix == "lora_A" else (outputs, rank)) / 64
        return _Adapter.write(path / name.replace(".keys.txt", ".safetensors"), tensors)


@pytest.mark.fast
@pytest.mark.parametrize(("flow_map", "count"), [(True, 273), (False, 271)])
@pytest.mark.parametrize("layout", ["diffusers", "bfl"])
def test_every_linear_layer_is_a_target_in_both_layouts(tmp_path, flow_map, count, layout):
    transformer = _Adapter.transformer(flow_map)
    paths = _Adapter.linear_paths(transformer)
    assert len(paths) == count
    modules = dict(transformer.named_modules())
    prefix, suffixes, name = {
        "diffusers": ("transformer.", ("lora_A", "lora_B"), _Names.diffusers),
        "bfl": ("diffusion_model.", ("lora_down", "lora_up"), _Names.bfl),
    }[layout]
    tensors, deltas = {}, {}
    for index, path in enumerate(paths):
        # Each layer gets its own matrices: a key read into another layer of the same shape changes the wrong one.
        down, up = _Adapter.matrices(modules[path], rank=2, seed=index)
        tensors.update(_Adapter.tensors(name(path), down, up, prefix=prefix, suffixes=suffixes))
        deltas[path] = _Names.model_delta(name(path), down, up)
    adapter = _Adapter.write(tmp_path / "all.safetensors", tensors)

    model = _Adapter.apply(transformer, flow_map, [adapter], [0.75])

    (report,) = model.lora_application_result.reports
    assert (report.applied_target_count, report.matched_key_count, report.unmatched_key_count) == (count, 2 * count, 0)
    adapted = _Adapter.adapted(transformer)
    assert sorted(adapted) == sorted(paths)
    for path in paths:
        np.testing.assert_allclose(_Adapter.delta(adapted[path]), 0.75 * deltas[path], rtol=0, atol=1e-6, err_msg=path)


@pytest.mark.fast
@pytest.mark.parametrize("flow_map", [True, False])
@pytest.mark.parametrize(("name", "distilled", "base", "refusal"), FIXTURE_RESULTS)
def test_each_published_key_list_is_read_one_key_per_slot_or_refused(
    tmp_path, flow_map, name, distilled, base, refusal
):
    transformer = _Adapter.transformer(flow_map)
    adapter = _Fixture.write(tmp_path, name, transformer)
    entries = _Fixture.entries(name)
    before = _Adapter.snapshot(transformer)

    if refusal is not None:
        with pytest.raises(LoRAApplicationError, match=refusal):
            _Adapter.apply(transformer, flow_map, [adapter])
        _Adapter.assert_untouched(transformer, before)
        return
    model = _Adapter.apply(transformer, flow_map, [adapter])

    (report,) = model.lora_application_result.reports
    assert report.applied_target_count == (distilled if flow_map else base)
    assert (report.matched_key_count, report.unmatched_key_count) == (len(entries), 0)


@pytest.mark.fast
def test_the_fixture_copies_are_the_published_key_lists():
    names = sorted(path.name for path in FIXTURES.glob("*.keys.txt"))

    assert names == sorted(name for name, *_ in FIXTURE_RESULTS)
    for name in names:
        assert _Fixture.entries(name), name


class _Refused:
    # (tensors builder, flow_map, message): each builder receives a valid adapter for one layer.
    @staticmethod
    def cases() -> list[tuple[str, bool, dict, str]]:
        down, up = np.ones((2, 64), np.float32) / 16, np.ones((64, 2), np.float32) / 16
        plain = _Adapter.tensors("diffusion_model.single_blocks.0.q_proj", down, up)
        return [
            ("pdd heads", True, {**plain, "pdd.heads": mx.ones((2, 2, 4))}, FEW_STEP),
            ("3-D proj_out", False, {**plain, "proj_out.weight": mx.ones((2, 2, 4))}, FEW_STEP),
            ("diff", True, {**plain, "diffusion_model.single_blocks.0.norm.query_norm.diff": mx.ones((4,))}, EXTRACT),
            ("delta", True, {**plain, "delta.single_blocks.0.norm.query_norm.scale": mx.ones((4,))}, EXTRACT),
            (
                "set_weight",
                True,
                {**plain, "diffusion_model.ref_time_in.in_layer.set_weight": mx.ones((4, 4))},
                EXTRACT,
            ),
            ("lokr", True, {**plain, "diffusion_model.txt_in.lokr_w1": mx.ones((4, 4))}, "LoKr / DoRA"),
            ("dora", True, {**plain, "diffusion_model.txt_in.dora_scale": mx.ones((1, 4))}, "LoKr / DoRA"),
            ("magnitude", True, {**plain, "transformer.proj_out.lora_magnitude_vector": mx.ones((4,))}, "LoKr / DoRA"),
            (
                "flat",
                True,
                {**plain, "lora_unet_single_blocks_0_q_proj.lora_down.weight": mx.ones((2, 64))},
                "flat kohya",
            ),
            (
                "target time on base",
                False,
                {**plain, **_Adapter.tensors("diffusion_model.ref_time_in.in_layer", down, up)},
                "run it on flux3-image-klein",
            ),
            (
                "target time on base, Diffusers name",
                False,
                {**plain, **_Adapter.tensors("target_timestep_embedder.linear_2", down, up)},
                "run it on flux3-image-klein",
            ),
            (
                "unknown key",
                True,
                {**plain, "diffusion_model.mystery.lora_A.weight": mx.ones((2, 64))},
                "reads two layouts",
            ),
            (
                "slot filled twice",
                True,
                {**plain, **_Adapter.tensors("transformer.single_transformer_blocks.0.attn.to_q", down, up)},
                "give the same layer matrix as another key",
            ),
            (
                "half pair",
                True,
                {"transformer.proj_out.lora_A.weight": mx.ones((2, 64))},
                "lack the other half of their down/up pair",
            ),
            (
                "alpha of two numbers on a later layer",
                True,
                {
                    **plain,
                    **_Adapter.tensors("diffusion_model.single_blocks.1.q_proj", down, up),
                    "diffusion_model.single_blocks.1.q_proj.alpha": mx.array([2.0, 2.0]),
                },
                "hold an alpha that is not one finite positive number",
            ),
            (
                "alpha that is not a number",
                True,
                {**plain, "diffusion_model.single_blocks.0.q_proj.alpha": mx.array(float("nan"))},
                "hold an alpha that is not one finite positive number",
            ),
            (
                "shape misfit",
                True,
                _Adapter.tensors("transformer.proj_out", np.ones((2, 32), np.float32), np.ones((64, 2), np.float32)),
                "shapes do not fit",
            ),
        ]


@pytest.mark.fast
@pytest.mark.parametrize(
    ("label", "flow_map", "tensors", "message"), _Refused.cases(), ids=[case[0] for case in _Refused.cases()]
)
def test_every_refusal_names_its_kind_and_leaves_the_model_untouched(tmp_path, label, flow_map, tensors, message):
    transformer = _Adapter.transformer(flow_map)
    down, up = _Adapter.matrices(transformer.context_embedder, rank=2, seed=1)
    good = _Adapter.write(tmp_path / "good.safetensors", _Adapter.tensors("transformer.context_embedder", down, up))
    refused = _Adapter.write(tmp_path / "refused.safetensors", tensors)
    before = _Adapter.snapshot(transformer)

    # A good file listed first is not applied either: every file is checked before the first layer changes.
    with pytest.raises(LoRAApplicationError, match=message):
        _Adapter.apply(transformer, flow_map, [good, refused])
    _Adapter.assert_untouched(transformer, before)

    # The strict loader alone refuses the same files, by their keys.
    with pytest.raises(LoRAApplicationError):
        LoRALoader.load_and_apply_lora_detailed(
            lora_mapping=Flux3LoRAMapping.get_mapping(),
            transformer=transformer,
            lora_paths=[good, refused],
            strict=True,
        )
    _Adapter.assert_untouched(transformer, before)


@pytest.mark.fast
def test_a_refusal_found_in_the_header_names_the_file_before_any_tensor_is_read(tmp_path):
    adapter = _Adapter.write(tmp_path / "pdd.safetensors", {"pdd.heads": mx.ones((2, 2, 4))})

    with pytest.raises(LoRAApplicationError, match=f"LoRA file {adapter} was not loaded: it is a {FEW_STEP}"):
        Flux3LoRAMapping.check_file(adapter, flow_map=True)


@pytest.mark.fast
@pytest.mark.parametrize("alpha", ["none", "peft metadata", "alpha tensor"])
def test_matrices_of_rank_zero_are_refused_by_their_keys_before_any_layer_changes(tmp_path, alpha):
    name = "transformer.single_transformer_blocks.0.attn.to_q"
    tensors = _Adapter.tensors(
        name,
        np.zeros((0, 64), np.float32),
        np.zeros((64, 0), np.float32),
        alpha=8.0 if alpha == "alpha tensor" else None,
    )
    metadata = {"lora_adapter_metadata": json.dumps({"lora_alpha": 8})} if alpha == "peft metadata" else None
    adapter = _Adapter.write(tmp_path / "rank0.safetensors", tensors, metadata)
    transformer = _Adapter.transformer(flow_map=True)
    before = _Adapter.snapshot(transformer)
    keys = f"{name}.lora_A.weight, {name}.lora_B.weight"

    with pytest.raises(LoRAStrictLoadError, match=f"2 key\\(s\\) hold matrices whose shapes do not fit .*: {keys}"):
        _Adapter.apply(transformer, True, [adapter])
    _Adapter.assert_untouched(transformer, before)

    for strict in (True, False):
        with pytest.raises(LoRAApplicationError, match="do not fit|incompatible"):
            LoRALoader.load_and_apply_lora_detailed(
                lora_mapping=Flux3LoRAMapping.get_mapping(),
                transformer=transformer,
                lora_paths=[adapter],
                strict=strict,
            )
        _Adapter.assert_untouched(transformer, before)


@pytest.mark.fast
def test_an_unmatched_key_lists_the_first_keys_and_the_two_layouts(tmp_path):
    transformer = _Adapter.transformer(True)
    keys = {f"diffusion_model.unknown_{index}.lora_A.weight": mx.ones((2, 4)) for index in range(7)}
    adapter = _Adapter.write(tmp_path / "unknown.safetensors", keys)

    with pytest.raises(LoRAApplicationError) as raised:
        _Adapter.apply(transformer, True, [adapter])

    text = str(raised.value)
    assert "7 key(s) match no layer of this model" in text and "and 2 more" in text
    assert "transformer.single_transformer_blocks.0.attn.to_q.lora_A.weight" in text
    assert "diffusion_model.single_blocks.0.q_proj.lora_down.weight" in text
    assert isinstance(raised.value.__cause__, LoRAStrictLoadError)


@pytest.mark.fast
def test_the_peft_default_infix_is_read(tmp_path):
    transformer = _Adapter.transformer(True)
    down, up = _Adapter.matrices(transformer.proj_out, rank=2, seed=3)
    tensors = {
        "proj_out.lora_A.default.weight": mx.array(down),
        "proj_out.lora_B.default.weight": mx.array(up),
    }
    adapter = _Adapter.write(tmp_path / "peft.safetensors", tensors)

    _Adapter.apply(transformer, True, [adapter])

    assert isinstance(transformer.proj_out, LoRALinear)


@pytest.mark.fast
def test_the_final_modulation_swaps_the_up_halves_only_under_its_black_forest_labs_name(tmp_path):
    transformer = _Adapter.transformer(True)
    down, up = _Adapter.matrices(transformer.norm_out.linear, rank=3, seed=5)
    half = up.shape[0] // 2
    swapped = np.concatenate([up[half:], up[:half]])
    bfl = _Adapter.write(
        tmp_path / "bfl.safetensors", _Adapter.tensors("diffusion_model.final_layer.image.adaLN_modulation.1", down, up)
    )
    diffusers = _Adapter.write(
        tmp_path / "diffusers.safetensors", _Adapter.tensors("transformer.norm_out.linear", down, swapped)
    )

    for path in (bfl, diffusers):
        model = _Adapter.apply(_Adapter.transformer(True), True, [path])
        layer = model.transformer.norm_out.linear
        assert np.array_equal(np.array(layer.lora_A.astype(mx.float32)), down.T)
        # Rows [shift; scale] in the file are [scale; shift] in the model.
        assert np.array_equal(np.array(layer.lora_B.astype(mx.float32)), swapped.T)


@pytest.mark.fast
def test_peft_metadata_that_changes_alpha_per_layer_is_refused_before_any_weight(tmp_path):
    transformer = _Adapter.transformer(True)
    down, up = _Adapter.matrices(transformer.proj_out, rank=2, seed=3)
    metadata = {"lora_adapter_metadata": json.dumps({"transformer.r": 2, "transformer.use_rslora": True})}
    adapter = _Adapter.write(tmp_path / "rs.safetensors", _Adapter.tensors("proj_out", down, up), metadata)
    before = _Adapter.snapshot(transformer)

    with pytest.raises(LoRAApplicationError, match="rsLoRA"):
        _Adapter.apply(transformer, True, [adapter])
    _Adapter.assert_untouched(transformer, before)


class _Case:
    SCALE = 0.75
    # Safetensors type names of the case file; numpy writes every one of them, F64 and BOOL included.
    TYPES = {"F16": np.float16, "F32": np.float32, "F64": np.float64, "I64": np.int64, "BOOL": np.bool_}

    @staticmethod
    def write(tmp_path: Path, case: dict, transformer: nn.Module) -> tuple[str, list[str | None], list[np.ndarray]]:
        layer_of, modules = _Names.layer_of(transformer), dict(transformer.named_modules())
        prefix, (down_suffix, up_suffix) = case["prefix"], case["suffix"]
        ranks = case.get("ranks", [case["rank"]] * len(case["modules"]))
        matrix_type = _Case.TYPES[case.get("matrix_dtype", "F32")]
        alpha_type = _Case.TYPES[case.get("alpha_dtype", "F32")]
        tensors, layers, deltas = {}, [], []
        for index, (name, rank) in enumerate(zip(case["modules"], ranks)):
            layer = layer_of.get(name)
            down, up = _Adapter.matrices(modules[layer or "proj_out"], rank=rank, seed=index)
            tensors[f"{prefix}{name}.{down_suffix}"] = down.astype(matrix_type)
            tensors[f"{prefix}{name}.{up_suffix}"] = up.astype(matrix_type)
            if str(index) in case["alpha"]:
                values = [float(value) for value in case["alpha"][str(index)]]
                tensors[f"{prefix}{name}.alpha"] = np.array(values).astype(alpha_type)
            if "also_with_suffix" in case:
                other_down, other_up = case["also_with_suffix"]
                tensors[f"{prefix}{name}.{other_down}"] = down.astype(matrix_type)
                tensors[f"{prefix}{name}.{other_up}"] = up.astype(matrix_type)
            layers.append(layer)
            deltas.append(_Names.model_delta(name, down, up))
        if "also_with_prefix" in case:
            tensors.update({f"{case['also_with_prefix']}{key[len(prefix) :]}": value for key, value in tensors.items()})
        tensors = {
            key: value for key, value in tensors.items() if not key.endswith(tuple(case.get("drop_keys_ending", ())))
        }
        metadata = {
            key: json.dumps(value) if isinstance(value, dict) else value for key, value in case["metadata"].items()
        }
        path = tmp_path / f"{case['name']}.safetensors"
        save_file(tensors, str(path), metadata=metadata)
        return str(path), layers, deltas


@pytest.mark.fast
@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_each_shared_adapter_case_reads_or_refuses_as_it_states(tmp_path, case):
    transformer = _Adapter.transformer(True)
    adapter, layers, deltas = _Case.write(tmp_path, case, transformer)
    before = _Adapter.snapshot(transformer)
    expect = case["expect"]

    if expect["outcome"] == "refused":
        with pytest.raises(LoRAApplicationError) as raised:
            _Adapter.apply(transformer, True, [adapter], [_Case.SCALE])
        assert expect["about"].lower() in str(raised.value).lower()
        _Adapter.assert_untouched(transformer, before)
        return
    _Adapter.apply(transformer, True, [adapter], [_Case.SCALE])

    adapted = _Adapter.adapted(transformer)
    assert sorted(adapted) == sorted(layers)
    for layer, delta, factor in zip(layers, deltas, expect["factors"]):
        np.testing.assert_allclose(_Adapter.delta(adapted[layer]), _Case.SCALE * factor * delta, rtol=0, atol=1e-6)


TYPED_CASES = [case for case in CASES if "alpha_dtype" in case or "matrix_dtype" in case]


@pytest.mark.fast
@pytest.mark.parametrize("case", TYPED_CASES, ids=[case["name"] for case in TYPED_CASES])
def test_the_tensor_types_are_checked_in_the_header(tmp_path, case):
    adapter, _, _ = _Case.write(tmp_path, case, _Adapter.transformer(True))
    dtype = case.get("alpha_dtype") or case["matrix_dtype"]

    if case["expect"]["outcome"] == "read":
        Flux3LoRAMapping.check_file(adapter, flow_map=True)
        return
    with pytest.raises(
        LoRAApplicationError, match=f"LoRA file {re.escape(adapter)} was not loaded: .* of type {dtype};"
    ):
        Flux3LoRAMapping.check_file(adapter, flow_map=True)
