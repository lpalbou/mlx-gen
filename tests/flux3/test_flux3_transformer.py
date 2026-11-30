import json
from pathlib import Path

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten

from mflux.models.common.config.model_config import ModelConfig
from mflux.models.flux2.model.flux2_transformer.attention import Flux2Attention
from mflux.models.flux3.model import Flux3Transformer
from mflux.models.flux3.model.flux3_transformer.flux3_block import Flux3Block

TINY = {
    "in_channels": 16,
    "cond_in_channels": 16,
    "attention_head_dim": 8,
    "num_attention_heads": 2,
    "joint_attention_dim": 32,
    "timestep_channels": 32,
    "axes_dims_rope": (2, 2, 2, 2),
}

# The transformer tensors of the published checkpoints, as Diffusers names them.
CHECKPOINT_TOP_LEVEL = [
    "context_embedder.weight",
    "early_stream_modulations.image.linear.weight",
    "early_stream_modulations.image_cond.linear.weight",
    "early_stream_modulations.txt.linear.weight",
    "norm_out.linear.weight",
    "proj_out.weight",
    "single_stream_modulations.image.linear.weight",
    "single_stream_modulations.image_cond.linear.weight",
    "single_stream_modulations.txt.linear.weight",
    "timestep_embedder.linear_1.weight",
    "timestep_embedder.linear_2.weight",
    "x_embedders.image.weight",
    "x_embedders.image_cond.weight",
]
CHECKPOINT_TARGET_TIME = ["target_timestep_embedder.linear_1.weight", "target_timestep_embedder.linear_2.weight"]
CHECKPOINT_BLOCK = [
    "attn.norm_k.weight",
    "attn.norm_q.weight",
    "attn.to_k.weight",
    "attn.to_out.0.weight",
    "attn.to_q.weight",
    "attn.to_v.weight",
    "ff.linear_in.weight",
    "ff.linear_out.weight",
]
CACHED_INDEX_GLOB = "models--black-forest-labs--flux-3-image-klein/snapshots/*/transformer/diffusion_pytorch_model.safetensors.index.json"  # fmt: off


class _Inputs:
    @staticmethod
    def image_ids(h: int, w: int, layer: int) -> mx.array:
        rows = mx.repeat(mx.arange(h, dtype=mx.float32), w) * 0.5
        cols = mx.tile(mx.arange(w, dtype=mx.float32), h) * 0.5
        zeros = mx.zeros((h * w,), dtype=mx.float32)
        return mx.stack([zeros, rows, cols, mx.full((h * w,), layer, dtype=mx.float32)], axis=-1)

    @staticmethod
    def text_ids(length: int) -> mx.array:
        zeros = mx.zeros((length,), dtype=mx.float32)
        return mx.stack([zeros, zeros, zeros, mx.arange(length, dtype=mx.float32)], axis=-1)

    @staticmethod
    def call(model: Flux3Transformer, with_references: bool, seed: int = 0, **overrides) -> mx.array:
        key = mx.random.key(seed)
        k_img, k_txt, k_ref = mx.random.split(key, 3)
        kwargs = {
            "hidden_states": mx.random.normal((1, 12, 16), key=k_img),
            "img_ids": _Inputs.image_ids(3, 4, 0),
            "encoder_hidden_states": mx.random.normal((1, 5, 32), key=k_txt),
            "txt_ids": _Inputs.text_ids(5),
            "timestep": mx.array([0.7], dtype=mx.float32),
            "target_timestep": mx.array([0.4], dtype=mx.float32) if model.flow_map else None,
        }
        if with_references:
            kwargs["cond_hidden_states"] = mx.random.normal((1, 8, 16), key=k_ref)
            kwargs["cond_ids"] = mx.concatenate([_Inputs.image_ids(2, 2, -1), _Inputs.image_ids(2, 2, -2)], axis=0)
        kwargs.update(overrides)
        return model(**kwargs)

    @staticmethod
    def parameter_names(model: Flux3Transformer) -> list[str]:
        return sorted(name for name, _ in tree_flatten(model.parameters()))

    @staticmethod
    def checkpoint_names(flow_map: bool, num_layers: int = 5, num_single_layers: int = 28) -> list[str]:
        prefixes = [f"mode_blocks.{mode}.{i}" for mode in ("image", "image_cond") for i in range(num_layers)]
        prefixes += [f"txt_mode_blocks.{i}" for i in range(num_layers)]
        prefixes += [f"single_transformer_blocks.{i}" for i in range(num_single_layers)]
        names = CHECKPOINT_TOP_LEVEL + (CHECKPOINT_TARGET_TIME if flow_map else [])
        names += [f"{prefix}.{suffix}" for prefix in prefixes for suffix in CHECKPOINT_BLOCK]
        return sorted(names)

    @staticmethod
    def as_module_name(checkpoint_name: str) -> str:
        return checkpoint_name.replace("attn.to_out.0.", "attn.to_out.")


@pytest.mark.fast
@pytest.mark.parametrize("flow_map", [True, False])
@pytest.mark.parametrize("with_references", [False, True])
def test_velocity_has_the_shape_of_the_image_tokens(flow_map, with_references):
    model = Flux3Transformer(num_layers=1, num_single_layers=2, flow_map=flow_map, **TINY)
    velocity = _Inputs.call(model, with_references)
    mx.eval(velocity)
    assert velocity.shape == (1, 12, 16)
    assert bool(mx.all(mx.isfinite(velocity)))


@pytest.mark.fast
def test_target_timestep_must_match_the_flow_map_setting():
    distilled = Flux3Transformer(num_layers=1, num_single_layers=1, flow_map=True, **TINY)
    base = Flux3Transformer(num_layers=1, num_single_layers=1, flow_map=False, **TINY)
    with pytest.raises(ValueError, match="target_timestep"):
        _Inputs.call(distilled, False, target_timestep=None)
    with pytest.raises(ValueError, match="target_timestep"):
        _Inputs.call(base, False, target_timestep=mx.array([0.4], dtype=mx.float32))


@pytest.mark.fast
def test_reference_tokens_need_their_ids():
    model = Flux3Transformer(num_layers=1, num_single_layers=1, **TINY)
    with pytest.raises(ValueError, match="cond_ids"):
        _Inputs.call(model, True, cond_ids=None)


@pytest.mark.fast
def test_base_build_has_no_target_timestep_embedder():
    base = Flux3Transformer(num_layers=1, num_single_layers=1, flow_map=False, **TINY)
    distilled = Flux3Transformer(num_layers=1, num_single_layers=1, flow_map=True, **TINY)
    assert base.target_timestep_embedder is None
    assert not any(name.startswith("target_timestep_embedder.") for name in _Inputs.parameter_names(base))
    assert "target_timestep_embedder.linear_1.weight" in _Inputs.parameter_names(distilled)


@pytest.mark.fast
def test_changing_a_reference_token_changes_the_velocity():
    model = Flux3Transformer(num_layers=1, num_single_layers=2, **TINY)
    references = mx.random.normal((1, 8, 16), key=mx.random.key(3))
    changed = mx.concatenate([references[:, :5], references[:, 5:6] + 1.0, references[:, 6:]], axis=1)
    first = _Inputs.call(model, True, cond_hidden_states=references)
    second = _Inputs.call(model, True, cond_hidden_states=changed)
    assert float(mx.max(mx.abs(first - second))) > 1e-4


@pytest.mark.fast
def test_the_target_time_changes_the_velocity_of_a_flow_map():
    model = Flux3Transformer(num_layers=1, num_single_layers=1, flow_map=True, **TINY)
    near = _Inputs.call(model, False, target_timestep=mx.array([0.6], dtype=mx.float32))
    far = _Inputs.call(model, False, target_timestep=mx.array([0.1], dtype=mx.float32))
    assert float(mx.max(mx.abs(near - far))) > 1e-4


@pytest.mark.fast
@pytest.mark.parametrize("flow_map", [True, False])
def test_parameter_names_equal_the_checkpoint_tensor_names(flow_map):
    model = Flux3Transformer(flow_map=flow_map, **TINY)
    expected = [_Inputs.as_module_name(name) for name in _Inputs.checkpoint_names(flow_map)]
    assert len(expected) == (359 if flow_map else 357)
    assert _Inputs.parameter_names(model) == sorted(expected)


@pytest.mark.fast
def test_parameter_names_equal_the_cached_checkpoint_index():
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    indexes = sorted(hub.glob(CACHED_INDEX_GLOB))
    if not indexes:
        pytest.skip("the FLUX.3 Image Klein checkpoint is not in the Hugging Face cache")
    checkpoint = json.loads(indexes[-1].read_text())["weight_map"]
    model = Flux3Transformer(flow_map=True, **TINY)
    assert _Inputs.parameter_names(model) == sorted(_Inputs.as_module_name(name) for name in checkpoint)


@pytest.mark.fast
@pytest.mark.parametrize("precision", [mx.bfloat16, mx.float32])
@pytest.mark.parametrize("flow_map", [True, False])
def test_every_stream_stays_in_the_model_precision(monkeypatch, precision, flow_map):
    monkeypatch.setattr(ModelConfig, "precision", precision)
    seen: list[mx.Dtype] = []
    block_call = Flux3Block.__call__

    def recording_call(block, x, rotary_emb, modulation):
        out = block_call(block, x, rotary_emb, modulation)
        seen.extend([x.dtype, *(part.dtype for part in modulation), out.dtype])
        return out

    monkeypatch.setattr(Flux3Block, "__call__", recording_call)
    model = Flux3Transformer(num_layers=1, num_single_layers=1, flow_map=flow_map, **TINY)
    model.set_dtype(precision)
    velocity = _Inputs.call(model, True)
    assert velocity.dtype == precision
    assert len(seen) == 4 * 5
    assert set(seen) == {precision}


@pytest.mark.fast
def test_the_time_is_rounded_to_the_model_precision_before_it_is_embedded(monkeypatch):
    monkeypatch.setattr(ModelConfig, "precision", mx.bfloat16)
    model = Flux3Transformer(num_layers=1, num_single_layers=1, flow_map=False, **TINY)
    model.set_dtype(mx.bfloat16)
    # 0.7305 and 0.7315 are the same bfloat16 value.
    first = _Inputs.call(model, False, timestep=mx.array([0.7305], dtype=mx.float32))
    second = _Inputs.call(model, False, timestep=mx.array([0.7315], dtype=mx.float32))
    assert bool(mx.array_equal(first, second))


@pytest.mark.fast
def test_blocks_normalize_queries_and_keys_with_the_checkpoint_eps():
    model = Flux3Transformer(num_layers=1, num_single_layers=1, **TINY)
    blocks = [*model.mode_blocks["image"], *model.mode_blocks["image_cond"], *model.txt_mode_blocks]
    blocks += model.single_transformer_blocks
    assert {(block.attn.norm_q.eps, block.attn.norm_k.eps, block.norm.eps) for block in blocks} == {(1e-6, 1e-6, 1e-6)}


@pytest.mark.fast
def test_flux2_attention_keeps_its_default_eps():
    attention = Flux2Attention(dim=16, heads=2, dim_head=8, added_kv_proj_dim=16)
    norms = (attention.norm_q, attention.norm_k, attention.norm_added_q, attention.norm_added_k)
    assert [norm.eps for norm in norms] == [1e-5] * 4


@pytest.mark.fast
def test_the_family_runs_without_float16_compute_precision():
    package = Path(__file__).resolve().parents[2] / "src" / "mflux" / "models" / "flux3"
    sources = list(package.rglob("*.py"))
    assert sources
    assert not [path for path in sources if "compute_precision" in path.read_text()]
