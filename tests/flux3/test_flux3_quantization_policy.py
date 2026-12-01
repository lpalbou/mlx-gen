import json
import re
import struct
from pathlib import Path

import mlx.core as mx
import pytest
from mlx import nn
from mlx.utils import tree_flatten

from mflux.cli.defaults import defaults as ui_defaults
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.weights.loading.weight_applier import WeightApplier
from mflux.models.common.weights.mapping.weight_mapper import WeightMapper
from mflux.models.flux2.model.flux2_text_encoder.qwen3_text_encoder import Qwen3TextEncoder
from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
from mflux.models.flux3.model.flux3_transformer.flux3_transformer import Flux3Transformer
from mflux.models.flux3.variants.flux3_klein import Flux3Klein
from mflux.models.flux3.weights import Flux3WeightDefinition
from tests.flux3.test_flux3_weights import TINY_TEXT_ENCODER, TINY_TRANSFORMER, _Flux3Package, _Packaging

FILLED = {"single_ff_in": 8, "modulations": 6, "te_embed": 8, "te_mlp": 5, "edge2": 8}


class _AttentionVAE(nn.Module):
    # The autoencoder modules the quantization families name, at a size MLX quantizes, beside one convolution.
    def __init__(self):
        super().__init__()
        self.quant_conv = nn.Conv2d(4, 4, kernel_size=1)
        self.encoder = _AttentionVAE.Side()
        self.decoder = _AttentionVAE.Side()

    class Side(nn.Module):
        def __init__(self):
            super().__init__()
            self.mid_block = _AttentionVAE.MidBlock()

    class MidBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.attentions = [_AttentionVAE.Attention()]

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.to_q, self.to_k, self.to_v, self.to_out = (nn.Linear(64, 64) for _ in range(4))

    @staticmethod
    def source(tmp_path: Path, monkeypatch) -> Path:
        # The tiny package source, its autoencoder replaced by this one in the released layout.
        from mflux.models.flux3 import flux3_initializer

        source = _Packaging.source(tmp_path, monkeypatch)
        monkeypatch.setattr(flux3_initializer, "Flux2VAE", _AttentionVAE)
        tensors = {
            key.replace(".to_out.", ".to_out.0."): value
            for key, value in tree_flatten(_AttentionVAE().parameters())
            if not key.startswith("quant_conv.")
        }
        shard = source / "vae" / "diffusion_pytorch_model.safetensors"
        mx.save_safetensors(str(shard), {**mx.load(str(shard)), **tensors})
        return source


class _Components:
    @staticmethod
    def build(distilled: bool = True) -> dict[str, nn.Module]:
        return {
            "transformer": Flux3Transformer(**TINY_TRANSFORMER, flow_map=distilled),
            "text_encoder": Qwen3TextEncoder(
                num_hidden_layers=Flux3WeightDefinition.TEXT_ENCODER_LAYERS, **TINY_TEXT_ENCODER
            ),
            "vae": Flux2VAE(),
        }

    @staticmethod
    def quantizable(module: nn.Module) -> list[str]:
        return [path for path, child in module.named_modules() if hasattr(child, "to_quantized")]

    @staticmethod
    def widths(module: nn.Module) -> dict[str, tuple]:
        return {
            path: (type(child).__name__, getattr(child, "bits", None), getattr(child, "group_size", None))
            for path, child in module.named_modules()
            if isinstance(child, (nn.Linear, nn.Embedding, nn.QuantizedLinear, nn.QuantizedEmbedding))
        }

    @staticmethod
    def quantized_bits(model) -> dict[str, int]:
        return {
            f"{name}.{path}": child.bits
            for name in ("transformer", "text_encoder", "vae")
            for path, child in getattr(model, name).named_modules()
            if isinstance(child, (nn.QuantizedLinear, nn.QuantizedEmbedding))
        }

    @staticmethod
    def checkpoint_modules(component: str) -> set[str] | None:
        # Module paths of the released checkpoint, read from the cached index and header JSON only.
        from huggingface_hub.constants import HF_HUB_CACHE

        snapshots = sorted(
            (Path(HF_HUB_CACHE) / "models--black-forest-labs--flux-3-image-klein" / "snapshots").glob("*")
        )
        if not snapshots:
            return None
        folder = snapshots[0] / component
        index = next(iter(sorted(folder.glob("*.safetensors.index.json"))), None)
        if index is not None:
            keys = list(json.loads(index.read_text())["weight_map"])
        elif (folder / "diffusion_pytorch_model.safetensors").exists():
            with open(folder / "diffusion_pytorch_model.safetensors", "rb") as handle:
                (length,) = struct.unpack("<Q", handle.read(8))
                keys = [key for key in json.loads(handle.read(length)) if key != "__metadata__"]
        else:
            return None
        definition = next(c for c in Flux3WeightDefinition.get_components() if c.name == component)
        if definition.weight_prefix_filters:
            keys = [key for key in keys if key.startswith(tuple(definition.weight_prefix_filters))]
        mapped = WeightMapper.apply_mapping(
            {key: mx.zeros((1,)) for key in keys}, definition.mapping_getter(), num_layers=definition.num_layers
        )
        return {key.rpartition(".")[0] for key, _ in tree_flatten(mapped) if key.endswith(".weight")}


@pytest.mark.fast
@pytest.mark.parametrize("distilled", [True, False])
def test_every_quantizable_module_falls_in_exactly_one_family(distilled):
    patterns = [
        (component, family, pattern)
        for component, families in Flux3WeightDefinition.FAMILIES.items()
        for family, pattern in families
    ]
    seen: dict[str, set[str]] = {}
    for component, module in _Components.build(distilled).items():
        for path in _Components.quantizable(module):
            matches = [(c, f) for c, f, pattern in patterns if re.fullmatch(pattern, path)]
            assert len(matches) == 1, (component, path, matches)
            assert matches[0][0] == component == Flux3WeightDefinition.component_of(path)
            assert Flux3WeightDefinition.family(component, path) == matches[0][1]
            seen.setdefault(component, set()).add(matches[0][1])
    for component, families in Flux3WeightDefinition.FAMILIES.items():
        assert seen[component] == {family for family, _ in families}


@pytest.mark.fast
@pytest.mark.parametrize("component", ["transformer", "text_encoder", "vae"])
def test_the_families_cover_the_linears_of_the_released_checkpoint(component):
    checkpoint = _Components.checkpoint_modules(component)
    if checkpoint is None:
        pytest.skip("FLUX.3 Image Klein is not in the Hugging Face cache")
    quantizable = set(_Components.quantizable(_Components.build()[component]))

    assert quantizable <= checkpoint
    patterns = [pattern for _, pattern in Flux3WeightDefinition.FAMILIES[component]]
    assert {path for path in checkpoint if any(re.fullmatch(p, path) for p in patterns)} == quantizable


@pytest.mark.fast
def test_a_path_outside_every_family_is_named():
    with pytest.raises(ValueError, match="'transformer.proj_out' is in no FLUX.3 Image Klein model"):
        Flux3WeightDefinition.module_bits("transformer.proj_out", 4, {"output": 8})


@pytest.mark.fast
@pytest.mark.parametrize("bits", [3, 4, 5, 6, 8])
def test_the_empty_table_quantizes_every_module_but_the_autoencoder_at_the_requested_width(bits, monkeypatch):
    monkeypatch.setattr(Flux3WeightDefinition, "WIDE_AT_4", {})
    for name in ("transformer", "text_encoder", "vae"):
        before, after = _Components.build()[name], _Components.build()[name]
        if name != "vae":
            nn.quantize(before, class_predicate=lambda path, module: hasattr(module, "to_quantized"), bits=bits)
        predicate = WeightApplier.quantization_predicate_for_weights(Flux3WeightDefinition, bits=bits)
        nn.quantize(after, class_predicate=predicate, bits=bits)
        assert _Components.widths(after) == _Components.widths(before)


@pytest.mark.fast
@pytest.mark.parametrize("bits", [3, 4, 5, 6, 8])
def test_the_autoencoder_keeps_its_precision_at_every_width_unless_a_table_names_it(bits, monkeypatch):
    monkeypatch.setattr(Flux3WeightDefinition, "WIDE_AT_4", dict(FILLED))
    product, studied = Flux2VAE(), Flux2VAE()
    predicate = WeightApplier.quantization_predicate_for_weights(Flux3WeightDefinition, bits=bits)
    nn.quantize(product, class_predicate=predicate, bits=bits)
    nn.quantize(studied, class_predicate=Flux3WeightDefinition.predicate_for_widths(bits, {"vae": 8}), bits=bits)
    attention = {
        f"{side}.mid_block.attentions.0.to_{name}" for side in ("encoder", "decoder") for name in "q k v out".split()
    }

    assert set(_Components.quantizable(product)) == attention
    assert {path: width for path, (_, width, _) in _Components.widths(studied).items() if width} == dict.fromkeys(
        attention, 8
    )


@pytest.mark.fast
def test_a_filled_table_changes_4_bits_only(monkeypatch):
    monkeypatch.setattr(Flux3WeightDefinition, "WIDE_AT_4", dict(FILLED))
    widths = {
        (component, path): Flux3WeightDefinition.module_bits(path, 4)
        for component, module in _Components.build().items()
        for path in _Components.quantizable(module)
    }

    assert widths[("transformer", "single_transformer_blocks.5.ff.linear_in")] == 8
    assert widths[("transformer", "single_transformer_blocks.5.attn.to_v")] == 4
    assert widths[("transformer", "early_stream_modulations.txt.linear")] == 6
    assert widths[("transformer", "single_transformer_blocks.0.attn.to_v")] == 8
    assert widths[("text_encoder", "embed_tokens")] == 8 and widths[("text_encoder", "layers.3.mlp.up_proj")] == 5
    assert widths[("text_encoder", "layers.3.self_attn.q_proj")] == 4
    assert widths[("vae", "encoder.mid_block.attentions.0.to_q")] is None
    for bits in (3, 5, 6, 8):
        assert {
            Flux3WeightDefinition.module_bits(path, bits)
            for name, module in _Components.build().items()
            if name != "vae"
            for path in _Components.quantizable(module)
        } == {bits}


@pytest.mark.fast
def test_the_whole_text_encoder_entry_yields_to_a_family_entry():
    widths = {"te": 6, "te_attn": 8}
    assert Flux3WeightDefinition.module_bits("embed_tokens", 4, widths) == 6
    assert Flux3WeightDefinition.module_bits("layers.3.self_attn.q_proj", 4, widths) == 8
    assert Flux3WeightDefinition.module_bits("context_embedder", 4, widths) == 4


@pytest.mark.fast
@pytest.mark.parametrize(
    ("widths", "message"),
    [
        ({"single_ff": 8}, "'single_ff' is not a FLUX.3 Image Klein quantization family"),
        ({"edge": 8}, "'edge' is not"),
        ({"single_ff_in": 7}, "single_ff_in=7: the width must be one of 3, 4, 5, 6, 8"),
        ({"te": 2}, "te=2: the width must be one of 3, 4, 5, 6, 8"),
        ({"edge2": 8, "edge4": 8}, "Only one edgeN entry"),
    ],
)
def test_an_invalid_table_is_refused(widths, message, monkeypatch):
    monkeypatch.setattr(Flux3WeightDefinition, "WIDE_AT_4", widths)
    with pytest.raises(ValueError, match=re.escape(message)):
        Flux3WeightDefinition.widths(4)


@pytest.mark.fast
def test_a_filled_table_sets_the_widths_at_load_and_a_package_keeps_them_when_the_table_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(Flux3WeightDefinition, "WIDE_AT_4", dict(FILLED))
    source = _Packaging.source(tmp_path, monkeypatch)
    config = ModelConfig.flux3_image_klein()
    model = Flux3Klein(model_config=config, model_path=str(source), quantize=4)
    bits = _Components.quantized_bits(model)

    expected = {
        "transformer.single_transformer_blocks.5.ff.linear_in": 8,
        "transformer.single_transformer_blocks.5.ff.linear_out": 4,
        "transformer.single_transformer_blocks.5.attn.to_q": 4,
        "transformer.single_transformer_blocks.1.attn.to_q": 8,
        "transformer.single_transformer_blocks.26.attn.to_out": 8,
        "transformer.single_transformer_blocks.25.attn.to_out": 4,
        "transformer.early_stream_modulations.txt.linear": 6,
        "transformer.mode_blocks.image.0.attn.to_q": 4,
        "transformer.proj_out": 4,
        "text_encoder.embed_tokens": 8,
        "text_encoder.layers.31.mlp.down_proj": 5,
        "text_encoder.layers.0.self_attn.q_proj": 4,
    }
    assert {key: bits[key] for key in expected} == expected
    assert set(bits.values()) == {4, 5, 6, 8}

    package = tmp_path / "package"
    model.save_model(str(package))
    velocity = _Flux3Package.velocity(model, True)
    for table, requested in (({}, None), ({"single_ff_in": 5, "te": 8}, 4), ({}, 8)):
        monkeypatch.setattr(Flux3WeightDefinition, "WIDE_AT_4", table)
        reloaded = Flux3Klein(model_config=config, model_path=str(package), quantize=requested)
        assert reloaded.bits == 4
        assert _Components.quantized_bits(reloaded) == bits
        assert mx.array_equal(_Flux3Package.velocity(reloaded, True), velocity).item()


@pytest.mark.fast
@pytest.mark.parametrize("columns", [7, 14])
def test_a_package_with_a_tensor_that_fits_no_width_is_refused_naming_it(tmp_path, monkeypatch, columns):
    source = _Packaging.source(tmp_path, monkeypatch)
    config = ModelConfig.flux3_image_klein()
    package = tmp_path / "package"
    Flux3Klein(model_config=config, model_path=str(source), quantize=4).save_model(str(package))
    shard = next(
        path
        for path in sorted((package / "transformer").glob("*.safetensors"))
        if "proj_out.weight" in mx.load(str(path))
    )
    tensors, metadata = mx.load(str(shard), return_metadata=True)
    rows = tensors["proj_out.weight"].shape[0]
    # 64 inputs: 7 packed columns hold 3.5 bits per value, 14 hold 7 bits.
    tensors["proj_out.weight"] = mx.zeros((rows, columns), dtype=mx.uint32)
    mx.save_safetensors(str(shard), tensors, metadata=metadata)

    with pytest.raises(ValueError, match=re.escape("The stored tensor transformer.proj_out.weight")):
        Flux3Klein(model_config=config, model_path=str(package))


@pytest.mark.fast
@pytest.mark.parametrize("bits", ui_defaults.QUANTIZE_CHOICES)
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_the_stored_width_is_read_from_the_shapes(bits, group_size):
    linear = nn.QuantizedLinear.from_linear(nn.Linear(256, 96), group_size=group_size, bits=bits)

    width = WeightApplier.stored_width("x.linear", (96, 256), tuple(linear.weight.shape), tuple(linear.scales.shape))

    assert width == {"bits": bits, "group_size": group_size}


@pytest.mark.fast
def test_a_stored_width_outside_the_quantize_choices_is_refused():
    linear = nn.QuantizedLinear.from_linear(nn.Linear(256, 96), bits=2)

    with pytest.raises(ValueError, match=re.escape("fits no supported quantization width (3, 4, 5, 6, 8 bits)")):
        WeightApplier.stored_width("x.linear", (96, 256), tuple(linear.weight.shape), tuple(linear.scales.shape))


@pytest.mark.fast
@pytest.mark.parametrize("widths", [{}, dict(FILLED), {"te": 8, "edge4": 6}])
def test_the_product_and_an_explicit_table_quantize_through_one_predicate(widths, monkeypatch):
    monkeypatch.setattr(Flux3WeightDefinition, "WIDE_AT_4", widths)
    for name in ("transformer", "text_encoder", "vae"):
        product, explicit = _Components.build()[name], _Components.build()[name]
        predicate = WeightApplier.quantization_predicate_for_weights(Flux3WeightDefinition, bits=4)
        nn.quantize(product, class_predicate=predicate, bits=4)
        nn.quantize(explicit, class_predicate=Flux3WeightDefinition.predicate_for_widths(4, widths), bits=4)
        assert _Components.widths(product) == _Components.widths(explicit)
        assert predicate.__code__ is Flux3WeightDefinition.predicate_for_widths(4, widths).__code__


@pytest.mark.fast
def test_edge_blocks_count_from_the_end_of_the_transformer():
    blocks = len(Flux3Transformer(**TINY_TRANSFORMER).single_transformer_blocks)
    widths = {"edge3": 8}

    assert [
        Flux3WeightDefinition.module_bits(f"single_transformer_blocks.{index}.attn.to_q", 4, widths)
        for index in range(blocks)
    ] == [8, 8, 8, *[4] * (blocks - 6), 8, 8, 8]


@pytest.mark.fast
@pytest.mark.parametrize("group_size", [16, 256])
def test_a_stored_group_size_outside_the_supported_ones_is_refused(group_size):
    # 4-bit packing of 256 inputs: 32 packed columns, one scale column per group.
    packed, scales = (96, 32), (96, 256 // group_size)

    with pytest.raises(ValueError, match=re.escape("fits no supported quantization width")):
        WeightApplier.stored_width("x.linear", (96, 256), packed, scales)
    assert WeightApplier.stored_width("x.linear", (96, 256), packed, (96, 4)) == {"bits": 4, "group_size": 64}


@pytest.mark.fast
@pytest.mark.parametrize("bits", [8, 4])
def test_a_package_keeps_the_autoencoder_unquantized_and_one_that_holds_it_quantized_still_loads(
    tmp_path, monkeypatch, bits
):
    source = _AttentionVAE.source(tmp_path, monkeypatch)
    config = ModelConfig.flux3_image_klein()
    kept = Flux3WeightDefinition.KEPT_FAMILIES
    Flux3Klein(model_config=config, model_path=str(source), quantize=bits).save_model(str(tmp_path / "package"))
    monkeypatch.setattr(Flux3WeightDefinition, "KEPT_FAMILIES", frozenset())
    Flux3Klein(model_config=config, model_path=str(source), quantize=bits).save_model(str(tmp_path / "earlier"))
    monkeypatch.setattr(Flux3WeightDefinition, "KEPT_FAMILIES", kept)

    package = Flux3Klein(model_config=config, model_path=str(tmp_path / "package"))
    earlier = Flux3Klein(model_config=config, model_path=str(tmp_path / "earlier"))
    vae_keys = mx.load(str(tmp_path / "package" / "vae" / "0.safetensors"))

    assert not any(key.endswith(".scales") for key in vae_keys)
    assert vae_keys["encoder.mid_block.attentions.0.to_q.weight"].dtype == mx.bfloat16
    assert not any(path.startswith("vae.") for path in _Components.quantized_bits(package))
    assert {path: width for path, width in _Components.quantized_bits(earlier).items() if path.startswith("vae.")} == {
        f"vae.{side}.mid_block.attentions.0.to_{name}": bits
        for side in ("encoder", "decoder")
        for name in ("q", "k", "v", "out")
    }
    assert package.bits == earlier.bits == bits


@pytest.mark.fast
def test_the_shipped_four_bit_recipe_keeps_the_transformer_at_six_bits():
    transformer = [
        "single_transformer_blocks.0.attn.to_q",
        "single_transformer_blocks.27.attn.to_v",
        "single_transformer_blocks.5.attn.to_out",
        "single_transformer_blocks.5.ff.linear_in",
        "single_transformer_blocks.5.ff.linear_out",
        "mode_blocks.image.0.attn.to_q",
        "mode_blocks.image_cond.4.ff.linear_out",
        "txt_mode_blocks.2.attn.to_k",
        "context_embedder",
        "single_stream_modulations.txt.linear",
        "norm_out.linear",
        "proj_out",
        "timestep_embedder.linear_1",
        "x_embedders.image",
    ]
    text_encoder = ["embed_tokens", "layers.0.self_attn.q_proj", "layers.31.mlp.down_proj"]
    autoencoder = ["decoder.mid_block.attentions.0.to_q", "encoder.mid_block.attentions.0.to_out"]
    assert {Flux3WeightDefinition.module_bits(path, 4) for path in transformer} == {6}
    assert {Flux3WeightDefinition.module_bits(path, 4) for path in text_encoder} == {4}
    assert {Flux3WeightDefinition.module_bits(path, 4) for path in autoencoder} == {None}
    for bits in (3, 5, 6, 8):
        assert {Flux3WeightDefinition.module_bits(path, bits) for path in transformer + text_encoder} == {bits}
        assert {Flux3WeightDefinition.module_bits(path, bits) for path in autoencoder} == {None}
