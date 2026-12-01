import json
from pathlib import Path

import mlx.core as mx
import pytest
from huggingface_hub.utils import filter_repo_objects
from mlx import nn
from mlx.utils import tree_flatten

from mflux.cli import mlx_gen
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.download_policy import allow_downloads
from mflux.models.common.resolution.path_resolution import PathResolution
from mflux.models.common.tokenizer import TokenizerLoader
from mflux.models.common.weights.loading.loaded_weights import LoadedWeights, MetaData
from mflux.models.common.weights.loading.weight_loader import WeightLoader
from mflux.models.common.weights.mapping.weight_mapper import WeightMapper
from mflux.models.common.weights.saving.model_saver import ModelSaver
from mflux.models.flux2.model.flux2_text_encoder.qwen3_text_encoder import Qwen3TextEncoder
from mflux.models.flux2.weights.flux2_weight_mapping import Flux2WeightMapping
from mflux.models.flux3 import flux3_initializer as flux3_initializer_module
from mflux.models.flux3.flux3_initializer import Flux3Initializer
from mflux.models.flux3.model.flux3_transformer.flux3_transformer import Flux3Transformer
from mflux.models.flux3.variants.flux3_klein import Flux3Klein
from mflux.models.flux3.weights import Flux3WeightDefinition, Flux3WeightMapping
from mflux.utils.exceptions import ModelConfigError

# Widths are tiny but quantizable (multiples of the 64-wide quantization group); the block counts are the real
# ones, because parameter names depend only on them.
TINY_TRANSFORMER = {
    "in_channels": 64,
    "cond_in_channels": 64,
    "attention_head_dim": 32,
    "num_attention_heads": 2,
    "joint_attention_dim": 64,
    "timestep_channels": 64,
    "axes_dims_rope": (8, 8, 8, 8),
}
TINY_TEXT_ENCODER = {
    "vocab_size": 512,
    "hidden_size": 64,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "intermediate_size": 128,
    "head_dim": 32,
}
CHAT_TEMPLATE = (
    "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
    "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

# The file list of the official repository (the distilled and base repositories share it).
OFFICIAL_REPOSITORY_FILES = [
    ".gitattributes", "LICENSE.md", "NOTICE.md", "README.md", "ae.safetensors", "assets/1_figurine.png",
    "config.json", "launch-gallery.jpg", "manifest.json", "model.safetensors", "modular_model_index.json",
    "teaser.jpg", "text_encoder/LICENSE", "text_encoder/README.md", "text_encoder/chat_template.json",
    "text_encoder/config.json", "text_encoder/generation_config.json", "text_encoder/merges.txt",
    "text_encoder/model-00001-of-00002.safetensors", "text_encoder/model-00002-of-00002.safetensors",
    "text_encoder/model.safetensors.index.json", "text_encoder/preprocessor_config.json",
    "text_encoder/tokenizer.json", "text_encoder/tokenizer_config.json",
    "text_encoder/video_preprocessor_config.json", "text_encoder/vocab.json", "transformer/config.json",
    "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
    "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
    "transformer/diffusion_pytorch_model.safetensors.index.json", "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors", "variants/fp8r/config.json", "variants/fp8r/hf_quant_config.json",
    "variants/fp8r/manifest.json", "variants/fp8r/model.safetensors", "variants/nvfp4/config.json",
    "variants/nvfp4/hf_quant_config.json", "variants/nvfp4/manifest.json", "variants/nvfp4/model.safetensors",
]  # fmt: skip
NATIVE_ONLY_FILES = [
    "model.safetensors",
    "ae.safetensors",
    "config.json",
    "variants/fp8r/model.safetensors",
    "variants/nvfp4/model.safetensors",
]


class _CheckpointKeys:
    GLOBAL = [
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
    TARGET_TIME = ["target_timestep_embedder.linear_1.weight", "target_timestep_embedder.linear_2.weight"]
    BLOCKS = {
        "mode_blocks.image": 5,
        "mode_blocks.image_cond": 5,
        "txt_mode_blocks": 5,
        "single_transformer_blocks": 28,
    }
    BLOCK_PARTS = [
        "attn.norm_k.weight",
        "attn.norm_q.weight",
        "attn.to_k.weight",
        "attn.to_out.0.weight",
        "attn.to_q.weight",
        "attn.to_v.weight",
        "ff.linear_in.weight",
        "ff.linear_out.weight",
    ]
    TEXT_LAYER_PARTS = [
        "input_layernorm.weight",
        "mlp.down_proj.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "post_attention_layernorm.weight",
        "self_attn.k_norm.weight",
        "self_attn.k_proj.weight",
        "self_attn.o_proj.weight",
        "self_attn.q_norm.weight",
        "self_attn.q_proj.weight",
        "self_attn.v_proj.weight",
    ]
    VISION_SAMPLE = [
        "model.visual.blocks.0.attn.qkv.weight",
        "model.visual.deepstack_merger_list.0.linear_fc1.weight",
        "model.visual.merger.norm.weight",
        "model.visual.patch_embed.proj.weight",
        "model.visual.pos_embed.weight",
    ]

    @staticmethod
    def transformer(distilled: bool) -> list[str]:
        keys = list(_CheckpointKeys.GLOBAL) + (_CheckpointKeys.TARGET_TIME if distilled else [])
        for prefix, count in _CheckpointKeys.BLOCKS.items():
            keys += [f"{prefix}.{block}.{part}" for block in range(count) for part in _CheckpointKeys.BLOCK_PARTS]
        return keys

    @staticmethod
    def text_encoder() -> list[str]:
        prefix = "model.language_model."
        keys = [f"{prefix}embed_tokens.weight", f"{prefix}norm.weight"]
        keys += [f"{prefix}layers.{layer}.{part}" for layer in range(36) for part in _CheckpointKeys.TEXT_LAYER_PARTS]
        return keys + _CheckpointKeys.VISION_SAMPLE

    @staticmethod
    def cached_index(component: str, index_name: str) -> list[str] | None:
        from huggingface_hub.constants import HF_HUB_CACHE

        snapshots = Path(HF_HUB_CACHE) / "models--black-forest-labs--flux-3-image-klein" / "snapshots"
        for index_path in sorted(snapshots.glob(f"*/{component}/{index_name}")):
            return list(json.loads(index_path.read_text())["weight_map"])
        return None

    @staticmethod
    def consumed(keys: list[str], mapping: list, num_layers: int | None = None) -> tuple[set[str], dict]:
        # Each source key carries its own index, so the mapped tree tells which keys were read.
        weights = {key: mx.array([float(index)]) for index, key in enumerate(keys)}
        mapped = WeightMapper.apply_mapping(weights, mapping, num_layers=num_layers)
        flat = dict(tree_flatten(mapped))
        return {keys[int(value.item())] for value in flat.values()}, flat


class _Flux3Package:
    @staticmethod
    def write(root: Path, distilled: bool) -> dict[str, dict[str, mx.array]]:
        mx.random.seed(0)
        transformer = Flux3Transformer(**TINY_TRANSFORMER, flow_map=distilled)
        text_encoder = Qwen3TextEncoder(num_hidden_layers=32, **TINY_TEXT_ENCODER)
        vae = _TinyVAE()
        sources = {
            "transformer": {
                key.replace(".attn.to_out.", ".attn.to_out.0."): value
                for key, value in tree_flatten(transformer.parameters())
            },
            "text_encoder": {
                f"model.language_model.{key}": value
                for key, value in tree_flatten(text_encoder.parameters())
                if key != "rotary_emb.inv_freq"
            },
            "vae": {
                "quant_conv.weight": vae.quant_conv.weight.transpose(0, 3, 1, 2),
                "quant_conv.bias": vae.quant_conv.bias,
            },
        }
        # Parts of the Qwen3-VL checkpoint that FLUX.3 never reads.
        width = TINY_TEXT_ENCODER["hidden_size"]
        unread = {
            f"model.language_model.layers.{layer}.input_layernorm.weight": mx.ones((width,)) for layer in (32, 35)
        }
        unread.update({key: mx.ones((4,)) for key in _CheckpointKeys.VISION_SAMPLE})
        files = {
            "transformer": ("diffusion_pytorch_model.safetensors", sources["transformer"]),
            "text_encoder": ("model-00001-of-00001.safetensors", {**sources["text_encoder"], **unread}),
            "vae": ("diffusion_pytorch_model.safetensors", sources["vae"]),
        }
        for component, (name, tensors) in files.items():
            (root / component).mkdir(parents=True)
            mx.save_safetensors(str(root / component / name), tensors)
            (root / component / "config.json").write_text("{}")
        _Flux3Package.write_official_tokenizer(root / "text_encoder")
        return sources

    @staticmethod
    def write_official_tokenizer(path: Path) -> None:
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import Qwen2TokenizerFast

        alphabet = pre_tokenizers.ByteLevel.alphabet()
        backend = Tokenizer(models.BPE(vocab={char: index for index, char in enumerate(sorted(alphabet))}, merges=[]))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer = Qwen2TokenizerFast(tokenizer_object=backend, pad_token="<|endoftext|>", eos_token="<|im_end|>")
        tokenizer.add_special_tokens({"additional_special_tokens": ["<|im_start|>"]})
        tokenizer.save_pretrained(path)
        # The official folder carries the template inside tokenizer_config.json and a processor-level copy.
        config_path = path / "tokenizer_config.json"
        config = json.loads(config_path.read_text())
        config["chat_template"] = CHAT_TEMPLATE
        config_path.write_text(json.dumps(config))
        (path / "chat_template.json").write_text(json.dumps({"chat_template": CHAT_TEMPLATE}))
        for leftover in path.glob("*.jinja"):
            leftover.unlink()

    @staticmethod
    def write_licenses(root: Path, names: tuple[str, ...] = Flux3WeightDefinition.LICENSE_FILES) -> None:
        for name in names:
            (root / name).write_text(f"{name} (test copy)\n", encoding="utf-8")

    @staticmethod
    def drop_tensors(shard: Path, prefixes: tuple[str, ...], rename: bool = False) -> int:
        tensors, metadata = mx.load(str(shard), return_metadata=True)
        touched = [key for key in tensors if key.startswith(prefixes)]
        kept = {key: value for key, value in tensors.items() if key not in touched}
        if rename:
            kept.update({f"renamed.{key}": tensors[key] for key in touched})
        mx.save_safetensors(str(shard), kept, metadata=metadata)
        return len(touched)

    @staticmethod
    def velocity(model, distilled: bool) -> mx.array:
        inputs = mx.random.normal((1, 4, TINY_TRANSFORMER["in_channels"]), key=mx.random.key(1))
        text = mx.random.normal((1, 3, TINY_TRANSFORMER["joint_attention_dim"]), key=mx.random.key(2))
        return model.transformer(
            hidden_states=inputs,
            img_ids=mx.zeros((4, 4)),
            encoder_hidden_states=text,
            txt_ids=mx.zeros((3, 4)),
            timestep=mx.array([0.5]),
            target_timestep=mx.array([0.25]) if distilled else None,
        ).astype(mx.float32)

    @staticmethod
    def files(root: Path) -> list[str]:
        return sorted(str(path.relative_to(root)) for path in root.rglob("*") if path.is_file())

    @staticmethod
    def install_tiny_modules(monkeypatch) -> None:
        monkeypatch.setattr(
            flux3_initializer_module,
            "Flux3Transformer",
            lambda **overrides: Flux3Transformer(**TINY_TRANSFORMER, **overrides),
        )
        monkeypatch.setattr(
            flux3_initializer_module,
            "Qwen3TextEncoder",
            lambda **overrides: Qwen3TextEncoder(**{**overrides, **TINY_TEXT_ENCODER}),
        )
        monkeypatch.setattr(flux3_initializer_module, "Flux2VAE", _TinyVAE)


class _TinyVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.quant_conv = nn.Conv2d(4, 4, kernel_size=1)


class _Model:
    pass


@pytest.mark.fast
@pytest.mark.parametrize("distilled", [True, False])
def test_transformer_mapping_reads_every_checkpoint_key_into_every_parameter(distilled):
    keys = _CheckpointKeys.transformer(distilled)
    assert len(keys) == (359 if distilled else 357)

    consumed, flat = _CheckpointKeys.consumed(keys, Flux3WeightMapping.get_transformer_mapping())

    transformer = Flux3Transformer(**TINY_TRANSFORMER, flow_map=distilled)
    assert consumed == set(keys)
    assert set(flat) == {name for name, _ in tree_flatten(transformer.parameters())}


@pytest.mark.fast
def test_transformer_checkpoint_keys_equal_the_cached_index():
    cached = _CheckpointKeys.cached_index("transformer", "diffusion_pytorch_model.safetensors.index.json")
    if cached is None:
        pytest.skip("FLUX.3 Image Klein is not in the Hugging Face cache")
    assert sorted(cached) == sorted(_CheckpointKeys.transformer(distilled=True))


@pytest.mark.fast
def test_text_encoder_mapping_reads_the_first_32_language_layers_only():
    cached = _CheckpointKeys.cached_index("text_encoder", "model.safetensors.index.json")
    for keys in filter(None, [_CheckpointKeys.text_encoder(), cached]):
        component = next(c for c in Flux3WeightDefinition.get_components() if c.name == "text_encoder")
        filtered = [key for key in keys if any(key.startswith(prefix) for prefix in component.weight_prefix_filters)]
        consumed, flat = _CheckpointKeys.consumed(filtered, component.mapping_getter(), component.num_layers)

        expected = {
            key
            for key in keys
            if key.startswith("model.language_model.")
            and not (key.startswith("model.language_model.layers.") and int(key.split(".")[3]) >= 32)
        }
        assert consumed == expected
        assert len(consumed) == 2 + 32 * 11
        assert not any("visual" in key for key in consumed)
        assert {int(name.split(".")[1]) for name in flat if name.startswith("layers.")} == set(range(32))


@pytest.mark.fast
def test_text_encoder_mapping_is_the_flux2_mapping_under_the_language_model_prefix():
    flux2 = Flux2WeightMapping.get_text_encoder_mapping()
    flux3 = Flux3WeightMapping.get_text_encoder_mapping()
    assert [target.to_pattern for target in flux3] == [target.to_pattern for target in flux2]
    for target_flux3, target_flux2 in zip(flux3, flux2):
        assert target_flux3.from_pattern == [
            "model.language_model." + pattern.removeprefix("model.") for pattern in target_flux2.from_pattern
        ]


@pytest.mark.fast
def test_vae_mapping_is_the_flux2_mapping():
    flux2 = Flux2WeightMapping.get_vae_mapping()
    flux3 = Flux3WeightMapping.get_vae_mapping()
    assert [(t.to_pattern, t.from_pattern) for t in flux3] == [(t.to_pattern, t.from_pattern) for t in flux2]


@pytest.mark.fast
def test_definition_components_tokenizer_and_precision():
    components = {component.name: component for component in Flux3WeightDefinition.get_components()}
    assert list(components) == ["vae", "transformer", "text_encoder"]
    assert all(component.precision == ModelConfig.precision for component in components.values())
    assert components["text_encoder"].num_layers == Flux3WeightDefinition.TEXT_ENCODER_LAYERS == 32
    assert components["text_encoder"].weight_prefix_filters == ["model.language_model."]

    (tokenizer,) = Flux3WeightDefinition.get_tokenizers()
    assert tokenizer.name == Flux3WeightDefinition.TOKENIZER_NAME == "qwen3_vl"
    assert tokenizer.hf_subdir == "text_encoder"
    assert tokenizer.tokenizer_class == "Qwen2TokenizerFast"
    assert tokenizer.use_chat_template is True
    assert tokenizer.max_length == ModelConfig.flux3_image_klein().max_sequence_length == 8192


@pytest.mark.fast
def test_required_patterns_match_the_official_repository_and_skip_native_files():
    required = Flux3WeightDefinition.get_download_patterns()
    for pattern in required:
        assert list(filter_repo_objects(OFFICIAL_REPOSITORY_FILES, allow_patterns=[pattern])), pattern

    every_pattern = required + Flux3WeightDefinition.get_optional_download_patterns()
    for tokenizer in Flux3WeightDefinition.get_tokenizers():
        every_pattern += tokenizer.download_patterns
    selected = set(filter_repo_objects(OFFICIAL_REPOSITORY_FILES, allow_patterns=every_pattern))
    assert selected.isdisjoint(NATIVE_ONLY_FILES)
    assert not any(name.startswith(("variants/", "assets/")) for name in selected)
    assert {"text_encoder/tokenizer.json", "text_encoder/tokenizer_config.json", "text_encoder/merges.txt"} <= selected


@pytest.mark.fast
def test_kind_guard_refuses_distilled_weights_loaded_as_base():
    weights = LoadedWeights(
        components={"transformer": {"target_timestep_embedder": {}, "proj_out": {}}},
        meta_data=MetaData(),
    )
    Flux3Initializer.check_checkpoint_kind(weights, ModelConfig.flux3_image_klein(), "some/path")
    with pytest.raises(ModelConfigError, match="'flux3-image-klein'"):
        Flux3Initializer.check_checkpoint_kind(weights, ModelConfig.flux3_image_klein_base(), "some/path")


@pytest.mark.fast
def test_kind_guard_refuses_base_weights_loaded_as_distilled():
    weights = LoadedWeights(components={"transformer": {"proj_out": {}}}, meta_data=MetaData())
    Flux3Initializer.check_checkpoint_kind(weights, ModelConfig.flux3_image_klein_base(), "some/path")
    with pytest.raises(ModelConfigError, match="'flux3-image-klein-base'"):
        Flux3Initializer.check_checkpoint_kind(weights, ModelConfig.flux3_image_klein(), "some/path")


@pytest.mark.fast
def test_lora_files_are_checked_before_any_weight_loads(tmp_path, monkeypatch):
    def fail_load(**kwargs):
        raise AssertionError("weights were loaded")

    monkeypatch.setattr(WeightLoader, "load", staticmethod(fail_load))
    flat = tmp_path / "flat.safetensors"
    mx.save_safetensors(str(flat), {"lora_unet_single_blocks_0_q_proj.lora_down.weight": mx.ones((2, 4))})
    for lora, message in (
        ({"lora_paths": [str(flat)]}, "flat kohya layout"),
        ({"lora_paths": [str(flat)], "lora_scales": [1.0, 2.0]}, "must match"),
        ({"lora_scales": [1.0]}, "--lora-scales requires --lora-paths"),
    ):
        with pytest.raises(ValueError, match=message):
            Flux3Initializer.init(_Model(), ModelConfig.flux3_image_klein(), quantize=None, model_path="x", **lora)


@pytest.mark.fast
@pytest.mark.parametrize("distilled", [True, False])
def test_init_loads_an_official_layout_and_a_saved_package_reloads(tmp_path, monkeypatch, distilled):
    _Flux3Package.install_tiny_modules(monkeypatch)
    config = ModelConfig.flux3_image_klein() if distilled else ModelConfig.flux3_image_klein_base()
    official = tmp_path / "official"
    sources = _Flux3Package.write(official, distilled)

    model = _Model()
    Flux3Initializer.init(model, config, quantize=None, model_path=str(official), lora_paths=[], lora_scales=[])

    assert model.model_config is config
    assert model.bits is None and model.lora_paths == [] and model.lora_scales == []
    assert model.lora_application_result.reports == ()
    assert model.tiling_config is None and model.prompt_cache == {}
    assert (model.transformer.target_timestep_embedder is not None) == distilled
    loaded = dict(tree_flatten(model.transformer.parameters()))
    for key, value in sources["transformer"].items():
        assert mx.array_equal(loaded[key.replace(".attn.to_out.0.", ".attn.to_out.")], value.astype(mx.bfloat16))
    assert model.vae.quant_conv.weight.dtype == ModelConfig.precision
    assert len(model.text_encoder.layers) == 32

    tokenizer = model.tokenizers[Flux3WeightDefinition.TOKENIZER_NAME].tokenizer
    chat = [{"role": "user", "content": "a red cube"}]
    prompt = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    assert prompt == "<|im_start|>user\na red cube<|im_end|>\n<|im_start|>assistant\n"

    velocity = _Flux3Package.velocity(model, distilled)
    assert velocity.shape == (1, 4, TINY_TRANSFORMER["in_channels"])
    assert bool(mx.all(mx.isfinite(velocity)))
    embeds = model.text_encoder.get_prompt_embeds(mx.array([[1, 2, 3]]), hidden_state_layers=(4, 32))
    assert embeds.shape == (1, 3, 2 * TINY_TEXT_ENCODER["hidden_size"])

    saved = tmp_path / "saved"
    ModelSaver.save_tokenizers(model, str(saved), Flux3WeightDefinition)
    for component in Flux3WeightDefinition.get_components():
        ModelSaver.save_component(str(saved), None, getattr(model, component.name), component)
    saved_files = _Flux3Package.files(saved)
    for pattern in Flux3WeightDefinition.get_download_patterns():
        assert list(filter_repo_objects(saved_files, allow_patterns=[pattern])), pattern

    reloaded = _Model()
    Flux3Initializer.init(reloaded, config, quantize=None, model_path=str(saved))
    reloaded_parameters = dict(tree_flatten(reloaded.transformer.parameters()))
    assert reloaded_parameters.keys() == loaded.keys()
    assert all(mx.array_equal(reloaded_parameters[key], value) for key, value in loaded.items())
    reloaded_tokenizer = reloaded.tokenizers[Flux3WeightDefinition.TOKENIZER_NAME].tokenizer
    assert reloaded_tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True) == prompt

    # The checkpoint-kind mismatch keeps its own message, ahead of the completeness check.
    other = ModelConfig.flux3_image_klein_base() if distilled else ModelConfig.flux3_image_klein()
    with pytest.raises(ModelConfigError, match="checkpoint, but the model was configured as the"):
        Flux3Initializer.init(_Model(), other, quantize=None, model_path=str(saved))


@pytest.mark.fast
def test_the_published_tokenizer_folder_loads_with_its_chat_template():
    from huggingface_hub.constants import HF_HUB_CACHE

    snapshots = sorted((Path(HF_HUB_CACHE) / "models--black-forest-labs--flux-3-image-klein" / "snapshots").glob("*"))
    if not snapshots or not (snapshots[0] / "text_encoder" / "tokenizer.json").exists():
        pytest.skip("FLUX.3 Image Klein is not in the Hugging Face cache")
    (definition,) = Flux3WeightDefinition.get_tokenizers()

    tokenizer = TokenizerLoader.load(definition, str(snapshots[0])).tokenizer

    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True
    )
    assert prompt == "<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n"
    assert tokenizer.pad_token == "<|endoftext|>"


class _Packaging:
    @staticmethod
    def source(tmp_path: Path, monkeypatch, licenses: tuple[str, ...] = Flux3WeightDefinition.LICENSE_FILES) -> Path:
        _Flux3Package.install_tiny_modules(monkeypatch)
        source = tmp_path / "source"
        _Flux3Package.write(source, distilled=True)
        _Flux3Package.write_licenses(source, licenses)
        return source

    @staticmethod
    def model(tmp_path: Path, monkeypatch, licenses: tuple[str, ...] = Flux3WeightDefinition.LICENSE_FILES):
        source = _Packaging.source(tmp_path, monkeypatch, licenses)
        return Flux3Klein(model_config=ModelConfig.flux3_image_klein(), model_path=str(source))

    @staticmethod
    def package(tmp_path: Path, monkeypatch) -> Path:
        package = tmp_path / "package"
        _Packaging.model(tmp_path, monkeypatch).save_model(str(package))
        return package


class _Resolutions:
    def __init__(self, monkeypatch, folder: Path):
        self.patterns: list[list[str]] = []
        resolve = PathResolution.resolve

        def recording(path, patterns=None, revision=None):
            if path == ModelConfig.flux3_image_klein().model_name:
                self.patterns.append(list(patterns))
                return folder
            return resolve(path=path, patterns=patterns, revision=revision)

        def no_load(**kwargs):
            raise _Resolutions.Stop

        monkeypatch.setattr(PathResolution, "resolve", staticmethod(recording))
        monkeypatch.setattr(WeightLoader, "load", staticmethod(no_load))

    class Stop(Exception):
        pass


@pytest.mark.fast
def test_init_keeps_the_resolved_source_folder(tmp_path, monkeypatch):
    model = _Packaging.model(tmp_path, monkeypatch, licenses=())

    assert Path(model.root_path) == tmp_path / "source"


@pytest.mark.fast
def test_a_package_carries_both_licenses_and_the_notice(tmp_path, monkeypatch):
    package = _Packaging.package(tmp_path, monkeypatch)

    for name in ("LICENSE.md", "text_encoder/LICENSE"):
        assert (package / name).read_text(encoding="utf-8") == f"{name} (test copy)\n"
    assert (package / "NOTICE.md").is_file()
    for pattern in Flux3WeightDefinition.get_download_patterns():
        assert list(filter_repo_objects(_Flux3Package.files(package), allow_patterns=[pattern])), pattern
    reloaded = Flux3Klein(model_config=ModelConfig.flux3_image_klein(), model_path=str(package))
    Flux3Initializer.require_licenses(reloaded.root_path, reloaded.model_config)


@pytest.mark.fast
@pytest.mark.parametrize("missing", Flux3WeightDefinition.LICENSE_FILES)
def test_a_source_without_either_license_is_refused_before_anything_is_written(tmp_path, monkeypatch, missing):
    kept = tuple(name for name in Flux3WeightDefinition.LICENSE_FILES if name != missing)
    model = _Packaging.model(tmp_path, monkeypatch, licenses=kept)
    package = tmp_path / "package"

    with pytest.raises(FileNotFoundError, match=missing) as refused:
        model.save_model(str(package))

    assert "mlxgen download --model flux3-image-klein" in str(refused.value)
    assert f"https://huggingface.co/black-forest-labs/flux-3-image-klein/blob/main/{missing}" in str(refused.value)
    assert not package.exists()


@pytest.mark.fast
@pytest.mark.parametrize("missing", Flux3WeightDefinition.LICENSE_FILES)
def test_a_flow_that_may_download_refuses_a_source_without_a_license_before_loading_weights(
    tmp_path, monkeypatch, missing
):
    kept = tuple(name for name in Flux3WeightDefinition.LICENSE_FILES if name != missing)
    source = _Packaging.source(tmp_path, monkeypatch, licenses=kept)

    def no_load(**kwargs):
        raise AssertionError("weights were loaded")

    monkeypatch.setattr(WeightLoader, "load", staticmethod(no_load))

    with allow_downloads(), pytest.raises(FileNotFoundError, match=missing):
        Flux3Klein(model_config=ModelConfig.flux3_image_klein(), model_path=str(source))


@pytest.mark.fast
def test_a_flow_that_may_download_fetches_the_licenses_first_then_the_weights_beside_them(tmp_path, monkeypatch):
    source = _Packaging.source(tmp_path, monkeypatch)
    resolutions = _Resolutions(monkeypatch, source)

    with allow_downloads(), pytest.raises(_Resolutions.Stop):
        Flux3Klein(model_config=ModelConfig.flux3_image_klein())

    licenses = list(Flux3WeightDefinition.LICENSE_FILES)
    assert resolutions.patterns == [licenses, Flux3WeightDefinition.get_download_patterns() + licenses]


@pytest.mark.fast
def test_generation_resolves_the_weights_alone_and_needs_no_license(tmp_path, monkeypatch):
    source = _Packaging.source(tmp_path, monkeypatch, licenses=())
    resolutions = _Resolutions(monkeypatch, source)

    with pytest.raises(_Resolutions.Stop):
        Flux3Klein(model_config=ModelConfig.flux3_image_klein())

    assert resolutions.patterns == [Flux3WeightDefinition.get_download_patterns()]


@pytest.mark.fast
@pytest.mark.parametrize("bits", [None, 8, 4])
def test_a_complete_tree_loads_saves_and_reloads_with_the_same_transformer_output(tmp_path, monkeypatch, bits):
    source = _Packaging.source(tmp_path, monkeypatch)
    config = ModelConfig.flux3_image_klein()
    model = Flux3Klein(model_config=config, model_path=str(source), quantize=bits)
    package = tmp_path / "package"

    model.save_model(str(package))
    reloaded = Flux3Klein(model_config=config, model_path=str(package))

    assert model.bits == reloaded.bits == bits
    quantized = [module for _, module in reloaded.transformer.named_modules() if isinstance(module, nn.QuantizedLinear)]
    assert bool(quantized) == (bits is not None)
    assert mx.array_equal(_Flux3Package.velocity(model, True), _Flux3Package.velocity(reloaded, True)).item()


@pytest.mark.fast
def test_a_package_with_transformer_tensors_under_foreign_names_is_refused(tmp_path, monkeypatch):
    package = _Packaging.package(tmp_path, monkeypatch)
    renamed = _Flux3Package.drop_tensors(package / "transformer" / "0.safetensors", ("proj_out",), rename=True)

    with pytest.raises(ModelConfigError) as refused:
        Flux3Klein(model_config=ModelConfig.flux3_image_klein(), model_path=str(package))

    message = str(refused.value)
    assert renamed == 1
    assert "FLUX.3 Image Klein transformer weights" in message
    assert "1 missing tensors (proj_out.weight)" in message
    assert "1 unexpected tensors (renamed.proj_out.weight)" in message


@pytest.mark.fast
@pytest.mark.parametrize(
    ("component", "shard", "prefixes", "missing"),
    [
        ("transformer", "diffusion_pytorch_model.safetensors", ("proj_out.",), "1 missing tensors (proj_out.weight)"),
        (
            "text_encoder",
            "model-00001-of-00001.safetensors",
            ("model.language_model.layers.31.mlp.down_proj.",),
            "(layers.31.mlp.down_proj.weight)",
        ),
        ("vae", "diffusion_pytorch_model.safetensors", ("quant_conv.bias",), "(quant_conv.bias)"),
    ],
)
def test_an_official_layout_missing_a_tensor_is_refused_naming_the_component(
    tmp_path, monkeypatch, component, shard, prefixes, missing
):
    source = _Packaging.source(tmp_path, monkeypatch)
    assert _Flux3Package.drop_tensors(source / component / shard, prefixes) == 1

    with pytest.raises(ModelConfigError, match=rf"Klein {component} weights .* do not match") as refused:
        Flux3Klein(model_config=ModelConfig.flux3_image_klein(), model_path=str(source))

    assert missing in str(refused.value)


@pytest.mark.fast
@pytest.mark.parametrize(
    ("model_config", "repository"),
    [
        (ModelConfig.flux3_image_klein(), "black-forest-labs/flux-3-image-klein"),
        (ModelConfig.flux3_image_klein_base(), "black-forest-labs/flux-3-image-klein-base"),
    ],
)
def test_a_download_fetches_both_licenses_and_the_notice(model_config, repository):
    patterns = mlx_gen._download_patterns(model_config, repository)

    selected = set(filter_repo_objects(OFFICIAL_REPOSITORY_FILES, allow_patterns=patterns))
    assert {"LICENSE.md", "text_encoder/LICENSE", "NOTICE.md"} <= selected
    assert selected.isdisjoint(NATIVE_ONLY_FILES)
