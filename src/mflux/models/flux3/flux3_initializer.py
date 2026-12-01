from pathlib import Path

from mlx import nn
from mlx.utils import tree_flatten

from mflux.models.common.config import ModelConfig
from mflux.models.common.download_policy import downloads_enabled
from mflux.models.common.lora.lora_compatibility import LoRACompatibility
from mflux.models.common.lora.mapping.lora_loader import LoRAApplicationError, LoRALoader, LoRAStrictLoadError
from mflux.models.common.resolution.lora_resolution import LoraResolution
from mflux.models.common.resolution.path_resolution import PathResolution
from mflux.models.common.tokenizer import TokenizerLoader
from mflux.models.common.weights.loading.loaded_weights import LoadedWeights
from mflux.models.common.weights.loading.weight_applier import WeightApplier
from mflux.models.common.weights.loading.weight_loader import WeightLoader
from mflux.models.flux2.flux2_initializer import Flux2Initializer
from mflux.models.flux2.model.flux2_text_encoder.qwen3_text_encoder import Qwen3TextEncoder
from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
from mflux.models.flux3.model.flux3_transformer.flux3_transformer import Flux3Transformer
from mflux.models.flux3.weights.flux3_lora_mapping import Flux3LoRAMapping
from mflux.models.flux3.weights.flux3_weight_definition import Flux3WeightDefinition
from mflux.utils.exceptions import ModelConfigError


class Flux3Initializer:
    COMPONENTS = ("vae", "transformer", "text_encoder")
    # Parameters a module computes when it is built: a checkpoint may carry them or not.
    COMPUTED_PARAMETERS = {"text_encoder": frozenset({"rotary_emb.inv_freq"})}
    NAMES_SHOWN = 5

    @staticmethod
    def init(
        model,
        model_config: ModelConfig,
        quantize: int | None,
        model_path: str | None = None,
        lora_paths: list[str] | None = None,
        lora_scales: list[float] | None = None,
    ) -> None:
        Flux3Initializer.require_flux3_config(model_config)
        path = model_path if model_path else model_config.model_name
        # Adapter files are checked before any weight loads, and applied once the model is complete.
        lora_scales, adapter_scales = Flux3Initializer.check_lora(model_config, path, lora_paths, lora_scales)
        # FLUX.3 starts from the FLUX.2 Klein model state.
        Flux2Initializer._init_config(model, model_config)
        # The resolved folder is kept: packaging copies the licenses from it.
        model.root_path = Flux3Initializer._resolve_root(path, model_config)
        weights = WeightLoader.load(weight_definition=Flux3WeightDefinition, model_path=str(model.root_path))
        Flux3Initializer.check_checkpoint_kind(weights, model_config, path)
        model.tokenizers = TokenizerLoader.load_all(
            definitions=Flux3WeightDefinition.get_tokenizers(),
            model_path=path,
        )
        Flux3Initializer._init_models(model)
        Flux3Initializer._apply_weights(model, weights, quantize)
        Flux3Initializer.check_complete(model, weights, path)
        Flux3Initializer.apply_lora(model, lora_paths, lora_scales, adapter_scales)

    @staticmethod
    def require_flux3_config(model_config: ModelConfig) -> None:
        # The transformer is built from the flow_map override, which only the FLUX.3 catalog entries carry.
        if "flow_map" not in model_config.transformer_overrides:
            raise ModelConfigError(
                f"'{model_config.model_name}' is not a FLUX.3 Image Klein model. Use "
                f"'{ModelConfig.flux3_image_klein().aliases[0]}' or '{ModelConfig.flux3_image_klein_base().aliases[0]}' "
                f"(for a local folder: --base-model {ModelConfig.flux3_image_klein().aliases[0]})."
            )

    @staticmethod
    def check_lora(
        model_config: ModelConfig,
        model_path: str,
        lora_paths: list[str] | None,
        lora_scales: list[float] | None,
    ) -> tuple[list[float], list[float]]:
        # Returns the scales asked for, and the scales applied: each one times its file's metadata alpha / rank.
        LoRACompatibility.validate_for_model_config(
            model_config=model_config,
            selected_model=model_path,
            lora_paths=lora_paths,
        )
        if not lora_paths:
            if lora_scales:
                raise LoRAApplicationError("--lora-scales requires --lora-paths.")
            return [], []
        resolved_paths = LoraResolution.resolve_paths(lora_paths)
        try:
            scales = [float(scale) for scale in LoraResolution.resolve_scales(lora_scales, len(resolved_paths))]
        except ValueError as exc:
            raise LoRAApplicationError(str(exc)) from None
        flow_map = model_config.transformer_overrides["flow_map"]
        factors = [Flux3LoRAMapping.check_file(path, flow_map=flow_map) for path in resolved_paths]
        return scales, [scale * factor for scale, factor in zip(scales, factors)]

    @staticmethod
    def apply_lora(
        model,
        lora_paths: list[str] | None,
        lora_scales: list[float],
        adapter_scales: list[float],
    ) -> None:
        try:
            result = LoRALoader.load_and_apply_lora_detailed(
                lora_mapping=Flux3LoRAMapping.get_mapping(),
                transformer=model.transformer,
                lora_paths=lora_paths,
                lora_scales=adapter_scales,
                strict=True,
                adapter_dtype=ModelConfig.precision,
            )
        except LoRAStrictLoadError as exc:
            if exc.kind != LoRAStrictLoadError.UNMATCHED:
                raise
            raise LoRAApplicationError(f"{exc} {Flux3LoRAMapping.LAYOUTS_READ}") from exc
        model.lora_application_result = result
        model.lora_application_reports = result.reports
        model.lora_paths = result.resolved_paths
        # The scales asked for, which a metadata replay passes back.
        model.lora_scales = list(lora_scales)

    @staticmethod
    def require_licenses(root_path: Path | str, model_config: ModelConfig) -> None:
        root = Path(root_path)
        missing = [name for name in Flux3WeightDefinition.LICENSE_FILES if not (root / name).is_file()]
        if missing:
            # The official repository of the checkpoint kind, whatever name or folder the weights were loaded from.
            official = (
                ModelConfig.flux3_image_klein()
                if model_config.transformer_overrides["flow_map"]
                else ModelConfig.flux3_image_klein_base()
            )
            links = ", ".join(f"https://huggingface.co/{official.model_name}/blob/main/{name}" for name in missing)
            raise FileNotFoundError(
                f"{str(root)!r} lacks {' and '.join(missing)}, and a FLUX.3 Image Klein package must carry the FLUX "
                "Kommunity License of the model and the Apache-2.0 license of its text encoder. Run "
                f"`mlxgen download --model {official.aliases[0]}` to fetch them, or copy {links} into that "
                "folder at the same place, then prepare again."
            )

    @staticmethod
    def check_checkpoint_kind(weights: LoadedWeights, model_config: ModelConfig, model_path: str) -> None:
        flow_map = model_config.transformer_overrides["flow_map"]
        is_distilled = "target_timestep_embedder" in (weights.transformer or {})
        if is_distilled == flow_map:
            return
        found, expected, right = (
            ("distilled", "base", ModelConfig.flux3_image_klein())
            if is_distilled
            else ("base", "distilled", ModelConfig.flux3_image_klein_base())
        )
        raise ModelConfigError(
            f"The weights at '{model_path}' are the FLUX.3 Image Klein {found} checkpoint, "
            f"but the model was configured as the {expected} one. "
            f"Load them as '{right.aliases[0]}' (for a local folder: --base-model {right.aliases[0]})."
        )

    @staticmethod
    def check_complete(model, weights: LoadedWeights, model_path: str) -> None:
        # The weights are applied with strict=False: a tensor missing from the checkpoint would stay random, and one
        # under a foreign name would be dropped without a word.
        for name in Flux3Initializer.COMPONENTS:
            module = getattr(model, name)
            expected = {key for key, _ in tree_flatten(module.parameters())}
            if weights.meta_data.quantization_level is None:
                # Quantized after loading: the scales and biases come from the quantization, not from the checkpoint.
                expected -= Flux3Initializer._quantization_parameters(module)
            loaded = {key for key, _ in tree_flatten(weights.components.get(name) or {})}
            computed = Flux3Initializer.COMPUTED_PARAMETERS.get(name, frozenset())
            problems = [
                Flux3Initializer._describe(names, label)
                for names, label in ((expected - loaded - computed, "missing"), (loaded - expected, "unexpected"))
                if names
            ]
            if problems:
                raise ModelConfigError(
                    f"The FLUX.3 Image Klein {name} weights at '{model_path}' do not match the model: "
                    f"{'; '.join(problems)}. Download the checkpoint again, or prepare the package again from the "
                    "official repository."
                )

    @staticmethod
    def _resolve_root(path: str, model_config: ModelConfig) -> Path:
        required = Flux3WeightDefinition.get_download_patterns()
        if not downloads_enabled():
            return PathResolution.resolve(path=path, patterns=required)
        # A flow that may download (mlxgen prepare) fetches the licenses first and refuses a source without them
        # before any weight is downloaded or loaded, then takes the weights from a folder that holds the licenses too.
        licenses = list(Flux3WeightDefinition.LICENSE_FILES)
        Flux3Initializer.require_licenses(PathResolution.resolve(path=path, patterns=licenses), model_config)
        return PathResolution.resolve(path=path, patterns=required + licenses)

    @staticmethod
    def _init_models(model) -> None:
        model.vae = Flux2VAE()
        model.transformer = Flux3Transformer(**model.model_config.transformer_overrides)
        model.text_encoder = Qwen3TextEncoder(**model.model_config.text_encoder_overrides)

    @staticmethod
    def _apply_weights(model, weights: LoadedWeights, quantize: int | None) -> None:
        model.bits = WeightApplier.apply_and_quantize(
            weights=weights,
            quantize_arg=quantize,
            weight_definition=Flux3WeightDefinition,
            models={name: getattr(model, name) for name in Flux3Initializer.COMPONENTS},
        )

    @staticmethod
    def _quantization_parameters(module: nn.Module) -> set[str]:
        quantized = {
            path
            for path, child in module.named_modules()
            if isinstance(child, (nn.QuantizedLinear, nn.QuantizedEmbedding))
        }
        return {
            key
            for key, _ in tree_flatten(module.parameters())
            if key.rpartition(".")[0] in quantized and key.rpartition(".")[2] in ("scales", "biases")
        }

    @staticmethod
    def _describe(names: set[str], label: str) -> str:
        shown = sorted(names)[: Flux3Initializer.NAMES_SHOWN]
        more = ", ..." if len(names) > len(shown) else ""
        return f"{len(names)} {label} tensors ({', '.join(shown)}{more})"
