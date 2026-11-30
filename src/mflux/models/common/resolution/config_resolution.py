import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from mflux.models.common.resolution.actions import ConfigAction, Rule

if TYPE_CHECKING:
    from mflux.models.common.config.model_config import ModelConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ResolvedModelConfig:
    model_config: "ModelConfig"
    identity_source: str


class ConfigResolution:
    RULES = frozenset(
        {
            Rule(priority=0, name="exact_match", check="is_exact_match", action=ConfigAction.EXACT_MATCH),
            Rule(priority=1, name="explicit_base", check="has_explicit_base", action=ConfigAction.EXPLICIT_BASE),
            Rule(priority=2, name="infer_substring", check="can_infer_substring", action=ConfigAction.INFER_SUBSTRING),
            Rule(priority=3, name="error", check="always", action=ConfigAction.ERROR),
        }
    )

    @staticmethod
    def resolve(model_name: str, base_model: str | None = None) -> "ModelConfig":
        return ConfigResolution.resolve_with_source(model_name=model_name, base_model=base_model).model_config

    @staticmethod
    def resolve_with_source(model_name: str, base_model: str | None = None) -> ResolvedModelConfig:
        from mflux.models.common.config.model_config import AVAILABLE_MODELS, ModelConfig
        from mflux.utils.exceptions import InvalidBaseModel, ModelConfigError

        if ConfigResolution._is_unsupported_flux2_dev(model_name):
            raise ModelConfigError(
                "black-forest-labs/FLUX.2-dev is not supported by the current MLX-Gen FLUX.2 runtime. "
                "Use a supported FLUX.2 Klein model, or add a first-class FLUX.2-dev model config and "
                "weight mapping before using FLUX.2-dev adapters."
            )
        flux3_refusal = ConfigResolution.unsupported_flux3_name_message(model_name)
        if flux3_refusal is not None:
            raise ModelConfigError(flux3_refusal)

        base_models = sorted(
            [m for m in AVAILABLE_MODELS.values() if m.base_model is None],
            key=lambda x: x.priority,
        )

        ctx = {
            "model_name": model_name,
            "base_model": base_model,
            "base_models": base_models,
            "ModelConfig": ModelConfig,
            "InvalidBaseModel": InvalidBaseModel,
            "ModelConfigError": ModelConfigError,
        }

        for rule in sorted(ConfigResolution.RULES, key=lambda r: r.priority):
            if ConfigResolution._check(rule.check, ctx):
                logger.debug(f"Config resolution: '{model_name}' → rule '{rule.name}' ({rule.action.value})")
                return ConfigResolution._execute(rule.action, ctx)

        raise ValueError(f"No rule matched for model_name: {model_name}")

    @staticmethod
    def identifying_name(model_name: str) -> str:
        # The one rule shared with AbstractVision (local-model-name spec): a local path is named by its own last
        # component, or, inside a Hugging Face cache, by the repository id followed by the path below the snapshot
        # root. A parent directory never names it; aliases, repository ids and empty text pass through unchanged.
        if not isinstance(model_name, str) or not model_name.strip():
            return model_name
        if not ConfigResolution._is_local_path(model_name):
            return model_name
        parts = Path(os.path.abspath(os.path.expanduser(model_name))).parts
        for index in range(len(parts) - 1, -1, -1):
            if not parts[index].startswith("models--"):
                continue
            org, _, name = parts[index].removeprefix("models--").partition("--")
            repo_id = f"{org}/{name}" if name else org
            below = parts[index + 1 :]
            if not below:
                return repo_id
            if below[0] == "snapshots" and len(below) >= 2:
                return "/".join((repo_id, *below[2:]))
        return parts[-1]

    @staticmethod
    def unsupported_flux3_name_message(model_name: str) -> str | None:
        # Sibling repositories whose names carry a FLUX.3 alias or the FLUX.1 "dev" alias but hold no
        # FLUX.3 Image Klein checkpoint: refused by name before substring inference picks a wrong entry.
        normalized = ConfigResolution.identifying_name(model_name).lower().replace("\\", "/").replace("--", "/")
        if "klein-pup" in normalized:
            return (
                f"{model_name} is the FLUX.3 Image Klein prompt upsampler, a language model that rewrites prompts, "
                "not an image checkpoint, and MLX-Gen does not run it. Use flux3-image-klein or "
                "flux3-image-klein-base to generate images."
            )
        if any(token in normalized for token in ("flux.3-dev", "flux-3-dev", "flux3-dev", "flux.3/dev")):
            return (
                f"{model_name} names FLUX.3 Dev, which is not released and has no MLX-Gen configuration. "
                "MLX-Gen runs FLUX.3 Image Klein: flux3-image-klein or flux3-image-klein-base."
            )
        return None

    @staticmethod
    def unidentified_local_path_hint(model_name: str, option: str) -> str | None:
        if not isinstance(model_name, str) or not model_name.strip() or not ConfigResolution._is_local_path(model_name):
            return None
        return (
            f"a local folder is identified by its own name ({ConfigResolution.identifying_name(model_name)!r}), "
            f"not by a parent directory: pass {option}"
        )

    @staticmethod
    def _check(check: str, ctx: dict) -> bool:
        if check == "is_exact_match":
            model_name = ctx["model_name"]
            for base in ctx["base_models"]:
                if model_name == base.model_name or model_name in base.aliases:
                    return True
            return False
        if check == "has_explicit_base":
            return ctx["base_model"] is not None
        if check == "can_infer_substring":
            model_name_lower = ConfigResolution.identifying_name(ctx["model_name"]).lower()
            for base in ctx["base_models"]:
                for alias in base.inference_aliases:
                    if alias and alias.lower() in model_name_lower:
                        return True
            return False
        if check == "always":
            return True
        return False

    @staticmethod
    def _execute(action: ConfigAction, ctx: dict) -> ResolvedModelConfig:
        model_name = ctx["model_name"]
        base_model = ctx["base_model"]
        base_models = ctx["base_models"]
        InvalidBaseModel = ctx["InvalidBaseModel"]
        ModelConfigError = ctx["ModelConfigError"]

        if action == ConfigAction.EXACT_MATCH:
            for base in base_models:
                if model_name == base.model_name or model_name in base.aliases:
                    return ResolvedModelConfig(model_config=base, identity_source="catalog")
            raise ValueError("Exact match check passed but no match found")

        if action == ConfigAction.EXPLICIT_BASE:
            allowed_names = []
            for base in base_models:
                allowed_names.extend(base.aliases + [base.model_name])
            if base_model not in allowed_names:
                raise InvalidBaseModel(f"Invalid base_model. Choose one of {allowed_names}")

            default_base = next(
                (b for b in base_models if base_model == b.model_name or base_model in b.aliases),
                None,
            )
            return ResolvedModelConfig(
                model_config=ConfigResolution._create_config(model_name, default_base),
                identity_source="explicit_base",
            )

        if action == ConfigAction.INFER_SUBSTRING:
            model_name_lower = ConfigResolution.identifying_name(model_name).lower()
            matching_bases = [
                (b, alias)
                for b in base_models
                for alias in b.inference_aliases
                if alias and alias.lower() in model_name_lower
            ]
            if not matching_bases:
                raise ModelConfigError(ConfigResolution._cannot_infer_message(model_name))

            default_base = sorted(matching_bases, key=lambda x: (-len(x[1]), x[0].priority))[0][0]
            return ResolvedModelConfig(
                model_config=ConfigResolution._create_config(model_name, default_base),
                identity_source=(
                    "official_prepared"
                    if ConfigResolution._is_official_prepared_repo_id(model_name)
                    else "infer_substring"
                ),
            )

        if action == ConfigAction.ERROR:
            raise ModelConfigError(ConfigResolution._cannot_infer_message(model_name))

        raise ValueError(f"Unknown action: {action}")

    @staticmethod
    def _create_config(model_name: str, base: "ModelConfig") -> "ModelConfig":
        from mflux.models.common.config.model_config import ModelConfig

        return ModelConfig(
            aliases=base.aliases,
            model_name=model_name,
            base_model=base.model_name,
            controlnet_model=base.controlnet_model,
            custom_transformer_model=base.custom_transformer_model,
            num_train_steps=base.num_train_steps,
            max_sequence_length=base.max_sequence_length,
            supports_guidance=base.supports_guidance,
            requires_sigma_shift=base.requires_sigma_shift,
            priority=base.priority,
            transformer_overrides=dict(base.transformer_overrides),
            text_encoder_overrides=dict(base.text_encoder_overrides),
            inference_aliases=list(base.inference_aliases),
            sigma_base_shift=base.sigma_base_shift,
            sigma_max_shift=base.sigma_max_shift,
            sigma_base_seq_len=base.sigma_base_seq_len,
            sigma_max_seq_len=base.sigma_max_seq_len,
            sigma_shift_terminal=base.sigma_shift_terminal,
        )

    @staticmethod
    def _is_unsupported_flux2_dev(model_name: str) -> bool:
        normalized = ConfigResolution.identifying_name(model_name).lower().replace("\\", "/").replace("--", "/")
        return "flux.2-dev" in normalized or "flux.2/dev" in normalized

    @staticmethod
    def _cannot_infer_message(model_name: str) -> str:
        hint = ConfigResolution.unidentified_local_path_hint(model_name, "base_model=<alias>")
        return f"Cannot infer base_model from {model_name}" + (f": {hint}" if hint else "")

    @staticmethod
    def _is_local_path(model_name: str) -> bool:
        # A relative text that is not on disk is a repository id, an alias or a spec, however many `/` it has.
        if model_name.startswith(("/", "./", "../", "~")) or model_name in (".", ".."):
            return True
        return os.path.exists(model_name)

    @staticmethod
    def _is_official_prepared_repo_id(model_name: str) -> bool:
        from mflux.models.common.config.model_config import AVAILABLE_MODELS

        normalized = model_name.replace("\\", "/")
        if not normalized.startswith("AbstractFramework/"):
            return False
        if normalized.count("/") != 1:
            return False
        if normalized.startswith(("./", "../", "~/")) or normalized.startswith("/"):
            return False
        if Path(normalized).exists():
            return False
        repo_slug = normalized.split("/", 1)[1].lower()
        return repo_slug in ConfigResolution._official_prepared_repo_slugs(
            tuple(sorted(model.model_name for model in AVAILABLE_MODELS.values() if model.base_model is None))
        )

    @staticmethod
    @lru_cache(maxsize=1)
    def _official_prepared_repo_slugs(base_model_names: tuple[str, ...]) -> frozenset[str]:
        slugs: set[str] = set()
        for model_name in base_model_names:
            repo_slug = Path(model_name).name.lower().replace("_", "-")
            slugs.add(repo_slug)
            slugs.add(f"{repo_slug}-4bit")
            slugs.add(f"{repo_slug}-8bit")
            slugs.add(f"{repo_slug}-bf16")
        return frozenset(slugs)
