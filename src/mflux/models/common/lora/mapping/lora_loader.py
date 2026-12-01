import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from safetensors import SafetensorError, safe_open

from mflux.models.common.lora.layer.fused_linear_lora_layer import FusedLoRALinear
from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear
from mflux.models.common.lora.mapping.lora_mapping import LoRATarget
from mflux.models.common.resolution.lora_resolution import LoraResolution


class LoRAApplicationError(ValueError):
    pass


class LoRAStrictLoadError(LoRAApplicationError):
    UNMATCHED = "unmatched"
    DUPLICATE_SLOT = "duplicate_slot"
    INCOMPLETE_PAIR = "incomplete_pair"
    MISSING_TARGET = "missing_target"
    SHAPE_MISMATCH = "shape_mismatch"
    BAD_ALPHA = "bad_alpha"

    _DESCRIPTIONS = {
        UNMATCHED: "key(s) match no layer of this model",
        DUPLICATE_SLOT: "key(s) give the same layer matrix as another key of the file",
        INCOMPLETE_PAIR: "key(s) lack the other half of their down/up pair",
        MISSING_TARGET: "key(s) target a layer that does not exist in this model",
        SHAPE_MISMATCH: "key(s) hold matrices whose shapes do not fit their target layer",
        BAD_ALPHA: "key(s) hold an alpha that is not one finite positive number",
    }

    def __init__(self, path: str, kind: str, keys: list[str]):
        self.path = path
        self.kind = kind
        shown = ", ".join(keys[:5])
        more = f", and {len(keys) - 5} more" if len(keys) > 5 else ""
        super().__init__(
            f"LoRA file {path} was not loaded: {len(keys)} {LoRAStrictLoadError._DESCRIPTIONS[kind]}: {shown}{more}."
        )


@dataclass
class PatternMatch:
    source_pattern: str
    target_path: str
    matrix_name: str  # "lora_A", "lora_B", or "alpha"
    transpose: bool
    transform: Callable[[mx.array], mx.array] | None = None


@dataclass
class LoRAFileMatch:
    requested_path: str
    resolved_path: str
    scale: float
    total_key_count: int
    unmatched_keys: list[str]
    matched_key_count: int
    lora_data_by_target: dict[str, dict[str, mx.array]] = field(default_factory=dict)
    keys_by_slot: dict[tuple[str, str], list[str]] = field(default_factory=dict)
    # Keys of the file that became one key once their prefix or adapter name was removed.
    merged_keys: list[str] = field(default_factory=list)

    def keys_for_target(self, target_path: str) -> list[str]:
        keys: dict[str, None] = {}
        for (slot_target, _), slot_keys in self.keys_by_slot.items():
            if slot_target == target_path:
                keys.update(dict.fromkeys(slot_keys))
        return list(keys)


@dataclass(frozen=True)
class LoRAFileReport:
    requested_path: str
    resolved_path: str
    scale: float
    role: str | None
    total_key_count: int
    matched_key_count: int
    unmatched_key_count: int
    applied_target_count: int

    def to_dict(self) -> dict:
        return {
            "requested_path": self.requested_path,
            "resolved_path": self.resolved_path,
            "scale": round(self.scale, 4),
            "role": self.role,
            "total_key_count": self.total_key_count,
            "matched_key_count": self.matched_key_count,
            "unmatched_key_count": self.unmatched_key_count,
            "applied_target_count": self.applied_target_count,
        }


@dataclass(frozen=True)
class LoRAApplicationResult:
    resolved_paths: list[str]
    resolved_scales: list[float]
    reports: tuple[LoRAFileReport, ...]

    def extra_metadata(self) -> dict:
        if not self.reports:
            return {}
        return {
            "lora_application_reports": [report.to_dict() for report in self.reports],
            "lora_applied_file_count": len(self.reports),
            "lora_applied_target_count": sum(report.applied_target_count for report in self.reports),
        }


class LoRALoader:
    _debug_enabled = False
    _KNOWN_STATE_DICT_PREFIXES = (
        "base_model.model.model.",
        "base_model.model.",
        "lora_unet.",
        "lora_transformer.",
    )
    _LORA_DOWN_KEY = re.compile(r"\.lora_(A|down)(\.[^.]+)?\.weight$")
    _PEFT_METADATA_KEY = "lora_adapter_metadata"
    # Diffusers prefixes each component's PEFT config with the component name; a bare config has no prefix.
    _PEFT_DENOISER_PREFIX = "transformer."

    @staticmethod
    def set_debug_enabled(debug_enabled: bool) -> None:
        LoRALoader._debug_enabled = debug_enabled

    @staticmethod
    def load_and_apply_lora(
        lora_mapping: list[LoRATarget],
        transformer: nn.Module,
        lora_paths: list[str] | None = None,
        lora_scales: list[float] | None = None,
        role: str | None = None,
        state_dict_transform: Callable[[dict[str, mx.array], nn.Module], dict[str, mx.array]] | None = None,
    ) -> tuple[list[str], list[float]]:
        result = LoRALoader.load_and_apply_lora_detailed(
            lora_mapping=lora_mapping,
            transformer=transformer,
            lora_paths=lora_paths,
            lora_scales=lora_scales,
            role=role,
            state_dict_transform=state_dict_transform,
        )
        return result.resolved_paths, result.resolved_scales

    @staticmethod
    def load_and_apply_lora_detailed(
        lora_mapping: list[LoRATarget],
        transformer: nn.Module,
        lora_paths: list[str] | None = None,
        lora_scales: list[float] | None = None,
        role: str | None = None,
        state_dict_transform: Callable[[dict[str, mx.array], nn.Module], dict[str, mx.array]] | None = None,
        *,
        strict: bool = False,
        adapter_dtype: mx.Dtype | None = None,
    ) -> LoRAApplicationResult:
        resolved_paths = LoraResolution.resolve_paths(lora_paths)
        if not resolved_paths:
            if lora_scales:
                raise LoRAApplicationError("--lora-scales requires --lora-paths.")
            return LoRAApplicationResult(resolved_paths=[], resolved_scales=[], reports=())

        resolved_scales = LoraResolution.resolve_scales(lora_scales, len(resolved_paths))
        if len(resolved_scales) != len(resolved_paths):
            raise ValueError(
                f"Number of LoRA scales ({len(resolved_scales)}) must match number of LoRA files ({len(resolved_paths)})"
            )

        print(f"📦 Loading {len(resolved_paths)} LoRA file(s)...")

        requested_paths = lora_paths or resolved_paths
        pattern_mappings = LoRALoader._build_pattern_mappings(lora_mapping)
        reports: list[LoRAFileReport] = []
        if strict:
            # Every file is matched and checked before the first layer of the model is replaced.
            file_matches = []
            for requested_path, resolved_path, scale in zip(requested_paths, resolved_paths, resolved_scales):
                file_match = LoRALoader._match_file(
                    transformer, requested_path, resolved_path, scale, pattern_mappings, state_dict_transform, strict
                )
                LoRALoader._check_strict(transformer, file_match)
                file_matches.append(file_match)
            for file_match in file_matches:
                applied_count = LoRALoader._apply_file_match(
                    transformer, file_match, role=role, adapter_dtype=adapter_dtype
                )
                reports.append(LoRALoader._report(file_match, applied_count, role=role))
        else:
            for requested_path, resolved_path, scale in zip(requested_paths, resolved_paths, resolved_scales):
                file_match = LoRALoader._match_file(
                    transformer, requested_path, resolved_path, scale, pattern_mappings, state_dict_transform, strict
                )
                applied_count = LoRALoader._apply_file_match(
                    transformer, file_match, role=role, adapter_dtype=adapter_dtype
                )
                reports.append(LoRALoader._report(file_match, applied_count, role=role))

        print("✅ All LoRA weights applied successfully")

        return LoRAApplicationResult(
            resolved_paths=resolved_paths,
            resolved_scales=resolved_scales,
            reports=tuple(reports),
        )

    @staticmethod
    def extra_metadata_for_model(model) -> dict | None:
        result = getattr(model, "lora_application_result", None)
        if result is None:
            return None
        metadata = result.extra_metadata()
        return metadata or None

    @staticmethod
    def read_header(path: str | Path) -> tuple[dict[str, str], dict[str, tuple[int, ...]], dict[str, str]]:
        # The metadata, and the shape and safetensors type name (F32, BF16, ...) of each tensor.
        try:
            with safe_open(str(path), framework="numpy") as handle:
                metadata = handle.metadata() or {}
                slices = {key: handle.get_slice(key) for key in handle.keys()}
                tensor_shapes = {key: tuple(tensor.get_shape()) for key, tensor in slices.items()}
                tensor_types = {key: tensor.get_dtype() for key, tensor in slices.items()}
        except (FileNotFoundError, OSError, SafetensorError) as e:
            raise LoRAApplicationError(f"Failed to read LoRA file {path}: {e}") from e
        return metadata, tensor_shapes, tensor_types

    @staticmethod
    def alpha_scale_from_header(
        metadata: dict[str, str],
        tensor_shapes: dict[str, tuple[int, ...]],
        source: str,
    ) -> float:
        empty = sorted(key for key, shape in tensor_shapes.items() if not key.endswith(".alpha") and 0 in shape)
        if empty:
            raise LoRAStrictLoadError(source, LoRAStrictLoadError.SHAPE_MISMATCH, empty)
        if any(key.endswith(".alpha") for key in tensor_shapes):
            # The loader folds in each per-layer alpha; a layer without one keeps a factor of 1.
            return 1.0
        config = LoRALoader._peft_denoiser_config(metadata, source)
        if config is None:
            return 1.0
        ranks = sorted(
            {shape[0] for key, shape in tensor_shapes.items() if shape and LoRALoader._LORA_DOWN_KEY.search(key)}
        )
        if config.get("r") is not None:
            declared = LoRALoader._finite_positive(config["r"], "r", source)
            if any(rank != declared for rank in ranks):
                raise LoRAApplicationError(
                    f"LoRA file {source} declares r = {config['r']!r} in lora_adapter_metadata, but its down "
                    f"matrices have rank {', '.join(str(rank) for rank in ranks)}."
                )
        if config.get("lora_alpha") is None:
            return 1.0
        alpha = LoRALoader._finite_positive(config["lora_alpha"], "lora_alpha", source)
        if len(ranks) != 1:
            raise LoRAApplicationError(
                f"LoRA file {source} declares one lora_alpha in lora_adapter_metadata, which needs one rank for all "
                f"its down matrices; found rank(s): {', '.join(str(rank) for rank in ranks) or 'none'}."
            )
        return alpha / ranks[0]

    @staticmethod
    def _match_file(
        transformer: nn.Module,
        requested_path: str,
        resolved_path: str,
        scale: float,
        pattern_mappings: list[PatternMatch],
        state_dict_transform: Callable[[dict[str, mx.array], nn.Module], dict[str, mx.array]] | None,
        strict: bool,
    ) -> LoRAFileMatch:
        if not Path(resolved_path).exists():
            raise LoRAApplicationError(f"LoRA file not found: {resolved_path}")

        print(f"🔧 Applying LoRA: {Path(resolved_path).name} (scale={scale})")

        try:
            loaded = dict(mx.load(resolved_path, return_metadata=True)[0].items())
        except (FileNotFoundError, ValueError, RuntimeError) as e:
            raise LoRAApplicationError(f"Failed to load LoRA file {resolved_path}: {e}") from e

        # Clean PEFT/Diffusers prefixes from weight keys
        names = {key: LoRALoader._normalize_state_dict_key(key) for key in loaded}
        if strict:
            # Every adapter name is removed: two adapter names in one file then meet on one slot and are refused.
            names = {
                key: LoRALoader._PEFT_ADAPTER_INFIX_PATTERN.sub(r".\1.weight", name) for key, name in names.items()
            }
        originals: dict[str, list[str]] = {}
        for key, name in names.items():
            originals.setdefault(name, []).append(key)
        weights = {names[key]: value for key, value in loaded.items()}
        if not strict:
            weights = LoRALoader._normalize_peft_adapter_infix(weights)

        if state_dict_transform is not None:
            weights = state_dict_transform(weights, transformer)

        lora_data_by_target, keys_by_slot, matched_keys = LoRALoader._match_weights(weights, pattern_mappings)
        return LoRAFileMatch(
            requested_path=requested_path,
            resolved_path=resolved_path,
            scale=scale,
            total_key_count=len(weights),
            unmatched_keys=sorted(set(weights.keys()) - matched_keys),
            matched_key_count=len(matched_keys),
            lora_data_by_target=lora_data_by_target,
            keys_by_slot=keys_by_slot,
            merged_keys=[key for keys in originals.values() if len(keys) > 1 for key in keys],
        )

    @staticmethod
    def _check_strict(transformer: nn.Module, file_match: LoRAFileMatch) -> None:
        path = file_match.resolved_path
        if file_match.total_key_count == 0:
            raise LoRAApplicationError(f"LoRA file {path} did not match any known adapter keys.")
        if file_match.unmatched_keys:
            raise LoRAStrictLoadError(path, LoRAStrictLoadError.UNMATCHED, file_match.unmatched_keys)

        duplicated = file_match.merged_keys + [
            key for keys in file_match.keys_by_slot.values() if len(keys) > 1 for key in keys
        ]
        if duplicated:
            raise LoRAStrictLoadError(path, LoRAStrictLoadError.DUPLICATE_SLOT, list(dict.fromkeys(duplicated)))

        incomplete = [
            key
            for target_path, lora_data in file_match.lora_data_by_target.items()
            if "lora_A" not in lora_data or "lora_B" not in lora_data
            for key in file_match.keys_for_target(target_path)
        ]
        if incomplete:
            raise LoRAStrictLoadError(path, LoRAStrictLoadError.INCOMPLETE_PAIR, incomplete)

        bad_alpha = [
            key
            for target_path, lora_data in file_match.lora_data_by_target.items()
            if "alpha" in lora_data and not LoRALoader._is_finite_positive_scalar(lora_data["alpha"])
            for key in file_match.keys_by_slot[(target_path, "alpha")]
        ]
        if bad_alpha:
            raise LoRAStrictLoadError(path, LoRAStrictLoadError.BAD_ALPHA, bad_alpha)

        modules = {
            target_path: LoRALoader._find_module(transformer, target_path)
            for target_path in file_match.lora_data_by_target
        }
        missing = [
            key
            for target_path, module in modules.items()
            if module is None
            for key in file_match.keys_for_target(target_path)
        ]
        if missing:
            raise LoRAStrictLoadError(path, LoRAStrictLoadError.MISSING_TARGET, missing)

        misfit = [
            key
            for target_path, lora_data in file_match.lora_data_by_target.items()
            if LoRALoader._matrix_shape_problem(
                modules[target_path], lora_data["lora_A"], lora_data["lora_B"], target_path
            )
            for key in file_match.keys_for_target(target_path)
        ]
        if misfit:
            raise LoRAStrictLoadError(path, LoRAStrictLoadError.SHAPE_MISMATCH, misfit)

    @staticmethod
    def _apply_file_match(
        transformer: nn.Module, file_match: LoRAFileMatch, *, role: str | None, adapter_dtype: mx.Dtype | None
    ) -> int:
        applied_count = 0
        for target_path, lora_data in file_match.lora_data_by_target.items():
            if LoRALoader._apply_lora_matrices_to_target(
                transformer, target_path, lora_data, file_match.scale, role=role, adapter_dtype=adapter_dtype
            ):
                applied_count += 1
        return applied_count

    @staticmethod
    def _report(file_match: LoRAFileMatch, applied_count: int, *, role: str | None) -> LoRAFileReport:
        resolved_path = file_match.resolved_path
        matched_count = file_match.matched_key_count
        unmatched_keys = file_match.unmatched_keys

        if not matched_count:
            raise LoRAApplicationError(f"LoRA file {resolved_path} did not match any known adapter keys.")
        if applied_count <= 0:
            raise LoRAApplicationError(
                f"LoRA file {resolved_path} matched {matched_count} keys but did not apply to any model layer."
            )

        print(f"   ✅ Applied to {applied_count} layers ({matched_count}/{file_match.total_key_count} keys matched)")

        if unmatched_keys:
            print(f"   ⚠️  {len(unmatched_keys)} unmatched keys in LoRA file:")
            for key in unmatched_keys[:5]:
                print(f"      - {key}")
            if len(unmatched_keys) > 5:
                print(f"      ... and {len(unmatched_keys) - 5} more")

        return LoRAFileReport(
            requested_path=file_match.requested_path,
            resolved_path=resolved_path,
            scale=file_match.scale,
            role=role,
            total_key_count=file_match.total_key_count,
            matched_key_count=matched_count,
            unmatched_key_count=len(unmatched_keys),
            applied_target_count=applied_count,
        )

    @staticmethod
    def _peft_denoiser_config(metadata: dict[str, str], source: str) -> dict | None:
        raw = metadata.get(LoRALoader._PEFT_METADATA_KEY)
        if not raw:
            return None
        try:
            packed = json.loads(raw)
        except json.JSONDecodeError as e:
            raise LoRAApplicationError(f"LoRA file {source} has lora_adapter_metadata that is not valid JSON.") from e
        if not isinstance(packed, dict):
            raise LoRAApplicationError(f"LoRA file {source} has lora_adapter_metadata that is not a JSON object.")

        # The transformer's configuration is taken whole when the file has one, else the bare one; never a mix.
        prefix = LoRALoader._PEFT_DENOISER_PREFIX
        config = {key[len(prefix) :]: value for key, value in packed.items() if key.startswith(prefix)}
        config = config or {key: value for key, value in packed.items() if "." not in key}
        if not config:
            return None

        refusals = (
            ("alpha_pattern", bool(config.get("alpha_pattern")), "sets a different alpha for some layers"),
            ("rank_pattern", bool(config.get("rank_pattern")), "sets a different rank for some layers"),
            ("use_rslora", LoRALoader._peft_flag_set(config, "use_rslora"), "uses rank-stabilized scaling (rsLoRA)"),
            ("use_dora", LoRALoader._peft_flag_set(config, "use_dora"), "is a DoRA adapter"),
        )
        for name, refused, meaning in refusals:
            if refused:
                raise LoRAApplicationError(
                    f"LoRA file {source} {meaning} ({name} in lora_adapter_metadata), which is not supported."
                )
        return config

    @staticmethod
    def _peft_flag_set(config: dict, name: str) -> bool:
        # Only false or an absent flag is off: 0 or "false" is not (0 == False in Python, hence the identity test).
        value = config.get(name)
        return value is not None and value is not False

    @staticmethod
    def _finite_positive(value, name: str, source: str) -> float:
        # A JSON number: text and booleans are refused.
        number = None
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            try:
                number = float(value)
            except OverflowError:
                number = None
        if number is None or not math.isfinite(number) or number <= 0:
            raise LoRAApplicationError(
                f"LoRA file {source} declares {name} = {value!r} in lora_adapter_metadata; "
                "it must be a finite positive number."
            )
        return number

    @staticmethod
    def _is_finite_positive_scalar(value: mx.array) -> bool:
        if value.size != 1:
            return False
        number = float(value.astype(mx.float32).reshape(()))
        return math.isfinite(number) and number > 0

    @staticmethod
    def _build_pattern_mappings(targets: list[LoRATarget]) -> list[PatternMatch]:
        mappings = []

        for target in targets:
            # Add up weight patterns (lora_B)
            for pattern in target.possible_up_patterns:
                mappings.extend(
                    PatternMatch(
                        source_pattern=alias,
                        target_path=target.model_path,
                        matrix_name="lora_B",
                        transpose=True,
                        transform=target.up_transform,
                    )
                    for alias in LoRALoader._pattern_aliases(pattern)
                )

            # Add down weight patterns (lora_A)
            for pattern in target.possible_down_patterns:
                mappings.extend(
                    PatternMatch(
                        source_pattern=alias,
                        target_path=target.model_path,
                        matrix_name="lora_A",
                        transpose=True,
                        transform=target.down_transform,
                    )
                    for alias in LoRALoader._pattern_aliases(pattern)
                )

            # Add alpha patterns (no transpose, no transform)
            for pattern in target.possible_alpha_patterns:
                mappings.extend(
                    PatternMatch(
                        source_pattern=alias,
                        target_path=target.model_path,
                        matrix_name="alpha",
                        transpose=False,
                        transform=None,
                    )
                    for alias in LoRALoader._pattern_aliases(pattern)
                )

        return mappings

    @staticmethod
    def _normalize_state_dict_key(key: str) -> str:
        for prefix in LoRALoader._KNOWN_STATE_DICT_PREFIXES:
            if key.startswith(prefix):
                return key[len(prefix) :]
        return key

    _PEFT_ADAPTER_INFIX_PATTERN = re.compile(r"\.(lora_[AB])\.([^.]+)\.weight$")

    @staticmethod
    def _normalize_peft_adapter_infix(weights: dict[str, mx.array]) -> dict[str, mx.array]:
        # PEFT state dicts saved with the adapter name retained use
        # `...lora_A.<adapter>.weight` (e.g. `.lora_A.default.weight`, the
        # format DiffSynth-trained Wan LoRAs such as SVI ship in). Strip the
        # infix ONLY when the file uses exactly one adapter name: with several
        # adapters the strip would collide keys, so those files stay untouched
        # and fail loudly as unmatched instead of merging silently.
        adapter_names = {
            match.group(2) for key in weights if (match := LoRALoader._PEFT_ADAPTER_INFIX_PATTERN.search(key))
        }
        if len(adapter_names) != 1:
            return weights
        return {LoRALoader._PEFT_ADAPTER_INFIX_PATTERN.sub(r".\1.weight", key): value for key, value in weights.items()}

    @staticmethod
    def _pattern_aliases(pattern: str) -> tuple[str, ...]:
        normalized_pattern = LoRALoader._normalize_state_dict_key(pattern)
        if normalized_pattern == pattern:
            return (pattern,)
        return tuple(dict.fromkeys((pattern, normalized_pattern)))

    @staticmethod
    def _match_weights(
        weights: dict[str, mx.array],
        pattern_mappings: list[PatternMatch],
    ) -> tuple[dict[str, dict[str, mx.array]], dict[tuple[str, str], list[str]], set[str]]:
        lora_data_by_target: dict[str, dict[str, mx.array]] = {}
        keys_by_slot: dict[tuple[str, str], list[str]] = {}
        matched_keys: set[str] = set()

        # For each weight key, find ALL matching patterns (not just first)
        # This allows multiple targets to use the same source (e.g., QKV split)
        for weight_key, weight_value in weights.items():
            for mapping in pattern_mappings:
                match_result = LoRALoader._match_pattern(weight_key, mapping.source_pattern)
                if match_result is None:
                    continue

                matched_keys.add(weight_key)
                block_idx = match_result

                # Resolve target path with block index if needed
                target_path = mapping.target_path
                if block_idx is not None and "{block}" in target_path:
                    target_path = target_path.format(block=block_idx)

                # Apply transform if specified
                transformed_value = weight_value
                if mapping.transform is not None:
                    transformed_value = mapping.transform(weight_value)

                # Apply transpose if needed
                if mapping.transpose:
                    transformed_value = transformed_value.T

                # A later key for the same slot replaces the earlier one; strict loading refuses that instead.
                lora_data_by_target.setdefault(target_path, {})[mapping.matrix_name] = transformed_value
                slot_keys = keys_by_slot.setdefault((target_path, mapping.matrix_name), [])
                if weight_key not in slot_keys:
                    slot_keys.append(weight_key)

        return lora_data_by_target, keys_by_slot, matched_keys

    @staticmethod
    def _match_pattern(weight_key: str, pattern: str) -> int | None:
        if "{block}" in pattern:
            # Find all numbers in the weight key
            numbers_in_key = re.findall(r"\d+", weight_key)
            for num_str in numbers_in_key:
                test_block_idx = int(num_str)
                concrete_pattern = pattern.replace("{block}", str(test_block_idx))
                if weight_key == concrete_pattern:
                    return test_block_idx
            return None
        else:
            if weight_key == pattern:
                return 0  # Return 0 to indicate match (no block)
            return None

    @staticmethod
    def _apply_lora_matrices_to_target(
        transformer: nn.Module,
        target_path: str,
        lora_data: dict,
        scale: float,
        *,
        role: str | None,
        adapter_dtype: mx.Dtype | None = None,
    ) -> bool:
        current_module = LoRALoader._find_module(transformer, target_path)
        if current_module is None:
            raise LoRAApplicationError(f"Could not find LoRA target path: {target_path}")
        path_parts = target_path.split(".")

        if "lora_A" not in lora_data or "lora_B" not in lora_data:
            raise LoRAApplicationError(f"Missing required LoRA matrices for target path: {target_path}")

        # Values are already transformed and transposed
        lora_A = lora_data["lora_A"]
        lora_B = lora_data["lora_B"]
        if adapter_dtype is not None:
            # A float32 adapter on a bfloat16 layer would otherwise promote the layer output to float32.
            lora_A = lora_A.astype(adapter_dtype)
            lora_B = lora_B.astype(adapter_dtype)

        effective_scale = scale

        is_linear = hasattr(current_module, "weight")
        is_lora_linear = isinstance(current_module, LoRALinear)
        is_fused_linear = isinstance(current_module, FusedLoRALinear)

        if is_linear or is_lora_linear or is_fused_linear:
            LoRALoader._validate_lora_matrix_shapes(current_module, lora_A, lora_B, target_path)
            alpha_scale = 1.0
            if "alpha" in lora_data:
                alpha_scale = float(lora_data["alpha"]) / lora_A.shape[1]
            if is_lora_linear:
                if LoRALoader._debug_enabled:
                    print(f"   🔀 Fusing with existing LoRA at {target_path}")
                lora_layer = LoRALinear.from_linear(current_module.linear, r=lora_A.shape[1], scale=effective_scale)
                lora_layer._mflux_lora_role = role
                lora_layer.lora_A = lora_A
                lora_layer.lora_B = lora_B
                if "alpha" in lora_data:
                    lora_layer.lora_B = lora_layer.lora_B * alpha_scale
                fused_layer = FusedLoRALinear(base_linear=current_module.linear, loras=[current_module, lora_layer])
                replacement_layer = fused_layer
            elif is_fused_linear:
                if LoRALoader._debug_enabled:
                    print(f"   🔀 Adding to existing fusion at {target_path}")
                lora_layer = LoRALinear.from_linear(
                    current_module.base_linear, r=lora_A.shape[1], scale=effective_scale
                )
                lora_layer._mflux_lora_role = role
                lora_layer.lora_A = lora_A
                lora_layer.lora_B = lora_B
                if "alpha" in lora_data:
                    lora_layer.lora_B = lora_layer.lora_B * alpha_scale
                fused_layer = FusedLoRALinear(
                    base_linear=current_module.base_linear, loras=current_module.loras + [lora_layer]
                )
                replacement_layer = fused_layer
            else:
                # First LoRA on this layer
                lora_layer = LoRALinear.from_linear(current_module, r=lora_A.shape[1], scale=effective_scale)
                lora_layer._mflux_lora_role = role
                lora_layer.lora_A = lora_A
                lora_layer.lora_B = lora_B
                if "alpha" in lora_data:
                    lora_layer.lora_B = lora_layer.lora_B * alpha_scale
                replacement_layer = lora_layer

            # Replace the layer in the parent module
            parent_module = LoRALoader._find_module(transformer, ".".join(path_parts[:-1]))

            final_attr = path_parts[-1]
            if final_attr.isdigit():
                parent_module[int(final_attr)] = replacement_layer
            elif isinstance(parent_module, dict) and final_attr in parent_module:
                parent_module[final_attr] = replacement_layer
            else:
                setattr(parent_module, final_attr, replacement_layer)

            return True

        raise LoRAApplicationError(f"LoRA target path {target_path} is not a linear layer.")

    @staticmethod
    def _find_module(root: nn.Module, path: str):
        module = root
        if not path:
            return module
        try:
            for part in path.split("."):
                if part.isdigit():
                    module = module[int(part)]
                elif isinstance(module, dict) and part in module:
                    module = module[part]
                else:
                    module = getattr(module, part)
        except (AttributeError, IndexError, KeyError):
            return None
        return module

    @staticmethod
    def _validate_lora_matrix_shapes(current_module, lora_A: mx.array, lora_B: mx.array, target_path: str) -> None:
        problem = LoRALoader._matrix_shape_problem(current_module, lora_A, lora_B, target_path)
        if problem is not None:
            raise LoRAApplicationError(problem)

    @staticmethod
    def _matrix_shape_problem(current_module, lora_A: mx.array, lora_B: mx.array, target_path: str) -> str | None:
        base_linear = current_module
        if isinstance(current_module, LoRALinear):
            base_linear = current_module.linear
        elif isinstance(current_module, FusedLoRALinear):
            base_linear = current_module.base_linear

        if not hasattr(base_linear, "weight") or len(base_linear.weight.shape) != 2:
            return f"LoRA target path {target_path} is not a linear layer."

        output_dims, input_dims = base_linear.weight.shape
        if isinstance(base_linear, nn.QuantizedLinear):
            # Packed columns hold `inputs * bits / 32`; `32 // bits` would be wrong for 3, 5 and 6 bits.
            input_dims = input_dims * 32 // base_linear.bits

        rank = lora_A.shape[1] if len(lora_A.shape) == 2 else None
        expected_a0 = input_dims
        expected_b1 = output_dims
        if (
            len(lora_A.shape) != 2
            or len(lora_B.shape) != 2
            or lora_A.shape[0] != expected_a0
            or lora_B.shape[1] != expected_b1
            or rank != lora_B.shape[0]
            or rank == 0
        ):
            return (
                f"LoRA matrices for {target_path} are incompatible with the selected model: "
                f"expected lora_A ({expected_a0}, rank) and lora_B (rank, {expected_b1}), "
                f"got lora_A {tuple(lora_A.shape)} and lora_B {tuple(lora_B.shape)}."
            )
        return None
