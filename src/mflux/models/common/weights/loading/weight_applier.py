import inspect
from collections.abc import Callable
from typing import TYPE_CHECKING

import mlx.nn as nn
from mlx.utils import tree_flatten

from mflux.cli.defaults import defaults as ui_defaults
from mflux.models.common.resolution.quantization_resolution import QuantizationResolution
from mflux.models.common.weights.loading.loaded_weights import LoadedWeights
from mflux.models.common.weights.loading.weight_definition import ComponentDefinition

if TYPE_CHECKING:
    from mflux.models.common.weights.loading.weight_definition import WeightDefinitionType


class WeightApplier:
    STORED_GROUP_SIZES = (32, 64, 128)

    @staticmethod
    def quantization_predicate_for_bits(quantization_predicate, bits: int | None):
        if quantization_predicate is None:
            return None

        try:
            parameters = inspect.signature(quantization_predicate).parameters
        except (TypeError, ValueError):
            return quantization_predicate

        if len(parameters) < 3:
            return quantization_predicate

        return lambda path, module: quantization_predicate(path, module, bits)

    @staticmethod
    def quantization_predicate_for_weights(
        weight_definition: "WeightDefinitionType",
        bits: int,
        weights: LoadedWeights | None = None,
    ):
        predicate_getter = getattr(weight_definition, "quantization_predicate_for_loaded_weights", None)
        if predicate_getter is not None:
            quantization_predicate = predicate_getter(weights=weights, bits=bits)
        else:
            quantization_predicate = weight_definition.quantization_predicate

        return WeightApplier.quantization_predicate_for_bits(quantization_predicate, bits)

    @staticmethod
    def stored_width_predicate(weights: LoadedWeights, component_of: Callable[[str], str | None]):
        # A prepared package is rebuilt at the widths its own tensors hold, read from their shapes, whatever the
        # current quantization policy says. `component_of` names the component a module path belongs to.
        stored: dict[str, dict[str, tuple]] = {}

        def predicate(path: str, module, bits: int | None = None):
            if not hasattr(module, "to_quantized"):
                return False
            component = component_of(path)
            if component not in stored:
                stored[component] = WeightApplier._stored_quantized_shapes(weights.components.get(component))
            shapes = stored[component].get(path)
            if shapes is None:
                return False
            return WeightApplier.stored_width(f"{component}.{path}", tuple(module.weight.shape), *shapes)

        return predicate

    @staticmethod
    def stored_width(name: str, float_shape: tuple, packed_shape: tuple | None, scales_shape: tuple) -> dict:
        # Packed uint32 columns hold `inputs * bits / 32` values per row; the scales hold one column per group.
        inputs = float_shape[-1]
        if packed_shape is not None and scales_shape[-1] and not inputs % scales_shape[-1]:
            bits, remainder = divmod(packed_shape[-1] * 32, inputs)
            group_size = inputs // scales_shape[-1]
            if (
                not remainder
                and bits in ui_defaults.QUANTIZE_CHOICES
                and group_size in WeightApplier.STORED_GROUP_SIZES
                and packed_shape[:-1] == float_shape[:-1] == scales_shape[:-1]
            ):
                return {"bits": bits, "group_size": group_size}
        raise ValueError(
            f"The stored tensor {name}.weight (shape {packed_shape}, scales {scales_shape}) fits no supported "
            f"quantization width ({', '.join(map(str, sorted(ui_defaults.QUANTIZE_CHOICES)))} bits) for a module of shape "
            f"{float_shape}. The package is damaged or was written for another model; prepare it again."
        )

    @staticmethod
    def apply_and_quantize_single(
        weights: LoadedWeights,
        model: nn.Module,
        component: ComponentDefinition,
        quantize_arg: int | None,
        quantization_predicate=None,
    ) -> int | None:
        stored_q = weights.meta_data.quantization_level
        component_weights = weights.components.get(component.name)

        if component_weights is None:
            raise ValueError(f"No weights found for component: {component.name}")

        if component.skip_quantization:
            model.update(component_weights, strict=False)
            return None

        if quantization_predicate is None:

            def quantization_predicate(path, module):
                return hasattr(module, "to_quantized")

        bits, warning = QuantizationResolution.resolve(stored=stored_q, requested=quantize_arg)

        if warning:
            print(f"⚠️  {warning}")

        quantization_predicate = WeightApplier.quantization_predicate_for_bits(quantization_predicate, bits)

        if bits is None:
            model.update(component_weights, strict=False)
        elif stored_q is None:
            model.update(component_weights, strict=False)
            if not component.skip_quantization:
                nn.quantize(model, class_predicate=quantization_predicate, bits=bits)
        else:
            if not component.skip_quantization:
                nn.quantize(model, class_predicate=quantization_predicate, bits=bits)
            model.update(component_weights, strict=False)

        return bits

    @staticmethod
    def apply_and_quantize(
        weights: LoadedWeights,
        models: dict[str, nn.Module],
        quantize_arg: int | None,
        weight_definition: "WeightDefinitionType",
    ) -> int | None:
        stored_q = weights.meta_data.quantization_level
        components = {c.name: c for c in weight_definition.get_components()}

        bits, warning = QuantizationResolution.resolve(stored=stored_q, requested=quantize_arg)

        if warning:
            print(f"⚠️  {warning}")

        if bits is None:
            WeightApplier._set_weights(weights, models, components)
        elif stored_q is None:
            WeightApplier._set_weights(weights, models, components)
            WeightApplier._quantize(models, bits, components, weight_definition)
        else:
            WeightApplier._quantize(models, bits, components, weight_definition, weights=weights)
            WeightApplier._set_weights(weights, models, components)

        return bits

    @staticmethod
    def _set_weights(
        weights: LoadedWeights,
        models: dict[str, nn.Module],
        components: dict | None = None,
    ) -> None:
        for name, model in models.items():
            component_weights = weights.components.get(name)
            if component_weights is not None:
                if components is not None:
                    component = components.get(name)
                    if component is not None and component.weight_subkey is not None:
                        component_weights = component_weights.get(component.weight_subkey, component_weights)
                model.update(component_weights, strict=False)

    @staticmethod
    def _quantize(
        models: dict[str, nn.Module],
        bits: int,
        components: dict,
        weight_definition: "WeightDefinitionType",
        weights: LoadedWeights | None = None,
    ) -> None:
        quantization_predicate = WeightApplier.quantization_predicate_for_weights(
            weight_definition=weight_definition,
            bits=bits,
            weights=weights,
        )
        for name, model in models.items():
            component = components.get(name)
            if component and component.skip_quantization:
                continue
            nn.quantize(model, class_predicate=quantization_predicate, bits=bits)

    @staticmethod
    def _stored_quantized_shapes(component_weights: dict | None) -> dict[str, tuple]:
        shapes = {key: tuple(value.shape) for key, value in tree_flatten(component_weights or {})}
        return {
            key[: -len(".scales")]: (shapes.get(key[: -len(".scales")] + ".weight"), value)
            for key, value in shapes.items()
            if key.endswith(".scales")
        }
