import argparse
import json
import sys
import typing as t
from pathlib import Path

from mflux.cli.defaults import defaults as ui_defaults
from mflux.cli.output_paths import normalize_output_template
from mflux.cli.runtime_events import CliArgumentError, emit_cli_failure_event_for_argv
from mflux.cli.seed_values import resolve_seed_values, validate_auto_seed_count
from mflux.models.common.config import ModelConfig
from mflux.models.common.config.inference_defaults import default_inference_steps
from mflux.models.common.lora.mapping.lora_loader import LoRALoader
from mflux.models.common.resolution.config_resolution import ConfigResolution
from mflux.models.common.resolution.lora_resolution import LoraResolution
from mflux.models.flux.variants.in_context.utils.in_context_loras import LORA_NAME_MAP
from mflux.task_inference import (
    FLUX2_OUTPAINT_FILL_MODES,
    OUTPAINT_DEFAULT_PASSES,
    OUTPAINT_FILL_AUTO,
    OUTPAINT_PASS_MODES,
)
from mflux.utils import box_values, scale_factor
from mflux.utils.dimension_resolver import (
    CANVAS_POLICY_CHOICES,
    CANVAS_POLICY_SOURCE_ASPECT,
    RESIZE_MODE_CHOICES,
    RESIZE_MODE_RESIZE,
)
from mflux.utils.exceptions import ModelConfigError


class ModelSpecAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)


def int_or_special_value(value) -> int | scale_factor.ScaleFactor:
    if value.lower() == "auto":
        return scale_factor.ScaleFactor(value=1)

    # Try to parse as integer first
    try:
        return int(value)
    except ValueError:
        pass

    # If not an integer, try to parse as scale factor
    try:
        return scale_factor.ScaleFactor.parse(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"'{value}' is not a valid integer or 'auto' or a scale factor like '2x' or '3.5x'"
        )


def positive_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{value}' is not a valid number")
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"'{value}' must be > 0")
    return parsed


def cache_limit_gb_value(value: str) -> float:
    # Positive GB values cap the MLX free cache; -1 is the explicit unlimited
    # opt-out for the machine-derived default (0094, ADR 0002).
    try:
        parsed = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{value}' is not a valid number")
    if parsed == -1:
        return parsed
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"'{value}' must be > 0, or exactly -1 for unlimited")
    return parsed


def boolean_flag_value(value: str) -> bool:
    normalized = value.lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"'{value}' is not a valid boolean value")


def image_strength_value(value: str) -> float:
    parsed = positive_float(value)
    if parsed > 1:
        raise argparse.ArgumentTypeError(f"'{value}' must be <= 1")
    return parsed


# Conditioning-canvas fill algorithms for --outpaint-padding. `auto` resolves to one of the
# concrete modes at run time and prints which one it picked; the concrete names match
# OutpaintUtil.create_expanded_canvas(fill_mode=...). The option offers the FLUX.2 route's fill
# contract because that is the only route publishing supports_outpaint_fill, and it is read off
# that published contract rather than restated here.
OUTPAINT_FILL_CHOICES = FLUX2_OUTPAINT_FILL_MODES
# --outpaint-passes is a property of the shared pass planner rather than of one route, so every
# expanded-canvas backend declares it; the values are the published outpaint_pass_modes.
OUTPAINT_PASS_CHOICES = OUTPAINT_PASS_MODES


def rgb_color_value(value: str) -> tuple[int, int, int]:
    # Accepts "R,G,B" (0-255 each) or "#rrggbb". Returns the PIL-style RGB tuple that
    # OutpaintUtil.create_expanded_canvas(fill_color=...) expects.
    text = str(value).strip()
    if text.startswith("#"):
        digits = text[1:]
        if len(digits) != 6:
            raise argparse.ArgumentTypeError(f"'{value}' is not a valid hex color; expected '#rrggbb'")
        try:
            return (int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16))
        except ValueError:
            raise argparse.ArgumentTypeError(f"'{value}' is not a valid hex color; expected '#rrggbb'") from None
    parts = [part.strip() for part in text.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"'{value}' is not a valid color; expected 'R,G,B' or '#rrggbb'")
    channels = []
    for part in parts:
        try:
            channel = int(part)
        except ValueError:
            raise argparse.ArgumentTypeError(f"'{value}' is not a valid color; expected 'R,G,B' or '#rrggbb'") from None
        if not 0 <= channel <= 255:
            raise argparse.ArgumentTypeError(f"'{value}' has a channel outside 0-255")
        channels.append(channel)
    return (channels[0], channels[1], channels[2])


def _model_config_for_parser(model_name: str | None, base_model: str | None = None) -> ModelConfig | None:
    if model_name is None:
        return None
    try:
        return ModelConfig.from_name(model_name=model_name, base_model=base_model)
    except ModelConfigError:
        return None


def _model_step_default(model_name: str | None, base_model: str | None = None) -> int:
    model_config = _model_config_for_parser(model_name, base_model=base_model)
    return default_inference_steps(model_config, model_name=model_name, base_model=base_model)


def _is_predefined_model_name(model_name: str | None, base_model: str | None = None) -> bool:
    if model_name is None:
        return False
    if _looks_like_local_path(model_name):
        return False
    if model_name in ui_defaults.MODEL_CHOICES:
        return True
    return _model_config_for_parser(model_name, base_model=base_model) is not None


def _looks_like_local_path(model_name: str) -> bool:
    if model_name.startswith(("/", "./", "../", "~")):
        return True
    return Path(model_name).expanduser().exists()


# fmt: off
class CommandLineParser(argparse.ArgumentParser):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.supports_metadata_config = False
        self.supports_image_generation = False
        self.supports_controlnet = False
        self.supports_dimension_scale_factor = False
        self.supports_image_to_image = False
        self.supports_image_outpaint = False
        self.supports_outpaint_fill = False
        self.supports_outpaint_passes = False
        self.supports_lora = False
        self.require_model_arg = True

    def error(self, message) -> t.NoReturn:
        if "--json-events" in sys.argv[1:]:
            emit_cli_failure_event_for_argv(
                prog=self.prog,
                argv=sys.argv[1:],
                error=CliArgumentError(message, usage=self.format_usage()),
            )
            self.print_usage(sys.stderr)
            self.exit(2, f"{self.prog}: error: {message}\n")
        super().error(message)

    def add_general_arguments(self) -> None:
        self.add_argument("--battery-percentage-stop-limit", "-B", type=lambda v: max(min(int(v), 99), 1), default=ui_defaults.BATTERY_PERCENTAGE_STOP_LIMIT, help=f"On Macs powered by battery, stop image generation when battery reaches this percentage. Default: {ui_defaults.BATTERY_PERCENTAGE_STOP_LIMIT}")
        self.add_argument("--low-ram", action="store_true", help="Enable low-RAM mode to reduce memory usage (may impact performance).")
        self.add_argument("--mlx-cache-limit-gb", type=cache_limit_gb_value, default=None, help="Limit MLX cache size in GB without enabling full low-RAM mode (e.g. 8 or 16). Unset applies a machine-derived default (total RAM / 8, clamped to 1-8 GiB); pass -1 for unlimited.")
        self.add_argument("--debug", action="store_true", help="Enable debug logging for internal generation details such as LoRA fusion targets.")
        self.add_argument("--json-events", action="store_true", help="Emit machine-readable JSONL runtime events to stdout and move human CLI text to stderr.")
        self.add_argument("--progress", action="store_true", default=True, help="Show CLI progress when the selected backend supports it. Default is true.")
        self.add_argument("--no-progress", action="store_false", dest="progress", help="Disable CLI progress output.")

    def add_seedvr2_upscale_arguments(self) -> None:
        self.supports_image_generation = True
        self.require_prompt = False
        # SeedVR2 restoration resolves steps itself: None means the automatic
        # single-step-plus-measured-refinement mode, so the generation-model step
        # default must not be filled in after parsing.
        self.steps_auto_default = True
        seedvr2_group = self.add_argument_group("SeedVR2 upscale configuration")
        input_group = seedvr2_group.add_mutually_exclusive_group(required=True)
        input_group.add_argument(
            "--image-path",
            "-i",
            type=Path,
            nargs="+",
            help="Path to the input image(s) or directories to upscale.",
        )
        input_group.add_argument(
            "--video-path",
            type=Path,
            nargs="+",
            help="Path to the input video(s) or directories to restore/upscale.",
        )
        seedvr2_group.add_argument("--seed", "-s", type=int, default=None, nargs="+", help="Specify 1+ Entropy Seeds (Default is 1 time-based random-seed)")
        seedvr2_group.add_argument("--auto-seeds", type=int, default=-1, help="Auto generate N entropy seeds (random ints between 0 and 10,000,000).")
        seedvr2_group.add_argument("--resolution", "-r", type=int_or_special_value, default=384, help="Target resolution for the shortest edge (pixels) or scale factor (e.g., '2x'). For video, omitting --resolution defaults to 1x.")
        seedvr2_group.add_argument("--softness", type=float, default=0.0, help="Value between 0.0 (off, factor 1) and 1.0 (max, factor 8). Default: 0.0.")
        seedvr2_group.add_argument(
            "--steps",
            type=int,
            default=None,
            help="Denoising steps for image restoration. Default is automatic: the official single step, plus a 4-step refinement only when the output measurably shows the one-step noise texture that flat or dark content can produce. Pass an explicit value (1-4) to force a fixed step count. Image inputs only.",
        )
        seedvr2_group.add_argument(
            "--color-correction",
            choices=["wavelet", "lab", "off"],
            default="wavelet",
            help="Post-process the restored image/video tone against the source. wavelet = wavelet tone reconstruction (default); lab = LAB tone matching; off = raw model output without tone correction. Default: wavelet.",
        )
        seedvr2_group.add_argument("--vae-tiling", action="store_true", help="Force tiled VAE encode/decode. By default, small outputs stay untiled and large outputs automatically use tiled decode.")
        seedvr2_group.add_argument("--start-seconds", type=float, default=0.0, help="For video inputs, skip frames before this source timestamp in seconds.")
        seedvr2_group.add_argument("--max-frames", type=int, default=None, help="For video inputs, decode at most this many frames after --start-seconds.")
        seedvr2_group.add_argument(
            "--drop-audio",
            action="store_true",
            help="For video inputs with source audio, opt out of the default audio-preservation contract and publish a silent restored MP4 intentionally.",
        )
        seedvr2_group.add_argument(
            "--temporal-chunk-size",
            type=int,
            default=49,
            help="For video inputs, restore this many source frames per chunk before stitching. Prefer official 4n+1 sizes such as 45 or 49. Default: 49.",
        )
        seedvr2_group.add_argument(
            "--temporal-chunk-overlap",
            type=int,
            default=16,
            help="For video inputs, reuse this many source frames as context between adjacent chunks. This is context overlap, not an output crossfade. Default: 16.",
        )
        seedvr2_group.add_argument(
            "--force-unsafe-video-memory",
            action="store_true",
            help="Bypass SeedVR2 video memory safety checks. Use only when you are intentionally accepting the risk of machine instability or process failure.",
        )
        seedvr2_group.add_argument(
            "--no-validate-health",
            action="store_true",
            help=(
                "For video inputs, skip the post-save full-file health re-decode. For embedded hosts that "
                "probe the saved file themselves; the skip is recorded as health_check=skipped."
            ),
        )

    def add_model_arguments(self, path_type: t.Literal["load", "save"] = "load", require_model_arg: bool = True) -> None:
        self.require_model_arg = require_model_arg
        self.add_argument("--model", "-m", type=str, required=require_model_arg, action=ModelSpecAction, help=f"The model to use ({' or '.join(ui_defaults.MODEL_CHOICES)}, a HuggingFace repo org/model, or a local path).")
        if path_type == "save":
            self.add_argument("--path", type=str, required=True, help="Local path for saving a model to disk.")
        self.add_argument("--base-model", type=str, required=False, help="Base model alias or upstream repo id for prepared/custom checkpoints.")
        self.add_argument("--quantize",  "-q", type=int, choices=ui_defaults.QUANTIZE_CHOICES, default=None, help=f"Quantize the model ({' or '.join(map(str, ui_defaults.QUANTIZE_CHOICES))}, Default is None)")

    def add_lora_arguments(self) -> None:
        self.supports_lora = True
        lora_group = self.add_argument_group("LoRA configuration")
        lora_group.add_argument("--lora-style", type=str, choices=sorted(LORA_NAME_MAP.keys()), help="Style of the LoRA to use (e.g., 'storyboard' for film storyboard style)")
        self.add_argument("--lora-paths", type=str, nargs="*", default=None, help="LoRA paths: local files, HuggingFace repos (org/model), or collection format (repo:filename.safetensors)")
        self.add_argument("--lora-scales", type=float, nargs="*", default=None, help="Scaling factor to adjust the impact of LoRA weights on the model. A value of 1.0 applies the LoRA weights as they are.")

    def _add_image_generator_common_arguments(self, supports_dimension_scale_factor=False) -> None:
        self.supports_image_generation = True
        if supports_dimension_scale_factor:
            self.supports_dimension_scale_factor = True
            self.add_argument("--height", type=int_or_special_value, default="auto", help="Image height (Default is source image height)")
            self.add_argument("--width", type=int_or_special_value, default="auto", help="Image width (Default is source image width)")
        else:
            self.add_argument("--height", type=int, default=ui_defaults.HEIGHT, help=f"Image height (Default is {ui_defaults.HEIGHT})")
            self.add_argument("--width", type=int, default=ui_defaults.WIDTH, help=f"Image width (Default is {ui_defaults.HEIGHT})")

        self.add_argument("--steps", type=int, default=None, help="Inference Steps")
        self.add_argument("--guidance", type=float, default=None, help=f"Guidance Scale (Default varies by tool: {ui_defaults.GUIDANCE_SCALE} for most, {ui_defaults.DEFAULT_DEV_FILL_GUIDANCE} for fill tools, {ui_defaults.DEFAULT_DEPTH_GUIDANCE} for depth)")
        self.add_argument("--canvas-policy", choices=CANVAS_POLICY_CHOICES, default=CANVAS_POLICY_SOURCE_ASPECT, help="For ordinary image-to-image, resolve the output canvas from the source aspect ratio by default. Use exact-resize only when intentionally resizing/recomposing the source into the exact requested width and height.")

    def add_resize_mode_argument(self) -> None:
        # Deliberately NOT in the common image-generator group: routes whose source/mask
        # geometry is reference-pinned (edit/reference, controlnet, outpaint) never define
        # the flag, so argparse rejects --resize-mode there loudly instead of ignoring it.
        self.add_argument("--resize-mode", choices=RESIZE_MODE_CHOICES, default=RESIZE_MODE_RESIZE, help="How source pixels map onto the output canvas (orthogonal to --canvas-policy): resize stretches to fill (default), crop center-crops to fill without distortion, pad letterboxes the full source onto the canvas without distortion.")

    def add_image_generator_arguments(self, supports_metadata_config=False, require_prompt=True, supports_dimension_scale_factor=False) -> None:
        prompt_group = self.add_mutually_exclusive_group(required=(require_prompt and not supports_metadata_config))
        prompt_group.add_argument("--prompt", type=str, help="The textual description of the image to generate.")
        prompt_group.add_argument("--prompt-file", type=Path, help="Path to a file containing the prompt text. The file will be re-read before each generation, allowing you to edit the prompt between iterations when using multiple seeds without restarting the program.")
        self.add_argument("--negative-prompt", "--negative", dest="negative_prompt", type=str, default="", help="The negative prompt to guide what the model should not generate.")
        self.add_argument("--seed", type=int, default=None, nargs='+', help="Specify 1+ Entropy Seeds (Default is 1 time-based random-seed)")
        self.add_argument("--auto-seeds", type=int, default=-1, help="Auto generate N entropy seeds (random ints between 0 and 10,000,000).")
        self.add_argument("--scheduler", type=str, default="linear", help="Choose from implemented schedulers (linear only for now). Or bring your own: 'your_package.some_module.FooScheduler'")
        self._add_image_generator_common_arguments(supports_dimension_scale_factor=supports_dimension_scale_factor)
        if supports_metadata_config:
            self.add_metadata_config()
        self.require_prompt = require_prompt

    def add_image_to_image_arguments(self, required=False) -> None:
        self.supports_image_to_image = True
        self.add_argument("--image-path", type=Path, required=required, default=None, help="Local path to init image")
        self.add_argument("--image-strength", type=image_strength_value, required=False, default=None, help=f"Latent image-to-image denoising strength in (0, 1]. Required for latent I2I. Higher values add more noise, allow more change, and run more denoise steps. A practical starting point is {ui_defaults.IMAGE_STRENGTH}.")

    def add_mask_path_argument(self, help_text: str) -> None:
        self.add_argument(
            "--mask-path",
            "--masked-image-path",
            dest="mask_path",
            type=Path,
            default=None,
            help=help_text,
        )

    def add_mask_strength_argument(self, help_text: str) -> None:
        self.add_argument(
            "--mask-strength",
            dest="mask_strength",
            type=image_strength_value,
            default=None,
            help=help_text,
        )

    def add_batch_image_generator_arguments(self) -> None:
        self.add_argument("--batch-prompts-file", type=Path, required=True, default=argparse.SUPPRESS, help="Local path for a file that holds a batch of prompts.")
        self.add_argument("--global-seed", type=int, default=argparse.SUPPRESS, help="Entropy Seed (used for all prompts in the batch)")
        self._add_image_generator_common_arguments()

    def add_fill_arguments(self) -> None:
        self.add_argument("--image-path", type=Path, required=True, help="Local path to the source image")
        self.add_argument("--masked-image-path", type=Path, required=True, help="Local path to the mask image")

    def add_catvton_arguments(self) -> None:
        self.add_argument("--person-image", type=str, required=True, help="Path to person image")
        self.add_argument("--person-mask", type=str, required=True, help="Path to person mask image")
        self.add_argument("--garment-image", type=str, required=True, help="Garment Image")

    def add_in_context_edit_arguments(self) -> None:
        self.supports_in_context_edit = True
        self.add_argument("--reference-image", type=str, required=True, help="Path to reference image")
        self.add_argument("--instruction", type=str, help="User instruction to be wrapped in diptych template (e.g., 'make the hair black'). This will be automatically formatted as 'A diptych with two side-by-side images of the same scene. On the right, the scene is exactly the same as on the left but {instruction}'. Either --instruction or --prompt is required.")  # fmt:off

    def add_in_context_arguments(self) -> None:
        self.add_argument("--save-full-image", action="store_true", default=False, help="Additionally, save the full image containing the reference image. Useful for verifying the in-context usage of the reference image.")

    def add_in_context_dev_arguments(self) -> None:
        self.add_argument("--reference-image", type=Path, required=True, dest="image_path", help="Path to reference image")

    def add_depth_arguments(self) -> None:
        self.add_argument("--image-path", type=Path, required=False, help="Local path to the source image")
        self.add_argument("--depth-image-path", type=Path, required=False, help="Local path to the depth image")
        self.add_argument("--save-depth-map", action="store_true", required=False, help="If set, save the depth map created from the source image.")

    def add_save_depth_arguments(self) -> None:
        self.add_argument("--image-path", type=Path, required=True, help="Local path to the source image")
        self.add_argument("--quantize",  "-q", type=int, choices=ui_defaults.QUANTIZE_CHOICES, default=None, required=False, help=f"Quantize the model ({' or '.join(map(str, ui_defaults.QUANTIZE_CHOICES))}, Default is None)")

    def add_redux_arguments(self) -> None:
        self.add_argument("--redux-image-paths", type=Path, nargs="*", required=True, help="Local path to the source image")
        self.add_argument("--redux-image-strengths", type=float, nargs="*", default=None, help="Strength values (between 0.0 and 1.0) for each reference image. Default is 1.0 for all images.")

    def add_output_arguments(self) -> None:
        self.add_argument("--metadata", action="store_true", help="Export image metadata as a JSON file.")
        self.add_argument("--embed-metadata", action="store_true", help="Embed image metadata into the saved image file. Off by default to keep save/finalization lightweight.")
        self.add_argument("--output", type=str, default="image.png", help="The filename for the output image or video. Supports {seed} and, when one command processes several source files, {input_name}. Default is \"image.png\".")
        self.add_argument("--replace", type=boolean_flag_value, nargs="?", const=True, default=True, help="Replace the target output file when it already exists. Use --replace false or --no-replace to keep the existing file and save to a suffixed path. Default is true.")
        self.add_argument("--no-replace", action="store_false", dest="replace", help="Do not replace an existing output file; save to the next suffixed filename instead.")
        self.add_argument('--stepwise-image-output-dir', type=str, default=None, help='[EXPERIMENTAL] Output dir to write step-wise images and their final composite image to. This feature may change in future versions.')
        self.add_argument(
            "--preview-decoder",
            choices=["auto", "tiny", "full"],
            default="auto",
            help=(
                "How to render step-wise preview images. tiny uses the published tiny autoencoder for the "
                "model's latent space (roughly 12-18x faster than the full VAE, approximate detail); full "
                "uses the model's own VAE; auto (default) picks tiny when one is available for the family "
                "and falls back to full. Final outputs are always decoded with the full VAE."
            ),
        )

    def add_outpaint_fill_arguments(self) -> None:
        # The conditioning-canvas fill algorithm used to be inferred from the resolved
        # --lora-paths basenames, which made outpaint quality depend on an unrelated flag and
        # left no way to see or choose the algorithm. It is an explicit option now.
        self.supports_outpaint_fill = True
        outpaint_group = self.add_argument_group("Outpaint canvas configuration")
        outpaint_group.add_argument(
            "--outpaint-fill",
            dest="outpaint_fill",
            choices=list(OUTPAINT_FILL_CHOICES),
            default=OUTPAINT_FILL_AUTO,
            help=(
                "How --outpaint-padding fills the expanded conditioning canvas. "
                "edge stretches the source border strip outward (good for continuing an existing "
                "texture across a small border, smears at large padding); neutral paints a flat "
                "per-side border color taken from the source, so the model generates new subject "
                "matter without a hard seam; solid paints one flat color (see --outpaint-fill-color); "
                "blur uses a blurred cover of the source. auto (default) picks solid green for a "
                "green-border outpaint adapter, edge while every padded side stays within the depth "
                "the border strip covers, and neutral past that. The resolved mode, the canvas size "
                "and the reason are printed on stderr for every outpaint run."
            ),
        )
        outpaint_group.add_argument(
            "--outpaint-fill-color",
            dest="outpaint_fill_color",
            type=rgb_color_value,
            default=None,
            help=(
                "Fill color for --outpaint-fill solid, as 'R,G,B' (0-255 per channel) or '#rrggbb'. "
                "Only meaningful with solid; edge, neutral and blur derive their canvas from the "
                "source. Default is 0,255,0 for a green-border outpaint adapter and the source "
                "image's mean border color otherwise."
            ),
        )

    def add_outpaint_pass_arguments(self) -> None:
        # Declared by every backend that runs the shared outpaint layer, whether or not it also
        # publishes a fill option: the pass planner is route-independent.
        self.supports_outpaint_passes = True
        self.add_argument(
            "--outpaint-passes",
            dest="outpaint_passes",
            choices=list(OUTPAINT_PASS_CHOICES),
            default=OUTPAINT_DEFAULT_PASSES,
            help=(
                "How many denoising passes --outpaint-padding runs. A request that pads a vertical side "
                "and a horizontal side deeply opens a free corner sharing neither a row nor a column "
                "with the source, and the model paints a second copy of the subject there. 2 splits the "
                "request into one horizontal and one vertical pass, each fed the previous output, which "
                "reaches the same canvas with no free corner; 1 forces a single pass and warns on such a "
                "corner; auto (default) splits only past the route's published auto-split depth. The "
                "pass plan and the reason are printed on stderr, and the resolved count is recorded in "
                "metadata and replayed by --config-from-metadata."
            ),
        )

    def add_image_outpaint_arguments(self, required=False) -> None:
        self.supports_image_outpaint = True
        self.add_argument("--image-outpaint-padding", type=str, default=None, required=required, help="For outpainting mode: CSS-style box padding values to extend the canvas of image specified by--image-path. E.g. '20', '50%%'")

    def add_controlnet_arguments(self, mode: str | None = None, require_image=False) -> None:
        self.supports_controlnet = True
        self.add_argument("--controlnet-image-path", type=str, required=require_image, help="Local path of the image to use as input for controlnet.")
        self.add_argument("--controlnet-strength", type=float, default=ui_defaults.CONTROLNET_STRENGTH, help=f"Controls how strongly the control image influences the output image. A value of 0.0 means no influence. (Default is {ui_defaults.CONTROLNET_STRENGTH})")
        self.add_argument("--controlnet-model", type=str, default=None, help="Exact ControlNet model spec. Use repo:file.safetensors for structured-control routes that require a sidecar ControlNet package.")
        if mode == 'canny':
            self.add_argument("--controlnet-save-canny", action="store_true", help="If set, save the Canny edge detection reference input image.")

    def add_concept_attention_arguments(self) -> None:
        concept_group = self.add_argument_group("Concept Attention configuration")
        concept_group.add_argument("--concept", type=str, required=True, help="The concept prompt to use for attention visualization")
        concept_group.add_argument("--input-image-path", type=Path, required=False, default=None, help="Local path to reference image for concept attention analysis (uses Flux1ConceptFromImage instead of text-based concept)")
        concept_group.add_argument("--heatmap-layer-indices", type=int, nargs="*", default=list(range(15, 19)), help="Layer indices to use for heatmap generation (default: 15-18)")
        concept_group.add_argument("--heatmap-timesteps", type=int, nargs="*", default=None, help="Timesteps to use for heatmap generation (default: all timesteps)")

    def add_concept_from_image_arguments(self) -> None:
        concept_group = self.add_argument_group("Concept Attention from Image configuration")
        concept_group.add_argument("--concept", type=str, required=True, help="The concept prompt to use for attention visualization")
        concept_group.add_argument("--input-image-path", type=Path, required=True, help="Local path to reference image for concept attention analysis")
        concept_group.add_argument("--heatmap-layer-indices", type=int, nargs="*", default=list(range(15, 19)), help="Layer indices to use for heatmap generation (default: 15-18)")
        concept_group.add_argument("--heatmap-timesteps", type=int, nargs="*", default=None, help="Timesteps to use for heatmap generation (default: all timesteps)")

    def add_metadata_config(self) -> None:
        self.supports_metadata_config = True
        self.add_argument("--config-from-metadata", "-C", type=Path, required=False, default=argparse.SUPPRESS, help="Re-use the parameters from prior metadata. Params from metadata are secondary to other args you provide.")

    def add_training_arguments(self) -> None:
        train_group = self.add_mutually_exclusive_group(required=True)
        train_group.add_argument(
            "--config",
            dest="config",
            type=Path,
            required=False,
            help="Local path of the training configuration file.",
        )
        train_group.add_argument(
            "--resume",
            dest="resume",
            type=Path,
            required=False,
            help="Path to a training checkpoint zip to resume.",
        )
        self.add_argument(
            "--dry-run",
            action="store_true",
            help="Validate training config/checkpoint and exit.",
        )

    def add_info_arguments(self) -> None:
        self.add_argument("image_path", type=str, help="Path to the image file to inspect")

    @staticmethod
    def _option_was_provided(*option_names: str) -> bool:
        argv = sys.argv[1:]
        for token in argv:
            if token in option_names:
                return True
            for option in option_names:
                if option.startswith("--") and token.startswith(f"{option}="):
                    return True
                if option.startswith("-") and not option.startswith("--") and len(option) == 2 and token.startswith(option) and token != option:
                    return True
        return False

    def parse_args(self) -> argparse.Namespace:  # type: ignore
        namespace = super().parse_args()
        LoRALoader.set_debug_enabled(bool(getattr(namespace, "debug", False)))

        # Check if either training arguments are provided
        has_training_args = (hasattr(namespace, "config") and namespace.config is not None) or \
                            (hasattr(namespace, "resume") and namespace.resume is not None)

        # Only enforce model requirement for path if we're not in training mode
        if hasattr(namespace, "path") and namespace.path is not None and namespace.model is None and not has_training_args:
            self.error("--model must be specified when using --path")

        if getattr(namespace, "config_from_metadata", False):
            prior_gen_metadata = json.load(namespace.config_from_metadata.open("rt"))

            if hasattr(namespace, "model") and not self._option_was_provided("--model", "-m"):
                # When --model was not provided explicitly, metadata should win
                # even if the parser set a command-specific default model.
                namespace.model = prior_gen_metadata.get("model", namespace.model)

            if namespace.base_model is None:
                namespace.base_model = prior_gen_metadata.get("base_model", None)

            if namespace.prompt is None:
                namespace.prompt = prior_gen_metadata.get("prompt", None)

            negative_prompt_from_metadata = prior_gen_metadata.get("negative_prompt", None)
            if (
                hasattr(namespace, "negative_prompt")
                and negative_prompt_from_metadata
                and not self._option_was_provided("--negative-prompt", "--negative")
            ):
                namespace.negative_prompt = negative_prompt_from_metadata

            # all configs from the metadata config defers to any explicitly defined args
            guidance_default = self.get_default("guidance")
            guidance_from_metadata = prior_gen_metadata.get("guidance")
            if namespace.guidance == guidance_default and guidance_from_metadata:
                namespace.guidance = guidance_from_metadata
            if namespace.quantize is None:
                namespace.quantize = prior_gen_metadata.get("quantize", None)
            seed_from_metadata = prior_gen_metadata.get("seed", None)
            if namespace.seed is None and namespace.auto_seeds == -1 and seed_from_metadata is not None:
                namespace.seed = [seed_from_metadata]

            if namespace.steps is None:
                namespace.steps = prior_gen_metadata.get("steps", None)

            if self.supports_lora:
                if namespace.lora_paths is None:
                    namespace.lora_paths = prior_gen_metadata.get("lora_paths", None)
                elif namespace.lora_paths:
                    # merge the loras from cli and config file
                    namespace.lora_paths = prior_gen_metadata.get("lora_paths", []) + namespace.lora_paths

                if namespace.lora_scales is None:
                    namespace.lora_scales = prior_gen_metadata.get("lora_scales", None)
                elif namespace.lora_scales:
                    # merge the loras from cli and config file
                    namespace.lora_scales = prior_gen_metadata.get("lora_scales", []) + namespace.lora_scales

            if hasattr(namespace, "image_path") and namespace.image_path is None:
                namespace.image_path = prior_gen_metadata.get("image_path", None)

            image_paths_from_metadata = prior_gen_metadata.get("image_paths", None)
            if hasattr(namespace, "image_paths") and namespace.image_paths is None and image_paths_from_metadata:
                if isinstance(image_paths_from_metadata, str):
                    image_paths_from_metadata = [image_paths_from_metadata]
                namespace.image_paths = [Path(path) for path in image_paths_from_metadata]

            if hasattr(namespace, "mask_path") and namespace.mask_path is None:
                namespace.mask_path = (
                    prior_gen_metadata.get("masked_image_path", None) or prior_gen_metadata.get("mask_path", None)
                )

            if hasattr(namespace, "mask_strength") and namespace.mask_strength is None:
                # `masked_warm_start_strength` is the 0.21.0 spelling of the same field.
                mask_strength_from_metadata = prior_gen_metadata.get(
                    "mask_strength", prior_gen_metadata.get("masked_warm_start_strength", None)
                )
                if mask_strength_from_metadata is not None:
                    try:
                        namespace.mask_strength = image_strength_value(str(mask_strength_from_metadata))
                    except argparse.ArgumentTypeError as exc:
                        self.error(f"Invalid mask_strength in metadata: {exc}")

            if self.supports_image_to_image:
                img_strength_from_metadata = prior_gen_metadata.get("image_strength", None)
                if namespace.image_strength == self.get_default("image_strength") and img_strength_from_metadata is not None:
                    try:
                        namespace.image_strength = image_strength_value(str(img_strength_from_metadata))
                    except argparse.ArgumentTypeError as exc:
                        self.error(f"Invalid image_strength in metadata: {exc}")

            # Canvas/mapping contract replay (cycle-3 review): metadata records
            # canvas_policy and resize_mode, and a faithful -C replay must reproduce
            # the same geometry (crop vs resize produces different pixels). Only
            # parsers that define the flags participate; explicit args still win.
            for canvas_field in ("canvas_policy", "resize_mode"):
                value_from_metadata = prior_gen_metadata.get(canvas_field)
                if (
                    hasattr(namespace, canvas_field)
                    and value_from_metadata is not None
                    and getattr(namespace, canvas_field) == self.get_default(canvas_field)
                ):
                    setattr(namespace, canvas_field, value_from_metadata)

            if self.supports_controlnet:
                if namespace.controlnet_image_path is None:
                    namespace.controlnet_image_path = prior_gen_metadata.get("controlnet_image_path", None)
                if namespace.controlnet_model is None:
                    namespace.controlnet_model = prior_gen_metadata.get("controlnet_model", None)
                if namespace.controlnet_strength == self.get_default("controlnet_strength") and (cnet_strength_from_metadata := prior_gen_metadata.get("controlnet_strength", None)):
                    namespace.controlnet_strength = cnet_strength_from_metadata
                # --controlnet-save-canny only exists on canny-mode parsers.
                if hasattr(namespace, "controlnet_save_canny") and namespace.controlnet_save_canny == self.get_default("controlnet_save_canny") and (cnet_canny_from_metadata := prior_gen_metadata.get("controlnet_save_canny", None)):
                    namespace.controlnet_save_canny = cnet_canny_from_metadata


            if self.supports_image_outpaint:
                if namespace.image_outpaint_padding is None:
                    namespace.image_outpaint_padding = prior_gen_metadata.get("image_outpaint_padding", None)

            # Outpaint fill contract replay: metadata records the RESOLVED fill mode and color
            # next to outpaint_padding, so a -C replay reproduces the same conditioning canvas
            # instead of re-running `auto` against a possibly different source. Explicit args win.
            if self.supports_outpaint_fill:
                fill_from_metadata = prior_gen_metadata.get("outpaint_fill", None)
                if fill_from_metadata is not None and namespace.outpaint_fill == self.get_default("outpaint_fill"):
                    if fill_from_metadata not in OUTPAINT_FILL_CHOICES:
                        self.error(
                            f"Invalid outpaint_fill in metadata: '{fill_from_metadata}'. "
                            f"Expected one of {', '.join(OUTPAINT_FILL_CHOICES)}."
                        )
                    namespace.outpaint_fill = fill_from_metadata
                color_from_metadata = prior_gen_metadata.get("outpaint_fill_color", None)
                if color_from_metadata is not None and namespace.outpaint_fill_color is None:
                    if isinstance(color_from_metadata, (list, tuple)):
                        color_from_metadata = ",".join(str(channel) for channel in color_from_metadata)
                    try:
                        namespace.outpaint_fill_color = rgb_color_value(str(color_from_metadata))
                    except argparse.ArgumentTypeError as exc:
                        self.error(f"Invalid outpaint_fill_color in metadata: {exc}")

            # Pass-plan replay: metadata records the RESOLVED pass count, so a -C replay runs the
            # same number of passes instead of re-deciding `auto` against a possibly different
            # source. Explicit args win. A split run whose passes resolved different fills cannot be
            # replayed with one explicit fill, so that case replays the recorded fill *request*
            # instead - `auto` is deterministic over the same geometry and reproduces both fills.
            if self.supports_outpaint_passes:
                passes_from_metadata = prior_gen_metadata.get("outpaint_passes", None)
                if passes_from_metadata is not None and namespace.outpaint_passes == self.get_default("outpaint_passes"):
                    passes_value = str(passes_from_metadata)
                    if passes_value not in OUTPAINT_PASS_CHOICES:
                        self.error(
                            f"Invalid outpaint_passes in metadata: '{passes_from_metadata}'. "
                            f"Expected one of {', '.join(OUTPAINT_PASS_CHOICES)}."
                        )
                    namespace.outpaint_passes = passes_value
                pass_fills = prior_gen_metadata.get("outpaint_pass_fills", None)
                if (
                    self.supports_outpaint_fill
                    and isinstance(pass_fills, (list, tuple))
                    and len(set(pass_fills)) > 1
                    and namespace.outpaint_fill == prior_gen_metadata.get("outpaint_fill", None)
                    and prior_gen_metadata.get("outpaint_fill_requested", None) in OUTPAINT_FILL_CHOICES
                ):
                    namespace.outpaint_fill = prior_gen_metadata["outpaint_fill_requested"]

        # Only require model if we're not in training mode and require_model_arg is True
        if hasattr(namespace, "model") and namespace.model is None and not has_training_args and self.require_model_arg:
            self.error("--model / -m must be provided, or 'model' must be specified in the config file.")

        if self.supports_image_generation:
            try:
                validate_auto_seed_count(namespace.auto_seeds)
                namespace.seed = resolve_seed_values(
                    seed_values=namespace.seed,
                    auto_seeds=namespace.auto_seeds,
                )
            except ValueError as exc:
                self.error(str(exc))

        if hasattr(namespace, "video_path") and getattr(namespace, "video_path", None):
            namespace.output = normalize_output_template(namespace.output, is_video=True)

        if self.supports_image_generation and len(namespace.seed) > 1:
            # auto append seed-$value to output names for multi image generations
            # e.g. output.png -> output_seed_101.png output_seed_102.png, etc
            namespace.output = normalize_output_template(namespace.output, include_seed=True)
            if getattr(namespace, "low_ram", False):
                if getattr(namespace, "prompt_file", None) is not None:
                    self.error(
                        "--low-ram cannot be combined with multiple seeds and --prompt-file because "
                        "the prompt file is re-read between generations after encoders may be released."
                    )
                model_config = _model_config_for_parser(
                    getattr(namespace, "model", None),
                    getattr(namespace, "base_model", None),
                )
                model_tokens = {
                    token.lower()
                    for token in (
                        *((model_config.aliases if model_config is not None else ()) or ()),
                        ConfigResolution.identifying_name(model_config.model_name) if model_config is not None else None,
                        model_config.base_model if model_config is not None else None,
                    )
                    if token is not None
                }
                if any("fibo" in token for token in model_tokens):
                    self.error(
                        "--low-ram cannot be combined with multiple seeds for FIBO models because "
                        "the text encoder is released after the first generation."
                    )

        has_multiple_named_inputs = (
            hasattr(namespace, "image_path")
            and isinstance(namespace.image_path, list)
            and len(namespace.image_path) > 1
        ) or (
            hasattr(namespace, "video_path")
            and isinstance(namespace.video_path, list)
            and len(namespace.video_path) > 1
        )
        if has_multiple_named_inputs:
            # auto append the input stem to output names when one invocation processes several files
            namespace.output = normalize_output_template(namespace.output, include_input_name=True)

        if self.supports_image_generation and getattr(namespace, "prompt", None) is None and getattr(namespace, "prompt_file", None) is None:
            # when metadata config is supported but neither prompt nor prompt-file is provided
            # Only error if prompt is actually required
            if getattr(self, 'require_prompt', True):
                self.error("Either --prompt or --prompt-file argument is required, or 'prompt' required in metadata config file")

        if (
            self.supports_image_to_image
            and getattr(namespace, "image_strength", None) is not None
            and getattr(namespace, "image_path", None) is None
        ):
            self.error("--image-strength requires --image-path.")

        if (
            self.supports_image_generation
            and not getattr(self, "steps_auto_default", False)
            and getattr(namespace, "steps", None) is None
        ):
            model_name = getattr(namespace, "model", None)
            namespace.steps = _model_step_default(model_name, getattr(namespace, "base_model", None))
        if self.supports_image_generation and getattr(namespace, "steps", None) is not None and namespace.steps < 1:
            self.error("--steps must be greater than zero.")

        # In-context edit specific validations
        if getattr(self, 'supports_in_context_edit', False):
            if not getattr(namespace, 'prompt', None) and not getattr(namespace, 'instruction', None):
                self.error("Either --prompt or --instruction argument is required for in-context editing")

            if getattr(namespace, 'prompt', None) and getattr(namespace, 'instruction', None):
                self.error("Cannot use both --prompt and --instruction. Choose one.")

        if self.supports_image_outpaint and namespace.image_outpaint_padding is not None:
            # parse and normalize any acceptable 1,2,3,4-tuple box value to 4-tuple
            namespace.image_outpaint_padding = box_values.BoxValues.parse(namespace.image_outpaint_padding)
            print(f"{namespace.image_outpaint_padding=}")

        # Keep the pre-resolution request. LoraResolution.resolve() rewrites a repo spec such as
        # "fal/flux-2-klein-4B-outpaint-lora" or "org/repo:file.safetensors" into a concrete cache
        # file path, which erases the adapter identity a caller asked for. Consumers that need to
        # recognize a specific adapter (the green-border outpaint LoRA) must be able to match the
        # requested spec, not only whatever basename resolution happened to land on.
        if self.supports_lora and hasattr(namespace, "lora_paths"):
            namespace.requested_lora_paths = list(namespace.lora_paths or [])

        # Resolve lora paths from library if needed
        if self.supports_lora and hasattr(namespace, "lora_paths") and namespace.lora_paths:
            resolved_paths = []
            for lora_path in namespace.lora_paths:
                try:
                    resolved_path = LoraResolution.resolve(lora_path)
                    resolved_paths.append(resolved_path)
                except (FileNotFoundError, ValueError) as e:  # noqa: PERF203
                    self.error(str(e))
            namespace.lora_paths = resolved_paths

        # Compute model_path: None for predefined names, otherwise use the model value
        # Predefined names like "schnell", "dev" are handled by ModelConfig, not PathResolution
        if hasattr(namespace, "model") and namespace.model is not None:
            namespace.model_path = (
                None if _is_predefined_model_name(namespace.model, getattr(namespace, "base_model", None)) else namespace.model
            )
        else:
            namespace.model_path = None

        return namespace
