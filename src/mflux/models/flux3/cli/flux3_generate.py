import argparse
import sys
from pathlib import Path
from typing import NoReturn

from mflux.callbacks.callback_manager import CallbackManager
from mflux.cli.output_paths import resolve_output_path
from mflux.cli.parser.parsers import CommandLineParser
from mflux.cli.runtime_events import CliRuntimeEventStream, cli_print, emit_cli_failure_event_for_argv
from mflux.models.common.config import ModelConfig
from mflux.models.common.lora.mapping.lora_loader import LoRAApplicationError
from mflux.models.flux2.latent_creator.flux2_latent_creator import Flux2LatentCreator
from mflux.models.flux3.latent_creator.flux3_reference_images import Flux3ReferenceImages
from mflux.models.flux3.variants.flux3_klein import Flux3Klein
from mflux.utils.dimension_resolver import DimensionResolver
from mflux.utils.exceptions import ModelConfigError, PromptFileReadError, StopImageGenerationException
from mflux.utils.prompt_util import PromptUtil
from mflux.utils.scale_factor import ScaleFactor


class Flux3GenerateCommand:
    @staticmethod
    def parser() -> CommandLineParser:
        limit = Flux3ReferenceImages.MAX_REFERENCES
        parser = CommandLineParser(
            description=(
                "Generate or edit an image with FLUX.3 Image Klein. Without --image-paths it generates from the "
                f"prompt; with 1 to {limit} reference images it edits them. The model expects a full scene caption."
            )
        )
        parser.add_general_arguments()
        parser.add_model_arguments(require_model_arg=False)
        parser.add_argument(
            "--image-paths",
            type=Path,
            nargs="+",
            default=None,
            help=f"Reference images (1 to {limit}). One image is edited on its own canvas; several are combined.",
        )
        parser.add_lora_arguments()
        parser.add_image_generator_arguments(supports_metadata_config=True, supports_dimension_scale_factor=True)
        parser.add_output_arguments()
        # Set before parsing so the --steps default follows the model the command runs.
        parser.set_defaults(model=ModelConfig.flux3_image_klein().aliases[0])
        return parser

    @staticmethod
    def requested_size(
        width: int | ScaleFactor,
        height: int | ScaleFactor,
        image_paths: list[Path],
    ) -> tuple[int | None, int | None]:
        # "auto" (1x) leaves a side to the model: 1024, or the first reference's canvas. Any other scale factor
        # sizes both sides from the first reference's source size, an "auto" side at 1x.
        if not any(
            isinstance(value, ScaleFactor) and not Flux3GenerateCommand._is_auto(value) for value in (width, height)
        ):
            return tuple(None if Flux3GenerateCommand._is_auto(value) else int(value) for value in (width, height))
        if not image_paths:
            raise ValueError(
                "A scale factor such as 2x sizes the output from the first reference image: give --image-paths, "
                "or --width and --height in pixels."
            )
        return DimensionResolver.resolve(height=height, width=width, reference_image_path=image_paths[0])

    @staticmethod
    def refuse_unused_options(parser: CommandLineParser, args: argparse.Namespace) -> None:
        if args.scheduler not in (parser.get_default("scheduler"), Flux3Klein.SCHEDULER):
            raise ValueError(
                f"FLUX.3 Image Klein samples with one schedule ({Flux3Klein.SCHEDULER}); drop --scheduler."
            )
        if args.lora_style:
            raise ValueError(
                "--lora-style selects a FLUX.1 in-context adapter and does not apply to FLUX.3 Image Klein; "
                "give the adapter file with --lora-paths."
            )
        # Only a value typed on the command line counts: a metadata replay restores the recorded policy as well.
        if args.canvas_policy != parser.get_default("canvas_policy") and CommandLineParser._option_was_provided(
            "--canvas-policy"
        ):
            raise ValueError(
                "FLUX.3 Image Klein follows the first reference's canvas, or --width and --height when given; "
                "drop --canvas-policy."
            )

    @staticmethod
    def fail(parser: CommandLineParser, args: argparse.Namespace, error: Exception) -> NoReturn:
        if args.json_events:
            emit_cli_failure_event_for_argv(prog=parser.prog, argv=sys.argv[1:], error=error, output_path=args.output)
        cli_print(str(error), json_events=bool(args.json_events), error=True)
        raise SystemExit(1) from None

    @staticmethod
    def _is_auto(value: int | ScaleFactor) -> bool:
        return isinstance(value, ScaleFactor) and value.value == 1


def main() -> None:
    parser = Flux3GenerateCommand.parser()
    args = parser.parse_args()

    try:
        model_config = ModelConfig.from_name(model_name=args.model, base_model=args.base_model)
    except ModelConfigError as exc:
        parser.error(str(exc))
    image_paths = list(args.image_paths or [])
    negative_prompt = PromptUtil.read_negative_prompt(args) or None
    try:
        Flux3GenerateCommand.refuse_unused_options(parser, args)
        Flux3Klein.validate_request(
            model_config=model_config,
            guidance=args.guidance,
            negative_prompt=negative_prompt,
            image_count=len(image_paths),
            num_inference_steps=args.steps,
        )
        Flux3ReferenceImages.verify(image_paths)
        width, height = Flux3GenerateCommand.requested_size(args.width, args.height, image_paths)
        Flux3Klein.validate_size(width, height, cropped_size=Flux3ReferenceImages.cropped_size(image_paths))
    except ValueError as exc:
        parser.error(str(exc))

    CallbackManager.apply_runtime_memory_options(args)

    try:
        model = Flux3Klein(
            model_config=model_config,
            quantize=args.quantize,
            model_path=args.model_path,
            lora_paths=args.lora_paths,
            lora_scales=args.lora_scales,
        )
    except (ModelConfigError, LoRAApplicationError) as exc:
        Flux3GenerateCommand.fail(parser, args, exc)

    memory_saver = CallbackManager.register_callbacks(
        args=args,
        model=model,
        latent_creator=Flux2LatentCreator,
    )

    try:
        for seed in args.seed:
            events = CliRuntimeEventStream(
                enabled=bool(args.json_events),
                command="mlxgen generate",
                model=model_config.model_name,
                seed=seed,
            )
            output_path = resolve_output_path(args.output, overwrite=args.replace, seed=seed)
            events.set_output_path(output_path)
            unsubscribe = events.subscribe_model(model, map_complete_to_generated=True)
            try:
                image = model.generate_image(
                    seed=seed,
                    prompt=PromptUtil.read_prompt(args),
                    num_inference_steps=args.steps,
                    width=width,
                    height=height,
                    guidance=args.guidance,
                    image_paths=image_paths or None,
                    negative_prompt=negative_prompt,
                )
                events.emit_save()
                image.save(
                    path=output_path,
                    export_json_metadata=args.metadata,
                    overwrite=True,
                    embed_metadata=args.embed_metadata,
                )
                events.emit_complete()
            except Exception as exc:
                events.emit_failed(error=exc)
                raise
            finally:
                if unsubscribe is not None:
                    unsubscribe()
    except (StopImageGenerationException, PromptFileReadError) as exc:
        cli_print(str(exc), json_events=bool(args.json_events))
    finally:
        if memory_saver:
            cli_print(memory_saver.memory_stats(), json_events=bool(args.json_events))


if __name__ == "__main__":
    main()
