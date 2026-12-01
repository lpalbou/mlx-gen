import math
import shutil
from pathlib import Path

import mlx.core as mx
import PIL.Image
from mlx import nn

from mflux.cli.defaults import defaults as ui_defaults
from mflux.models.common.config.config import Config
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.lora.mapping.lora_loader import LoRALoader
from mflux.models.common.schedulers.flow_match_euler_discrete_scheduler import FlowMatchEulerDiscreteScheduler
from mflux.models.common.weights.saving.model_saver import ModelSaver
from mflux.models.flux2.model.flux2_text_encoder.qwen3_text_encoder import Qwen3TextEncoder
from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
from mflux.models.flux3.flux3_initializer import Flux3Initializer
from mflux.models.flux3.latent_creator.flux3_latent_creator import Flux3LatentCreator
from mflux.models.flux3.latent_creator.flux3_reference_images import Flux3ReferenceImages
from mflux.models.flux3.model.flux3_text_encoder.prompt_encoder import Flux3PromptEncoder
from mflux.models.flux3.model.flux3_transformer.flux3_transformer import Flux3Transformer
from mflux.models.flux3.weights.flux3_weight_definition import Flux3WeightDefinition
from mflux.utils.exceptions import StopImageGenerationException
from mflux.utils.generated_image import GeneratedImage
from mflux.utils.image_util import ImageUtil
from mflux.utils.runtime_timer import RuntimeTimer


class Flux3Klein(nn.Module):
    DEFAULT_BASE_GUIDANCE = 3.5
    # The one schedule FLUX.3 samples with; the catalog entry sets its shift.
    SCHEDULER = "flow_match_euler_discrete"

    vae: Flux2VAE
    transformer: Flux3Transformer
    text_encoder: Qwen3TextEncoder

    def __init__(
        self,
        quantize: int | None = None,
        model_path: str | None = None,
        lora_paths: list[str] | None = None,
        lora_scales: list[float] | None = None,
        model_config: ModelConfig | None = None,
    ):
        super().__init__()
        Flux3Initializer.init(
            model=self,
            model_config=model_config or ModelConfig.flux3_image_klein(),
            quantize=quantize,
            model_path=model_path,
            lora_paths=lora_paths,
            lora_scales=lora_scales,
        )

    def generate_image(
        self,
        seed: int,
        prompt: str,
        num_inference_steps: int | None = None,
        height: int | None = None,
        width: int | None = None,
        guidance: float | None = None,
        image_paths: list[Path | str] | None = None,
        negative_prompt: str | None = None,
    ) -> GeneratedImage:
        timer = RuntimeTimer()
        image_paths = list(image_paths) if image_paths else None
        Flux3Klein.validate_request(
            model_config=self.model_config,
            guidance=guidance,
            negative_prompt=negative_prompt,
            image_count=len(image_paths or ()),
            num_inference_steps=num_inference_steps,
        )
        guidance = Flux3Klein.resolve_guidance(self.model_config, guidance)
        uses_cfg = Flux3Klein.uses_cfg(self.model_config, guidance)

        # 1. Prepare the references and fix the canvas
        references, box, crop_box = None, None, None
        if image_paths:
            references, box = Flux3ReferenceImages.prepare(Flux3ReferenceImages.open(image_paths))
        Flux3Klein.validate_size(width, height, cropped_size=(box[2] - box[0], box[3] - box[1]) if box else None)
        if references:
            width, height, crop_box = Flux3ReferenceImages.resolve_canvas(references, box, width, height)
        config = Config(
            model_config=self.model_config,
            num_inference_steps=num_inference_steps,
            height=height or ui_defaults.HEIGHT,
            width=width or ui_defaults.WIDTH,
            guidance=guidance,
            scheduler=Flux3Klein.SCHEDULER,
        )
        sigmas = config.scheduler.sigmas

        # 2. Encode the prompt(s) and the references before the loop, so --low-ram can drop the text encoder
        text_tokens, text_ids = self._encode_prompt(prompt)
        uncond_tokens, uncond_ids = self._encode_prompt(negative_prompt or "") if uses_cfg else (None, None)
        cond_tokens, cond_ids = self._encode_references(references) if references else (None, None)

        # 3. Prepare latents
        h, w = Flux3LatentCreator.latent_shape(config.height, config.width)
        latents = Flux3LatentCreator.create_noise(seed, config.height, config.width)
        latent_ids = Flux3LatentCreator.prepare_ids(h, w)

        # 4. Denoising loop
        ctx = self.callbacks.start(
            seed=seed,
            prompt=prompt,
            config=config,
            task="image-to-image" if references else None,
        )
        ctx.before_loop(latents)
        flow_map = self.transformer.flow_map
        for t in config.time_steps:
            try:
                velocity = self._velocity(
                    latents=latents,
                    latent_ids=latent_ids,
                    text_tokens=text_tokens,
                    text_ids=text_ids,
                    uncond_tokens=uncond_tokens,
                    uncond_ids=uncond_ids,
                    cond_tokens=cond_tokens,
                    cond_ids=cond_ids,
                    guidance=guidance,
                    timestep=sigmas[t : t + 1],
                    target_timestep=sigmas[t + 1 : t + 2] if flow_map else None,
                )
                latents = config.scheduler.step(noise=velocity, timestep=t, latents=latents)
                ctx.in_loop(t, latents)
                mx.eval(latents)
            except KeyboardInterrupt:  # noqa: PERF203
                ctx.interruption(t, latents)
                raise StopImageGenerationException(
                    f"Stopping image generation at step {t + 1}/{config.num_inference_steps}"
                )

        ctx.after_loop(latents)

        # 5. Decode latents
        try:
            decoded = Flux3LatentCreator.decode_tokens(self.vae, latents, h, w)
            image = ImageUtil.to_image(
                decoded_latents=decoded,
                config=config,
                seed=seed,
                prompt=prompt,
                negative_prompt=(negative_prompt or "") if uses_cfg else None,
                quantization=self.bits,
                lora_paths=self.lora_paths,
                lora_scales=self.lora_scales,
                image_paths=image_paths,
                generation_time=timer.elapsed_seconds(),
                extra_metadata=LoRALoader.extra_metadata_for_model(self),
            )
            if crop_box is not None:
                image.image = image.image.crop(crop_box)
                image.width, image.height = image.image.size
        except Exception:
            ctx.failed()
            raise
        ctx.complete()
        return image

    def save_model(self, base_path: str) -> None:
        if self.lora_paths:
            raise ValueError(
                "A FLUX.3 Image Klein model with adapters loaded cannot be saved: save the model without adapters, "
                "then load the adapters at run time with lora_paths (--lora-paths)."
            )
        # A package redistributes the weights, so it carries the licenses they come under.
        Flux3Initializer.require_licenses(self.root_path, self.model_config)
        ModelSaver.save_model(
            model=self,
            bits=self.bits,
            base_path=base_path,
            weight_definition=Flux3WeightDefinition,
        )
        for name in Flux3WeightDefinition.LICENSE_FILES:
            source, target = Path(self.root_path) / name, Path(base_path) / name
            if not (target.exists() and target.samefile(source)):
                shutil.copyfile(source, target)

    @staticmethod
    def validate_request(
        model_config: ModelConfig,
        guidance: float | None = None,
        negative_prompt: str | None = None,
        image_count: int = 0,
        num_inference_steps: int | None = None,
    ) -> None:
        Flux3Initializer.require_flux3_config(model_config)
        if not model_config.supports_guidance:
            if guidance is not None and guidance != 1.0:
                raise ValueError(
                    "The distilled FLUX.3 Image Klein samples without classifier-free guidance: leave guidance "
                    "unset (or 1.0), or use flux3-image-klein-base."
                )
            if negative_prompt:
                raise ValueError(
                    "The distilled FLUX.3 Image Klein takes no negative prompt; use flux3-image-klein-base for one."
                )
        elif guidance is not None and guidance < 1.0:
            raise ValueError(
                f"FLUX.3 Image Klein base needs guidance of at least 1.0 (1.0 runs without classifier-free guidance), "
                f"got {guidance}."
            )
        elif negative_prompt and guidance is not None and math.isclose(guidance, 1.0):
            raise ValueError("A negative prompt needs guidance other than 1.0 on FLUX.3 Image Klein base.")
        limit = Flux3ReferenceImages.MAX_REFERENCES
        if image_count > limit:
            raise ValueError(f"FLUX.3 Image Klein takes at most {limit} reference images, got {image_count}.")
        if num_inference_steps is not None:
            try:
                FlowMatchEulerDiscreteScheduler._validate_num_inference_steps(num_inference_steps)
            except ValueError as exc:
                raise ValueError(f"FLUX.3 Image Klein got {num_inference_steps} inference steps: {exc}") from None

    @staticmethod
    def validate_size(width: int | None, height: int | None, cropped_size: tuple[int, int] | None = None) -> None:
        # An edit asked for at the size its reference is cropped back to follows the reference: that size is what the
        # metadata of the cropped result records, and it need not sit on the grid.
        if cropped_size is not None and (width, height) == cropped_size:
            return
        multiple = Flux3LatentCreator.DOWNSAMPLING_RATIO
        for name, value in (("width", width), ("height", height)):
            if value is not None and (value <= 0 or value % multiple):
                raise ValueError(f"FLUX.3 Image Klein {name} must be a positive multiple of {multiple}, got {value}.")

    @staticmethod
    def resolve_guidance(model_config: ModelConfig, guidance: float | None) -> float | None:
        if not model_config.supports_guidance:
            return None
        return Flux3Klein.DEFAULT_BASE_GUIDANCE if guidance is None else float(guidance)

    @staticmethod
    def uses_cfg(model_config: ModelConfig, guidance: float | None) -> bool:
        # A guidance of 1.0 reduces the CFG combination to the conditional prediction alone.
        return bool(model_config.supports_guidance) and guidance is not None and not math.isclose(guidance, 1.0)

    def _encode_prompt(self, prompt: str) -> tuple[mx.array, mx.array]:
        return Flux3PromptEncoder.encode_prompt(
            prompt=prompt,
            tokenizer=self.tokenizers[Flux3WeightDefinition.TOKENIZER_NAME],
            text_encoder=self.text_encoder,
            max_sequence_length=self.model_config.max_sequence_length,
            prompt_cache=self.prompt_cache,
        )

    def _encode_references(self, references: list[PIL.Image.Image]) -> tuple[mx.array, mx.array]:
        tokens, ids = [], []
        for index, reference in enumerate(references):
            encoded = Flux3LatentCreator.encode_tokens(
                self.vae, ImageUtil.to_array(reference), tiling_config=self.tiling_config
            )
            h, w = Flux3LatentCreator.latent_shape(reference.height, reference.width)
            tokens.append(encoded.astype(ModelConfig.precision))
            # Each reference is its own RoPE layer: -1, -2, ...
            ids.append(Flux3LatentCreator.prepare_ids(h, w, layer=-(1 + index)))
        cond_tokens = mx.concatenate(tokens, axis=1)
        cond_ids = mx.concatenate(ids, axis=0)
        mx.eval(cond_tokens, cond_ids)
        return cond_tokens, cond_ids

    def _velocity(
        self,
        latents: mx.array,
        latent_ids: mx.array,
        text_tokens: mx.array,
        text_ids: mx.array,
        uncond_tokens: mx.array | None,
        uncond_ids: mx.array | None,
        cond_tokens: mx.array | None,
        cond_ids: mx.array | None,
        guidance: float | None,
        timestep: mx.array,
        target_timestep: mx.array | None,
    ) -> mx.array:
        conditional = self.transformer(
            hidden_states=latents,
            img_ids=latent_ids,
            encoder_hidden_states=text_tokens,
            txt_ids=text_ids,
            timestep=timestep,
            target_timestep=target_timestep,
            cond_hidden_states=cond_tokens,
            cond_ids=cond_ids,
        )
        if uncond_tokens is None:
            return conditional
        unconditional = self.transformer(
            hidden_states=latents,
            img_ids=latent_ids,
            encoder_hidden_states=uncond_tokens,
            txt_ids=uncond_ids,
            timestep=timestep,
            target_timestep=target_timestep,
            cond_hidden_states=cond_tokens,
            cond_ids=cond_ids,
        )
        u = unconditional.astype(mx.float32)
        return (u + guidance * (conditional.astype(mx.float32) - u)).astype(conditional.dtype)
