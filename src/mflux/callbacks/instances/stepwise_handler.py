from pathlib import Path

import mlx.core as mx
import PIL.Image
import tqdm

from mflux.callbacks.callback import BeforeLoopCallback, InLoopCallback, InterruptCallback
from mflux.models.common.config.config import Config
from mflux.utils.generated_image import GeneratedImage
from mflux.utils.image_util import ImageUtil
from mflux.utils.runtime_memory import RuntimeMemory


class StepwiseHandler(BeforeLoopCallback, InLoopCallback, InterruptCallback):
    def __init__(
        self,
        model,
        output_dir: str,
        latent_creator,
        preview_decoder=None,
    ):
        self.model = model
        self.output_dir = Path(output_dir)
        self.latent_creator = latent_creator
        self.preview_decoder = preview_decoder
        self.step_wise_images: list[PIL.Image.Image | GeneratedImage] = []

        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)

    def call_before_loop(
        self,
        seed: int,
        prompt: str,
        latents: mx.array,
        config: Config,
        canny_image: PIL.Image.Image | None = None,
        depth_image: PIL.Image.Image | None = None,
    ) -> None:
        self._reset_stepwise_images()
        self._save_image(
            step=config.init_time_step,
            seed=seed,
            prompt=prompt,
            latents=latents,
            config=config,
            time_steps=None,
        )

    def call_in_loop(
        self,
        t: int,
        seed: int,
        prompt: str,
        latents: mx.array,
        config: Config,
        time_steps: tqdm,
    ) -> None:
        self._save_image(
            step=t + 1,
            seed=seed,
            prompt=prompt,
            latents=latents,
            config=config,
            time_steps=time_steps,
        )

    def call_interrupt(
        self,
        t: int,
        seed: int,
        prompt: str,
        latents: mx.array,
        config: Config,
        time_steps: tqdm,
    ) -> None:
        self._save_composite(seed=seed)

    def _save_image(
        self,
        step: int,
        seed: int,
        prompt: str,
        latents: mx.array,
        config: Config,
        time_steps: tqdm,
    ) -> None:
        unpack_latents = self.latent_creator.unpack_latents(latents=latents, height=config.height, width=config.width)
        if self.preview_decoder is not None:
            stepwise_decoded = self.preview_decoder.decode(unpack_latents, vae=self.model.vae)
        elif hasattr(self.model.vae, "decode_packed_latents"):
            stepwise_decoded = self.model.vae.decode_packed_latents(unpack_latents)
        else:
            stepwise_decoded = self.model.vae.decode(unpack_latents)
        generation_time = time_steps.format_dict["elapsed"] if time_steps is not None else 0
        stepwise_img = ImageUtil.to_image(
            decoded_latents=stepwise_decoded,
            config=config,
            seed=seed,
            prompt=prompt,
            quantization=self.model.bits,
            # Only the families that take adapters hold LoRA state.
            lora_paths=getattr(self.model, "lora_paths", None),
            lora_scales=getattr(self.model, "lora_scales", None),
            generation_time=generation_time,
        )
        stepwise_img.save(
            path=self.output_dir / f"seed_{seed}_step{step}of{config.num_inference_steps}.png",
            export_json_metadata=False,
        )
        if self._benchmark_legacy_retention():
            self.step_wise_images.append(stepwise_img)
        else:
            self.step_wise_images.append(stepwise_img.image.copy())
        self._save_composite(seed=seed)

    def _save_composite(self, seed: int) -> None:
        if self.step_wise_images:
            if self._benchmark_legacy_retention():
                composite_img = ImageUtil.to_composite_image(self.step_wise_images)
            else:
                composite_img = ImageUtil.to_composite_pil_images(self.step_wise_images)
            composite_img.save(self.output_dir / f"seed_{seed}_composite.png")

    def _reset_stepwise_images(self) -> None:
        for image in self.step_wise_images:
            if isinstance(image, GeneratedImage):
                image.image.close()
                continue
            image.close()
        self.step_wise_images = []

    @staticmethod
    def _benchmark_legacy_retention() -> bool:
        return RuntimeMemory._internal_benchmark_flag_enabled("legacy_stepwise_retention")
