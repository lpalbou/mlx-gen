import math
from pathlib import Path

import numpy as np
import PIL.Image
from PIL import ImageOps

from mflux.models.flux3.latent_creator.flux3_latent_creator import Flux3LatentCreator

Box = tuple[int, int, int, int]


class Flux3ReferenceImages:
    MAX_REFERENCES = 10
    MIN_SIDE = 64
    MAX_SIDE = 4096
    SINGLE_REFERENCE_MAX_PIXELS = 4 * 1024 * 1024
    MULTI_REFERENCE_MAX_PIXELS = 1024 * 1024
    CANVAS_BACKOFF = 0.995
    # What PIL raises for a missing, truncated or corrupt file, or one too large to decode safely.
    READ_ERRORS = (OSError, SyntaxError, ValueError, PIL.Image.DecompressionBombError)

    @staticmethod
    def open(paths: list[Path | str]) -> list[PIL.Image.Image]:
        return [Flux3ReferenceImages._read(path, verify_only=False) for path in paths]

    @staticmethod
    def verify(paths: list[Path | str]) -> None:
        for path in paths:
            Flux3ReferenceImages._read(path, verify_only=True)

    @staticmethod
    def prepare(images: list[PIL.Image.Image]) -> tuple[list[PIL.Image.Image], Box | None]:
        count = len(images)
        if not 1 <= count <= Flux3ReferenceImages.MAX_REFERENCES:
            raise ValueError(f"FLUX.3 takes 1 to {Flux3ReferenceImages.MAX_REFERENCES} reference images, got {count}")
        # Images keep their own mode through the resize and become RGB after it, as the reference does: alpha is
        # dropped without compositing, and a palette image is resized with nearest-neighbour sampling.
        images = [ImageOps.exif_transpose(image) for image in images]
        if count == 1:
            image, box = Flux3ReferenceImages._keep_whole(images[0])
            return [image], box
        return [Flux3ReferenceImages._fit_and_crop(image) for image in images], None

    @staticmethod
    def resolve_canvas(
        references: list[PIL.Image.Image],
        box: Box | None,
        width: int | None,
        height: int | None,
    ) -> tuple[int, int, Box | None]:
        canvas_width, canvas_height = references[0].size
        # The cropped size counts as no size: it is what the metadata of a cropped result records.
        if box is not None and (
            (width is None and height is None) or (width, height) == (box[2] - box[0], box[3] - box[1])
        ):
            return canvas_width, canvas_height, box
        return width or canvas_width, height or canvas_height, None

    @staticmethod
    def cropped_size(paths: list[Path | str]) -> tuple[int, int] | None:
        # The size one reference is resized to before padding, which its edit is cropped back to; several are not.
        if len(paths) != 1:
            return None
        image = ImageOps.exif_transpose(Flux3ReferenceImages._read(paths[0], verify_only=False))
        width, height, _, _ = Flux3ReferenceImages._fit(*image.size)
        return width, height

    @staticmethod
    def canvas_side(side: int) -> int:
        step = Flux3LatentCreator.DOWNSAMPLING_RATIO
        return min(Flux3ReferenceImages.MAX_SIDE, max(Flux3ReferenceImages.MIN_SIDE, -(-side // step) * step))

    @staticmethod
    def _read(path: Path | str, verify_only: bool) -> PIL.Image.Image:
        # The file is closed on return: a loaded image keeps its pixels, a verified one is discarded.
        try:
            with PIL.Image.open(path) as image:
                if verify_only:
                    image.verify()
                else:
                    image.load()
        except FileNotFoundError as exc:
            raise ValueError(f"FLUX.3 reference image not found: {path}") from exc
        except Flux3ReferenceImages.READ_ERRORS as exc:
            raise ValueError(f"FLUX.3 reference image is not a readable image: {path} ({exc})") from exc
        return image

    @staticmethod
    def _keep_whole(image: PIL.Image.Image) -> tuple[PIL.Image.Image, Box]:
        width, height, canvas_width, canvas_height = Flux3ReferenceImages._fit(*image.size)
        if (width, height) != image.size:
            image = image.resize((width, height), PIL.Image.Resampling.LANCZOS)
        image = image.convert("RGB")
        left, top = (canvas_width - width) // 2, (canvas_height - height) // 2
        box = (left, top, left + width, top + height)
        if (width, height) == (canvas_width, canvas_height):
            return image, box
        padding = ((top, canvas_height - box[3]), (left, canvas_width - box[2]), (0, 0))
        # Reflection leaves out the edge pixel; an image no wider than one token is mirrored instead.
        mode = "reflect" if min(width, height) > Flux3LatentCreator.DOWNSAMPLING_RATIO else "symmetric"
        return PIL.Image.fromarray(np.pad(np.asarray(image), padding, mode=mode)), box

    @staticmethod
    def _fit(image_width: int, image_height: int) -> tuple[int, int, int, int]:
        limit = Flux3ReferenceImages.SINGLE_REFERENCE_MAX_PIXELS
        scale = min(
            1.0,
            math.sqrt(limit / (image_width * image_height)),
            Flux3ReferenceImages.MAX_SIDE / max(image_width, image_height),
        )
        # Rounding the sides up to the grid can push the canvas back over the limit: back off until it fits.
        while True:
            width, height = max(1, round(image_width * scale)), max(1, round(image_height * scale))
            canvas_width = Flux3ReferenceImages.canvas_side(width)
            canvas_height = Flux3ReferenceImages.canvas_side(height)
            if canvas_width * canvas_height <= limit:
                return width, height, canvas_width, canvas_height
            scale *= Flux3ReferenceImages.CANVAS_BACKOFF

    @staticmethod
    def _fit_and_crop(image: PIL.Image.Image) -> PIL.Image.Image:
        image_width, image_height = image.size
        limit = Flux3ReferenceImages.MULTI_REFERENCE_MAX_PIXELS
        if image_width * image_height > limit:
            scale = math.sqrt(limit / (image_width * image_height))
            image = image.resize((int(image_width * scale), int(image_height * scale)), PIL.Image.Resampling.LANCZOS)
            image_width, image_height = image.size
        step = Flux3LatentCreator.DOWNSAMPLING_RATIO
        width, height = image_width - image_width % step, image_height - image_height % step
        if width < step or height < step:
            raise ValueError(
                f"A FLUX.3 reference image needs at least {step} pixels per side, got {image_width}x{image_height}"
            )
        left, top = (image_width - width) // 2, (image_height - height) // 2
        return image.crop((left, top, left + width, top + height)).convert("RGB")
