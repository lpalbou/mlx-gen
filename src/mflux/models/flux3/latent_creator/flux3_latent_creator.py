import mlx.core as mx

from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.vae.tiling_config import TilingConfig
from mflux.models.flux2.latent_creator.flux2_latent_creator import Flux2LatentCreator
from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE


class Flux3LatentCreator:
    # One token per 16 x 16 pixels: the generation canvas and every reference canvas are multiples of it.
    DOWNSAMPLING_RATIO = 16
    IMAGE_ROPE_SCALE = 0.5
    LATENT_CHANNELS = 128

    @staticmethod
    def latent_shape(height: int, width: int) -> tuple[int, int]:
        ratio = Flux3LatentCreator.DOWNSAMPLING_RATIO
        if height % ratio or width % ratio:
            raise ValueError(f"FLUX.3 width and height must be multiples of {ratio}, got {width}x{height}")
        return height // ratio, width // ratio

    @staticmethod
    def create_noise(seed: int, height: int, width: int) -> mx.array:
        h, w = Flux3LatentCreator.latent_shape(height, width)
        # Drawn in float32, then cast to the compute dtype, as the reference does.
        noise = mx.random.normal(shape=(1, h * w, Flux3LatentCreator.LATENT_CHANNELS), key=mx.random.key(seed))
        return noise.astype(ModelConfig.precision)

    @staticmethod
    def prepare_ids(h: int, w: int, layer: int = 0) -> mx.array:
        # (t, row, column, layer) per token, row-major; rows and columns are scaled by the image RoPE scale.
        scale = Flux3LatentCreator.IMAGE_ROPE_SCALE
        rows = mx.broadcast_to(mx.arange(h, dtype=mx.float32)[:, None], (h, w)).reshape(-1) * scale
        columns = mx.broadcast_to(mx.arange(w, dtype=mx.float32)[None, :], (h, w)).reshape(-1) * scale
        zeros = mx.zeros_like(rows)
        return mx.stack([zeros, rows, columns, mx.full(rows.shape, layer, dtype=mx.float32)], axis=1)

    @staticmethod
    def encode_tokens(vae: Flux2VAE, image: mx.array, tiling_config: TilingConfig | None = None) -> mx.array:
        return Flux2LatentCreator.pack_latents(Flux2LatentCreator.encode_packed_latents(vae, image, tiling_config))

    @staticmethod
    def decode_tokens(vae: Flux2VAE, tokens: mx.array, h: int, w: int) -> mx.array:
        ratio = Flux3LatentCreator.DOWNSAMPLING_RATIO
        return vae.decode_packed_latents(Flux2LatentCreator.unpack_latents(tokens, h * ratio, w * ratio))
