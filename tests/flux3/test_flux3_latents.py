from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mflux.models.common.config.model_config import ModelConfig
from mflux.models.flux2.latent_creator.flux2_latent_creator import Flux2LatentCreator
from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
from mflux.models.flux2.variants.edit.flux2_klein_edit_helpers import _Flux2KleinEditHelpers
from mflux.models.flux3.latent_creator import Flux3LatentCreator


class _FakeVAE:
    # Encodes to fixed latents and decodes through the real FLUX.2 packed-latent path with an identity decoder.
    decode_packed_latents = Flux2VAE.decode_packed_latents
    _unpatchify_latents = staticmethod(Flux2VAE._unpatchify_latents)

    def __init__(self, latents: mx.array):
        self.latents = latents
        channels = 4 * latents.shape[1]
        self.bn = SimpleNamespace(
            running_mean=mx.arange(channels, dtype=mx.float32) * 0.1,
            running_var=mx.arange(1, channels + 1, dtype=mx.float32) * 0.5,
            eps=1e-4,
        )
        self.encoded_images = []

    def encode(self, image: mx.array) -> mx.array:
        self.encoded_images.append(image)
        return self.latents

    def decode(self, latents: mx.array) -> mx.array:
        return latents


class _RecordingVAE:
    def __init__(self):
        self.calls = []

    def decode_packed_latents(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return mx.zeros((1, 3, 8, 8))


@pytest.mark.fast
def test_latent_shape_is_one_token_per_16_pixels():
    assert Flux3LatentCreator.latent_shape(1024, 768) == (64, 48)
    assert Flux3LatentCreator.latent_shape(16, 32) == (1, 2)


@pytest.mark.fast
@pytest.mark.parametrize(("height", "width"), [(1000, 1024), (1024, 1000), (8, 16)])
def test_latent_shape_refuses_sizes_off_the_16_pixel_grid(height, width):
    with pytest.raises(ValueError, match="multiples of 16"):
        Flux3LatentCreator.latent_shape(height, width)


@pytest.mark.fast
def test_noise_is_one_token_per_grid_cell_with_128_channels():
    noise = Flux3LatentCreator.create_noise(seed=3, height=64, width=96)

    assert noise.shape == (1, 4 * 6, 128)
    assert noise.dtype == ModelConfig.precision
    assert mx.array_equal(noise, Flux3LatentCreator.create_noise(seed=3, height=64, width=96)).item()
    assert not mx.array_equal(noise, Flux3LatentCreator.create_noise(seed=4, height=64, width=96)).item()
    with pytest.raises(ValueError):
        Flux3LatentCreator.create_noise(seed=3, height=60, width=96)


@pytest.mark.fast
def test_image_ids_are_row_major_with_halved_rows_and_columns():
    ids = Flux3LatentCreator.prepare_ids(2, 3)

    assert ids.dtype == mx.float32
    assert ids.tolist() == [
        [0, 0.0, 0.0, 0],
        [0, 0.0, 0.5, 0],
        [0, 0.0, 1.0, 0],
        [0, 0.5, 0.0, 0],
        [0, 0.5, 0.5, 0],
        [0, 0.5, 1.0, 0],
    ]


@pytest.mark.fast
@pytest.mark.parametrize("index", [0, 1, 9])
def test_reference_ids_carry_a_negative_layer(index):
    ids = np.array(Flux3LatentCreator.prepare_ids(3, 2, layer=-(1 + index)))

    assert ids.shape == (6, 4)
    assert (ids[:, 3] == -(1 + index)).all()
    assert (ids[:, 0] == 0).all()
    assert ids[:, 1].max() == 1.0 and ids[:, 2].max() == 0.5


@pytest.mark.fast
def test_the_flux2_unpack_reads_flux3_tokens_on_their_pixel_canvas():
    # Step previews unpack FLUX.3 tokens with the FLUX.2 latent creator: one token per 16 pixels, row-major.
    grid = mx.random.normal((1, 128, 3, 5), key=mx.random.key(0))
    tokens = Flux2LatentCreator.pack_latents(grid)

    unpacked = Flux2LatentCreator.unpack_latents(tokens, height=48, width=80)

    assert mx.array_equal(unpacked, grid).item()
    # Token i sits at row i // w, column i % w, as the ids say.
    assert mx.array_equal(tokens[0, 7], grid[0, :, 1, 2]).item()
    assert np.array(Flux3LatentCreator.prepare_ids(3, 5))[7].tolist() == [0.0, 0.5, 1.0, 0.0]


@pytest.mark.fast
def test_a_token_count_that_does_not_fill_the_canvas_is_refused():
    with pytest.raises(ValueError, match="seq_len mismatch"):
        Flux3LatentCreator.decode_tokens(_RecordingVAE(), mx.zeros((1, 14, 128)), 3, 5)


@pytest.mark.fast
def test_encode_tokens_patchifies_and_normalises_with_the_vae_batch_norm():
    latents = mx.random.normal((1, 32, 4, 6), key=mx.random.key(1))
    vae = _FakeVAE(latents)
    image = mx.zeros((1, 3, 32, 48))

    tokens = Flux3LatentCreator.encode_tokens(vae, image)

    assert vae.encoded_images[0] is image
    assert tokens.shape == (1, 2 * 3, 128)
    # Channel c * 4 + dy * 2 + dx of token (row, column) holds latent pixel (2 row + dy, 2 column + dx) of channel c.
    c, dy, dx, row, column = 5, 1, 0, 1, 2
    channel = c * 4 + dy * 2 + dx
    raw = latents[0, c, 2 * row + dy, 2 * column + dx]
    expected = (raw - vae.bn.running_mean[channel]) / mx.sqrt(vae.bn.running_var[channel] + vae.bn.eps)
    assert mx.allclose(tokens[0, row * 3 + column, channel], expected, atol=1e-6).item()


@pytest.mark.fast
def test_decode_inverts_encode_through_the_vae_packed_latent_path():
    latents = mx.random.normal((1, 32, 4, 6), key=mx.random.key(2))
    vae = _FakeVAE(latents)

    tokens = Flux3LatentCreator.encode_tokens(vae, mx.zeros((1, 3, 32, 48)))
    decoded = Flux3LatentCreator.decode_tokens(vae, tokens, 2, 3)

    assert mx.allclose(decoded, latents, atol=1e-5).item()


@pytest.mark.fast
def test_decode_tokens_passes_only_the_unpacked_latents():
    vae = _RecordingVAE()
    tokens = mx.random.normal((1, 6, 128), key=mx.random.key(3))

    Flux3LatentCreator.decode_tokens(vae, tokens, 2, 3)

    ((args, kwargs),) = vae.calls
    assert kwargs == {}
    assert len(args) == 1
    assert mx.array_equal(args[0], tokens.reshape(1, 2, 3, 128).transpose(0, 3, 1, 2)).item()


@pytest.mark.fast
@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_the_shared_normalisation_is_the_flux2_edit_normalisation_bit_for_bit(dtype):
    vae = _FakeVAE(mx.zeros((1, 32, 2, 2)))
    latents = mx.random.normal((1, 128, 3, 5), key=mx.random.key(4)).astype(dtype)
    bn_mean = vae.bn.running_mean.reshape(1, -1, 1, 1).astype(dtype)
    bn_std = mx.sqrt(vae.bn.running_var.reshape(1, -1, 1, 1) + vae.bn.eps).astype(dtype)

    shared = Flux2LatentCreator.normalize_packed_latents(latents, vae)
    edit = _Flux2KleinEditHelpers.bn_normalize_vae_encoded_latents(latents, vae=vae)

    assert shared.dtype == edit.dtype == dtype
    assert mx.array_equal(shared, (latents - bn_mean) / bn_std).item()
    assert mx.array_equal(edit, shared).item()


@pytest.mark.fast
def test_encode_packed_latents_is_the_inverse_of_the_vae_packed_decode():
    latents = mx.random.normal((1, 32, 4, 6), key=mx.random.key(5))
    vae = _FakeVAE(latents)

    packed = Flux2LatentCreator.encode_packed_latents(vae, mx.zeros((1, 3, 32, 48)))

    assert packed.shape == (1, 128, 2, 3)
    assert mx.allclose(vae.decode_packed_latents(packed), latents, atol=1e-5).item()
