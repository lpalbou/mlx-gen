import io
import os

import numpy as np
import PIL.Image
import pytest

from mflux.models.flux3.latent_creator import Flux3ReferenceImages as References


class _Images:
    EXIF_ORIENTATION = 0x0112
    ROTATED_90_CLOCKWISE = 6

    @staticmethod
    def random(width: int, height: int, seed: int = 0) -> PIL.Image.Image:
        rng = np.random.default_rng(seed)
        return PIL.Image.fromarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8))

    @staticmethod
    def rotated_by_exif(width: int, height: int) -> PIL.Image.Image:
        exif = PIL.Image.Exif()
        exif[_Images.EXIF_ORIENTATION] = _Images.ROTATED_90_CLOCKWISE
        buffer = io.BytesIO()
        _Images.random(width, height).save(buffer, format="PNG", exif=exif.tobytes())
        buffer.seek(0)
        return PIL.Image.open(buffer)

    @staticmethod
    def with_partial_alpha(width: int, height: int, seed: int = 0) -> PIL.Image.Image:
        rng = np.random.default_rng(seed)
        return PIL.Image.fromarray(rng.integers(0, 256, (height, width, 4), dtype=np.uint8), "RGBA")

    @staticmethod
    def palette(width: int, height: int, seed: int = 0) -> PIL.Image.Image:
        return _Images.random(width, height, seed).quantize(colors=32)

    @staticmethod
    def animated_gif(path) -> str:
        frames = [PIL.Image.fromarray(np.full((32, 48, 3), value, dtype=np.uint8)) for value in (10, 200)]
        frames[0].save(path, save_all=True, append_images=frames[1:])
        return str(path)

    @staticmethod
    def open_descriptors() -> int:
        return len(os.listdir("/dev/fd"))

    @staticmethod
    def saved(image: PIL.Image.Image, path) -> str:
        image.save(path, exif=image.getexif().tobytes())
        return str(path)

    @staticmethod
    def canvas(size: tuple[int, int], width: int | None = None, height: int | None = None):
        references, box = References.prepare([_Images.random(*size)])
        return References.resolve_canvas(references, box, width, height)


@pytest.mark.fast
def test_one_reference_is_reflect_padded_to_the_16_pixel_grid_with_its_box():
    original = _Images.random(500, 380)

    (reference,), box = References.prepare([original])

    assert reference.size == (512, 384)
    assert box == (6, 2, 506, 382)
    expected = np.pad(np.asarray(original), ((2, 2), (6, 6), (0, 0)), mode="reflect")
    np.testing.assert_array_equal(np.asarray(reference), expected)
    np.testing.assert_array_equal(np.asarray(reference.crop(box)), np.asarray(original))


@pytest.mark.fast
def test_one_large_reference_is_brought_under_4_megapixels_canvas_included():
    (reference,), box = References.prepare([_Images.random(3000, 2500)])

    # sqrt(4 MP / area) gives 2243 x 1870, whose 2256 x 1872 canvas is over 4 MP; one 0.995 back-off fits.
    assert reference.size == (2240, 1872)
    assert reference.width * reference.height <= References.SINGLE_REFERENCE_MAX_PIXELS
    assert box == (4, 6, 2236, 1866)


@pytest.mark.fast
def test_the_back_off_also_applies_when_rounding_up_crosses_the_cap():
    (reference,), box = References.prepare([_Images.random(2050, 2046)])

    assert reference.size == (2048, 2048)
    assert box == (4, 6, 2044, 2042)


@pytest.mark.fast
def test_one_reference_is_capped_at_4096_pixels_per_side():
    (reference,), box = References.prepare([_Images.random(8000, 500)])

    assert reference.size == (4096, 256)
    assert box == (0, 0, 4096, 256)


@pytest.mark.fast
def test_a_reference_already_on_the_grid_is_kept_as_is_with_a_whole_canvas_box():
    original = _Images.random(512, 320)

    (reference,), box = References.prepare([original])

    assert box == (0, 0, 512, 320)
    np.testing.assert_array_equal(np.asarray(reference), np.asarray(original))


@pytest.mark.fast
def test_a_tiny_reference_is_mirrored_to_the_minimum_canvas():
    original = _Images.random(10, 8)

    (reference,), box = References.prepare([original])

    assert reference.size == (64, 64)
    assert box == (27, 28, 37, 36)
    expected = np.pad(np.asarray(original), ((28, 28), (27, 27), (0, 0)), mode="symmetric")
    np.testing.assert_array_equal(np.asarray(reference), expected)


@pytest.mark.fast
def test_a_reference_of_exactly_one_token_is_mirrored_and_a_wider_one_reflected():
    one_token = _Images.random(16, 40)
    wider = _Images.random(17, 40)

    (mirrored,), _ = References.prepare([one_token])
    (reflected,), _ = References.prepare([wider])

    symmetric = np.pad(np.asarray(one_token), ((12, 12), (24, 24), (0, 0)), mode="symmetric")
    reflect = np.pad(np.asarray(wider), ((12, 12), (23, 24), (0, 0)), mode="reflect")
    np.testing.assert_array_equal(np.asarray(mirrored), symmetric)
    np.testing.assert_array_equal(np.asarray(reflected), reflect)


@pytest.mark.fast
def test_exif_orientation_is_applied_before_sizing():
    (reference,), box = References.prepare([_Images.rotated_by_exif(100, 60)])

    assert reference.size == (64, 112)
    assert box == (2, 6, 62, 106)


@pytest.mark.fast
def test_alpha_is_dropped_without_compositing():
    rgba = _Images.with_partial_alpha(80, 64)

    (reference,), _ = References.prepare([rgba])
    several, _ = References.prepare([rgba, rgba])

    assert reference.mode == "RGB"
    np.testing.assert_array_equal(np.asarray(reference), np.asarray(rgba)[..., :3])
    assert {image.mode for image in several} == {"RGB"}
    np.testing.assert_array_equal(np.asarray(several[0]), np.asarray(rgba)[..., :3])


@pytest.mark.fast
def test_a_reference_with_alpha_is_resized_before_it_becomes_rgb():
    rgba = _Images.with_partial_alpha(1100, 1000)

    references, _ = References.prepare([rgba, _Images.random(64, 64)])

    # sqrt(1 MiB / 1.1 MP) gives int(1073.97) x int(976.3) = 1073 x 976, then the crop to 1072 x 976.
    resized = rgba.resize((1073, 976), PIL.Image.Resampling.LANCZOS)
    expected = np.asarray(resized.crop((0, 0, 1072, 976)).convert("RGB"))
    converted_first = np.asarray(rgba.convert("RGB").resize((1073, 976), PIL.Image.Resampling.LANCZOS))[:, :1072]
    np.testing.assert_array_equal(np.asarray(references[0]), expected)
    assert not np.array_equal(expected, converted_first)


@pytest.mark.fast
def test_a_palette_reference_is_resized_with_nearest_sampling_then_made_rgb():
    palette = _Images.palette(1100, 1000)

    references, _ = References.prepare([palette, _Images.random(64, 64)])

    expected = palette.resize((1073, 976), PIL.Image.Resampling.NEAREST).crop((0, 0, 1072, 976)).convert("RGB")
    assert references[0].mode == "RGB"
    np.testing.assert_array_equal(np.asarray(references[0]), np.asarray(expected))


@pytest.mark.fast
def test_a_palette_reference_on_its_own_canvas_is_its_rgb_conversion():
    palette = _Images.palette(80, 64)

    (reference,), box = References.prepare([palette])

    assert box == (0, 0, 80, 64)
    np.testing.assert_array_equal(np.asarray(reference), np.asarray(palette.convert("RGB")))


@pytest.mark.fast
def test_open_loads_every_image_and_leaves_no_file_open(tmp_path):
    path = _Images.animated_gif(tmp_path / "two-frames.gif")
    before = _Images.open_descriptors()

    (image,) = References.open([path])

    assert _Images.open_descriptors() == before
    assert image.size == (48, 32)
    assert References.prepare([image])[0][0].mode == "RGB"


@pytest.mark.fast
def test_open_names_a_missing_file(tmp_path):
    missing = tmp_path / "missing.png"

    with pytest.raises(ValueError, match="reference image not found: .*missing.png"):
        References.open([missing])
    with pytest.raises(ValueError, match="reference image not found: .*missing.png"):
        References.verify([missing])


@pytest.mark.fast
@pytest.mark.parametrize("content", [b"not an image", b"\x89PNG\r\n\x1a\n" + b"\x00" * 40])
def test_open_and_verify_name_an_unreadable_file(tmp_path, content):
    path = tmp_path / "broken.png"
    path.write_bytes(content)
    before = _Images.open_descriptors()

    with pytest.raises(ValueError, match="not a readable image: .*broken.png"):
        References.open([path])
    with pytest.raises(ValueError, match="not a readable image: .*broken.png"):
        References.verify([path])
    assert _Images.open_descriptors() == before


@pytest.mark.fast
def test_verify_accepts_readable_images(tmp_path):
    png = tmp_path / "frame.png"
    _Images.random(40, 30).save(png)

    References.verify([png, _Images.animated_gif(tmp_path / "two-frames.gif")])


@pytest.mark.fast
def test_several_references_are_centre_cropped_to_the_grid_without_a_box():
    first, second = _Images.random(700, 520, seed=1), _Images.random(1300, 667, seed=2)

    references, box = References.prepare([first, second])

    assert [reference.size for reference in references] == [(688, 512), (1296, 656)]
    assert box is None
    np.testing.assert_array_equal(np.asarray(references[0]), np.asarray(first)[4:516, 6:694])
    np.testing.assert_array_equal(np.asarray(references[1]), np.asarray(second)[5:661, 2:1298])


@pytest.mark.fast
def test_each_of_several_references_is_brought_under_one_megapixel_by_truncation():
    references, _ = References.prepare([_Images.random(3000, 2000), _Images.random(64, 64)])

    # sqrt(1 MP / 6 MP) gives int(1254.1) x int(836.1) = 1254 x 836, then the crop to 1248 x 832.
    assert references[0].size == (1248, 832)
    assert references[1].size == (64, 64)


@pytest.mark.fast
def test_one_of_several_references_thinner_than_a_token_is_refused():
    with pytest.raises(ValueError, match="at least 16 pixels"):
        References.prepare([_Images.random(10, 100), _Images.random(64, 64)])


@pytest.mark.fast
@pytest.mark.parametrize("count", [0, 11])
def test_the_reference_count_is_one_to_ten(count):
    with pytest.raises(ValueError, match="1 to 10"):
        References.prepare([_Images.random(32, 32)] * count)


@pytest.mark.fast
def test_ten_references_are_accepted():
    references, box = References.prepare([_Images.random(32, 48, seed=index) for index in range(10)])

    assert len(references) == References.MAX_REFERENCES == 10
    assert box is None


@pytest.mark.fast
def test_without_a_size_one_reference_generates_on_its_canvas_and_crops_back():
    assert _Images.canvas((700, 500)) == (704, 512, (2, 6, 702, 506))


@pytest.mark.fast
def test_the_fitted_size_replayed_from_metadata_crops_back_too():
    assert _Images.canvas((700, 500), 700, 500) == (704, 512, (2, 6, 702, 506))


@pytest.mark.fast
@pytest.mark.parametrize(("width", "height"), [(512, 512), (700, None), (None, 500), (704, 512)])
def test_any_other_given_size_is_used_without_a_crop(width, height):
    assert _Images.canvas((700, 500), width, height) == (width or 704, height or 512, None)


@pytest.mark.fast
def test_a_reference_on_the_grid_crops_to_its_whole_canvas():
    assert _Images.canvas((704, 512)) == (704, 512, (0, 0, 704, 512))


@pytest.mark.fast
def test_several_references_default_to_the_first_and_never_crop():
    references, box = References.prepare([_Images.random(700, 520), _Images.random(300, 1200)])

    assert References.resolve_canvas(references, box, None, None) == (688, 512, None)
    assert References.resolve_canvas(references, box, 688, 512) == (688, 512, None)
    assert References.resolve_canvas(references, box, 1024, None) == (1024, 512, None)


@pytest.mark.fast
@pytest.mark.parametrize("size", [(40, 56), (700, 500), (3000, 2500), (2050, 2046), (10, 8), (8000, 500), (512, 320)])
def test_the_cropped_size_of_one_path_is_the_box_of_its_prepared_reference(tmp_path, size):
    image = _Images.random(*size)
    path = _Images.saved(image, tmp_path / "reference.png")

    (_,), box = References.prepare([image])

    assert References.cropped_size([path]) == (box[2] - box[0], box[3] - box[1])


@pytest.mark.fast
def test_the_cropped_size_follows_the_exif_orientation(tmp_path):
    path = _Images.saved(_Images.rotated_by_exif(100, 60), tmp_path / "rotated.png")

    assert References.cropped_size([path]) == (60, 100)


@pytest.mark.fast
def test_several_or_no_references_have_no_cropped_size(tmp_path):
    path = _Images.saved(_Images.random(40, 56), tmp_path / "reference.png")

    assert References.cropped_size([]) is None
    assert References.cropped_size([path, path]) is None
