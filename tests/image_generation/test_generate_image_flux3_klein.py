import gc
import json
import os
from pathlib import Path

import numpy as np
import pytest

from mflux.models.common.config import ModelConfig
from mflux.models.common.resolution.path_resolution import PathResolution
from mflux.models.flux3.variants import Flux3Klein
from mflux.models.flux3.weights import Flux3WeightDefinition

PROMPT = (
    "A wide photograph of a small red-roofed fishing harbour at golden hour. Three wooden boats painted blue, "
    "white and yellow rest on calm water in the foreground, their reflections stretching toward the camera. "
    "Behind them a row of stone houses with green shutters climbs a gentle hill, and a white lighthouse stands "
    "on the rocky point to the right. Warm low sunlight from the left, soft clouds, natural colours, sharp focus."
)


class _CachedSnapshot:
    @staticmethod
    def is_complete() -> bool:
        # The rule the weight loader itself uses to take a cached snapshot, so a partial download skips too.
        snapshot = PathResolution._find_complete_cached_snapshot(
            ModelConfig.flux3_image_klein().model_name, Flux3WeightDefinition.get_download_patterns()
        )
        return snapshot is not None


class TestImageGeneratorFlux3Klein:
    @pytest.mark.slow
    def test_flux3_klein_text_to_image(self):
        if not _CachedSnapshot.is_complete():
            pytest.skip("FLUX.3 Image Klein is not in the Hugging Face cache.")
        output_path = Path(__file__).parent.parent / "resources" / "output_flux3_klein_harbour.png"
        model = None
        try:
            model = Flux3Klein(model_config=ModelConfig.flux3_image_klein())
            image = model.generate_image(seed=42, prompt=PROMPT, num_inference_steps=16, height=512, width=512)
            image.save(path=output_path, overwrite=True, export_json_metadata=True)

            assert image.image.size == (512, 512)
            metadata = json.loads(output_path.with_suffix(".metadata.json").read_text())
            assert metadata["model"] == "black-forest-labs/flux-3-image-klein"
            assert (metadata["width"], metadata["height"]) == (512, 512)
            assert metadata["steps"] == 16
            assert metadata["seed"] == 42
            assert metadata["guidance"] is None
            assert metadata["prompt"] == PROMPT
            assert metadata["negative_prompt"] is None

            pixels = np.asarray(image.image.convert("RGB"), dtype=np.float32)
            assert np.isfinite(pixels).all()
            # A collapsed run comes out as one flat colour or as noise with no spatial structure. A correct image at
            # this size has a pixel standard deviation well above 40 and tens of thousands of distinct colours.
            assert pixels.std() > 20.0
            assert len(np.unique(pixels.reshape(-1, 3), axis=0)) > 5000
            assert np.abs(np.diff(pixels, axis=1)).mean() < pixels.std()
        finally:
            if "MFLUX_PRESERVE_TEST_OUTPUT" not in os.environ:
                for path in (output_path, output_path.with_suffix(".metadata.json")):
                    if path.exists():
                        path.unlink()
            model = None
            gc.collect()
