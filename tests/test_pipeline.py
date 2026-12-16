"""Unit tests for the pipeline around inpainting and corner cleanup."""

import numpy as np
from PIL import Image

from erasso.inpainter import LamaInpainter
from erasso.pipeline import WatermarkRemovalPipeline


class NoWatermarkLocalizer:
    def localize(self, image):
        return [], {"total_proposals": 0, "accepted_regions": 0, "experts": []}

    def localize_residuals(self, image, regions):
        return []


def _pipeline_with(localizer, inpainter):
    pipeline = WatermarkRemovalPipeline.__new__(WatermarkRemovalPipeline)
    pipeline.verbose = False
    pipeline.device = "cpu"
    pipeline.localizer = localizer
    pipeline.inpainter = inpainter
    return pipeline


def test_process_removes_black_corner_box(corner_box_image):
    pipeline = _pipeline_with(NoWatermarkLocalizer(), LamaInpainter(device="cpu"))

    result, metadata = pipeline.process(corner_box_image)

    assert metadata["status"] == "cleaned"
    assert metadata["watermarks_found"] == 0
    assert metadata["corner_boxes_removed"] == 1
    pixels = np.asarray(result.crop((0, 0, 40, 35))).astype(int)
    assert pixels.min() > 60


def test_blocked_overflow_returns_partial_without_edits(tmp_path):
    class BlockedLocalizer:
        def localize(self, image):
            return [], {
                "total_proposals": 7,
                "accepted_regions": 0,
                "experts": ["open_vocabulary", "ocr_text"],
                "safety": {
                    "automatic_removal_blocked": True,
                    "overflow": [{"expert": "ocr_text", "reason": "max_regions"}],
                },
            }

    source = tmp_path / "blocked.png"
    original = Image.new("RGB", (80, 60), color=(12, 34, 56))
    original.save(source)
    pipeline = _pipeline_with(BlockedLocalizer(), None)

    result, metadata = pipeline.process(str(source))

    assert result.tobytes() == original.tobytes()
    assert metadata["status"] == "partial"
    assert metadata["validation"]["reason"] == "candidate_budget_exceeded"
