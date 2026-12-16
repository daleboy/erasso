"""Unit tests for Gemini sparkle detection and masking."""

import numpy as np
from PIL import Image

from erasso.gemini import _alpha_map, create_gemini_mask, detect_gemini


def _sparkle_image(width, height, alpha_file, margin, background=(30, 30, 30)):
    """Composite the calibrated alpha profile at its bottom-right anchor."""
    alpha = _alpha_map(alpha_file)
    size = alpha.shape[0]
    pixels = np.zeros((height, width, 3), dtype=np.float32)
    pixels[:, :] = background
    x = width - margin - size
    y = height - margin - size
    region = pixels[y:y + size, x:x + size]
    pixels[y:y + size, x:x + size] = (
        region * (1.0 - alpha[..., None]) + 255.0 * alpha[..., None]
    )
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def test_detects_preview_layout_and_builds_mask():
    image = _sparkle_image(640, 480, "bg_48.png", 32)

    detection = detect_gemini(image)

    assert detection["found"] is True
    assert detection["layout"] == "gemini_preview"
    assert detection["size"] == 48
    assert abs(detection["x"] - (640 - 32 - 48)) <= 4
    assert abs(detection["y"] - (480 - 32 - 48)) <= 4
    mask = create_gemini_mask(image.size, detection)
    assert mask.getbbox() is not None


def test_detects_may2026_layout_on_large_image():
    image = _sparkle_image(2048, 1200, "bg_96_20260520.png", 192)

    detection = detect_gemini(image)

    assert detection["found"] is True
    assert detection["layout"] == "gemini_2k_may2026"
    assert detection["size"] == 96


def test_blank_image_is_not_detected():
    image = Image.new("RGB", (640, 480), (200, 200, 200))

    detection = detect_gemini(image)

    assert detection["found"] is False
