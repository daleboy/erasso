"""Unit tests for mask creation and local crop context."""

import numpy as np
from PIL import Image, ImageDraw

from erasso.inpainter import LamaInpainter, create_box_mask


def test_box_mask_covers_box_and_padding():
    mask = create_box_mask((200, 200), [{"box": [50, 60, 100, 90]}], padding=5, feather=0)

    bbox = mask.getbbox()
    assert bbox == (45, 55, 106, 96)


def test_inpaint_local_gives_edge_masks_context():
    calls = {}

    def fake_inpaint(image, mask):
        calls["size"] = image.size
        calls["mask_box"] = mask.getbbox()
        return image.copy()

    inpainter = LamaInpainter.__new__(LamaInpainter)
    inpainter.device = "cpu"
    inpainter.inpaint = fake_inpaint

    rng = np.random.default_rng(0)
    noise = rng.integers(0, 255, (300, 300, 3), dtype=np.uint8)
    image = Image.fromarray(noise)
    mask = Image.new("L", (300, 300), 0)
    ImageDraw.Draw(mask).rectangle([10, 8, 120, 100], fill=255)

    result = inpainter.inpaint_local(image, mask)

    assert result.size == image.size
    left, top, right, bottom = calls["mask_box"]
    crop_width, crop_height = calls["size"]
    assert left >= 128
    assert top >= 128
    assert crop_width - right >= 128
    assert crop_height - bottom >= 128


def test_uniform_background_fills_without_model():
    inpainter = LamaInpainter.__new__(LamaInpainter)
    inpainter.device = "cpu"
    image = Image.new("RGB", (200, 200), color=(240, 240, 240))
    ImageDraw.Draw(image).rectangle([10, 10, 29, 23], fill=(0, 0, 0))
    mask = create_box_mask(image.size, [{"box": [10, 10, 30, 24]}], padding=3, feather=4)

    result = inpainter.inpaint_local(image, mask)

    pixels = np.asarray(result.crop((0, 0, 40, 35))).astype(int)
    assert pixels.min() >= 235


def test_empty_mask_returns_copy():
    inpainter = LamaInpainter.__new__(LamaInpainter)
    inpainter.device = "cpu"
    image = Image.new("RGB", (64, 64), color=(10, 20, 30))
    mask = Image.new("L", (64, 64), 0)

    result = inpainter.inpaint_local(image, mask)

    assert result.tobytes() == image.tobytes()
