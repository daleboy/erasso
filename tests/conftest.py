"""Shared fixtures for Erasso tests."""

import pytest
from PIL import Image, ImageDraw


@pytest.fixture
def output_dir(tmp_path):
    out = tmp_path / "output"
    out.mkdir()
    return str(out)


@pytest.fixture
def corner_box_image(tmp_path):
    image = Image.new("RGB", (640, 480), (240, 240, 240))
    ImageDraw.Draw(image).rectangle([10, 10, 29, 23], fill=(0, 0, 0))
    path = tmp_path / "corner_box.png"
    image.save(path)
    return str(path)
