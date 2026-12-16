"""Unit tests for the black corner rectangle detector."""

from PIL import Image, ImageDraw

from erasso.corner_boxes import detect_corner_boxes


def test_detects_solid_and_hollow_corner_rectangles():
    canvas = Image.new("RGB", (1000, 800), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([10, 10, 30, 24], fill=(0, 0, 0))
    draw.rectangle([920, 20, 956, 44], outline=(0, 0, 0), width=2)

    boxes = detect_corner_boxes(canvas)

    assert {tuple(box) for box in boxes} == {
        (10, 10, 31, 25),
        (920, 20, 957, 45),
    }


def test_rejects_round_and_rotated_shapes():
    canvas = Image.new("RGB", (1000, 800), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    draw.ellipse([60, 10, 90, 40], fill=(0, 0, 0))
    draw.polygon([(100, 10), (130, 30), (110, 60), (80, 40)], fill=(0, 0, 0))

    assert detect_corner_boxes(canvas) == []


def test_ignores_black_rectangle_outside_corners():
    canvas = Image.new("RGB", (1000, 800), (250, 250, 250))
    ImageDraw.Draw(canvas).rectangle([400, 350, 450, 390], fill=(0, 0, 0))

    assert detect_corner_boxes(canvas) == []


def test_ignores_tiny_solid_fragment():
    canvas = Image.new("RGB", (1000, 800), (250, 250, 250))
    ImageDraw.Draw(canvas).rectangle([10, 10, 17, 17], fill=(0, 0, 0))

    assert detect_corner_boxes(canvas) == []


def test_detects_edge_clipped_corner_mark():
    canvas = Image.new("RGB", (1000, 800), (250, 250, 250))
    ImageDraw.Draw(canvas).rectangle([0, 0, 3, 0], fill=(0, 0, 0))

    assert detect_corner_boxes(canvas) == [[0, 0, 4, 1]]
