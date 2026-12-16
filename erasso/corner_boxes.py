"""Detect small black rectangles that generators sometimes leave in corners.

The marks are geometric artifacts rather than semantic watermarks: tiny solid
black rectangles, thin black frames, or border-clipped fragments near a
corner. Detection stays conservative so dark scene content survives.
"""

from __future__ import annotations

import cv2
import numpy as np

MAX_SIDE_RATIO = 0.05
EDGE_ARTIFACT_MAX_RATIO = 0.02
EDGE_MARGIN = 4
MIN_SIDE = 4
SOLID_MIN_SIDE = 12
DARK_GRAY_MAX = 40
DARK_CHROMA_MAX = 20
DARK_STD_MAX = 20
SOLID_DENSITY = 0.7
MIN_FILL_OF_RECT = 0.8
MIN_RECT_OVER_BBOX = 0.75


def _corner_windows(width, height, window):
    """Return the four corner windows as (x0, y0, x1, y1)."""
    size = min(window, width, height)
    return (
        (0, 0, min(width, size), min(height, size)),
        (max(0, width - size), 0, width, min(height, size)),
        (0, max(0, height - size), min(width, size), height),
        (max(0, width - size), max(0, height - size), width, height),
    )


def _inside_corner(box, windows):
    """Return True when the box fits completely inside one corner window."""
    x1, y1, x2, y2 = box
    return any(
        x1 >= wx0 and y1 >= wy0 and x2 <= wx1 and y2 <= wy1
        for wx0, wy0, wx1, wy1 in windows
    )


def _touches_image_corner(x, y, width, height, image_width, image_height):
    """Return True when the box overlaps a vertical and a horizontal border."""
    left = x <= EDGE_MARGIN
    top = y <= EDGE_MARGIN
    right = x + width >= image_width - EDGE_MARGIN
    bottom = y + height >= image_height - EDGE_MARGIN
    return (left or right) and (top or bottom)


def detect_corner_boxes(image):
    """Return boxes [x1, y1, x2, y2] for small black corner rectangles."""
    rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]
    if width < 8 or height < 8:
        return []

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    chroma = rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2).astype(np.int16)
    dark = (
        (gray <= DARK_GRAY_MAX) & (chroma <= DARK_CHROMA_MAX)
    ).astype(np.uint8)

    short_side = min(width, height)
    max_side = max(16, int(round(short_side * MAX_SIDE_RATIO)))
    edge_max = max(16, int(round(short_side * EDGE_ARTIFACT_MAX_RATIO)))
    windows = _corner_windows(width, height, max(64, max_side * 2))

    found = []
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        bx, by, bw, bh = cv2.boundingRect(contour)
        if max(bw, bh) > max_side:
            continue
        if not _inside_corner((bx, by, bx + bw, by + bh), windows):
            continue

        pixels = dark[by:by + bh, bx:bx + bw].astype(bool)
        density = float(pixels.mean()) if pixels.size else 0.0
        # A mark clipped by the image border may be only a few pixels tall;
        # the rectangle test cannot resolve it, so a solid fragment touching
        # both borders of a corner is accepted directly.
        if (
            max(bw, bh) <= edge_max
            and density >= 0.5
            and int(pixels.sum()) >= 3
            and _touches_image_corner(bx, by, bw, bh, width, height)
        ):
            found.append([bx, by, bx + bw, by + bh])
            continue

        if min(bw, bh) < MIN_SIDE:
            continue
        if min(bw, bh) / float(max(bw, bh)) < 0.2:
            continue

        area = cv2.contourArea(contour)
        (_, _), (rect_w, rect_h), _ = cv2.minAreaRect(contour)
        if min(rect_w, rect_h) < MIN_SIDE or max(rect_w, rect_h) > max_side:
            continue
        if min(rect_w, rect_h) / max(rect_w, rect_h) < 0.2:
            continue
        rect_area = rect_w * rect_h
        if rect_area <= 0:
            continue
        if area / rect_area < MIN_FILL_OF_RECT:
            continue
        if rect_area / float(bw * bh) < MIN_RECT_OVER_BBOX:
            continue

        values = gray[by:by + bh, bx:bx + bw][pixels]
        if values.size == 0 or float(values.std()) > DARK_STD_MAX:
            continue
        if density >= SOLID_DENSITY:
            if min(bw, bh) < SOLID_MIN_SIDE:
                continue
        else:
            inner = pixels[2:-2, 2:-2]
            if inner.size == 0 or float(inner.mean()) > 0.2:
                continue

        found.append([bx, by, bx + bw, by + bh])
    return found
