"""Gemini sparkle watermark detection and silhouette masking.

The layout catalog and calibrated alpha profiles derive from
GargantuaX/gemini-watermark-remover (MIT) and AllenK/GeminiWatermarkTool
(MIT). See THIRD_PARTY_NOTICES.md and erasso/assets/gemini/NOTICE.md.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_ASSET_DIR = Path(__file__).resolve().parent / "assets" / "gemini"

_LAYOUTS = (
    {
        "name": "gemini_2k_may2026",
        "size": 96,
        "margin": 192,
        "alpha": "bg_96_20260520.png",
    },
    {
        "name": "gemini_legacy_large",
        "size": 96,
        "margin": 64,
        "alpha": "bg_96.png",
    },
    {
        "name": "gemini_preview",
        "size": 48,
        "margin": 32,
        "alpha": "bg_48.png",
    },
)

DETECTION_DEFAULTS = {
    "min_spatial": 0.18,
    "min_gradient": 0.18,
    "search_radius": 24,
    "search_step": 4,
    "refine_radius": 3,
}

_alpha_cache: dict[str, np.ndarray] = {}
_gradient_cache: dict[str, np.ndarray] = {}


def _alpha_map(filename: str) -> np.ndarray:
    """Load an alpha profile as floats in [0, 1] (max channel / 255)."""
    if filename not in _alpha_cache:
        with Image.open(_ASSET_DIR / filename) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
        _alpha_cache[filename] = rgb.max(axis=2) / 255.0
    return _alpha_cache[filename]


def _sobel_magnitude(gray: np.ndarray) -> np.ndarray:
    """Return the Sobel edge magnitude of a grayscale image."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _alpha_gradient(filename: str) -> np.ndarray:
    """Return the cached edge template for an alpha profile."""
    if filename not in _gradient_cache:
        _gradient_cache[filename] = _sobel_magnitude(_alpha_map(filename))
    return _gradient_cache[filename]


def _ncc(first: np.ndarray, second: np.ndarray) -> float:
    """Normalized cross-correlation of two same-sized arrays."""
    a = first.astype(np.float64).ravel()
    b = second.astype(np.float64).ravel()
    a = a - a.mean()
    b = b - b.mean()
    denominator = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)))
    if denominator < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denominator)


def _score_at(gray, gradient, alpha, alpha_gradient, x, y, size):
    """Score one candidate patch against the spatial and edge templates."""
    patch = gray[y:y + size, x:x + size]
    edge_patch = gradient[y:y + size, x:x + size]
    return _ncc(patch, alpha), _ncc(edge_patch, alpha_gradient)


def _search_layout(gray, gradient, layout, config):
    """Coarse-to-fine search around the layout's bottom-right anchor."""
    height, width = gray.shape
    size = layout["size"]
    margin = layout["margin"]
    alpha = _alpha_map(layout["alpha"])
    alpha_gradient = _alpha_gradient(layout["alpha"])
    anchor_x = width - margin - size
    anchor_y = height - margin - size

    best = None
    radius = config["search_radius"]
    step = config["search_step"]
    for dx in range(-radius, radius + 1, step):
        for dy in range(-radius, radius + 1, step):
            x, y = anchor_x + dx, anchor_y + dy
            if x < 0 or y < 0 or x + size > width or y + size > height:
                continue
            spatial, edge_score = _score_at(
                gray, gradient, alpha, alpha_gradient, x, y, size
            )
            rank = spatial + 0.8 * max(0.0, edge_score)
            if best is None or rank > best["rank"]:
                best = {
                    "x": x,
                    "y": y,
                    "spatial": spatial,
                    "gradient": edge_score,
                    "rank": rank,
                }
    if best is None:
        return None

    refine = config["refine_radius"]
    coarse_x, coarse_y = best["x"], best["y"]
    for dx in range(-refine, refine + 1):
        for dy in range(-refine, refine + 1):
            x, y = coarse_x + dx, coarse_y + dy
            if x < 0 or y < 0 or x + size > width or y + size > height:
                continue
            spatial, edge_score = _score_at(
                gray, gradient, alpha, alpha_gradient, x, y, size
            )
            rank = spatial + 0.8 * max(0.0, edge_score)
            if rank > best["rank"]:
                best = {
                    "x": x,
                    "y": y,
                    "spatial": spatial,
                    "gradient": edge_score,
                    "rank": rank,
                }
    best.update({"size": size, "layout": layout["name"], "alpha": layout["alpha"]})
    return best


def _layouts_for_size(width, height):
    """Pick the plausible layout tiers for the output resolution."""
    long_side = max(width, height)
    short_side = min(width, height)
    if long_side >= 2048 and short_side >= 600:
        return (_LAYOUTS[0], _LAYOUTS[1])
    return (_LAYOUTS[2], _LAYOUTS[1])


def detect_gemini(image: Image.Image, thresholds: dict | None = None) -> dict:
    """Detect a Gemini sparkle near the bottom-right anchor.

    Returns a JSON-safe dict; ``found`` is true only when both the spatial
    and edge templates clear their thresholds.
    """
    config = {**DETECTION_DEFAULTS, **(thresholds or {})}
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    gray = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    gradient = _sobel_magnitude(gray)
    height, width = gray.shape

    candidates = []
    for layout in _layouts_for_size(width, height):
        candidate = _search_layout(gray, gradient, layout, config)
        if candidate is not None:
            candidates.append(candidate)
    if not candidates:
        return {"found": False, "confidence": 0.0}

    best = max(candidates, key=lambda item: item["rank"])
    spatial = best["spatial"]
    edge_score = best["gradient"]
    found = spatial >= config["min_spatial"] and edge_score >= config["min_gradient"]
    confidence = float(
        np.clip((max(0.0, spatial) + max(0.0, edge_score)) / 2.0, 0.0, 1.0)
    )
    return {
        "found": bool(found),
        "x": int(best["x"]),
        "y": int(best["y"]),
        "size": int(best["size"]),
        "layout": best["layout"],
        "alpha": best["alpha"],
        "spatial_score": float(spatial),
        "gradient_score": float(edge_score),
        "confidence": confidence,
    }


def create_gemini_mask(
    image_size,
    detection,
    alpha_threshold=0.02,
    dilation=5,
    feather=2,
):
    """Build a tight sparkle-shaped removal mask for a detection."""
    alpha = _alpha_map(detection["alpha"])
    size = alpha.shape[0]
    silhouette = np.where(alpha >= alpha_threshold, 255, 0).astype(np.uint8)
    if dilation > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (dilation * 2 + 1, dilation * 2 + 1)
        )
        silhouette = cv2.dilate(silhouette, kernel)

    width, height = image_size
    canvas = np.zeros((height, width), dtype=np.uint8)
    x = int(detection["x"])
    y = int(detection["y"])
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + size), min(height, y + size)
    if x1 > x0 and y1 > y0:
        canvas[y0:y1, x0:x1] = silhouette[y0 - y:y1 - y, x0 - x:x1 - x]
    if feather > 0:
        canvas = cv2.GaussianBlur(canvas, (0, 0), sigmaX=feather)
    return Image.fromarray(canvas, mode="L")
