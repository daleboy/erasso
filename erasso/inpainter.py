"""LaMa inpainting with tight masks and local crops.

The TorchScript checkpoint is loaded from the project models directory and
downloaded on first use when missing.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from .model_store import LAMA_CHECKPOINT_PATH

LAMA_URL = (
    "https://github.com/enesmsahin/simple-lama-inpainting/"
    "releases/download/v0.1.0/big-lama.pt"
)


def create_box_mask(image_size, boxes, padding=3, feather=4):
    """Draw one feathered mask covering the given boxes."""
    mask = Image.new("L", image_size, 0)
    draw = ImageDraw.Draw(mask)
    for item in boxes:
        x1, y1, x2, y2 = item["box"]
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(image_size[0], x2 + padding)
        y2 = min(image_size[1], y2 + padding)
        draw.rectangle([x1, y1, x2, y2], fill=255)

    if feather > 0:
        core = np.asarray(mask, dtype=np.uint8)
        blurred = cv2.GaussianBlur(core, (0, 0), sigmaX=feather)
        peak = blurred.max()
        if peak > 0:
            blurred = np.clip(
                blurred.astype(np.float32) * (255.0 / float(peak)), 0, 255
            ).astype(np.uint8)
        # Keep the box plus padding fully masked; the feather extends outward.
        mask = Image.fromarray(np.maximum(blurred, core), mode="L")
    return mask


def _uniform_ring_color(image, mask, ring=12, max_std=4.0):
    """Return the median color of a uniform ring around the mask, if any."""
    bbox = mask.getbbox()
    if bbox is None:
        return None
    width, height = image.size
    left = max(0, bbox[0] - ring)
    top = max(0, bbox[1] - ring)
    right = min(width, bbox[2] + ring)
    bottom = min(height, bbox[3] + ring)
    pixels = np.asarray(image.crop((left, top, right, bottom)), dtype=np.float32)
    mask_values = np.asarray(mask.crop((left, top, right, bottom)), dtype=np.uint8)
    outside = mask_values == 0
    if int(outside.sum()) < 64:
        return None
    ring_pixels = pixels[outside]
    if float(ring_pixels.std(axis=0).max()) > max_std:
        return None
    return np.median(ring_pixels, axis=0).astype(np.uint8)


def _blend_color(image, mask, color):
    """Blend a flat color into the masked area through the mask alpha."""
    alpha = np.asarray(mask, dtype=np.float32)[:, :, np.newaxis] / 255.0
    original = np.asarray(image, dtype=np.float32)
    blended = original * (1.0 - alpha) + color.astype(np.float32) * alpha
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))


class LamaInpainter:
    """TorchScript LaMa model with local-crop inpainting."""

    def __init__(self, device=None):
        model_path = LAMA_CHECKPOINT_PATH
        if not model_path.exists():
            from torch.hub import download_url_to_file

            model_path.parent.mkdir(parents=True, exist_ok=True)
            download_url_to_file(LAMA_URL, str(model_path))

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if isinstance(device, torch.device):
            device = device.type
        # Apple MPS does not support several ops used by the LaMa graph.
        if device == "mps":
            device = "cpu"
        self.device = torch.device(device)

        # The checkpoint was serialized on CUDA; load on CPU first.
        self.model = torch.jit.load(str(model_path), map_location="cpu")
        self.model = self.model.to(self.device)
        self.model.eval()

    def create_mask(self, image_size, boxes, padding=3, feather=4):
        """Return a feathered box mask."""
        return create_box_mask(image_size, boxes, padding=padding, feather=feather)

    def inpaint(self, image, mask):
        """Run LaMa on the masked pixels and blend back through the mask."""
        width, height = image.size
        original = np.asarray(image, dtype=np.float32)
        pixels = original / 255.0
        pixels = np.transpose(pixels, (2, 0, 1))
        mask_values = np.asarray(mask, dtype=np.float32) / 255.0
        hard_mask = (mask_values > 0.1).astype(np.float32)[np.newaxis, ...]

        _, h, w = pixels.shape
        pad_h = (-h) % 8
        pad_w = (-w) % 8
        padded_image = np.pad(
            pixels, ((0, 0), (0, pad_h), (0, pad_w)), mode="symmetric"
        )
        padded_mask = np.pad(
            hard_mask, ((0, 0), (0, pad_h), (0, pad_w)), mode="symmetric"
        )

        image_tensor = torch.from_numpy(padded_image).unsqueeze(0).to(self.device)
        mask_tensor = torch.from_numpy(padded_mask).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            output = self.model(image_tensor, mask_tensor)

        filled = output[0].permute(1, 2, 0).cpu().numpy()[:height, :width, :]
        filled = np.clip(filled * 255.0, 0, 255)
        alpha = mask_values[:, :, np.newaxis]
        blended = filled * alpha + original * (1.0 - alpha)
        return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))

    def inpaint_local(self, image, mask, context_padding=None):
        """Inpaint only the masked neighborhood and paste it back.

        A mark on a uniform background is replaced by the ring's median color
        directly. Otherwise LaMa runs on a local crop; when the crop is
        clamped by an image border, mirror padding restores a context margin
        and any padded pixels that mirror the masked content are replaced
        with the clean padding color so the reflection never duplicates the
        mark.
        """
        bbox = mask.getbbox()
        if bbox is None:
            return image.copy()

        ring_color = _uniform_ring_color(image, mask)
        if ring_color is not None:
            return _blend_color(image, mask, ring_color)

        left, top, right, bottom = bbox
        region_size = max(right - left, bottom - top)
        padding = (
            max(96, int(round(region_size * 1.5)))
            if context_padding is None
            else max(0, int(context_padding))
        )
        crop_box = (
            max(0, left - padding),
            max(0, top - padding),
            min(image.width, right + padding),
            min(image.height, bottom + padding),
        )
        crop = image.crop(crop_box)
        crop_mask = mask.crop(crop_box)
        crop_width, crop_height = crop.size

        margin = min(128, padding)
        pad_left = max(0, margin - (left - crop_box[0]))
        pad_top = max(0, margin - (top - crop_box[1]))
        pad_right = max(0, margin - (crop_box[2] - right))
        pad_bottom = max(0, margin - (crop_box[3] - bottom))
        if pad_left or pad_top or pad_right or pad_bottom:
            source = np.asarray(crop, dtype=np.uint8)
            mask_values = np.asarray(crop_mask, dtype=np.uint8)
            padded_source = np.pad(
                source,
                ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
                mode="symmetric",
            )
            mirrored_mask = np.pad(
                mask_values,
                ((pad_top, pad_bottom), (pad_left, pad_right)),
                mode="symmetric",
            )
            pad_region = np.ones(mirrored_mask.shape, dtype=bool)
            pad_region[
                pad_top:pad_top + crop_height, pad_left:pad_left + crop_width
            ] = False
            clean_pad = pad_region & (mirrored_mask == 0)
            if clean_pad.any():
                pad_color = np.median(
                    padded_source[clean_pad].reshape(-1, 3), axis=0
                ).astype(np.uint8)
            else:
                pad_color = np.array([128, 128, 128], dtype=np.uint8)
            copy_pixels = pad_region & (mirrored_mask > 0)
            padded_source = padded_source.copy()
            padded_source[copy_pixels] = pad_color
            crop = Image.fromarray(padded_source)
            crop_mask = Image.fromarray(
                np.pad(
                    mask_values,
                    ((pad_top, pad_bottom), (pad_left, pad_right)),
                    mode="constant",
                )
            )

        cleaned = self.inpaint(crop, crop_mask)
        if pad_left or pad_top:
            cleaned = cleaned.crop(
                (pad_left, pad_top, pad_left + crop_width, pad_top + crop_height)
            )
        result = image.copy()
        result.paste(cleaned, (crop_box[0], crop_box[1]))
        return result
