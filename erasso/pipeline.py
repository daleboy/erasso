"""Core pipeline: localize watermarks, inpaint them, and clean corner artifacts."""

from __future__ import annotations

import os

from PIL import Image, ImageChops, ImageFilter

from .corner_boxes import detect_corner_boxes
from .inpainter import LamaInpainter
from .localizer import WatermarkLocalizer


class WatermarkRemovalPipeline:
    """End-to-end watermark removal for one image at a time."""

    def __init__(self, device=None, verbose=True):
        self.verbose = verbose
        if self.verbose:
            print("Loading inpainting model...")
        self.device = device
        self.localizer = WatermarkLocalizer(device=device)
        self.inpainter = LamaInpainter(device=device)
        if self.verbose:
            print("Inpainting model loaded.")

    def process(self, image_path, output_path=None, save_debug=False):
        """Process one image and return ``(result_image, metadata)``."""
        image = Image.open(image_path).convert("RGB")
        filename = os.path.basename(image_path)
        regions, localization = self.localizer.localize(image)
        methods_used = []
        region_metadata = [region.metadata() for region in regions]
        metadata = {
            "input": image_path,
            "methods": methods_used,
            "localization": localization,
            "total_detections": localization["total_proposals"],
            "watermarks_found": len(regions),
            "regions": region_metadata,
            "boxes": region_metadata,
        }
        blocked = bool(
            localization.get("safety", {}).get("automatic_removal_blocked")
        )

        if not regions and blocked:
            metadata["validation"] = {
                "passed": False,
                "attempts": 0,
                "overlapping_residual_regions": [],
                "reason": "candidate_budget_exceeded",
            }
            metadata["status"] = "partial"
            return image, metadata

        result = image
        for region in regions:
            result = self.inpainter.inpaint_local(result, region.mask)
            method = f"{region.source}_local_lama"
            if method not in methods_used:
                methods_used.append(method)

        overlapping = []
        attempts = 0
        if regions:
            residual_regions = self.localizer.localize_residuals(result, regions)
            overlapping = self._overlapping(regions, residual_regions)
            attempts = 1
            if overlapping:
                # Retry once with a slightly grown mask for the same regions
                # when a faint fringe survives the first pass.
                for region in regions:
                    if any(
                        self._overlap_ratio(region.box, residual.box) >= 0.25
                        for residual in overlapping
                    ):
                        expanded = region.mask.filter(ImageFilter.MaxFilter(9))
                        result = self.inpainter.inpaint_local(result, expanded)
                attempts = 2
                residual_regions = self.localizer.localize_residuals(result, regions)
                overlapping = self._overlapping(regions, residual_regions)

        # Some generators leave a tiny black rectangle at a corner. Those are
        # geometric artifacts, so they are detected on the cleaned result and
        # removed with the same local inpainter.
        corner_boxes = detect_corner_boxes(result)
        for box in corner_boxes:
            mask = self.inpainter.create_mask(
                result.size,
                [{"box": box}],
                padding=max(3, int(round(min(result.size) * 0.002))),
                feather=4,
            )
            result = self.inpainter.inpaint_local(result, mask)
        if corner_boxes:
            method = "corner_box_local_lama"
            if method not in methods_used:
                methods_used.append(method)
            metadata["corner_boxes_removed"] = len(corner_boxes)
            metadata["corner_boxes"] = [
                {"box": [float(value) for value in box]} for box in corner_boxes
            ]

        metadata["methods"] = methods_used
        metadata["validation"] = {
            "passed": not overlapping and not blocked,
            "attempts": attempts,
            "overlapping_residual_regions": [
                region.metadata() for region in overlapping
            ],
        }
        if blocked:
            metadata["validation"]["reason"] = "candidate_budget_exceeded"
        if not regions and not corner_boxes:
            metadata["status"] = "no_watermark"
        else:
            metadata["status"] = (
                "cleaned" if not overlapping and not blocked else "partial"
            )

        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            ext = os.path.splitext(image_path)[1].lower()
            if ext in (".jpg", ".jpeg"):
                result.save(output_path, quality=95)
            else:
                result.save(output_path)

            if save_debug:
                debug_dir = os.path.dirname(output_path)
                from PIL import ImageDraw

                debug_image = image.copy()
                draw = ImageDraw.Draw(debug_image)
                combined_mask = Image.new("L", image.size, 0)
                for region in regions:
                    draw.rectangle(region.box, outline="red", width=3)
                    combined_mask = ImageChops.lighter(combined_mask, region.mask)
                debug_image.save(os.path.join(debug_dir, f"debug_{filename}"))
                combined_mask.save(os.path.join(debug_dir, f"mask_{filename}"))

        return result, metadata

    def process_manual(self, image_path, regions, output_path=None):
        """Repair user-confirmed normalized rectangles without auto-detection."""
        image = Image.open(image_path).convert("RGB")
        result = image
        public_regions = []

        for region in regions:
            x1 = int(round(float(region["x"]) * image.width))
            y1 = int(round(float(region["y"]) * image.height))
            x2 = int(round((float(region["x"]) + float(region["width"])) * image.width))
            y2 = int(round((float(region["y"]) + float(region["height"])) * image.height))
            x1, x2 = sorted((max(0, x1), min(image.width, x2)))
            y1, y2 = sorted((max(0, y1), min(image.height, y2)))
            if x2 <= x1 or y2 <= y1:
                continue
            box = [x1, y1, x2, y2]
            mask = self.inpainter.create_mask(
                image.size, [{"box": box}], padding=3, feather=4
            )
            result = self.inpainter.inpaint_local(result, mask)
            public_regions.append(
                {
                    "box": box,
                    "source": "manual_selection",
                    "method": "box_mask",
                    "score": 1.0,
                }
            )

        if not public_regions:
            raise ValueError("No valid manual regions were supplied")

        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            ext = os.path.splitext(image_path)[1].lower()
            if ext in (".jpg", ".jpeg"):
                result.save(output_path, quality=95)
            else:
                result.save(output_path)

        return result, {
            "status": "cleaned",
            "watermarks_found": len(public_regions),
            "methods": ["manual_selection_local_lama"],
            "regions": public_regions,
            "validation": {"passed": True, "manual_confirmation": True},
        }

    @classmethod
    def _overlapping(cls, original_regions, residual_regions):
        return [
            residual
            for residual in residual_regions
            if any(
                cls._overlap_ratio(original.box, residual.box) >= 0.25
                for original in original_regions
            )
        ]

    @staticmethod
    def _overlap_ratio(reference, other):
        x1 = max(float(reference[0]), float(other[0]))
        y1 = max(float(reference[1]), float(other[1]))
        x2 = min(float(reference[2]), float(other[2]))
        y2 = min(float(reference[3]), float(other[3]))
        intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        reference_area = (
            max(0.0, float(reference[2]) - float(reference[0]))
            * max(0.0, float(reference[3]) - float(reference[1]))
        )
        return intersection / reference_area if reference_area else 0.0

    def process_batch(self, image_paths, output_dir, save_debug=False, callback=None):
        """Process multiple images; ``callback(done, total, metadata)`` reports progress."""
        os.makedirs(output_dir, exist_ok=True)
        results = []
        for index, path in enumerate(image_paths):
            filename = os.path.basename(path)
            name, ext = os.path.splitext(filename)
            if not ext or ext.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
                ext = ".png"
            out_path = os.path.join(output_dir, f"clean_{name}{ext}")
            _, meta = self.process(path, out_path, save_debug=save_debug)
            meta["output"] = out_path
            results.append(meta)
            if callback:
                callback(index + 1, len(image_paths), meta)
        return results
