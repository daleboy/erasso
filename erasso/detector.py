"""OWLv2 open-vocabulary watermark proposals and conservative filtering.

OWLv2 runs two prompt groups in separate passes. The corner lane accepts
compact trusted-label signatures near an image edge; the generic lane accepts
small non-corner marks only with a strong single score or prompt agreement.
All thresholds are initial defaults and should be recalibrated on the
project's own corpus with ``scripts`` or a calibration notebook.
"""

from __future__ import annotations

import math

import torch

from .model_store import HUGGINGFACE_CACHE_DIR

MODEL_ID = "google/owlv2-base-patch16-ensemble"

CORNER_PROMPTS = ("watermark", "brand watermark")
GENERIC_PROMPTS = (
    "watermark",
    "brand watermark",
    "text watermark",
    "logo watermark",
    "copyright watermark",
    "transparent watermark",
    "logo",
    "icon",
    "symbol",
    "badge",
    "stamp",
)
PROMPT_THRESHOLDS = {
    "watermark": 0.05,
    "brand watermark": 0.03,
    "text watermark": 0.05,
    "logo watermark": 0.05,
    "copyright watermark": 0.05,
    "transparent watermark": 0.05,
    "logo": 0.05,
    "icon": 0.05,
    "symbol": 0.05,
    "badge": 0.05,
    "stamp": 0.05,
}
CORNER_LABELS = frozenset({"watermark", "brand watermark"})
GENERIC_LABELS = frozenset(
    {
        "watermark",
        "brand watermark",
        "text watermark",
        "logo watermark",
        "copyright watermark",
        "transparent watermark",
    }
)

GEOMETRY = {
    "edge_ratio": 0.08,
    "min_width_ratio": 0.03,
    "max_width_ratio": 0.40,
    "min_height_ratio": 0.01,
    "max_height_ratio": 0.15,
    "min_aspect_ratio": 1.5,
    "top_edge_min_score": 0.15,
    "max_area_ratio": 0.08,
    "nms_iou": 0.35,
    "containment_overlap": 0.75,
    "max_regions": 4,
}
GENERIC_GEOMETRY = {
    "single_min_score": 0.20,
    "agreement_min_score": 0.10,
    "min_supporting_prompts": 2,
    "min_width_ratio": 0.02,
    "max_width_ratio": 0.60,
    "min_height_ratio": 0.01,
    "max_height_ratio": 0.35,
    "max_area_ratio": 0.12,
    "max_total_area_ratio": 0.12,
}


class WatermarkDetector:
    """OWLv2 proposal model with a conservative two-lane acceptance filter."""

    def __init__(self, device=None):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        cache_dir = str(HUGGINGFACE_CACHE_DIR)
        self.processor = Owlv2Processor.from_pretrained(
            MODEL_ID, cache_dir=cache_dir
        )
        self.model = Owlv2ForObjectDetection.from_pretrained(
            MODEL_ID, cache_dir=cache_dir
        ).to(self.device)
        self.last_report: dict = {}

    def detect(self, image):
        """Run the corner and generic prompt groups and return proposals."""
        proposals = []
        for prompts in (CORNER_PROMPTS, GENERIC_PROMPTS):
            inputs = self.processor(
                text=list(prompts), images=image, return_tensors="pt"
            ).to(self.device)
            with torch.inference_mode():
                outputs = self.model(**inputs)
            target_sizes = torch.tensor([image.size[::-1]]).to(self.device)
            results = self.processor.post_process_grounded_object_detection(
                outputs=outputs,
                target_sizes=target_sizes,
                threshold=min(PROMPT_THRESHOLDS.values()),
            )
            result = results[0]
            for box, score, label_index in zip(
                result["boxes"].cpu().numpy(),
                result["scores"].cpu().numpy(),
                result["labels"].cpu().numpy(),
            ):
                label = prompts[int(label_index)]
                score = float(score)
                if score < PROMPT_THRESHOLDS[label]:
                    continue
                proposals.append(
                    {"box": box.tolist(), "label": label, "score": score}
                )
        return proposals

    def filter_watermarks(self, proposals, width, height):
        """Accept corner signatures plus conservative generic marks."""
        short_side = min(width, height)
        image_area = max(1.0, float(width * height))

        candidates = []
        for item in proposals:
            candidate = self._normalize(item, width, height)
            if candidate is None:
                continue
            # Proposals outside the removable size envelope can never become
            # removal boxes, and keeping them in clustering would bridge
            # distant marks into one region.
            if not self._in_generic_envelope(candidate, short_side, image_area):
                continue
            candidates.append(candidate)

        clusters = self._cluster(candidates)
        accepted = []
        for cluster in clusters:
            region = self._accept_cluster(
                cluster, width, height, short_side, image_area
            )
            if region is not None:
                accepted.append(region)

        corner_regions = [
            item for item in accepted if item["detection_tier"] == "corner_signature"
        ]
        generic_regions = [
            item for item in accepted if item["detection_tier"] == "generic_anywhere"
        ]
        max_regions = GEOMETRY["max_regions"]
        corner_overflow = len(corner_regions) > max_regions
        selected = [] if corner_overflow else list(corner_regions)

        capacity = max(0, max_regions - len(selected))
        area_budget = image_area * GENERIC_GEOMETRY["max_total_area_ratio"]
        generic_area = sum(self._area(item["box"]) for item in generic_regions)
        reasons = []
        if len(generic_regions) > capacity:
            reasons.append("max_regions")
        if generic_area > area_budget + 1e-6:
            reasons.append("area_budget")
        if not corner_overflow and not reasons:
            selected.extend(generic_regions)

        selected.sort(
            key=lambda item: (
                0 if item["detection_tier"] == "corner_signature" else 1,
                -float(item["score"]),
                -self._area(item["box"]),
                tuple(item["box"]),
                item["label"],
            )
        )
        self.last_report = {
            "candidate_clusters": len(clusters),
            "corner_regions": len(corner_regions),
            "accepted_corner_regions": 0 if corner_overflow else len(corner_regions),
            "corner_regions_truncated": corner_overflow,
            "generic_regions": len(generic_regions),
            "accepted_generic_regions": 0 if reasons else len(generic_regions),
            "generic_overflow": bool(reasons),
            "overflow_reason": "+".join(reasons) if reasons else None,
            "max_regions": max_regions,
            "generic_area_ratio": float(generic_area / image_area),
        }
        return selected

    def _normalize(self, item, width, height):
        label = item.get("label")
        box = item.get("box")
        if (
            label not in PROMPT_THRESHOLDS
            or not isinstance(box, (list, tuple))
            or len(box) != 4
        ):
            return None
        try:
            score = float(item.get("score", 0.0))
            x1, y1, x2, y2 = (float(value) for value in box)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(score) or not all(
            math.isfinite(value) for value in (x1, y1, x2, y2)
        ):
            return None
        if score < PROMPT_THRESHOLDS[label]:
            return None
        clamped = [
            max(0.0, min(float(width), x1)),
            max(0.0, min(float(height), y1)),
            max(0.0, min(float(width), x2)),
            max(0.0, min(float(height), y2)),
        ]
        if clamped[2] <= clamped[0] or clamped[3] <= clamped[1]:
            return None
        return {"box": clamped, "label": str(label), "score": score}

    def _in_generic_envelope(self, candidate, short_side, image_area):
        x1, y1, x2, y2 = candidate["box"]
        width = x2 - x1
        height = y2 - y1
        return (
            GENERIC_GEOMETRY["min_width_ratio"]
            <= width / short_side
            <= GENERIC_GEOMETRY["max_width_ratio"]
            and GENERIC_GEOMETRY["min_height_ratio"]
            <= height / short_side
            <= GENERIC_GEOMETRY["max_height_ratio"]
            and (width * height) / image_area
            <= GENERIC_GEOMETRY["max_area_ratio"]
        )

    def _in_corner_geometry(self, candidate, width, height, short_side, image_area):
        x1, y1, x2, y2 = candidate["box"]
        box_width = x2 - x1
        box_height = y2 - y1
        if not (
            GEOMETRY["min_width_ratio"]
            <= box_width / short_side
            <= GEOMETRY["max_width_ratio"]
            and GEOMETRY["min_height_ratio"]
            <= box_height / short_side
            <= GEOMETRY["max_height_ratio"]
            and box_width / box_height >= GEOMETRY["min_aspect_ratio"]
            and (box_width * box_height) / image_area
            <= GEOMETRY["max_area_ratio"]
        ):
            return False

        horizontal_gap = min(max(0.0, x1), max(0.0, width - x2)) / width
        vertical_gap = min(max(0.0, y1), max(0.0, height - y2)) / height
        if (
            horizontal_gap > GEOMETRY["edge_ratio"]
            or vertical_gap > GEOMETRY["edge_ratio"]
        ):
            return False

        nearest_vertical_edge = "top" if y1 <= height - y2 else "bottom"
        return not (
            nearest_vertical_edge == "top"
            and candidate["score"] < GEOMETRY["top_edge_min_score"]
        )

    def _cluster(self, candidates):
        ranked = sorted(
            candidates,
            key=lambda item: (
                -item["score"],
                -self._area(item["box"]),
                tuple(item["box"]),
                item["label"],
            ),
        )
        clusters = []
        for candidate in ranked:
            matching = [
                index
                for index, cluster in enumerate(clusters)
                if any(self._same_region(candidate["box"], item["box"]) for item in cluster)
            ]
            if not matching:
                clusters.append([candidate])
                continue
            primary = matching[0]
            clusters[primary].append(candidate)
            for index in reversed(matching[1:]):
                clusters[primary].extend(clusters.pop(index))
        return clusters

    def _accept_cluster(self, cluster, width, height, short_side, image_area):
        watermark_candidates = [
            item for item in cluster if item["label"] in GENERIC_LABELS
        ]
        if not watermark_candidates:
            return None

        corner_candidates = [
            item
            for item in watermark_candidates
            if item["label"] in CORNER_LABELS
            and self._in_corner_geometry(item, width, height, short_side, image_area)
        ]
        generic_candidates = [
            item
            for item in watermark_candidates
            if self._in_generic_envelope(item, short_side, image_area)
        ]
        if corner_candidates:
            tier = "corner_signature"
            pool = generic_candidates or corner_candidates
        elif generic_candidates:
            best_score = max(item["score"] for item in generic_candidates)
            prompt_count = len({item["label"] for item in generic_candidates})
            strong_single = best_score >= GENERIC_GEOMETRY["single_min_score"]
            agreement = (
                best_score >= GENERIC_GEOMETRY["agreement_min_score"]
                and prompt_count >= GENERIC_GEOMETRY["min_supporting_prompts"]
            )
            if not (strong_single or agreement):
                return None
            tier = "generic_anywhere"
            pool = generic_candidates
        else:
            return None

        primary = min(
            pool,
            key=lambda item: (
                -item["score"],
                -self._area(item["box"]),
                tuple(item["box"]),
                item["label"],
            ),
        )
        best_score = primary["score"]
        expansions = [
            item
            for item in cluster
            if self._same_region(primary["box"], item["box"])
            and self._in_generic_envelope(item, short_side, image_area)
            and self._area(item["box"]) > self._area(primary["box"])
            and item["score"] >= best_score * 0.5
        ]
        expansion = max(
            expansions,
            key=lambda item: (
                self._area(item["box"]),
                item["score"],
                tuple(item["box"]),
            ),
            default=primary,
        )
        return {
            "box": [float(value) for value in expansion["box"]],
            "label": primary["label"],
            "score": float(best_score),
            "detection_tier": tier,
            "supporting_labels": sorted({item["label"] for item in cluster}),
        }

    def _same_region(self, first, second):
        return (
            self._iou(first, second) >= GEOMETRY["nms_iou"]
            or self._intersection_over_smaller(first, second)
            >= GEOMETRY["containment_overlap"]
        )

    @staticmethod
    def _area(box):
        return max(0.0, float(box[2]) - float(box[0])) * max(
            0.0, float(box[3]) - float(box[1])
        )

    @classmethod
    def _iou(cls, first, second):
        x1 = max(float(first[0]), float(second[0]))
        y1 = max(float(first[1]), float(second[1]))
        x2 = min(float(first[2]), float(second[2]))
        y2 = min(float(first[3]), float(second[3]))
        intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        union = cls._area(first) + cls._area(second) - intersection
        return intersection / union if union > 0 else 0.0

    @classmethod
    def _intersection_over_smaller(cls, first, second):
        x1 = max(float(first[0]), float(second[0]))
        y1 = max(float(first[1]), float(second[1]))
        x2 = min(float(first[2]), float(second[2]))
        y2 = min(float(first[3]), float(second[3]))
        intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        smaller = min(cls._area(first), cls._area(second))
        return intersection / smaller if smaller > 0 else 0.0
