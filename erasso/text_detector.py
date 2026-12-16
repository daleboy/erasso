"""Conservative OCR proposals for visible text watermarks.

PP-OCRv5 mobile detection and recognition run lazily on first use. Strong
watermark phrases are accepted anywhere; URLs, handles, and dates require
edge placement. Ordinary recognized scene text is rejected, and budget
overflows fail closed.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from PIL import Image

from .model_store import HUGGINGFACE_CACHE_DIR

DETECTION_MODEL_ID = "PaddlePaddle/PP-OCRv5_mobile_det_safetensors"
RECOGNITION_MODEL_ID = "PaddlePaddle/PP-OCRv5_mobile_rec_safetensors"

STRONG_PATTERNS = (
    ("sample", re.compile(r"\bSAMPLE\b")),
    ("preview", re.compile(r"\bPREVIEW\b")),
    ("proof", re.compile(r"\bPROOF\b")),
    ("draft", re.compile(r"\bDRAFT\b")),
    ("watermark", re.compile(r"\bWATER[\s_-]*MARK\b")),
    ("copyright", re.compile(r"\bCOPYRIGHT\b")),
    ("confidential", re.compile(r"\bCONFIDENTIAL\b")),
    ("do_not_copy", re.compile(r"\bDO\s+NOT\s+COPY\b")),
    ("ai_generated", re.compile(r"\bAI[\s_-]*GENERATED\b")),
    ("generated_with", re.compile(r"\bGENERATED\s+WITH\b")),
    ("ai_generated_zh", re.compile(r"(?:由\s*)?AI\s*生成", re.IGNORECASE)),
)
URL_PATTERNS = (
    re.compile(r"\bhttps?://[^\s]+", re.IGNORECASE),
    re.compile(r"\bwww\.[^\s]+", re.IGNORECASE),
    re.compile(
        r"(?<![@\w])(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+"
        r"(?:com|org|net|io|ai|co|cn|dev|app|me|tv)(?:/[^\s]*)?\b",
        re.IGNORECASE,
    ),
)
HANDLE_PATTERN = re.compile(r"(?<![\w@])@[a-z0-9_.-]{2,32}\b", re.IGNORECASE)
DATE_PATTERNS = (
    re.compile(r"\b(?:19|20)\d{2}[-/.](?:0?[1-9]|1[0-2])[-/.](?:0?[1-9]|[12]\d|3[01])\b"),
    re.compile(r"(?:19|20)\d{2}年(?:0?[1-9]|1[0-2])月(?:0?[1-9]|[12]\d|3[01])日"),
)


def _as_float(value: Any) -> float:
    """Convert a tensor or scalar to a finite float, defaulting to zero."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        return 0.0
    return result if math.isfinite(result) else 0.0


def _move(value: Any, device: torch.device) -> Any:
    """Recursively move tensors to the target device."""
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, Mapping):
        return {key: _move(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_move(item, device) for item in value)
    return value


def _model_inputs(inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Drop processor metadata that the model does not accept."""
    return {key: value for key, value in inputs.items() if key != "target_sizes"}


def _polygon_from_box(raw: Any, width: int, height: int):
    """Normalize a box or polygon proposal into clamped corner points."""
    if raw is None:
        return None
    try:
        values = raw.detach().cpu().tolist() if hasattr(raw, "detach") else raw
    except Exception:
        return None
    if not isinstance(values, (list, tuple)) or not values:
        return None
    if len(values) == 4 and all(isinstance(v, (int, float)) for v in values):
        x1, y1, x2, y2 = (float(v) for v in values)
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            return None
        x1, x2 = sorted(
            (max(0.0, min(float(width), x1)), max(0.0, min(float(width), x2)))
        )
        y1, y2 = sorted(
            (max(0.0, min(float(height), y1)), max(0.0, min(float(height), y2)))
        )
        if x2 <= x1 or y2 <= y1:
            return None
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

    points = []
    try:
        for point in values:
            if len(point) < 2:
                return None
            px, py = float(point[0]), float(point[1])
            if not (math.isfinite(px) and math.isfinite(py)):
                return None
            points.append(
                [max(0.0, min(float(width), px)), max(0.0, min(float(height), py))]
            )
    except (TypeError, ValueError):
        return None
    return points if len(points) >= 3 else None


def _bounding_box(points):
    """Return [x1, y1, x2, y2] around a list of points."""
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return [min(xs), min(ys), max(xs), max(ys)]


class TextWatermarkDetector:
    """PP-OCRv5 proposal expert with conservative watermark arbitration."""

    def __init__(
        self,
        device=None,
        detection_score_threshold: float = 0.5,
        recognition_score_threshold: float = 0.5,
        edge_ratio: float = 0.08,
        max_regions: int = 4,
        max_total_area_ratio: float = 0.12,
    ):
        self.device = (
            torch.device(device)
            if device is not None
            else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        )
        self.detection_score_threshold = float(detection_score_threshold)
        self.recognition_score_threshold = float(recognition_score_threshold)
        self.edge_ratio = float(edge_ratio)
        self.max_regions = max(1, int(max_regions))
        self.max_total_area_ratio = float(max_total_area_ratio)
        self._detection_processor = None
        self._detection_model = None
        self._recognition_processor = None
        self._recognition_model = None
        self.last_report: dict[str, Any] = self._report()

    def _ensure_models(self) -> None:
        if self._detection_model is not None and self._recognition_model is not None:
            return
        from transformers import (
            AutoImageProcessor,
            AutoModelForObjectDetection,
            AutoModelForTextRecognition,
        )

        cache_dir = str(HUGGINGFACE_CACHE_DIR)
        if self._detection_model is None:
            self._detection_processor = AutoImageProcessor.from_pretrained(
                DETECTION_MODEL_ID, cache_dir=cache_dir
            )
            self._detection_model = AutoModelForObjectDetection.from_pretrained(
                DETECTION_MODEL_ID, cache_dir=cache_dir
            ).to(self.device).eval()
        if self._recognition_model is None:
            self._recognition_processor = AutoImageProcessor.from_pretrained(
                RECOGNITION_MODEL_ID, cache_dir=cache_dir
            )
            self._recognition_model = AutoModelForTextRecognition.from_pretrained(
                RECOGNITION_MODEL_ID, cache_dir=cache_dir
            ).to(self.device).eval()

    def detect(self, image: Image.Image) -> list[dict[str, Any]]:
        """Return JSON-safe OCR proposals with boxes, polygons, and text."""
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL.Image.Image")
        image = image.convert("RGB")
        self._ensure_models()

        inputs = self._detection_processor(images=image, return_tensors="pt")
        inputs = _move(inputs, self.device)
        target_sizes = inputs.get("target_sizes")
        with torch.inference_mode():
            outputs = self._detection_model(**_model_inputs(inputs))
        processed = self._detection_processor.post_process_object_detection(
            outputs, target_sizes=target_sizes
        )
        if not processed:
            return []

        result = processed[0]
        proposals = []
        for raw_box, raw_score in zip(
            result.get("boxes", []), result.get("scores", [])
        ):
            score = _as_float(raw_score)
            if score < self.detection_score_threshold:
                continue
            polygon = _polygon_from_box(raw_box, image.width, image.height)
            if polygon is None:
                continue
            box = _bounding_box(polygon)
            crop = image.crop(
                (
                    max(0, math.floor(box[0])),
                    max(0, math.floor(box[1])),
                    min(image.width, math.ceil(box[2])),
                    min(image.height, math.ceil(box[3])),
                )
            )
            text, recognition_score = self._recognize(crop)
            proposals.append(
                {
                    "box": [float(value) for value in box],
                    "polygon": [[float(value) for value in point] for point in polygon],
                    "detection_score": float(score),
                    "text": str(text),
                    "recognition_score": float(recognition_score),
                }
            )
        return proposals

    def _recognize(self, crop: Image.Image):
        """Recognize text in one cropped proposal box."""
        self._ensure_models()
        inputs = self._recognition_processor(images=crop, return_tensors="pt")
        inputs = _move(inputs, self.device)
        with torch.inference_mode():
            outputs = self._recognition_model(**_model_inputs(inputs))
        processed = self._recognition_processor.post_process_text_recognition(outputs)
        if not processed:
            return "", 0.0
        first = processed[0]
        if isinstance(first, Mapping):
            return str(first.get("text", "")), _as_float(first.get("score", 0.0))
        return str(first), 0.0

    def filter_watermarks(
        self,
        proposals: Sequence[Mapping[str, Any]],
        width: int,
        height: int,
    ) -> list[dict[str, Any]]:
        """Accept strong watermark phrases or edge-bound attribution text."""
        image_area = float(max(1, width * height))
        accepted = []
        for proposal in proposals:
            item = self._normalize(proposal, width, height)
            if item is not None:
                accepted.append(item)

        total_area = sum(self._area(item["box"]) for item in accepted)
        total_area_ratio = total_area / image_area
        reasons = []
        if len(accepted) > self.max_regions:
            reasons.append("max_regions")
        if total_area_ratio > self.max_total_area_ratio + 1e-12:
            reasons.append("max_total_area_ratio")
        if reasons:
            self.last_report = self._report(
                overflow=True,
                reasons=reasons,
                candidate_count=len(accepted),
                accepted_count=0,
                total_area_ratio=total_area_ratio,
            )
            return []

        accepted.sort(
            key=lambda item: (
                item.get("_rank", 1),
                -float(item["recognition_score"]),
                -float(item["detection_score"]),
                float(item["box"][1]),
                float(item["box"][0]),
                float(item["box"][3]),
                float(item["box"][2]),
                unicodedata.normalize("NFKC", item["text"]).casefold(),
            )
        )
        for item in accepted:
            item.pop("_rank", None)
        self.last_report = self._report(
            candidate_count=len(accepted),
            accepted_count=len(accepted),
            total_area_ratio=total_area_ratio,
        )
        return accepted

    def _normalize(self, proposal, width, height):
        text = str(proposal.get("text", "")).strip()
        if not text:
            return None
        detection_score = _as_float(proposal.get("detection_score", 0.0))
        recognition_score = _as_float(proposal.get("recognition_score", 0.0))
        if detection_score < self.detection_score_threshold:
            return None
        if recognition_score < self.recognition_score_threshold:
            return None

        polygon = _polygon_from_box(
            proposal.get("polygon", proposal.get("box")), width, height
        )
        if polygon is None:
            return None
        box = _bounding_box(polygon)
        normalized_text = unicodedata.normalize("NFKC", text)
        uppercase = re.sub(r"\s+", " ", normalized_text).strip().upper()

        strong = [
            f"strong_lexical:{name}"
            for name, pattern in STRONG_PATTERNS
            if pattern.search(uppercase)
        ]
        if strong:
            evidence = strong
            rank = 0
        else:
            weak = []
            if any(pattern.search(normalized_text) for pattern in URL_PATTERNS):
                weak.append("weak_lexical:url")
            if HANDLE_PATTERN.search(normalized_text):
                weak.append("weak_lexical:handle")
            if any(pattern.search(normalized_text) for pattern in DATE_PATTERNS):
                weak.append("weak_lexical:date")
            if not weak or not self._is_edge_box(box, width, height):
                return None
            evidence = ["edge_geometry", *weak]
            rank = 1

        return {
            "box": [float(value) for value in box],
            "polygon": [[float(value) for value in point] for point in polygon],
            "detection_score": float(detection_score),
            "text": text,
            "recognition_score": float(recognition_score),
            "source": "generic_ocr",
            "evidence": evidence,
            "detection_tier": "generic_ocr",
            "_rank": rank,
        }

    def _is_edge_box(self, box, width, height):
        x_margin = width * self.edge_ratio
        y_margin = height * self.edge_ratio
        x1, y1, x2, y2 = (float(value) for value in box)
        return (
            x1 <= x_margin
            or y1 <= y_margin
            or x2 >= width - x_margin
            or y2 >= height - y_margin
        )

    @staticmethod
    def _area(box):
        return max(0.0, float(box[2]) - float(box[0])) * max(
            0.0, float(box[3]) - float(box[1])
        )

    def _report(
        self,
        *,
        overflow: bool = False,
        reasons: Sequence[str] = (),
        candidate_count: int = 0,
        accepted_count: int = 0,
        total_area_ratio: float = 0.0,
    ):
        return {
            "overflow": bool(overflow),
            "reasons": [str(reason) for reason in reasons],
            "candidate_count": int(candidate_count),
            "accepted_count": int(accepted_count),
            "total_area_ratio": float(total_area_ratio),
            "max_regions": int(self.max_regions),
            "max_total_area_ratio": float(self.max_total_area_ratio),
        }
