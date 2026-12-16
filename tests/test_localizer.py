"""Unit tests for evidence fusion in the localizer."""

from PIL import Image

from erasso.localizer import WatermarkLocalizer


class FakeDetector:
    def __init__(self, accepted=None):
        self.accepted = list(accepted or [])
        self.calls = 0
        self.last_report = {}

    def detect(self, image):
        self.calls += 1
        return list(self.accepted)

    def filter_watermarks(self, proposals, width, height):
        return list(self.accepted)


class FakeTextDetector:
    def __init__(self, accepted=None, overflow=False):
        self.accepted = list(accepted or [])
        self.calls = 0
        self.last_report = {
            "overflow": overflow,
            "reasons": ["max_regions"] if overflow else [],
        }

    def detect(self, image):
        self.calls += 1
        return list(self.accepted)

    def filter_watermarks(self, proposals, width, height):
        return [] if self.last_report["overflow"] else list(self.accepted)


def _spatial(confidence=0.275):
    return {
        "found": True,
        "x": 569,
        "y": 1131,
        "size": 96,
        "layout": "gemini_legacy_large",
        "alpha": "bg_96.png",
        "spatial_score": 0.322,
        "gradient_score": 0.227,
        "confidence": confidence,
    }


def test_keeps_corner_signature_in_another_corner(monkeypatch):
    detector = FakeDetector(
        accepted=[
            {
                "box": [5.0, 1245.0, 130.0, 1273.0],
                "label": "brand watermark",
                "score": 0.8,
                "detection_tier": "corner_signature",
            }
        ]
    )
    monkeypatch.setattr(
        "erasso.localizer.detect_gemini",
        lambda image: _spatial(confidence=0.21),
    )
    image = Image.new("RGB", (720, 1280), color=(32, 48, 64))

    regions, evidence = WatermarkLocalizer(
        detector_factory=lambda: detector,
        text_detector_factory=lambda: FakeTextDetector(),
    ).localize(image)

    assert evidence["arbitration"] == "spatial_different_corner"
    assert [region.source for region in regions] == [
        "spatial_template",
        "open_vocabulary",
    ]
    assert regions[1].details["detector_profile"] == "corner_signature"


def test_suppresses_same_corner_corner_signature(monkeypatch):
    detector = FakeDetector(
        accepted=[
            {
                "box": [420.0, 1245.0, 540.0, 1275.0],
                "label": "brand watermark",
                "score": 0.8,
                "detection_tier": "corner_signature",
            }
        ]
    )
    monkeypatch.setattr(
        "erasso.localizer.detect_gemini",
        lambda image: _spatial(confidence=0.21),
    )
    image = Image.new("RGB", (720, 1280), color=(32, 48, 64))

    regions, evidence = WatermarkLocalizer(
        detector_factory=lambda: detector,
        text_detector_factory=lambda: FakeTextDetector(),
    ).localize(image)

    assert evidence["arbitration"] == "spatial_closer_to_edges"
    assert len(regions) == 1
    assert regions[0].source == "spatial_template"


def test_stronger_edge_text_overrides_spatial_match(monkeypatch):
    detector = FakeDetector(
        accepted=[
            {
                "box": [588.0, 1245.0, 713.0, 1273.0],
                "label": "brand watermark",
                "score": 0.28,
            }
        ]
    )
    monkeypatch.setattr("erasso.localizer.detect_gemini", lambda image: _spatial())
    image = Image.new("RGB", (720, 1280), color=(32, 48, 64))

    regions, evidence = WatermarkLocalizer(
        detector_factory=lambda: detector,
        text_detector_factory=lambda: FakeTextDetector(),
    ).localize(image)

    assert evidence["arbitration"] == "semantic_override"
    assert regions[0].source == "open_vocabulary"
    assert regions[0].details["suppressed_spatial_score"] == 0.275


def test_strong_ocr_text_survives_known_platform_evidence(monkeypatch):
    detector = FakeDetector(
        accepted=[
            {
                "box": [5.0, 1245.0, 130.0, 1273.0],
                "label": "brand watermark",
                "score": 0.8,
                "detection_tier": "corner_signature",
            }
        ]
    )
    text_detector = FakeTextDetector(
        accepted=[
            {
                "box": [350.0, 400.0, 450.0, 450.0],
                "polygon": [[350, 400], [450, 400], [450, 450], [350, 450]],
                "detection_score": 0.9,
                "text": "SAMPLE",
                "recognition_score": 0.9,
                "evidence": ["strong_lexical:sample"],
                "detection_tier": "generic_ocr",
            }
        ]
    )
    monkeypatch.setattr(
        "erasso.localizer.detect_gemini",
        lambda image: _spatial(confidence=0.21),
    )
    image = Image.new("RGB", (720, 1280), color=(32, 48, 64))

    regions, evidence = WatermarkLocalizer(
        detector_factory=lambda: detector,
        text_detector_factory=lambda: text_detector,
    ).localize(image)

    assert "ocr_text" in [region.source for region in regions]
    assert "ocr_text" in evidence["experts"]


def test_ocr_fallback_when_semantic_detector_misses(monkeypatch):
    detector = FakeDetector(accepted=[])
    text_detector = FakeTextDetector(
        accepted=[
            {
                "box": [350.0, 400.0, 450.0, 620.0],
                "polygon": [[350, 400], [410, 400], [450, 620], [390, 620]],
                "detection_score": 0.88,
                "text": "PROOF",
                "recognition_score": 0.91,
                "evidence": ["strong_lexical:proof"],
                "detection_tier": "generic_ocr",
            }
        ]
    )
    monkeypatch.setattr(
        "erasso.localizer.detect_gemini",
        lambda image: {"found": False, "confidence": 0.0},
    )
    image = Image.new("RGB", (800, 1200), color=(32, 48, 64))

    regions, evidence = WatermarkLocalizer(
        detector_factory=lambda: detector,
        text_detector_factory=lambda: text_detector,
    ).localize(image)

    assert text_detector.calls == 1
    assert len(regions) == 1
    assert regions[0].source == "ocr_text"
    assert evidence["experts"] == ["open_vocabulary", "ocr_text"]
