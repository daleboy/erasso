"""Unit tests for conservative OCR watermark arbitration."""

from erasso.text_detector import TextWatermarkDetector


def _proposal(text, box, detection_score=0.9, recognition_score=0.9):
    x1, y1, x2, y2 = box
    return {
        "box": [x1, y1, x2, y2],
        "polygon": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        "detection_score": detection_score,
        "text": text,
        "recognition_score": recognition_score,
    }


def test_accepts_strong_watermark_words_anywhere():
    detector = TextWatermarkDetector(device="cpu")

    accepted = detector.filter_watermarks(
        [_proposal("SAMPLE", [350, 400, 450, 450])], 1000, 1000
    )

    assert len(accepted) == 1
    assert accepted[0]["evidence"] == ["strong_lexical:sample"]
    assert accepted[0]["detection_tier"] == "generic_ocr"


def test_accepts_chinese_ai_generated_phrase():
    detector = TextWatermarkDetector(device="cpu")

    accepted = detector.filter_watermarks(
        [_proposal("AI生成", [40, 40, 200, 100])], 1000, 1000
    )

    assert len(accepted) == 1
    assert "strong_lexical:ai_generated_zh" in accepted[0]["evidence"]


def test_rejects_ordinary_scene_text():
    detector = TextWatermarkDetector(device="cpu")

    assert (
        detector.filter_watermarks(
            [_proposal("CENTRAL STATION", [300, 400, 600, 460])], 1000, 1000
        )
        == []
    )


def test_weak_attribution_requires_edge_placement():
    detector = TextWatermarkDetector(device="cpu")

    edge = detector.filter_watermarks(
        [_proposal("https://example.com/gallery", [4, 500, 240, 540])], 1000, 1000
    )
    center = detector.filter_watermarks(
        [_proposal("https://example.com/gallery", [300, 500, 540, 540])], 1000, 1000
    )

    assert len(edge) == 1
    assert "weak_lexical:url" in edge[0]["evidence"]
    assert center == []


def test_overflow_rejects_everything():
    detector = TextWatermarkDetector(device="cpu")
    proposals = [
        _proposal("SAMPLE", [10, 10, 60, 30]),
        _proposal("PREVIEW", [10, 40, 60, 60]),
        _proposal("PROOF", [10, 70, 60, 90]),
        _proposal("DRAFT", [10, 100, 60, 120]),
        _proposal("AI GENERATED", [10, 130, 60, 150]),
    ]

    assert detector.filter_watermarks(proposals, 1000, 1000) == []
    assert detector.last_report["overflow"] is True
    assert "max_regions" in detector.last_report["reasons"]
