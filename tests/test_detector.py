"""Unit tests for the OWLv2 acceptance filter (no model inference)."""

from erasso.detector import WatermarkDetector


def _filter(proposals, width=1000, height=1000):
    detector = WatermarkDetector.__new__(WatermarkDetector)
    detector.last_report = {}
    return detector.filter_watermarks(proposals, width, height)


def test_keeps_separate_corner_marks_despite_full_image_proposal():
    proposals = [
        {"box": [37, 34, 280, 135], "label": "brand watermark", "score": 0.337},
        {"box": [37, 34, 280, 135], "label": "logo watermark", "score": 0.33},
        {"box": [2898, 4435, 3463, 4619], "label": "brand watermark", "score": 0.361},
        {"box": [2898, 4435, 3463, 4619], "label": "copyright watermark", "score": 0.394},
        {"box": [23, 22, 3477, 4646], "label": "copyright watermark", "score": 0.112},
    ]

    accepted = _filter(proposals, 3520, 4672)

    assert [item["detection_tier"] for item in accepted] == [
        "corner_signature",
        "corner_signature",
    ]
    assert [item["box"] for item in accepted] == [
        [2898.0, 4435.0, 3463.0, 4619.0],
        [37.0, 34.0, 280.0, 135.0],
    ]


def test_invalid_full_image_proposal_does_not_merge_remote_box():
    proposals = [
        {"box": [850, 10, 950, 50], "label": "brand watermark", "score": 0.40},
        {"box": [300, 400, 500, 450], "label": "brand watermark", "score": 0.30},
        {"box": [0, 0, 1000, 1000], "label": "copyright watermark", "score": 0.21},
    ]

    accepted = _filter(proposals)

    assert [item["detection_tier"] for item in accepted] == [
        "corner_signature",
        "generic_anywhere",
    ]
    assert [item["box"] for item in accepted] == [
        [850.0, 10.0, 950.0, 50.0],
        [300.0, 400.0, 500.0, 450.0],
    ]


def test_rejects_untrusted_labels():
    proposals = [
        {"box": [650, 20, 790, 70], "label": "badge", "score": 0.9},
        {"box": [650, 1130, 790, 1180], "label": "icon", "score": 0.8},
    ]

    assert _filter(proposals, 800, 1200) == []


def test_corner_overflow_fails_closed():
    detector = WatermarkDetector.__new__(WatermarkDetector)
    detector.last_report = {}
    proposals = [
        {"box": [10, 10, 150, 40], "label": "brand watermark", "score": 0.5},
        {"box": [10, 50, 150, 80], "label": "brand watermark", "score": 0.5},
        {"box": [650, 10, 790, 40], "label": "brand watermark", "score": 0.5},
        {"box": [10, 1120, 150, 1150], "label": "brand watermark", "score": 0.5},
        {"box": [650, 1120, 790, 1150], "label": "brand watermark", "score": 0.5},
    ]

    assert detector.filter_watermarks(proposals, 800, 1200) == []
    assert detector.last_report["corner_regions_truncated"] is True
