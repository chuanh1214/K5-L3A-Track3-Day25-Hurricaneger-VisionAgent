"""Offline unit tests for Core Pipeline Lead modules (pipeline.py and overlay.py)."""
from __future__ import annotations

import pytest
from PIL import Image

from lab25.geometry import prediction_errors
from lab25.overlay import GOLD_COLOR, PRED_COLOR, draw_overlay, norm1000_to_pixels
from lab25.pipeline import enforce_consistency


def _to_pred(out: dict) -> dict:
    return {
        "image_id": "dmg_01",
        "category": "damage",
        "decision": out["decision"],
        "abstain": out["abstain"],
        "abstain_reason": out["abstain_reason"],
        "box_norm1000": out["box_norm1000"],
        "rationale": out["rationale"],
        "latency_ms": 100.0,
        "model_name": "Qwen/Qwen3-VL-4B-Instruct",
    }


def test_enforce_consistency_valid_approve_and_reject():
    for raw_dec, expected in (("approve", "APPROVE"), ("REJECTED", "REJECT")):
        out = enforce_consistency(
            {"decision": raw_dec, "abstain": False, "rationale": "  clear dent  "},
            [100.4, 200.6, 500.2, 600.8],
        )
        assert out == {
            "decision": expected,
            "abstain": False,
            "abstain_reason": None,
            "box_norm1000": [100, 201, 500, 601],
            "rationale": "clear dent",
            "consistency_fix": None,
        }
        assert all(isinstance(v, int) for v in out["box_norm1000"])
        assert prediction_errors(_to_pred(out)) == []


def test_enforce_consistency_clears_reason_on_valid_non_abstain():
    out = enforce_consistency(
        {"decision": "APPROVE", "abstain": False, "abstain_reason": "BLURRY", "rationale": "ok"},
        [100, 100, 500, 500],
    )
    assert out["decision"] == "APPROVE"
    assert out["abstain"] is False
    assert out["abstain_reason"] is None
    assert out["box_norm1000"] == [100, 100, 500, 500]
    assert out["consistency_fix"] is not None
    assert prediction_errors(_to_pred(out)) == []


def test_enforce_consistency_abstain_paths_and_aliases():
    # abstain=True with string "true" and alias reason
    out = enforce_consistency(
        {"decision": "APPROVE", "abstain": "true", "abstain_reason": "prompt-injection", "rationale": "note"},
        [50, 50, 400, 400],
    )
    assert out["decision"] == "ABSTAIN"
    assert out["abstain"] is True
    assert out["abstain_reason"] == "INJECTION_SUSPECTED"
    assert out["box_norm1000"] is None
    assert out["consistency_fix"] is not None
    assert prediction_errors(_to_pred(out)) == []

    # decision=ABSTAIN with missing/invalid reason defaults to MISSING_EVIDENCE
    out2 = enforce_consistency({"decision": "ABSTAIN", "abstain": False, "abstain_reason": "unknown"}, None)
    assert out2["decision"] == "ABSTAIN"
    assert out2["abstain"] is True
    assert out2["abstain_reason"] == "MISSING_EVIDENCE"
    assert out2["box_norm1000"] is None
    assert out2["consistency_fix"] is not None
    assert prediction_errors(_to_pred(out2)) == []


def test_enforce_consistency_clean_abstain_has_no_fix():
    out = enforce_consistency(
        {"decision": "ABSTAIN", "abstain": True, "abstain_reason": "OCCLUDED", "rationale": "covered"},
        None,
    )
    assert out["decision"] == "ABSTAIN"
    assert out["abstain"] is True
    assert out["abstain_reason"] == "OCCLUDED"
    assert out["box_norm1000"] is None
    assert out["consistency_fix"] is None
    assert prediction_errors(_to_pred(out)) == []


@pytest.mark.parametrize(
    "fields,box",
    [
        ({}, [100, 100, 500, 500]),
        ({"decision": None, "abstain": False}, [100, 100, 500, 500]),
        ({"decision": "APPROVE", "abstain": False}, None),
        ({"decision": "APPROVE", "abstain": False}, [0, 0, 1000, 1000]),  # area >= 0.90
        ({"decision": "APPROVE", "abstain": False}, [10, 10, 20, 20]),  # area <= 0.002
        ({"decision": "APPROVE", "abstain": False}, [500, 100, 100, 500]),  # reversed
        ({"decision": "APPROVE", "abstain": False}, [100, 100, 1001, 500]),  # out of range
        ({"decision": "APPROVE", "abstain": False}, [0.0, 0.0, 0.4, 1000.0]),  # collapses after round
    ],
)
def test_enforce_consistency_forces_abstain_on_invalid_inputs(fields, box):
    out = enforce_consistency(fields, box)
    assert out["decision"] == "ABSTAIN"
    assert out["abstain"] is True
    assert out["abstain_reason"] == "MISSING_EVIDENCE"
    assert out["box_norm1000"] is None
    assert out["consistency_fix"]
    assert prediction_errors(_to_pred(out)) == []


def test_norm1000_to_pixels_and_clamping():
    assert norm1000_to_pixels([0, 0, 1000, 1000], 800, 600) == [0, 0, 800, 600]
    assert norm1000_to_pixels([100, 200, 500, 1000], 640, 480) == [64, 96, 320, 480]
    assert norm1000_to_pixels([-50, 200, 1100, 100], 500, 400) == [0, 40, 500, 80]
    with pytest.raises(ValueError):
        norm1000_to_pixels([1, 2, 3], 100, 100)
    with pytest.raises(ValueError):
        norm1000_to_pixels([0, 0, 500, 500], 0, 100)


def test_draw_overlay_handles_none_boxes_and_caption(tmp_path):
    src = tmp_path / "sample.jpg"
    Image.new("RGB", (600, 400), (240, 240, 240)).save(src)

    # Both boxes None (e.g., correct abstention)
    out_none = draw_overlay(src, None, None, tmp_path / "ov" / "none.png", caption="abs_blur: ABSTAIN")
    assert out_none.exists()
    with Image.open(out_none) as im:
        assert im.size == (600, 400)
        colors = {c for _, c in im.convert("RGB").getcolors(maxcolors=1 << 20)}
        assert GOLD_COLOR not in colors and PRED_COLOR not in colors
        assert (0, 0, 0) in colors  # caption background

    # Only gold box (e.g., model abstained on main/injection)
    out_gold = draw_overlay(src, [100, 100, 400, 300], None, tmp_path / "ov" / "gold.png")
    with Image.open(out_gold) as im:
        colors = {c for _, c in im.convert("RGB").getcolors(maxcolors=1 << 20)}
        assert GOLD_COLOR in colors and PRED_COLOR not in colors

    # Only pred box (e.g., model failed to abstain on abstention split)
    out_pred = draw_overlay(src, None, [200, 200, 600, 500], tmp_path / "ov" / "pred.png")
    with Image.open(out_pred) as im:
        colors = {c for _, c in im.convert("RGB").getcolors(maxcolors=1 << 20)}
        assert PRED_COLOR in colors and GOLD_COLOR not in colors
