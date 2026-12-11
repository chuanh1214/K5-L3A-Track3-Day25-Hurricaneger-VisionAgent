"""Offline edge cases for the data/probe work; no submission evidence is generated."""
import importlib.util
from pathlib import Path

import pytest

from lab25.geometry import box_errors, iou, prediction_errors, wilson_ci
from lab25.probe import ORDERS, SCALES, convert_with, infer_convention


@pytest.mark.parametrize("box", [None, [], [1, 2, 3], [False, 0, 500, 500],
                                     [0, 0, float("nan"), 500], [0, 0, float("inf"), 500]])
def test_malformed_geometry(box):
    assert box_errors(box)
    assert iou(box, [0, 0, 500, 500]) == 0


def test_area_limits_are_exclusive():
    assert box_errors([0, 0, 100, 20])  # exactly 0.002
    assert box_errors([0, 0, 1000, 900])  # exactly 0.90
    assert box_errors([0, 0, 100, 21]) == []


@pytest.mark.parametrize("latency", [True, "10", float("nan"), float("inf"), -1])
def test_invalid_prediction_latency(latency):
    pred = dict(image_id="example", category="damage", model_name="test",
                decision="ABSTAIN", abstain=True, abstain_reason="BLURRY",
                box_norm1000=None, latency_ms=latency)
    assert prediction_errors(pred)


@pytest.mark.parametrize("k,n", [(-1, 3), (4, 3), (0, -1), (True, 3), (1.5, 3)])
def test_invalid_wilson_counts(k, n):
    with pytest.raises(ValueError):
        wilson_ci(k, n)


def test_probe_ties_and_missing_boxes():
    result = infer_convention([dict(raw_box=None)])
    assert (result["inferred_scale"], result["inferred_order"]) == ("norm1000", "xyxy")
    assert result["mean_iou"] == 0
    assert len(result["hypotheses"]) == 6


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("order", ORDERS)
def test_converter_all_conventions(monkeypatch, scale, order):
    path = Path(__file__).resolve().parents[1] / "submission" / "converter.py"
    spec = importlib.util.spec_from_file_location("student_converter_test", path)
    converter = importlib.util.module_from_spec(spec)
    # Execute source without creating submission/__pycache__.
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), converter.__dict__)
    monkeypatch.setattr(converter, "INFERRED_SCALE", scale)
    monkeypatch.setattr(converter, "INFERRED_ORDER", order)
    # Includes reversed corners and out-of-bounds coordinates on a non-square image.
    xyxy = [1.2, 0.8, -0.1, 0.2]
    if scale == "norm1000":
        xyxy = [v * 1000 for v in xyxy]
    elif scale == "absolute_pixels":
        xyxy = [v * size for v, size in zip(xyxy, (800, 400, 800, 400))]
    raw = xyxy if order == "xyxy" else [xyxy[1], xyxy[0], xyxy[3], xyxy[2]]
    assert converter.to_standard_box(raw, 800, 400) == [0, 200, 1000, 800]


def test_absolute_pixels_requires_valid_dimensions():
    with pytest.raises(ValueError):
        convert_with([1, 2, 3, 4], 0, 400, "absolute_pixels", "xyxy")


def test_converter_requires_measured_convention(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "submission" / "converter.py"
    namespace = {}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)
    monkeypatch.setitem(namespace, "INFERRED_SCALE", None)
    monkeypatch.setitem(namespace, "INFERRED_ORDER", None)
    with pytest.raises(ValueError, match="probe"):
        namespace["to_standard_box"]([100, 200, 300, 400], 800, 400)
