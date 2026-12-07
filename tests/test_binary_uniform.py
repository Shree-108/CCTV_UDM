"""Binary uniform decision (2026-12-04): uniform evidence, decision head, persons counted once per video."""
from __future__ import annotations

import json

import numpy as np
import pytest

from backend.core.config import ROOT
from backend.detection.person import Person
from backend.extraction.dashboard import video_people
from backend.uniform import stripes
from backend.uniform.classifier import FusionHead, UniformDetector


def stripe_img(angle: float, period: int = 14, dark=(25, 25, 25), light=(235, 235, 235), size: int = 160) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    t = np.deg2rad(angle)
    on = (((xx * np.cos(t) + yy * np.sin(t)) % period) / period) < 0.5
    img = np.empty((size, size, 3), np.uint8)
    img[on], img[~on] = dark, light
    return img


def test_vertical_bw_stripes_are_along_the_body_axis():
    f = stripes.features(stripe_img(0))
    assert f["achromatic"] > 0.9 and f["along_axis"] > 0.9 and f["across_axis"] < 0.1 and f["stripe_power"] > 0.5


def test_horizontal_stripes_run_across_the_body():
    f = stripes.features(stripe_img(90))
    assert f["across_axis"] > 0.9 and f["along_axis"] < 0.1


def test_tilted_body_axis_makes_tilted_stripes_vertical():
    """Someone leaning over the counter: the stripes follow the body, not the image."""
    img = stripe_img(40)
    assert stripes.features(img, 0.0)["along_axis"] < 0.2
    assert stripes.features(img, 40.0)["along_axis"] > 0.9


def test_colour_and_checks_are_measured():
    assert stripes.features(stripe_img(0, dark=(40, 40, 200)))["achromatic"] < 0.3
    check = np.where(stripe_img(0)[..., :1] ^ stripe_img(90)[..., :1], 235, 25).astype(np.uint8).repeat(3, axis=2)
    assert stripes.features(check)["crossed"] > 0.5
    assert stripes.features(np.full((120, 80, 3), 230, np.uint8))["energy"] < 0.05


def test_axis_from_keypoints():
    kp = np.zeros((17, 3))
    kp[[5, 6, 11, 12], 2] = 1.0
    kp[5, :2], kp[6, :2], kp[11, :2], kp[12, :2] = (40, 20), (80, 20), (40, 100), (80, 100)
    assert abs(stripes.axis_from_keypoints(kp)) < 1e-6
    assert stripes.axis_from_keypoints(None) is None


HEAD = ROOT / "models" / "uniform" / "fusion_head.json"


@pytest.mark.skipif(not HEAD.exists(), reason="decision head not fitted on this machine")
def test_head_separates_uniform_from_look_alikes():
    head = FusionHead(HEAD)
    uniform = head.score(0.5, stripes.features(stripe_img(0)))
    for name, img in {"horizontal": stripe_img(90), "plain white": np.full((160, 160, 3), 225, np.uint8),
                      "plain black": np.full((160, 160, 3), 28, np.uint8),
                      "coloured stripes": stripe_img(0, dark=(40, 40, 200))}.items():
        assert head.score(0.5, stripes.features(img)) < head.threshold, name
    assert uniform >= head.threshold


class _Backend:
    name = "trained"
    device = "cpu"

    def __init__(self, pu):
        self.pu = pu

    def predict(self, crops):
        return [{"uniform": self.pu, "non_uniform": 1 - self.pu} for _ in crops]


class _Head:
    version, threshold = "test-head", 0.6

    def __init__(self, s):
        self.s = s

    def score(self, p_cnn, f):
        return self.s


@pytest.mark.parametrize("score,label", [(0.9, "uniform"), (0.61, "uniform"), (0.59, "non_uniform"), (0.3, "non_uniform")])
def test_head_decision_is_binary_for_visible_people(score, label):
    det = UniformDetector(None, "cpu", "disabled")
    det.backend, det.head = _Backend(0.65), _Head(score)        # 0.65 used to be "uncertain - low confidence"
    tile = np.tile(stripe_img(0, size=400), (1, 1, 1))
    p = Person(1, (100, 20, 220, 380), 0.9)
    det.classify(tile, [p], 0.7, 0.6, 50)
    assert p.label == label and p.extra["uniform_prob"] == score and p.extra["cnn_prob"] == 0.65


def test_invisible_upper_body_is_not_assessed_not_guessed():
    det = UniformDetector(None, "cpu", "disabled")
    det.backend, det.head = _Backend(0.9), _Head(0.9)
    p = Person(1, (100, 20, 120, 50), 0.9)                       # 30 px tall: too far to see the clothing
    det.classify(np.zeros((400, 400, 3), np.uint8), [p], 0.7, 0.6, 50)
    assert p.label == "uncertain" and "small" in p.reason


def _row(img, idx, typ, track="", conf=""):
    return {"image_id": img, "detection_index": idx, "detection_type": typ, "person_track": track, "confidence": conf}


def test_video_counts_each_person_once():
    rows = [_row("a", 1, "uniform_shirt", "T1", "0.9"), _row("a", 2, "not_uniform", "T2", "0.1"),
            _row("b", 1, "uniform_shirt", "T1", "0.8"), _row("b", 2, "not_uniform", "T2", "0.2"),
            _row("c", 1, "not_uniform", "T1", "0.4"), _row("c", 2, "uncertain", "T3")]
    assert video_people(rows, 0.6) == {"persons": 2, "uniform": 1, "non_uniform": 1, "not_assessed": 1, "counting": "unique"}


def test_video_runs_before_tracking_never_sum_screenshots():
    rows = [_row("a", 1, "uniform_shirt"), _row("b", 1, "uniform_shirt"), _row("b", 2, "not_uniform")]
    out = video_people(rows)
    assert out["persons"] == 2 and out["uniform"] == 1 and out["counting"] == "per_screenshot_max"


def test_head_file_documents_its_evaluation():
    if not HEAD.exists():
        pytest.skip("decision head not fitted on this machine")
    h = json.loads(HEAD.read_text(encoding="utf-8"))
    assert set(h["metrics"]) >= {"train", "val", "test"} and 0 < h["threshold"] < 1
