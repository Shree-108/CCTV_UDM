"""Posture-independent shirt crop (crop_mode torso_band, inference.pose_torso_below_aspect) and evidence shared
between the screenshots of one video (backend/extraction/associate.py). Stand-in pose model and classifier."""
import numpy as np
import pytest

from backend.detection.person import Person
from backend.extraction import associate
from backend.uniform import classifier, garment
from tests.test_garment import FakePose, skeleton


class Backend:
    name, device = "trained", "cpu"

    def __init__(self, pu=0.02):
        self.pu, self.seen = pu, []

    def predict(self, crops):
        self.seen += [c.shape for c in crops]
        return [{"uniform": self.pu, "non_uniform": 1 - self.pu} for _ in crops]


def detector(pose, pu=0.02):
    det = classifier.UniformDetector.__new__(classifier.UniformDetector)
    det.backend, det._pose = Backend(pu), pose
    return det


def frame(seed=0, size=600):
    return np.random.default_rng(seed).integers(40, 255, (size, size, 3), dtype=np.uint8)


# ----------------------------------------------------------------- torso band from keypoints
def test_torso_band_matches_the_trained_band_geometry():
    """Standing box: shoulders ~19 %, hips ~50 % of the height -> the keypoint band ~= upper_body_box (12-55 %)."""
    person = np.zeros((1000, 300, 3), np.uint8)
    x1, y1, x2, y2 = garment.torso_band(person, skeleton(190, 500, x_l=90, x_r=210))
    assert abs(y1 - 128) <= 3 and abs(y2 - 553) <= 3


def test_torso_band_needs_the_torso_position():
    person = np.zeros((400, 300, 3), np.uint8)
    assert garment.torso_band(person, None) is None
    one_shoulder = skeleton(100, 0, hips=False)
    one_shoulder[garment.R_SH, 2] = 0.1                       # only one shoulder, no hips: not enough
    assert garment.torso_band(person, one_shoulder) is None
    assert garment.torso_band(person, skeleton(100, 0, hips=False)) is not None   # both shoulders, hips hidden


@pytest.mark.parametrize("box", [
    (100, 100, 400, 400),          # seated / leaning: h/w 1.0
    (100, 150, 420, 600),          # rear view over a counter, cut by the frame edge: h/w 1.4
    (100, 100, 300, 420),          # waist-up behind a counter: h/w 1.6 (the fixed band would hit the face)
])
def test_posture_alone_never_sends_a_person_to_review(monkeypatch, box):
    monkeypatch.setattr(classifier, "POSE_BELOW_ASPECT", 2.2)
    det = detector(FakePose(skeleton(60, 170, x_l=60, x_r=200)))
    p = Person(1, box, 0.9)
    det.classify(frame(), [p], 0.70, 0.60, 50, occluders=[p.box])
    assert (p.label, p.extra["crop_source"]) == ("non_uniform", "pose")
    assert p.extra["uniform_prob"] == pytest.approx(0.02)     # the model's own score is kept
    sx1, sy1, sx2, sy2 = p.extra["shirt_box"]
    crop_top = int(box[1] - 0.05 * (box[3] - box[1]))          # the person crop has a 5 % margin
    shoulders, torso = crop_top + 60, 170 - 60
    assert abs(sy1 - (shoulders - 0.2 * torso)) <= 2           # starts at the collar, not on the head
    assert abs(sy2 - min(box[3] + 0.05 * (box[3] - box[1]), shoulders + 1.17 * torso)) <= 2


def test_standing_full_body_keeps_the_trained_fixed_band(monkeypatch):
    monkeypatch.setattr(classifier, "POSE_BELOW_ASPECT", 2.2)
    det = detector(FakePose(skeleton(60, 170)))
    p = Person(1, (200, 50, 320, 450), 0.9)                    # h/w 3.3
    det.classify(frame(), [p], 0.70, 0.60, 50, occluders=[p.box])
    assert p.extra["crop_source"] == "band" and p.extra["shirt_box"] == classifier.upper_body_box(p.box)


def test_no_keypoints_falls_back_to_the_previous_behaviour(monkeypatch):
    monkeypatch.setattr(classifier, "POSE_BELOW_ASPECT", 2.2)
    det = detector(FakePose(None))
    squat = Person(1, (100, 100, 400, 400), 0.9)               # h/w 1.0: the shirt cannot be located
    upright = Person(2, (450, 100, 550, 300), 0.9)             # h/w 2.0: fixed band, as before
    det.classify(frame(), [squat, upright], 0.70, 0.60, 50, occluders=[squat.box, upright.box])
    assert (squat.label, squat.reason) == ("uncertain", "seated / leaning / cut off - shirt position unclear")
    assert upright.label == "non_uniform" and upright.extra["crop_source"] == "band"


def test_off_switch_restores_the_old_rule(monkeypatch):
    monkeypatch.setattr(classifier, "POSE_BELOW_ASPECT", 0.0)
    det = detector(FakePose(skeleton(60, 170)))
    p = Person(1, (100, 100, 400, 400), 0.9)
    det.classify(frame(), [p], 0.70, 0.60, 50, occluders=[p.box])
    assert p.label == "uncertain" and p.reason.startswith("seated")


def test_too_dark_is_review_but_a_dim_scene_is_normalised(monkeypatch):
    monkeypatch.setattr(classifier, "POSE_BELOW_ASPECT", 2.2)
    det = detector(FakePose(skeleton(60, 170, x_l=60, x_r=200)))
    black = np.full((600, 600, 3), 3, np.uint8)
    p = Person(1, (100, 100, 400, 400), 0.9)
    det.classify(black, [p], 0.70, 0.60, 50, occluders=[p.box])
    assert (p.label, p.reason) == ("uncertain", "too dark")
    dim = (frame() * 0.15).astype(np.uint8)                    # low light, texture still there
    q = Person(1, (100, 100, 400, 400), 0.9)
    det.classify(dim, [q], 0.70, 0.60, 50, occluders=[q.box])
    assert q.label == "non_uniform" and q.extra["light"].startswith("gamma")


def test_dark_clothing_in_a_bright_scene_is_not_altered():
    img = np.full((600, 600, 3), 200, np.uint8)
    img[150:450, 150:450] = 20                                 # a black jacket
    assert classifier.scene_luma(img, (150, 150, 450, 450)) > classifier.DARK_SCENE_LUMA


# ----------------------------------------------------------------- evidence across screenshots
def person(box, label, probs=None, reason=""):
    p = Person(1, box, 0.9, label=label, conf=0.0, reason=reason)
    p.extra["shirt_box"] = (box[0] + 10, box[1] + 30, box[2] - 10, box[3] - 30)
    if probs:
        p.extra["probs"], p.extra["uniform_prob"] = probs, probs["uniform"]
    return p


def shot(img, people, when):
    return {"people": people, "when": when, "desc": [associate.descriptor(img, p) for p in people]}


def jacket(seed=0):
    img = np.full((500, 700, 3), 180, np.uint8)
    img[100:450, 100:350] = (90, 40, 20)                        # dark navy jacket
    img[100:450, 100:350] += np.random.default_rng(seed).integers(0, 12, (350, 250, 3), dtype=np.uint8)
    return img


def test_inconclusive_screenshot_takes_the_same_persons_decision():
    a = person((100, 100, 350, 450), "non_uniform", {"uniform": 0.01, "non_uniform": 0.99})
    b = person((110, 105, 355, 450), "uncertain", {"uniform": 0.45, "non_uniform": 0.55}, "low confidence")
    frames = [shot(jacket(0), [a], "00:00:11.800"), shot(jacket(1), [b], "00:00:40.650")]
    assert associate.share_evidence(frames) == {1}
    assert b.label == "non_uniform" and b.extra["uniform_prob"] == 0.45          # own score, not borrowed
    assert "00:00:11.800" in b.reason and "low confidence" in b.reason
    assert a.label == "non_uniform" and a.reason == ""                          # confident decisions untouched


def test_no_sharing_when_this_screenshot_points_the_other_way_or_on_conflict():
    a = person((100, 100, 350, 450), "non_uniform", {"uniform": 0.01, "non_uniform": 0.99})
    b = person((100, 100, 350, 450), "uncertain", {"uniform": 0.60, "non_uniform": 0.40}, "low confidence")
    assert associate.share_evidence([shot(jacket(), [a], "t1"), shot(jacket(), [b], "t2")]) == set()
    assert b.label == "uncertain"
    u = person((100, 100, 350, 450), "uniform", {"uniform": 0.95, "non_uniform": 0.05})
    c = person((100, 100, 350, 450), "uncertain", {"uniform": 0.3, "non_uniform": 0.5}, "low confidence")
    frames = [shot(jacket(), [a], "t1"), shot(jacket(), [u], "t2"), shot(jacket(), [c], "t3")]
    assert associate.share_evidence(frames) == set() and c.label == "uncertain"


def test_different_clothing_or_place_is_not_the_same_person():
    a = person((100, 100, 350, 450), "non_uniform", {"uniform": 0.01, "non_uniform": 0.99})
    other = np.full((500, 700, 3), 180, np.uint8)
    other[100:450, 100:350] = (230, 230, 230)                   # white shirt in the same place
    b = person((100, 100, 350, 450), "uncertain", reason="too blurred")
    assert associate.share_evidence([shot(jacket(), [a], "t1"), shot(other, [b], "t2")]) == set()
    far = person((420, 100, 680, 450), "uncertain", reason="too blurred")        # same jacket, elsewhere
    img = jacket()
    img[100:450, 420:670] = img[100:450, 100:350]
    assert associate.share_evidence([shot(jacket(), [a], "t1"), shot(img, [far], "t2")]) == set()
