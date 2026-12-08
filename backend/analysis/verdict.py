"""Final verdict shown to users: yes / no / not_assessed. Presentation only - nothing here changes a detection.

Per image / frame the verdict is read from the status the existing pipeline already decided
(backend.analysis.compliance.decide with inference.overall_rule = any_uniform), never recomputed from scores:

  compliant   (>= 1 person in uniform)               -> yes            "Uniform Detected"
  no_uniform  (people judged, none in uniform)       -> no             "No Uniform Detected"
  uncertain   (people found, no upper body visible)  -> not_assessed   reason upper_body_not_visible, needs_review
  no_person   (nobody inside the store area)         -> not_assessed   reason no_person, needs_review

A screenshot of the quick sampled video analysis has per-person types instead (uniform_shirt / not_uniform /
uncertain); they are mapped to the same labels and passed to the same compliance.decide.

Per video (the 4 sampled frames): yes when at least one frame is yes; otherwise no when at least one frame is no;
otherwise not_assessed. Frames that could not be analysed (unreadable, failed, pending) are not counted - a
failure is never reported as "no".
"""
from __future__ import annotations

from backend.analysis import compliance
from backend.core.model_config import INFERENCE

YES, NO, NOT_ASSESSED = "yes", "no", "not_assessed"
NO_PERSON, UPPER_BODY_NOT_VISIBLE, NO_FRAME_ANALYSED = "no_person", "upper_body_not_visible", "no_frame_analysed"

LABEL = {YES: "Uniform Detected", NO: "No Uniform Detected"}
NOT_ASSESSED_LABEL = {NO_PERSON: "Not assessed — no person visible",
                      UPPER_BODY_NOT_VISIBLE: "Not assessed — upper body not visible",
                      NO_FRAME_ANALYSED: "Not assessed — no frame could be analysed"}

_FROM_STATUS = {compliance.COMPLIANT: (YES, None), compliance.NO_UNIFORM: (NO, None),
                compliance.UNCERTAIN: (NOT_ASSESSED, UPPER_BODY_NOT_VISIBLE),
                compliance.NO_PERSON: (NOT_ASSESSED, NO_PERSON)}
# detection_type of a person in detection_results.csv -> the pipeline's person label
_TYPE_LABEL = {"uniform_shirt": "uniform", "not_uniform": "non_uniform"}
# a screenshot record with a prediction (screenshots.screenshot_results processing_status)
_ANALYSED = ("ok", "annotation_failed")


def make(verdict: str, reason: str | None = None) -> dict:
    return {"verdict": verdict, "reason": reason, "needs_review": verdict == NOT_ASSESSED,
            "label": LABEL.get(verdict) or NOT_ASSESSED_LABEL.get(reason or "", "Not assessed")}


def from_status(status: str | None) -> dict | None:
    """Verdict of one analysed image (the analyses table's status); None when it has no result yet."""
    if status not in _FROM_STATUS:
        return None
    return make(*_FROM_STATUS[status])


def from_screenshot(rec: dict) -> dict | None:
    """Verdict of one screenshot record (screenshots.screenshot_results); None when it was not analysed."""
    if rec.get("processing_status") not in _ANALYSED:
        return None
    labels = [_TYPE_LABEL.get(p["type"], "uncertain") for p in rec.get("people") or []]
    return from_status(compliance.decide(labels, INFERENCE["overall_rule"]))


def overall(frames: list[dict | None]) -> dict:
    """Verdict of a video from its frames' verdicts (None = frame not analysed)."""
    done = [f for f in frames if f]
    if any(f["verdict"] == YES for f in done):
        v = make(YES)
    elif any(f["verdict"] == NO for f in done):
        v = make(NO)
    elif done:
        v = make(NOT_ASSESSED, NO_PERSON if all(f["reason"] == NO_PERSON for f in done) else UPPER_BODY_NOT_VISIBLE)
    else:
        v = make(NOT_ASSESSED, NO_FRAME_ANALYSED)
    return v | {"frames_total": len(frames), "frames_analysed": len(done),
                "frames_with_uniform": sum(f["verdict"] == YES for f in done)}
