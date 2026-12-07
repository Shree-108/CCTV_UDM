"""Run the EXISTING uniform model on extracted frames.

The project's trained model is two-stage (config/uniform_config.yaml):
  1. YOLO person detector (models/person/yolo11n.pt) finds people;
  2. YOLO-cls uniform classifier (models/uniform_best.pt) judges each person's upper-body
     (shirt) crop as uniform / non_uniform, or UNCERTAIN (too small, cut off, occluded,
     blurred, or below the thresholds).
A "target-shirt detection" here is a person whose shirt crop the classifier scores as uniform
with P(uniform) >= the configured threshold. Its bounding box is that shirt (torso) region
of the person box - it is derived from the person detection, not a separately trained shirt box.

detection_results.csv: one row per PERSON the detector found (detection_type uniform_shirt |
not_uniform | uncertain), all linked to the same image_id; one row with detection_count 0 when
nobody was found; one row with prediction PROCESSING_FAILED (prediction-specific fields blank)
when the image could not be read or inference failed. `detection_count` is the number of
target-shirt detections in the image, `person_count` the number of people found.

Outcome per image (`prediction`, the same on every row of the image)
  UNIFORM_DETECTED     >= 1 target-shirt detection passes the threshold
  NO_UNIFORM_DETECTED  none passes, and every person found could be judged (or nobody was found).
                       This does NOT establish that anyone is non-compliant.
  REVIEW_REQUIRED      none passes while at least one person could not be judged
                       (insufficient visual evidence)
  PROCESSING_FAILED    the image could not be read or inference raised an error - no prediction made

`processing_status` is separate from the outcome: ok | annotation_failed | failed.

Confidence is the classifier's softmax score for "uniform" on THIS screenshot - not a calibrated
probability that the person is compliant. Detections are counted per image; the number of shirts
is not a number of unique people.

The shirt crop: standing full-body boxes use the fixed band; seated / leaning / bending / waist-up
people get the same band located from body keypoints (backend/uniform/classifier.py), so posture
alone never makes a person uncertain. After all screenshots are classified, a person who was
inconclusive in one screenshot takes the confident decision of the SAME person (same place, same
clothing) in another screenshot of the video (backend/extraction/associate.py); person_reason
says which screenshot supplied it, and the confidence stays this screenshot's own model output.

Originals are never modified; annotated copies go to the run's own folder.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from backend.core.config import ROOT
from backend.core.storage import StorageBackend, get_storage
from backend.extraction import associate, frame_quality
from backend.extraction.plan import hhmmss
from backend.uniform.classifier import upper_body_box

UNIFORM_DETECTED, NO_UNIFORM_DETECTED, REVIEW_REQUIRED = "UNIFORM_DETECTED", "NO_UNIFORM_DETECTED", "REVIEW_REQUIRED"
PROCESSING_FAILED = "PROCESSING_FAILED"
OUTCOMES = (UNIFORM_DETECTED, NO_UNIFORM_DETECTED, REVIEW_REQUIRED, PROCESSING_FAILED)
RESULT_FIELDS = ["image_id", "extraction_job_id", "detection_run_id", "source_video", "store_id", "camera_id",
                 "video_timestamp_seconds", "video_timestamp_hhmmss", "original_image_path", "annotated_image_path",
                 "detection_count", "prediction", "confidence", "bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax",
                 "model_version", "confidence_threshold", "processing_status", "review_status",
                 # supporting fields (after the required ones)
                 "detection_index", "detection_type", "person_confidence", "person_count", "recording_timestamp",
                 "review_reason",
                 # why THIS person is uncertain (too small / far, upper body cut off, occluded by another person,
                 # too blurred, too dark, low resolution, shoulders not visible, low confidence); for a person
                 # decided from another screenshot of the same video: which one; "" for people judged here
                 "person_reason",
                 # the same person across the screenshots of this run (associate.groups: same place + same clothing),
                 # T1, T2 ...: the Result Dashboard counts each person once per video
                 "person_track"]
# processing_status (image level, separate from the outcome):
#   ok                 inference ran and the annotated copy was saved
#   annotation_failed  inference ran, but the annotated copy could not be saved
#   failed             the original could not be read, or inference raised an error (no prediction is made)
PROCESSING_STATUSES = ("ok", "annotation_failed", "failed")
DETECTION_TYPE = {"uniform": "uniform_shirt", "non_uniform": "not_uniform", "uncertain": "uncertain"}
_LEGACY_FAILED = ("read_failed", "inference_failed")          # written by runs before the schema change
GREEN, AMBER, GREY, RED = (153, 211, 52), (36, 191, 251), (170, 170, 170), (113, 113, 248)


def normalize(row: dict, run: dict, meta: dict | None = None) -> dict:
    """A detection_results.csv row in the current schema - also for files written by older runs.
    `meta` = extractor.row_meta(extraction) supplies store / camera when the file lacks them."""
    if "capture_timestamp" in row and "video_timestamp_hhmmss" not in row:
        hms = row.pop("capture_timestamp")
        h, m, s = hms.split(":")
        row["video_timestamp_hhmmss"] = hms
        row.setdefault("timestamp_seconds", str(round(int(h) * 3600 + int(m) * 60 + float(s), 3)))
    for old, new in (("timestamp_seconds", "video_timestamp_seconds"), ("timestamp_hhmmss", "video_timestamp_hhmmss")):
        if old in row and new not in row:
            row[new] = row.pop(old)
    if row.get("processing_status") in _LEGACY_FAILED:
        row["processing_status"] = "failed"
    if row.get("processing_status") == "failed":
        row["prediction"] = PROCESSING_FAILED
    if "detection_type" not in row:                               # older runs wrote target shirts only
        row["detection_type"] = "uniform_shirt" if row.get("confidence") else ""
    defaults = {"extraction_job_id": run["extraction_id"], "detection_run_id": run["id"],
                "confidence_threshold": run["threshold"], "store_id": (meta or {}).get("store_id", ""),
                "camera_id": (meta or {}).get("camera_id", ""), "detection_index": "", "person_confidence": "",
                "person_count": "", "recording_timestamp": "", "person_reason": "", "person_track": ""}
    for k, v in defaults.items():
        if row.get(k) in (None, ""):
            row[k] = v
    return row


def _abs(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else ROOT / q


def _shirt_box(p, w: int, h: int) -> tuple[int, int, int, int]:
    """The region the classifier saw: located from keypoints for seated / leaning / waist-up people, else the
    fixed band of the person box."""
    x1, y1, x2, y2 = p.extra.get("shirt_box") or upper_body_box(p.box)
    return max(0, int(x1)), max(0, int(y1)), min(w - 1, int(x2)), min(h - 1, int(y2))


PERSON_STATUS = {"uniform": "UNIFORM DETECTED", "non_uniform": "UNIFORM NOT DETECTED"}


def _label(img, text: str, x: int, y: int, color, scale: float) -> None:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    y0 = max(0, y - th - 8)
    cv2.rectangle(img, (x, y0), (x + tw + 8, y0 + th + 8), color, -1)
    cv2.putText(img, text, (x + 4, y0 + th + 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (15, 12, 10), max(1, int(scale * 1.5)), cv2.LINE_AA)


def annotate(img: np.ndarray, people: list, outcome: str, threshold: float, model_label: str) -> np.ndarray:
    """A COPY of the frame with each person's box and status; the original is not touched.
    Green = UNIFORM DETECTED, red = UNIFORM NOT DETECTED. A person whose upper body could not be assessed gets a thin
    grey box and no uniform status (never shown as compliant / non-compliant). Scores and thresholds are kept in
    detection_results.csv, not burned into the evidence image (`threshold` / `model_label` stay for callers)."""
    out = img.copy()
    h, w = out.shape[:2]
    scale = max(0.45, min(1.6, w / 1300))          # legible on 2592 px NVR frames shown as thumbnails
    thick = max(2, w // 450)
    # numbered like the CSV remark (detection_index order); OpenCV's Hershey fonts draw ASCII only
    for i, p in enumerate(sorted(people, key=_person_order), 1):
        x1, y1, x2, y2 = (int(v) for v in p.box)
        if p.label in PERSON_STATUS:
            color = GREEN if p.label == "uniform" else RED
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
            sx1, sy1, sx2, sy2 = _shirt_box(p, w, h)
            cv2.rectangle(out, (sx1, sy1), (sx2, sy2), color, 1)           # the clothing that was judged
            _label(out, f"Person {i} - {PERSON_STATUS[p.label]}", x1, y1, color, scale)
        else:
            cv2.rectangle(out, (x1, y1), (x2, y2), GREY, 1)
    n = {k: sum(p.label == k for p in people) for k in ("uniform", "non_uniform", "uncertain")}
    color = GREEN if n["uniform"] and not n["non_uniform"] else RED if n["non_uniform"] else GREY
    banner = f"{n['uniform']} UNIFORM DETECTED  |  {n['non_uniform']} UNIFORM NOT DETECTED"
    if not people:
        banner = "NO PERSON DETECTED"
    elif n["uncertain"]:
        banner += f"  |  {n['uncertain']} not assessed (upper body not visible)"
    cv2.rectangle(out, (0, 0), (w, int(28 * max(scale, 0.5) + 8)), (20, 20, 20), -1)
    cv2.putText(out, banner, (8, int(22 * max(scale, 0.5))), cv2.FONT_HERSHEY_SIMPLEX, max(scale, 0.45), color, 1, cv2.LINE_AA)
    return out


def classify_frame(img: np.ndarray, models, cfg: dict, threshold: float) -> list:
    """Existing pipeline pieces, whole frame: person detection -> shirt crop classification."""
    with models.image_lock:
        people = models.image_detector.detect(img, cfg["person_confidence"], cfg["inference_size"])
        models.uniform.classify(img, people, threshold, cfg["non_uniform_confidence"], cfg["min_person_height_px"],
                                occluders=[p.box for p in people])
    return people


def outcome_for(people: list) -> tuple[str, str]:
    dets = [p for p in people if p.label == "uniform"]
    if dets:
        return UNIFORM_DETECTED, ""
    unclear = [p for p in people if p.label == "uncertain"]
    if unclear:
        reasons = sorted({p.reason or "low confidence" for p in unclear})
        return REVIEW_REQUIRED, f"{len(unclear)} person(s) could not be judged: {'; '.join(reasons)}"
    return NO_UNIFORM_DETECTED, ""


def _person_order(p) -> tuple:
    """Target shirts first (highest score first), then the other people left to right."""
    return (p.label != "uniform", -p.conf if p.label == "uniform" else 0, p.box[0])


def run(frames: list[dict], out_dir: Path, models, cfg: dict, threshold: float, model_version: str,
        on_progress: Callable[[dict], None] | None = None, should_stop: Callable[[], bool] = lambda: False,
        run_id: str = "", storage: StorageBackend | None = None) -> dict:
    """`frames` = image manifest rows of an extraction (current schema). Writes detection_results.csv
    row by row."""
    storage = storage or get_storage()
    uniform = getattr(models, "uniform", None)
    if uniform is not None and hasattr(uniform, "decision_threshold"):
        threshold = uniform.decision_threshold(threshold)       # the decision head's threshold when it is active
    ann_dir = out_dir / "annotated"
    ann_dir.mkdir(parents=True, exist_ok=False)                  # a run folder is never reused
    model_label = model_version.split(" · ")[0]
    stats = {"processed": 0, "succeeded": 0, "failed": 0, "uniform_images": 0, "no_uniform_images": 0,
             "review_images": 0, "detections": 0, "people": 0, "stopped": False}
    outcome_key = {UNIFORM_DETECTED: "uniform_images", NO_UNIFORM_DETECTED: "no_uniform_images",
                   REVIEW_REQUIRED: "review_images"}
    all_rows: list[list[dict]] = []                              # per processed frame, in file order
    analysed: list[dict] = []                                    # frames with people, for evidence sharing

    def judged_rows(fr: dict, base: dict, img: np.ndarray, people: list) -> tuple[str, list[dict]]:
        outcome, reason = outcome_for(people)
        ann_path = ann_dir / f"{Path(fr['image_filename']).stem}_annotated.jpg"
        try:
            ok = cv2.imwrite(str(ann_path), annotate(img, people, outcome, threshold, model_label),
                             [cv2.IMWRITE_JPEG_QUALITY, 90])
        except cv2.error:
            ok = False
        common = base | {"annotated_image_path": storage.put(ann_path, "annotated") if ok else "",
                         "detection_count": sum(p.label == "uniform" for p in people), "prediction": outcome,
                         "person_count": len(people), "processing_status": "ok" if ok else "annotation_failed",
                         "review_reason": reason if ok else "; ".join(
                             x for x in (reason, "annotated copy could not be saved") if x)}
        if not people:
            return outcome, [common]
        h, wdt = img.shape[:2]
        rows = []
        for i, p in enumerate(sorted(people, key=_person_order), 1):
            x1, y1, x2, y2 = _shirt_box(p, wdt, h)
            pu = p.extra.get("uniform_prob")
            dc = getattr(p, "det_conf", None)
            rows.append(common | {
                "detection_index": i, "detection_type": DETECTION_TYPE.get(p.label, p.label),
                "person_track": p.extra.get("track", ""),
                # uncertain: why it could not be judged; judged from another screenshot: where the evidence came from
                "person_reason": (p.reason or "low confidence") if p.label == "uncertain" else
                (p.reason if p.extra.get("evidence_from") else ""),
                "confidence": round(pu, 4) if pu is not None else "",
                "person_confidence": round(dc, 4) if dc is not None else "",
                "bbox_xmin": x1, "bbox_ymin": y1, "bbox_xmax": x2, "bbox_ymax": y2})
        for p, r in zip(sorted(people, key=_person_order), rows):
            p.extra["_row"] = r
        return outcome, rows

    with open(out_dir / "detection_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        w.writeheader(); f.flush()
        for fr in frames:
            if should_stop():
                stats["stopped"] = True
                break
            base = {"image_id": fr["image_id"], "extraction_job_id": fr["extraction_job_id"], "detection_run_id": run_id,
                    "source_video": fr["source_video"], "store_id": fr.get("store_id", ""),
                    "camera_id": fr.get("camera_id", ""), "video_timestamp_seconds": fr["video_timestamp_seconds"],
                    "video_timestamp_hhmmss": fr["video_timestamp_hhmmss"] or hhmmss(float(fr["video_timestamp_seconds"])),
                    "original_image_path": fr["original_image_path"], "annotated_image_path": "",
                    "detection_count": "", "prediction": PROCESSING_FAILED, "confidence": "", "bbox_xmin": "",
                    "bbox_ymin": "", "bbox_xmax": "", "bbox_ymax": "", "model_version": model_version,
                    "confidence_threshold": threshold, "processing_status": "failed", "review_status": "unreviewed",
                    "detection_index": "", "detection_type": "", "person_confidence": "", "person_count": "",
                    "recording_timestamp": fr.get("recording_timestamp", ""), "review_reason": "", "person_reason": ""}
            img = cv2.imread(str(_abs(fr["original_image_path"])))
            unreadable = frame_quality.problem(img) if img is not None else None
            if img is None:
                rows = [base | {"review_reason": "original image could not be read"}]
                stats["failed"] += 1
            elif unreadable:                     # e.g. a grey frame saved by an extraction made before the check
                rows = [base | {"review_reason": f"frame unreadable: {unreadable}"}]
                stats["failed"] += 1
            else:
                try:
                    people = classify_frame(img, models, cfg, threshold)
                except Exception as e:  # noqa: BLE001 - one bad image must not stop the run
                    rows = [base | {"review_reason": f"inference error: {e}"}]
                    stats["failed"] += 1
                else:
                    stats["succeeded"] += 1
                    outcome, rows = judged_rows(fr, base, img, people)
                    stats[outcome_key[outcome]] += 1
                    stats["detections"] += sum(p.label == "uniform" for p in people)
                    stats["people"] += len(people)
                    if people:
                        analysed.append({"row_index": len(all_rows), "fr": fr, "base": base, "outcome": outcome,
                                         "people": people, "when": base["video_timestamp_hhmmss"],
                                         "desc": [associate.descriptor(img, p) for p in people]})
            w.writerows(rows); f.flush()
            all_rows.append(rows)
            stats["processed"] += 1
            if on_progress:
                on_progress(stats)

    # one track id per person of this video (each person counted once in the Result Dashboard)
    member = {x: gi for gi, g in enumerate(associate.groups(analysed) if len(analysed) > 1 else []) for x in g}
    n_tracks, by_group = 0, {}
    for fi, a in enumerate(analysed):
        for pi, p in enumerate(a["people"]):
            g = member.get((fi, pi))
            if g is None or g not in by_group:
                n_tracks += 1
                if g is not None:
                    by_group[g] = n_tracks
            p.extra["track"] = f"T{by_group[g] if g is not None else n_tracks}"
            if "_row" in p.extra:
                p.extra["_row"]["person_track"] = p.extra["track"]
    # the same person in other screenshots of this video: resolve screenshots that were inconclusive on their own
    changed = associate.share_evidence(analysed) if len(analysed) > 1 else set()
    for k in sorted(changed):
        a = analysed[k]
        img = cv2.imread(str(_abs(a["fr"]["original_image_path"])))
        if img is None:
            continue
        outcome, rows = judged_rows(a["fr"], a["base"], img, a["people"])
        stats[outcome_key[a["outcome"]]] -= 1
        stats[outcome_key[outcome]] += 1
        stats["detections"] += sum(r["detection_type"] == "uniform_shirt" for r in rows) - sum(
            r["detection_type"] == "uniform_shirt" for r in all_rows[a["row_index"]])
        all_rows[a["row_index"]] = rows
    if changed or analysed:              # nothing has read the file yet: the runner reports after run() returns
        tmp = out_dir / "detection_results.csv.tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
            w.writeheader()
            for rows in all_rows:
                w.writerows(rows)
        tmp.replace(out_dir / "detection_results.csv")
    for a in analysed:
        for p in a["people"]:
            p.extra.pop("_row", None)
    return stats
