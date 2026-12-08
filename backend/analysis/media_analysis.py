"""POST /api/analyze/media: one image or one short video -> uniform verdict (standalone API, added 2026-12-08).

Nothing here detects, classifies or draws. Every picture goes through the SAME image analysis as the image upload
of the dashboard (POST /api/analyses): runner.start_analysis -> pipeline.analyze_image (person detector, store ROI,
upper-body crop, uniform classifier, annotated image with boxes, labels and confidence). Each analysed picture is
therefore also an ordinary image analysis (GET /api/analyses/{id}, Results), with source "analyze_media".

  image  analysed once.
  video  4 equal segments; one random frame per segment (seeded). A frame that is blurry, too dark or unreadable is
         replaced by up to 5 other random frames of the same segment; when none of them is good, the sharpest
         readable one is used and its problem is reported (frame_quality). Frames are decoded IN ORDER, never by
         seeking (NVR exports return grey / wrong frames when seeking - extractor.SequentialReader).
         Limits (this endpoint only): ANALYZE_MEDIA_MAX_VIDEO_MB (100) and ANALYZE_MEDIA_MAX_VIDEO_SEC (120).

Verdicts: backend.analysis.verdict (yes / no / not_assessed, from the status the pipeline decided).

Outputs, besides the JSON (kept in storage/media_analyses/<id>/result.json, GET /api/analyze/media/{id}):
  * storage/exports/media_analysis_results.csv - append-only, one row per image / frame plus one per video, with
    verdict (yes / no / not_assessed), reason and needs_review.
  * S3, when a configured Card ID is given (location: s3_location below, set by ANALYZE_MEDIA_S3_BUCKET /
    ANALYZE_MEDIA_S3_PREFIX):
        s3://ai-training-bot/detection/<cart>/<MM-YYYY>/<DD-MM-YYYY>/uniform-detection/
            csv/card<N>_YYYY_MM_DD.csv          the day's CSV; rows appended (same columns and same append-only,
                                                verified writes as the video analyses - s3.append_csv)
            img/card<N>_YYYY_MM_DD_pic<K>.jpg   the annotated image of row pic<K> (s3_output.upload_images, never replaced) The cart is never guessed: without a
    Card ID nothing is uploaded and the response says so; POST /api/analyze/media/{id}/s3/retry uploads later.
    The day is the given captured_date (DD-MM-YYYY), else today in Asia/Kolkata.
"""
from __future__ import annotations

import csv
import json
import logging
import os
import random
import threading
import uuid
from pathlib import Path
from typing import Callable

import cv2

from backend.analysis import verdict as V
from backend.analysis.media import probe
from backend.analysis.runner import AnalysisFailed, full_frame_area, start_analysis
from backend.core import s3
from backend.core.config import ANALYSES, MAX_IMAGE_MB, STORAGE, UPLOADS
from backend.core.storage import rel
from backend.database.db import now_iso
from backend.extraction import cart_report, frame_quality
from backend.extraction.extractor import FRAME_UNREADABLE, SequentialReader
from backend.extraction.plan import clock_time, hhmmss
from backend.extraction.s3_output import appended_first_row, describe_error, highest_image_pic, upload_images

log = logging.getLogger(__name__)

SEGMENTS, RETRIES = 4, 5
OUT = STORAGE / "media_analyses"
VERDICT_CSV = STORAGE / "exports" / "media_analysis_results.csv"
VERDICT_FIELDS = ["media_analysis_id", "created_at", "media_type", "file_name", "level", "frame_no", "frame_at_sec",
                  "analysis_id", "verdict", "reason", "needs_review", "persons", "uniform", "non_uniform",
                  "not_assessed", "uniform_probability", "annotated_image"]
_csv_lock, _s3_lock = threading.Lock(), threading.Lock()


class Rejected(ValueError):
    """The upload is refused; `status` is the HTTP status, the message is shown as is."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _env(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


def limits() -> dict:
    """Read on every request, so a changed environment applies after a restart without code changes."""
    return {"max_video_mb": _env("ANALYZE_MEDIA_MAX_VIDEO_MB", 100), "max_video_sec": _env("ANALYZE_MEDIA_MAX_VIDEO_SEC", 120),
            "max_image_mb": _env("ANALYZE_MEDIA_MAX_IMAGE_MB", MAX_IMAGE_MB),
            "min_brightness": _env("ANALYZE_MEDIA_MIN_BRIGHTNESS", 25), "min_sharpness": _env("ANALYZE_MEDIA_MIN_SHARPNESS", 100)}


# ---------------------------------------------------------------------- frame choice (videos)
def _gray(frame):
    h, w = frame.shape[:2]
    return cv2.cvtColor(cv2.resize(frame, (640, max(16, round(h * 640 / w))), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def sharpness(frame) -> float:
    """Variance of the Laplacian of a 640-px-wide copy (real CCTV frames measured 4,800-9,200; motion blur is far lower)."""
    return float(cv2.Laplacian(_gray(frame), cv2.CV_64F).var())


def frame_issue(frame, lim: dict) -> str | None:
    """unreadable (corrupted / blank, frame_quality) / too_dark / blurry, or None for a usable frame."""
    if frame_quality.problem(frame):
        return "unreadable"
    g = _gray(frame)
    if g.mean() < lim["min_brightness"]:
        return "too_dark"
    if cv2.Laplacian(g, cv2.CV_64F).var() < lim["min_sharpness"]:
        return "blurry"
    return None


def plan(duration: float, fps: float, rng: random.Random) -> list[dict]:
    """4 segments of equal LENGTH IN TIME ([start, end) seconds); per segment 1 random time + up to 5 random
    alternatives. Time, not frame count: NVR exports have recording gaps (e.g. 41.6 s of frames over 64 s)."""
    out, step = [], duration / SEGMENTS
    for k in range(SEGMENTS):
        a, b = k * step, (k + 1) * step
        hi = max(a, b - 1.0 / fps)                      # a time some frame of the segment can still reach
        out.append({"segment": k + 1, "start": a, "end": b,
                    "candidates": [rng.uniform(a, hi) for _ in range(1 + RETRIES)]})
    return out


def pick_frames(path: str, meta: dict, rng: random.Random, lim: dict) -> list[dict]:
    fps = float(meta.get("fps") or 25.0)
    duration = float(meta.get("duration_sec") or 0)
    if duration <= 0:
        raise Rejected(422, "No frames could be read from this video.")
    segments = plan(duration, fps, rng)
    # every candidate time takes the first frame decoded at or after it - one pass, in order, never seeking
    wanted = sorted((t, k, c) for k, s in enumerate(segments) for c, t in enumerate(s["candidates"]))
    got: dict[tuple, tuple] = {}                        # (segment, candidate) -> (frame number, image, seconds)
    cap = cv2.VideoCapture(path)
    try:
        reader, j, last = SequentialReader(cap, fps), 0, None
        while j < len(wanted):
            t = reader._grab()                          # decode the next frame; its time from frame 0 (no image yet)
            if t is None:
                break                                   # the video ends before the remaining times
            n = reader.next - 1
            while j < len(wanted) and wanted[j][0] <= t:
                if last is None or last[0] != n:
                    ok, img = cap.retrieve()
                    last = (n, img if ok else None, t)
                got[wanted[j][1:]] = last
                j += 1
    finally:
        cap.release()
    picks = []
    for k, s in enumerate(segments):
        rejected, chosen = [], None
        for c in range(len(s["candidates"])):
            g = got.get((k, c))
            if g is None or g[1] is None:
                rejected.append({"frame_number": g[0] if g else None, "frame_at_sec": round(g[2], 3) if g else None,
                                 "issue": "not_decodable"})
                continue
            issue = frame_issue(g[1], lim) if g[2] < s["end"] else "outside_segment"
            if issue is None:
                chosen = (g, None)
                break
            rejected.append({"frame_number": g[0], "frame_at_sec": round(g[2], 3), "issue": issue})
        if chosen is None:                              # no good frame: the sharpest readable one, flagged
            readable = [got[(k, c)] for c in range(len(s["candidates"])) if (k, c) in got and got[(k, c)][1] is not None
                        and got[(k, c)][2] < s["end"] and frame_quality.problem(got[(k, c)][1]) is None]
            if readable:
                best = max(readable, key=lambda g: sharpness(g[1]))
                chosen = (best, next(r["issue"] for r in rejected if r["frame_number"] == best[0]))
                drop = next(i for i, r in enumerate(rejected) if r["frame_number"] == best[0])
                rejected = rejected[:drop] + rejected[drop + 1:]
        seg = {"segment": s["segment"], "segment_start_sec": round(s["start"], 3), "segment_end_sec": round(s["end"], 3),
               "retries": len(rejected), "rejected_frames": rejected}
        if chosen is None:
            seg |= {"frame_number": None, "frame_at_sec": None, "image": None, "frame_quality": "unreadable"}
        else:
            (n, img, t), issue = chosen
            seg |= {"frame_number": n, "frame_at_sec": round(t, 3), "image": img, "frame_quality": issue or "ok"}
        picks.append(seg)
    return picks


# ---------------------------------------------------------------------- the existing image analysis
def area_for(settings, meta: dict) -> dict:
    """The camera area the dashboard's image upload uses (frontend runImage): the saved camera / ROI preset when it
    fits this picture's layout, otherwise the whole picture."""
    p = settings.roi_preset
    return p if p and p.get("layout") in (meta.get("suggested_layout"), "custom") else full_frame_area()


def analyse_picture(state, meta: dict, extra: dict) -> str:
    """Store the media record and run the existing image analysis on it; returns the analysis id
    (AnalysisFailed: the failed analysis is kept, as for POST /api/analyses)."""
    state.db.add_media(meta)
    return start_analysis(state.db, state.settings, state.models, state.jobs, meta, area_for(state.settings, meta), extra)


def save_frame(img, name: str) -> dict:
    path = UPLOADS / f"{uuid.uuid4().hex[:16]}.png"
    UPLOADS.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)
    return probe(path, name, "image", path.stat().st_size)


def _p_uniform(person: dict, binary: bool) -> float | None:
    """The classifier's P(uniform) of a person from the stored label confidence (never invented): uniform -> the
    confidence; non_uniform -> 1 - confidence when the binary decision head is in use (its confidence is
    1 - P(uniform)); otherwise unknown."""
    if person["label"] == "uniform":
        return person["confidence"]
    if person["label"] == "non_uniform" and binary:
        return round(1.0 - person["confidence"], 4)
    return None


def _item(detail: dict | None, binary: bool, **frame) -> dict:
    """One analysed picture: the same fields as GET /api/analyses/{id} plus the frame position and the verdict."""
    if detail is None:
        return frame | {"verdict": None, "annotated_image_url": None}
    persons = detail.get("persons") or []
    for p in persons:
        p["uniform_probability"] = _p_uniform(p, binary)
    files = detail.get("files") or {}
    return detail | frame | {"verdict": V.from_status(detail.get("status")) if detail.get("state") == "done" else None,
                             "annotated_image_url": files.get("annotated")}


# ---------------------------------------------------------------------- run (once per file + card + day)
_key_locks: dict[str, threading.Lock] = {}
_key_guard = threading.Lock()


def dedup_key(sha256: str, card_id: int | None, day) -> str:
    return f"{sha256}_{card_id if card_id is not None else 'none'}_{day:%d-%m-%Y}"


def _index(key: str) -> Path:
    return OUT / "_index" / f"{key}.txt"


def earlier(key: str) -> dict | None:
    """The stored result of an earlier request with the same file content, Card ID and day, if any."""
    p = _index(key)
    return load(p.read_text(encoding="utf-8").strip()) if p.is_file() else None


def run(state, path: Path, filename: str, kind: str, size: int, sha256: str, detail: Callable[[str], dict], *,
        card_id: int | None = None, captured_date: str | None = None, seed: int | None = None) -> dict:
    """Analyse once per (file content, Card ID, day). A repeated request (e.g. a cron job retrying after a timeout)
    is not analysed again and adds no rows: it gets the earlier result, after finishing that result's S3 upload when
    it had failed or was cut short. Requests for the same key wait for each other."""
    day = s3.parse_day(captured_date) if captured_date else s3.today()   # ValueError: shown by the route
    key = dedup_key(sha256, card_id, day)
    with _key_guard:
        lock = _key_locks.setdefault(key, threading.Lock())
    with lock:
        doc = earlier(key)
        if doc is None:
            return _run(state, path, filename, kind, size, sha256, detail, key, day,
                        card_id=card_id, captured_date=captured_date, seed=seed)
        path.unlink(missing_ok=True)                    # the repeated upload is not kept
        out = upload(state, doc)
        out["duplicate"] = True
        out["message"] = f"Already processed as {doc['id']} (same file, Card ID and day); no new rows. " + out["message"]
        return out


def _run(state, path: Path, filename: str, kind: str, size: int, sha256: str, detail: Callable[[str], dict],
         key: str, day, *, card_id: int | None, captured_date: str | None, seed: int | None) -> dict:
    lim = limits()
    try:
        meta = probe(path, filename, kind, size)
    except ValueError as e:
        path.unlink(missing_ok=True)
        raise Rejected(422, str(e))
    if kind == "video":
        dur = meta.get("duration_sec")
        if not dur:
            path.unlink(missing_ok=True)
            raise Rejected(422, "The length of this video could not be read.")
        if dur > lim["max_video_sec"]:
            path.unlink(missing_ok=True)
            raise Rejected(413, f"This video is {dur:.0f} seconds long. The limit is {lim['max_video_sec']:.0f} seconds "
                                f"({lim['max_video_sec'] / 60:g} minutes).")
    meta["sha256"] = sha256
    mid = f"am-{now_iso()[:10].replace('-', '')}-{uuid.uuid4().hex[:8]}"
    seed = seed if seed is not None else random.SystemRandom().randrange(2 ** 31)
    extra = {"source": "analyze_media"}
    binary = bool(state.models.uniform and getattr(state.models.uniform, "head", None))
    items, s3_records = [], []
    rec_start = cart_report.recording_start(filename) if kind == "video" else None

    def analyse(m: dict) -> tuple[dict | None, str]:
        try:
            return detail(analyse_picture(state, m, extra)), "ok"
        except AnalysisFailed as e:
            return detail(e.aid), "failed"

    if kind == "image":
        d, status = analyse(meta)
        items.append(_item(d, binary, frame_no=1, frame_at_sec=None, frame_at=None))
        s3_records.append(_s3_record(d, status, meta, filename, None, None, binary))
    else:
        state.db.add_media(meta)                                 # the video itself, like POST /api/media
        stem = Path(filename).stem
        for f in pick_frames(meta["path"], meta, random.Random(seed), lim):
            t, img = f.pop("frame_at_sec"), f.pop("image")
            pos = {"frame_no": f["segment"], "frame_at_sec": t, "frame_at": hhmmss(t) if t is not None else None, **f}
            if img is None:
                items.append(_item(None, binary, **pos, error="No readable frame in this part of the video."))
                s3_records.append(_s3_record(None, FRAME_UNREADABLE, None, filename, t or f["segment_start_sec"], rec_start, binary))
                continue
            fm = save_frame(img, f"{stem}_frame{f['segment']}_{hhmmss(t).replace(':', '-')}.png")
            d, status = analyse(fm)
            items.append(_item(d, binary, **pos))
            s3_records.append(_s3_record(d, status, fm, filename, t, rec_start, binary))

    doc = {"id": mid, "created_at": now_iso(), "media_type": kind, "file_name": filename, "media_id": meta["id"],
           "size_bytes": size, "duration_sec": meta.get("duration_sec") if kind == "video" else None,
           "fps": meta.get("fps") if kind == "video" else None, "seed": seed if kind == "video" else None,
           "frames": items, "overall_verdict": V.overall([i["verdict"] for i in items]),
           "limits": {k: lim[k] for k in ("max_video_mb", "max_video_sec", "max_image_mb")},
           "s3": {"state": "pending", "card_id": card_id, "day": f"{day:%d-%m-%Y}",
                  "day_source": "captured_date" if captured_date else "processing_date"},
           "s3_records": s3_records}
    doc["csv"] = append_verdict_csv(doc)
    save(doc)
    _index(key).parent.mkdir(parents=True, exist_ok=True)     # before the upload: a crash mid-upload is resumed, not redone
    _index(key).write_text(mid, encoding="utf-8")
    return upload(state, doc)


# ---------------------------------------------------------------------- local verdict CSV
def _verdict_row(doc: dict, level: str, it: dict | None) -> dict:
    v = (it or {}).get("verdict") if it is not None else doc["overall_verdict"]
    persons = (it or {}).get("persons") or []
    probs = [p.get("uniform_probability") for p in persons if p.get("uniform_probability") is not None]
    return {"media_analysis_id": doc["id"], "created_at": doc["created_at"], "media_type": doc["media_type"],
            "file_name": doc["file_name"], "level": level,
            "frame_no": it.get("frame_no") if it else "", "frame_at_sec": (it.get("frame_at_sec") if it else None) or "",
            "analysis_id": (it or {}).get("id") or "",
            "verdict": v["verdict"] if v else "", "reason": (v or {}).get("reason") or "",
            "needs_review": "" if not v else str(v["needs_review"]).lower(),
            "persons": len(persons) if it else "", "uniform": sum(p["label"] == "uniform" for p in persons) if it else "",
            "non_uniform": sum(p["label"] == "non_uniform" for p in persons) if it else "",
            "not_assessed": sum(p["label"] == "uncertain" for p in persons) if it else "",
            "uniform_probability": "; ".join(f"{x:.4f}" for x in probs),
            "annotated_image": (it or {}).get("annotated_image_url") or ""}


def append_verdict_csv(doc: dict) -> dict:
    """Append-only; header written once. One row per image / frame, plus the video's overall row."""
    rows = [_verdict_row(doc, "image" if doc["media_type"] == "image" else "frame", it) for it in doc["frames"]]
    if doc["media_type"] == "video":
        rows.append(_verdict_row(doc, "video", None))
    with _csv_lock:
        VERDICT_CSV.parent.mkdir(parents=True, exist_ok=True)
        new = not VERDICT_CSV.exists() or VERDICT_CSV.stat().st_size == 0
        with open(VERDICT_CSV, "a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=VERDICT_FIELDS)
            if new:
                w.writeheader()
            w.writerows(rows)
    return {"path": rel(VERDICT_CSV), "rows_appended": len(rows)}


# ---------------------------------------------------------------------- S3 (daily CSV + annotated images)
_TYPE = {"uniform": "uniform_shirt", "non_uniform": "not_uniform"}


def _s3_record(d: dict | None, status: str, m: dict | None, filename: str, t: float | None, rec_start: str | None,
               binary: bool) -> dict:
    """One row of the daily CSV, in the shape cart_report expects (screenshots.screenshot_results)."""
    persons = (d or {}).get("persons") or []
    if d and status == "ok" and d.get("state") != "done":
        status = "failed"
    annotated = None
    if d and status == "ok":
        p = ANALYSES / d["id"] / "annotated.jpg"            # written by pipeline.analyze_image
        annotated = str(p) if p.is_file() else None
    return {"recording_timestamp": clock_time(rec_start, t) if rec_start and t is not None else "",
            "source_video": filename, "video_timestamp_seconds": t or 0.0,
            "video_timestamp_hhmmss": hhmmss(t) if t is not None else "", "is_image": t is None and status != FRAME_UNREADABLE,
            "processing_status": status,
            "people": [{"type": _TYPE.get(p["label"], "uncertain"), "confidence": _p_uniform(p, binary)} for p in persons],
            "image_filename": (m or {}).get("filename", ""), "original_image_path": (m or {}).get("path", ""),
            "annotated_image_path": annotated or ""}


def _report_rows(cart: str, records: list[dict], first: int) -> list[dict]:
    rows = cart_report.rows(cart, records, first)
    if records and all(r["is_image"] for r in records):     # an image has no position in a video: blank Time Stamp
        for r in rows:
            r["time"] = ""
    return rows


DEFAULT_S3_BUCKET = "ai-training-bot"
DEFAULT_S3_PREFIX = "detection/{cart}/{month}/{day}/uniform-detection/"
PLACEHOLDERS = {"cart": "cart_50", "card_id": "50", "month": "12-2026", "day": "08-12-2026"}


def s3_location(day, cart: str) -> tuple[str, str, str]:
    """(bucket, daily CSV key, image folder) of this endpoint's output. ANALYZE_MEDIA_S3_PREFIX may use {cart}
    (cart_50), {card_id} (50), {month} (MM-YYYY) and {day} (DD-MM-YYYY); the CSV goes in its csv/ folder and the
    images in its img/ folder."""
    bucket = os.environ.get("ANALYZE_MEDIA_S3_BUCKET", "").strip() or DEFAULT_S3_BUCKET
    template = os.environ.get("ANALYZE_MEDIA_S3_PREFIX", "").strip() or DEFAULT_S3_PREFIX
    try:
        base = template.format(cart=cart, card_id=s3.card_number(cart), month=f"{day:%m-%Y}", day=f"{day:%d-%m-%Y}")
    except (KeyError, IndexError, ValueError) as e:
        raise ValueError(f"ANALYZE_MEDIA_S3_PREFIX is not valid ({e}); placeholders: "
                         + ", ".join("{%s}" % k for k in PLACEHOLDERS))
    base = base.strip("/") + "/"
    return bucket, f"{base}csv/{s3.daily_csv_name(day, cart)}", f"{base}img/"


def check_card(card_id) -> str:
    """The S3 cart folder of a Card ID; ValueError when it is not one of config/carts.yaml (never guessed)."""
    cart = s3.cart_name(str(card_id))
    if cart not in cart_report.known_carts():
        raise ValueError(f"Card ID {card_id} is not configured in config/carts.yaml")
    return cart


def upload(state, doc: dict, card_id: int | None = None) -> dict:
    """Append the rows to the day's CSV in S3 and upload the annotated images; records the outcome in doc['s3'].
    Safe to repeat: rows already verified in S3 (csv_first_row) are never appended again."""
    with _s3_lock:
        o = doc["s3"]
        if card_id is not None:
            if o.get("csv_first_row"):
                raise Rejected(409, "The rows are already in S3; the Card ID can no longer be changed.")
            o["card_id"] = card_id
        if o.get("state") == "completed":
            return public(doc)
        if o.get("card_id") is None:
            o.update(state="not_uploaded", error="No Card ID was given, so the S3 folder is unknown (it is never guessed). "
                                                 "Retry with the Card ID to upload.")
            save(doc)
            return public(doc)
        stage = "uploading"
        try:
            cart = check_card(o["card_id"])
            day = s3.parse_day(o["day"])
            if o.get("key"):                                      # a retry keeps the location chosen the first time
                bucket, key, images = o["bucket"], o["key"], o.get("image_prefix") or o["key"].rsplit("/", 1)[0] + "/"
            else:
                bucket, key, images = s3_location(day, cart)
            o.update(cart=cart, bucket=bucket, key=key, image_prefix=images, state=stage, error=None)
            records, local = doc["s3_records"], OUT / doc["id"] / "s3_daily.csv"
            s3c = state.s3_batches.client_factory()
            if not o.get("csv_first_row"):
                used: dict = {}

                def make(first: int) -> list[list]:
                    used["first"] = first
                    return [cart_report.csv_row(r) for r in _report_rows(cart, records, first)]

                def prepared(size: int, sha: str) -> None:
                    o.update(size_bytes=size, sha256=sha)
                    save(doc)

                size, sha = s3.append_csv(s3c, bucket, key, cart_report.HEADERS, make, local, already=o.get("sha256"),
                                          on_prepared=prepared, floor=highest_image_pic(s3c, bucket, key, images))
                s3.verify(s3c, bucket, key, size, sha)
                o["csv_first_row"] = used.get("first") or appended_first_row(local, len(records))
                save(doc)
            stage = "uploading_images"
            o["state"] = stage
            n = upload_images(s3c, bucket, key, _report_rows(cart, records, o["csv_first_row"]), doc["id"], images)
            o.update(state="completed", images_uploaded=n, verified=True, s3_uri=f"s3://{bucket}/{key}",
                     images_uri=f"s3://{bucket}/{images}", finished_at=now_iso())
        except Exception as e:  # noqa: BLE001 - recorded; POST .../s3/retry resumes it
            o.update(state="failed", failed_stage=stage, error=describe_error(e))
            log.warning("S3 output of media analysis %s failed while %s: %s", doc["id"], stage, o["error"])
        save(doc)
        return public(doc)


# ---------------------------------------------------------------------- stored result
def save(doc: dict) -> None:
    d = OUT / doc["id"]
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "result.json.tmp"
    tmp.write_text(json.dumps(doc, indent=1, default=str), encoding="utf-8")
    tmp.replace(d / "result.json")


def load(mid: str) -> dict | None:
    p = OUT / Path(mid).name / "result.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def message(doc: dict) -> str:
    """One line for the caller (e.g. a cron job): what was analysed and where the output went."""
    v, o = doc["overall_verdict"], doc["s3"]
    what = f"{doc['media_type'].capitalize()} {doc['file_name']} analysed: {v['label']}."
    if o.get("state") == "completed":
        return f"{what} CSV and {o.get('images_uploaded', 0)} image(s) uploaded to {o['s3_uri']} and {o.get('images_uri') or 'the same folder'}."
    if o.get("state") == "not_uploaded":
        return f"{what} Nothing uploaded to S3: no Card ID was given."
    return f"{what} S3 upload failed ({o.get('error')}); retry with POST /api/analyze/media/{doc['id']}/s3/retry."


def public(doc: dict) -> dict:
    """The API response: no local paths. `success`: the analysis finished and its S3 upload is verified (or none was
    asked for: no Card ID). `duplicate`: this request repeated an earlier one and got its result."""
    return {"success": doc["s3"].get("state") in ("completed", "not_uploaded"), "duplicate": False,
            "message": message(doc)} | {k: v for k, v in doc.items() if k != "s3_records"}
