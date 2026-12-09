"""Cart batches from S3. Inputs: the files directly in s3://<bucket>/training_bot/<MM-YYYY>/<DD-MM-YYYY>/<cart_id>/.
Results (appended and verified, s3_output.py):

    detection/<MM-YYYY>/<DD-MM-YYYY>/<cart_id>/uniform-detection/card<N>_YYYY_MM_DD.csv          the day's CSV
    detection/<MM-YYYY>/<DD-MM-YYYY>/<cart_id>/uniform-detection/card<N>_YYYY_MM_DD_pic<K>.jpg   each row's detection image

  scan    POST /api/v1/scan: every cart folder of a day; ONLY the selfie images (file name contains "selfie") are
          read - no other image or file is downloaded. Results go under the SCANNED day. Files whose rows are
          already in S3 from an earlier scan are skipped (ledger storage/s3_batches/scanned.jsonl).
  batch   POST /api/s3/process: named carts; images and videos; results under the processing day (today, IST).
          videos -> the quick sampled analysis (ExtractionRunner, so they also reach the master CSV); the recording
          time is read from CCTV file names like 20261029_20261029183009_20261029183120_183009.mp4.

An image is one report row, analysed with the same per-frame functions as a video screenshot
(detect.classify_frame / outcome_for / annotate): Date = the input day folder, Time Stamp blank (a photo has no
recording time); images are not in the master CSV. A file that could not be analysed gets a blank score - it is
never reported as non-uniform. Kept locally per batch: storage/s3_batches/<id>/summary.json, <cart>/<cart>.xlsx,
<cart>/pictures.csv (which picN is which file) and <cart>/images/. One batch runs at a time.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import logging
import queue
import threading
import time
import uuid
from datetime import date, datetime
from pathlib import Path

import cv2

from backend.analysis.media import kind_of, new_upload_path, probe
from backend.core import s3
from backend.core.config import STORAGE
from backend.database.db import DB, now_iso
from backend.extraction import cart_report, detect, s3_output
from backend.extraction.runner import ExtractionRejected, ExtractionRunner
from backend.extraction.screenshots import DETECTION_FAILED, screenshot_results

log = logging.getLogger(__name__)
BATCHES = STORAGE / "s3_batches"
LEDGER = BATCHES / "scanned.jsonl"      # one line per input file whose rows are verified in S3 (scans skip them)
POLL_SECONDS = 1.0
XLSX_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(2 ** 20):
            h.update(chunk)
    return h.hexdigest()


class S3BatchRunner:
    def __init__(self, db: DB, extractions: ExtractionRunner, client_factory=s3.client):
        self.db, self.extractions, self.client_factory = db, extractions, client_factory
        self.batches: dict[str, dict] = {}
        self.q: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="s3-batch-worker", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------ API
    def check(self, bucket: str) -> dict:
        try:
            return s3.check(self.client_factory(), bucket)
        except s3.S3Unavailable as e:
            return {"ok": False, "bucket": bucket, "credentials": None, "message": str(e)}

    def create(self, day: date, carts: list[str], bucket: str, threshold: float | None = None, *,
               skip_scanned: bool = False, kind: str = "batch") -> dict:
        """skip_scanned: files whose rows an earlier batch already put in S3 (the ledger) are skipped."""
        bid = f"{'scan' if kind == 'scan' else 's3'}-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        batch = {"id": bid, "kind": kind, "created_at": now_iso(), "finished_at": None, "state": "queued",
                 "error": None, "bucket": bucket, "date": f"{day:%d-%m-%Y}", "threshold": threshold,
                 "skip_scanned": skip_scanned,
                 "carts": [{"cart": c, "state": "queued", "error": None, "report": None,
                            "input": f"s3://{bucket}/{s3.input_prefix(day, c)}",
                            "output": f"s3://{bucket}/{s3.daily_csv_key(day if kind == 'scan' else s3.today(), c)}",
                            "files": []}
                           for c in carts]}
        with self._lock:
            self.batches[bid] = batch
        self._save(batch)
        self.q.put((bid, day))
        return self.get(bid)

    def get(self, bid: str) -> dict | None:
        with self._lock:
            b = self.batches.get(bid)
            return copy.deepcopy(b) if b else None

    def list(self) -> list[dict]:
        with self._lock:
            return [copy.deepcopy(b) for b in sorted(self.batches.values(), key=lambda b: b["id"], reverse=True)]

    def shutdown(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    # ------------------------------------------------------------------ worker
    def _save(self, batch: dict) -> None:
        d = BATCHES / batch["id"]
        d.mkdir(parents=True, exist_ok=True)
        with self._lock:
            text = json.dumps(batch, indent=2)
        (d / "summary.json").write_text(text, encoding="utf-8")

    def _set(self, obj: dict, **fields) -> None:
        with self._lock:
            obj.update(fields)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                bid, day = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            batch = self.batches[bid]
            self._set(batch, state="running")
            try:
                s3c = self.client_factory()
                for cart in batch["carts"]:
                    self._run_cart(s3c, batch, cart, day)
                failed = all(c["state"] == "failed" for c in batch["carts"])
                self._set(batch, state="failed" if failed else "done",
                          error="Every cart failed (see each cart's error)" if failed else None)
            except Exception as e:  # noqa: BLE001 - recorded on the batch
                log.exception("S3 batch %s failed", bid)
                self._set(batch, state="failed", error=str(e))
            self._set(batch, finished_at=now_iso())
            self._save(batch)

    def _run_cart(self, s3c, batch: dict, cart: dict, day: date) -> None:
        bucket = batch["bucket"]
        self._set(cart, state="running")
        try:
            keys = s3.input_keys(s3c, bucket, day, cart["cart"])
        except Exception as e:  # noqa: BLE001
            self._set(cart, state="failed", error=f"Could not list {cart['input']}: {e}")
            return
        scan = batch.get("kind") == "scan"
        if scan:                                   # the scan reads the selfie images only, nothing else
            keys = [k for k in keys if s3.is_selfie(k)]
        if not keys:
            self._set(cart, state="failed", error=f"No {'selfie image' if scan else 'files'} found in {cart['input']}")
            return
        records: list[dict] = []
        scanned = self._ledger() if batch.get("skip_scanned") else {}
        images: list[dict] = []
        for key in keys:
            if self._stop.is_set():
                break
            f = {"key": key, "name": key.rsplit("/", 1)[-1], "state": "queued", "error": None,
                 "recording_start_time": None, "extraction_id": None, "detection_run_id": None, "screenshots": 0}
            with self._lock:
                cart["files"].append(f)
            kind = kind_of(f["name"])
            if f"{bucket}/{key}" in scanned:
                self._set(f, state="skipped", error=f"Already scanned: its rows are in {scanned[f'{bucket}/{key}']}")
                continue
            if kind == "image":
                f["kind"] = "image"
                images.append(f)
                continue
            if kind != "video":
                self._set(f, state="skipped", error="Not an image or video file")
                continue
            try:
                got = self.analyse_file(s3c, batch["bucket"], batch["threshold"], cart["cart"], f, day=day)
                records += got
                if f["state"] == "done" and f.get("s3_csv"):
                    self._remember(bucket, key, f["s3_csv"])
            except Exception as e:  # noqa: BLE001 - one bad file must not stop the cart
                log.exception("S3 batch %s: %s failed", batch["id"], key)
                self._set(f, state="failed", error=str(e))
            self._save(batch)
        if images and not self._stop.is_set():
            records += self._run_images(s3c, batch, cart, images, day)
            self._save(batch)

        counts = {s: sum(f["state"] == s for f in cart["files"]) for s in ("done", "failed", "skipped")}
        summary = {"files": len(cart["files"]), "analysed": counts["done"], "failed": counts["failed"],
                   "skipped": counts["skipped"], "screenshots": len(records)}
        if not records:
            self._set(cart, state="failed", summary=summary,
                      error=("Every file was already scanned (see the files)" if counts["skipped"] == len(cart["files"])
                             else "No screenshot or image could be analysed in the cart folder (see the files)"))
            return
        rows = cart_report.rows(cart["cart"], records)
        local = BATCHES / batch["id"] / cart["cart"]
        xlsx = cart_report.write_xlsx(local / f"{cart['cart']}.xlsx", rows)
        with open(local / "pictures.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["img name", "source_file", "image_filename", "original_image_path"])
            w.writerows([r["img"], r["source_video"], r["image_filename"], r["original_image_path"]] for r in rows)
        # the xlsx stays local (only the CSV goes to S3); report = the day's CSV the videos' rows went to
        csv_uris = sorted({f["s3_csv"] for f in cart["files"] if f.get("s3_csv")})
        self._set(cart, state="done", summary=summary, report=csv_uris[0] if csv_uris else None,
                  error=None if not counts["failed"] else f"{counts['failed']} file(s) could not be analysed (see the files)")

    def analyse_file(self, s3c, bucket: str, threshold: float | None, cart: str, f: dict, *,
                     s3_output: bool = True, day: date | None = None) -> list[dict]:
        """Download s3://bucket/f["key"] and analyse it; returns its screenshot records
        (screenshots.screenshot_results). Also used by the admin uploads (s3_upload.py, s3_output=False: they
        upload their own CSV). `f` is updated while it runs: state downloading -> processing -> done / failed,
        media_id, extraction_id, ... With s3_output the video's CSV is uploaded to
        the processing day's <cart_id>/uniform-detection/ CSV and the file is "done" only once it is verified there (f["s3_csv"])."""
        self._set(f, state="downloading")
        path = new_upload_path(f["name"])
        try:
            s3c.download_file(bucket, f["key"], str(path))
            media = probe(path, f["name"], "video", path.stat().st_size)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        media["sha256"] = _sha256(path)
        self.db.add_media(media)

        start = cart_report.recording_start(f["name"])
        self._set(f, state="processing", media_id=media["id"], recording_start_time=start)
        job, _ = self.extractions.create(media, None, None, new_run=True, run_detection=True,
                                         threshold=threshold, strategy=None, store_id=cart,
                                         recording_start_time=start, source="s3", s3_output=s3_output,
                                         s3_bucket=bucket, s3_cart=cart, s3_day=f"{day:%d-%m-%Y}" if day else None)
        self._set(f, extraction_id=job["id"])
        ext, run = self._wait(job["id"])
        if run:
            self._set(f, detection_run_id=run["id"])
        if ext["state"] != "done":
            error = f"Screenshot extraction {ext['state']}: {ext.get('error') or 'no detail'}"
            # every sample failed (e.g. all frames unreadable): still one report row each, never dropped
            records = screenshot_results(ext, None) if ext["state"] == "failed" and ext.get("failed") else []
            if not records:
                raise RuntimeError(error)
            self._set(f, state="failed", error=error, screenshots=len(records))
            return records
        records = screenshot_results(ext, run if run and run["state"] == "done" else None, DETECTION_FAILED)
        self._set(f, screenshots=len(records))
        if not run or run["state"] != "done":         # listed with a blank score, never as non-uniform
            self._set(f, state="failed", error=f"Uniform detection {run['state'] if run else 'not started'}: "
                                               f"{(run or {}).get('error') or 'no detail'}")
            return records
        out = self.db.s3_output(run["id"]) if s3_output else None
        if s3_output and (not out or out["state"] != "completed"):
            self._set(f, state="failed", error="The video's CSV could not be uploaded to S3: "
                                               f"{(out or {}).get('error') or 'the upload did not finish'}")
        else:
            self._set(f, state="done", s3_csv=f"s3://{out['bucket']}/{out['key']}" if out else None)
        return records

    # ------------------------------------------------------------------ images
    def _run_images(self, s3c, batch: dict, cart: dict, files: list[dict], day: date) -> list[dict]:
        """Analyse each image as one screenshot, then append their rows to today's CSV and upload their
        detection images (the same append_rows / upload_images as every video run). The images are "done"
        only once both are verified in S3. Returns their records (for the local xlsx)."""
        bucket, name = batch["bucket"], cart["cart"]
        local = BATCHES / batch["id"] / name / "images"
        local.mkdir(parents=True, exist_ok=True)
        try:
            version, _sha = self.extractions.model_check()
            cfg = self.extractions.settings.get()
            models = self.extractions.models.get(cfg)
        except ExtractionRejected as e:
            for f in files:
                self._set(f, state="failed", error=str(e))
            return []
        threshold = float(batch["threshold"] or cfg["uniform_confidence"])
        label = version.split(" · ")[0]
        records, analysed = [], []
        for f in files:
            if self._stop.is_set():
                break
            self._set(f, state="processing")
            rec = {"processing_status": "failed", "people": [], "recording_timestamp": None, "day": day,
                   "time_label": "", "source_video": f["name"], "video_timestamp_seconds": 0,
                   "video_timestamp_hhmmss": "", "image_filename": f["name"], "original_image_path": "",
                   "annotated_image_path": ""}
            try:
                path = local / s3.safe_filename(f["name"])
                s3c.download_file(bucket, f["key"], str(path))
                rec["original_image_path"] = str(path)
                img = cv2.imread(str(path))
                if img is None:
                    raise ValueError("the file is not a readable image")
                people = detect.classify_frame(img, models, cfg, threshold)
                outcome, reason = detect.outcome_for(people)
                ann = local / f"annotated_{path.stem}.jpg"
                ok = cv2.imwrite(str(ann), detect.annotate(img, people, outcome, threshold, label),
                                 [cv2.IMWRITE_JPEG_QUALITY, 90])
                rec |= {"processing_status": "ok" if ok else "annotation_failed",
                        "annotated_image_path": str(ann) if ok else "",
                        "people": [{"type": detect.DETECTION_TYPE.get(p.label, p.label),
                                    "confidence": p.extra.get("uniform_prob")} for p in people]}
                self._set(f, prediction=outcome, people=len(people), review_reason=reason, screenshots=1)
                analysed.append(f)
            except Exception as e:  # noqa: BLE001 - listed with a blank score, never as non-uniform
                log.warning("S3 batch %s: image %s could not be analysed: %s", batch["id"], f["key"], e)
                self._set(f, state="failed", error=f"Image could not be analysed: {e}", screenshots=1)
            records.append(rec)
        if not records:
            return []
        # the scan: the scanned day (detection/<month>/<day>/...); a batch: the processing day (today, IST)
        key = s3.daily_csv_key(day if batch.get("kind") == "scan" else s3.today(), name)
        uri = f"s3://{bucket}/{key}"
        try:
            first = s3_output.append_rows(s3c, bucket, key, name, records, local / "daily.csv",
                                          already=None, on_prepared=lambda size, sha: None)
            s3_output.upload_images(s3c, bucket, key, cart_report.rows(name, records, first), batch["id"])
        except Exception as e:  # noqa: BLE001
            msg = s3_output.describe_error(e)
            for f in analysed:
                self._set(f, state="failed", error=f"The image's row could not be uploaded to S3: {msg}")
            return records
        for f in files:
            if any(f is a for a in analysed):
                self._set(f, state="done", s3_csv=uri)
            if f["state"] in ("done", "failed") and f.get("screenshots"):
                self._remember(bucket, f["key"], uri)        # its row (even a blank-score one) is in S3
        return records

    # ------------------------------------------------------------------ ledger of scanned files
    def _ledger(self) -> dict[str, str]:
        out = {}
        try:
            for line in LEDGER.read_text(encoding="utf-8").splitlines():
                try:
                    e = json.loads(line)
                    out[e["object"]] = e["csv"]
                except (ValueError, KeyError):
                    continue                                 # a torn last line after a crash
        except FileNotFoundError:
            pass
        return out

    def _remember(self, bucket: str, key: str, csv_uri: str) -> None:
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, open(LEDGER, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"object": f"{bucket}/{key}", "csv": csv_uri, "at": now_iso()}) + "\n")

    def _wait(self, jid: str) -> tuple[dict, dict | None]:
        """Until the extraction, its automatic detection run and (S3 output) the run's CSV upload have finished."""
        while True:
            ext = self.db.extraction(jid)
            runs = self.db.detection_runs(jid)
            out = self.db.s3_output(runs[0]["id"]) if ext.get("s3_output") and runs and runs[0]["state"] == "done" else None
            busy = (ext["state"] in ("queued", "running") or self.extractions.detection_requested(jid)
                    or (runs and runs[0]["state"] in ("queued", "running"))
                    or (out is not None and out["state"] not in ("completed", "failed")))
            if not busy or self._stop.is_set():
                return ext, runs[0] if runs else None
            time.sleep(POLL_SECONDS)
