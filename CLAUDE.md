@AGENTS.md

# Yatrikart Uniform Compliance — development notes

Local CCTV analysis app: FastAPI backend (`backend/`, port 8010) + Next.js dashboard (`app/`, `frontend/`,
port 3010). Detects people, classifies each person's upper-body crop as uniform / non-uniform / uncertain,
and reports per screenshot in a fixed six-column business CSV. See README.md for setup.

## Commands

```bash
.venv\Scripts\python -m uvicorn backend.main:app --host 127.0.0.1 --port 8010   # API
npm run dev                                                                     # dashboard
npm run dev:all                                                                 # API + dashboard together
.venv\Scripts\python -m pytest tests -q                                         # tests (temp storage)
npx tsc --noEmit                                                                # frontend type check
```

There is no JS test runner and no ESLint config; frontend behaviour is checked with `tsc` and in the browser.

## Two analysis pipelines (do not mix them up)

1. **Quick sampled analysis** — used by BOTH Video Analysis (default mode) and the Results Dashboard.
   `POST /api/media` → `POST /api/extractions` (`run_detection: true`) → `backend/extraction/runner.py`
   (one worker thread) → `plan.py` (`random_segments`: one random frame per quarter, seeded) →
   `extractor.py` (decodes in order, once, up to the last planned frame - never seeks: NVR exports
   are HEVC in MPEG-PS where seeking returns grey / wrong frames; corrupted or blank frames are rejected by
   `frame_quality.py` as `frame_unreadable`) → `detect.py`
   (`classify_frame` per screenshot: person detector + per-person classifier) → reports →
   `business_csv.write` (per-job CSV) → `master_csv.append` → run marked `done` →
   `s3_output.py` (`S3OutputRunner`, own worker thread): the run's rows (cart_report columns) are appended to
   TODAY's CSV `detection/<MM-YYYY>/<DD-MM-YYYY>/<cart_id>/uniform-detection/card<N>_YYYY_MM_DD.csv` (bucket `ai-training-bot`; `<cart_id>` = bare number, e.g. `54`) (`s3.today()` = Asia/Kolkata date at
   run time, never the video's date; `s3.append_csv`) and verified (size + SHA-256), then each row's detection image
   goes next to it as `card<N>_YYYY_MM_DD_pic<K>.jpg` (`upload_images`, `s3.put_new`, never replaced). Numbering
   continues after the highest pic<K> in the CSV or the folder. All keys come from `backend/core/s3.py` (`day_prefix` / `cart_prefix` / `output_prefix`); layout `s3://ai-training-bot/training_bot/<month>/<date>/<cart_id>/` (user, 2026-12-09).
   The job's `status` is `completed` only after both; a failed upload is `failed` with a Retry
   (`POST /api/detection-runs/{id}/s3-output/retry`, optionally with the missing Card ID). `csv_first_row` marks the
   rows as in S3, so a retry never appends them twice. Cart = the job's `card_id` (or a store ID that is a
   configured cart) - never guessed. Jobs created with `s3_output=False` (the admin uploads) and older jobs are not uploaded.
   Frontend: `ProcessPanel` in `frontend/features/results/ResultsDashboard.tsx`, reused by
   `frontend/features/analysis/VideoAnalysisPage.tsx`.
2. **Full-video analysis** — `POST /api/analyses` → `backend/analysis/pipeline.py`: every analysed frame
   (5 fps by default), ByteTrack, temporal voting, alerts, annotated H.264 video. Video Analysis
   `?mode=full`; also started from the dashboard's "Annotated video" panel. Its results are NOT in the
   business CSVs.

3. **S3 paths** (both reuse pipeline 1 via `S3BatchRunner.analyse_file`):
   `POST /api/s3/process` (cart batch) and `POST /api/v1/scan` (`{"date": "YYYY-MM-DD"}`, header `X-API-Key` = `SCAN_API_KEY`, as for `/api/s3/process`: every cart folder of the day, already-scanned files skipped via `storage/s3_batches/scanned.jsonl`): the images (analysed per image) and videos directly in the cart folder → rows in today's CSV; `<cart>.xlsx` local only, no login) and
   the admin **S3 Upload** page `/s3-upload` → `POST /api/s3/uploads` (`backend/extraction/s3_upload.py`, admin
   login `backend/core/auth.py`): one video → conditional PUT to the cart folder → analysis →
   rows appended to today's `card<N>_YYYY_MM_DD.csv` + detection images; completed only after both are verified in S3;
   same video + card = one job. Inputs stay directly in `training_bot/<MM-YYYY>/<DD-MM-YYYY>/<cart_id>/`; outputs in `detection/<MM-YYYY>/<DD-MM-YYYY>/<cart_id>/uniform-detection/`.

## Key modules

| Module | Role |
|---|---|
| `backend/uniform/classifier.py` | `upper_body_box` (12–55 % height, 10–90 % width — shared with training), visibility checks, `TrainedClassifier` (maps classes BY NAME via `class_map`), decision thresholds |
| `backend/uniform/garment.py` `torso_band` | for person boxes squatter than `inference.pose_torso_below_aspect` (2.2: seated, leaning, bending, rear view over a counter, waist-up) the SAME trained band is located from YOLO11n-pose keypoints (`models/person/yolo11n-pose.pt`) - posture alone never means review. No keypoints -> the fixed band / old checks, as before. Dark scenes: gamma on the crop (scene luma < 50) |
| `backend/uniform/stripes.py`, `models/uniform/fusion_head.json` | binary decision (2026-12-04): explicit uniform evidence on the shirt crop (black-and-white colour, stripe regularity, stripes ALONG vs ACROSS the body axis from pose keypoints, checks) + CNN logit -> logistic head (`FusionHead` in classifier.py) -> uniform / non_uniform for every visible person. "uncertain" now only means NOT ASSESSED (upper body not visible), shown as a grey box, excluded from counts. Fitted / evaluated by `python -m training.fusion_fit features|fit` (labels remapped to the strict rule; CNN weights unchanged). `fusion.path: null` in the config = old 3-way behaviour |
| `backend/extraction/dashboard.py` | `/api/dashboard` (Result Dashboard): image + video analyses in persons; videos count each person once via `person_track` (detection_results.csv, from associate.groups) |
| `backend/extraction/detect.py` | per-screenshot inference, `detection_results.csv` (one row per person, `person_reason` for uncertain people), annotated image ("Person N - Uniform Worn / Uniform Not Worn / Needs Review", numbered like the remark) |
| `backend/extraction/associate.py` | after a run: same person (box IoU >= 0.3 AND clothing histogram distance <= 0.35) across one video's screenshots; an inconclusive screenshot takes the group's single confident decision unless its own scores lean the other way. Keeps its own P(uniform); `person_reason` names the source screenshot |
| `backend/extraction/screenshots.py` | one record per sampled screenshot + the remark text; distinguishes pending / detection failed / not analysed |
| `backend/extraction/business_csv.py` | the six business columns (`BUSINESS_FIELDS`) |
| `backend/extraction/master_csv.py` | append-only master CSV + ledger (dedup key = job id + image id), file lock, crash repair |
| `backend/extraction/reports_service.py` | latest / monthly / historical reports, derived from DB + stored files |
| `backend/database/db.py` | SQLite schema; columns added later are additive migrations (backup before adding) |
| `backend/core/model_config.py`, `config/uniform_config.yaml` | model path, version, SHA-256, class map, thresholds |

## UI (2026-12-05)

Sidebar = exactly four: Image Analysis (`frontend/features/simple/ImageAnalysisPage.tsx`), Video Analysis
(`.../VideoAnalysisPage.tsx`, quick sampled pipeline, auto-start, card auto-selected when exactly one is configured),
Results Dashboard (`.../ResultDashboard.tsx`), Alerts. Both analysis pages: Captured Date (today IST, read-only) + upload.
The video job carries `captured_date` (DD-MM-YYYY, column `extractions.s3_captured_day`) and its S3 report goes to that
day's folder (`day_source = captured_date`); jobs without one use the processing day. The technical dashboard is
`/results/technical`, the full-video workspace `/analysis/video/full`; other pages keep their routes (hidden "More", not in search).
User-facing statuses are only UNIFORM DETECTED / UNIFORM NOT DETECTED - presentation only (`status.tsx`, `WEAR_TEXT`,
annotation text, `compliance.TITLE`); the decision logic still has "uncertain" internally (upper body not visible), shown as a
grey "not assessed" and never as a violation. Alert titles are mapped by kind in `status.tsx` (`alertTitle`); stored titles and
alert conditions are unchanged. Detection code is frozen (user, 2026-12-05): UI / presentation / S3 changes only, verified with a
before/after regression run (checksums, boxes, scores, labels, tracks, votes, status, alerts).

## Rules that must hold

- **Business CSV schema is fixed:** `Store Name, Date, Time Stamp, img name, confidence score, remark (Example)`,
  one row per screenshot. Never add, rename or reorder columns. Person-level detail goes in
  `detection_results.csv` / the database.
- **Never invent data:** blank Date when the recording time is unknown; no score when no prediction was made;
  a failed or pending analysis is never reported as non-uniform.
- **Confidence score** in the CSV is the classifier's P(uniform) per person, not the person detector's.
- **The master CSV is append-only.** Do not rewrite earlier rows; reports must stay consistent with it.
- **Do not overwrite `models/uniform_best.pt`** or retrain without being asked. The model is experimental
  (v0.2.0); its known weakness is false "uniform" on light-coloured shirts. See `training/DATA_COLLECTION_PLAN.md`.
- **Training and inference crops must match** (`upper_body_box`); change both together or neither.
- **Privacy:** `storage/`, `data/` and `runs/` contain images of real people and are git-ignored. Never commit them.
- **No fake integrations:** S3 holds the daily CSV reports, the detection images next to them (asked for by the user)
  and the admin uploads' input videos - the batch xlsx stays local; live CCTV is not connected. Status badges must say so.
- **S3 output never loses rows:** input videos and images go up with `s3.put_new` (If-None-Match). The daily CSV
  `card<N>_YYYY_MM_DD.csv` is append-only via `s3.append_csv`: existing bytes kept exactly, header must match,
  conditional write (If-Match ETag / If-None-Match), re-merged on conflict; verified with `s3.verify`.
  Credentials / bucket / region come only from `.env` (`s3.client()` passes them explicitly; no ~/.aws, no role).
  Tests never reach AWS: `conftest.py` blanks the credentials and the shared credentials file; S3 tests patch
  `s3_batches.client_factory` with `FakeS3` (`tests/test_s3_batch.py`).

## Tests

`tests/conftest.py` points `SU_STORAGE_DIR` / `SU_DB_PATH` at a temp folder and pins the uniform model to a
missing file; tests that need the real weights use the `real_model` fixture (`tests/test_frame_detection.py`).
Most pipeline tests replace `detect.classify_frame` with deterministic outputs. The app session is shared, so
tests that read the master CSV patch `master_csv.EXPORTS` to their own folder.
