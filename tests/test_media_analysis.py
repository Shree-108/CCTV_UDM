"""POST /api/analyze/media (standalone image / short video API) and the yes / no / not_assessed verdicts.

The endpoint must analyse every picture with the SAME image analysis as POST /api/analyses (runner.analyze_image),
write the local verdict CSV, and - with a configured Card ID - append its rows to the day's S3 CSV and upload the
annotated images. Its limits apply to it alone."""
import csv
import io
import random

import cv2
import numpy as np
import pytest

from backend.analysis import media_analysis, runner
from backend.analysis import verdict as V
from backend.core import s3
from backend.extraction import cart_report, detect
from tests.test_compliance_reports import Person, run_job
from tests.test_frame_detection import real_model  # noqa: F401  (fixture re-used)
from tests.test_s3_batch import FakeS3

MEDIA = media_analysis.Path(__file__).resolve().parent / "media"
DAY = s3.today()
BASE = f"detection/cart_50/{DAY:%m-%Y}/{DAY:%d-%m-%Y}/uniform-detection/"
KEY = f"{BASE}csv/card50_{DAY:%Y_%m_%d}.csv"
IMG = f"{BASE}img/card50_{DAY:%Y_%m_%d}_pic1.jpg"


@pytest.fixture()
def calls(monkeypatch):
    """Counts the calls of the existing image analysis (pipeline.analyze_image, as used by runner.start_analysis)."""
    seen = []
    real = runner.analyze_image
    monkeypatch.setattr(runner, "analyze_image", lambda db, aid, *a: seen.append(aid) or real(db, aid, *a))
    return seen


@pytest.fixture()
def fake(client, monkeypatch):
    f = FakeS3({})
    monkeypatch.setattr(client.app.state.app_state.s3_batches, "client_factory", lambda: f)
    return f


API_KEY = "test-key"


@pytest.fixture(autouse=True)
def own_outputs(tmp_path, monkeypatch, client):
    monkeypatch.setattr(media_analysis, "VERDICT_CSV", tmp_path / "media_analysis_results.csv")
    monkeypatch.setattr(media_analysis, "OUT", tmp_path / "media_analyses")
    monkeypatch.setenv("ANALYZE_MEDIA_API_KEY", API_KEY)
    monkeypatch.setitem(client.headers, "X-API-Key", API_KEY)               # removed again after the test


def post(client, name, data=None, **form):
    return client.post("/api/analyze/media", files={"file": (name, data or (MEDIA / name).read_bytes())},
                       data={k: str(v) for k, v in form.items()})


def verdict_rows():
    return list(csv.DictReader(media_analysis.VERDICT_CSV.read_text(encoding="utf-8").splitlines()))


# ------------------------------------------------------------------ verdict rules (presentation only)
def test_verdict_rules():
    assert V.from_status("compliant") == {"verdict": "yes", "reason": None, "needs_review": False, "label": "Uniform Detected"}
    assert V.from_status("no_uniform")["verdict"] == "no" and V.from_status("no_uniform")["label"] == "No Uniform Detected"
    assert V.from_status("no_person") == {"verdict": "not_assessed", "reason": "no_person", "needs_review": True,
                                          "label": "Not assessed — no person visible"}
    assert V.from_status("uncertain")["reason"] == "upper_body_not_visible" and V.from_status("uncertain")["needs_review"]
    assert V.from_status(None) is None                       # no result yet: no verdict
    shot = lambda *types, status="ok": {"processing_status": status, "people": [{"type": t} for t in types]}  # noqa: E731
    assert V.from_screenshot(shot("not_uniform", "uniform_shirt"))["verdict"] == "yes"     # at least one person
    assert V.from_screenshot(shot("not_uniform", "uncertain"))["verdict"] == "no"
    assert V.from_screenshot(shot("uncertain"))["reason"] == "upper_body_not_visible"
    assert V.from_screenshot(shot())["reason"] == "no_person"
    assert V.from_screenshot(shot("uniform_shirt", status="failed")) is None                # a failure is never "no"
    yes, no, nobody = V.make("yes"), V.make("no"), V.make("not_assessed", "no_person")
    assert V.overall([no, nobody, yes, None]) | {} == V.make("yes") | {"frames_total": 4, "frames_analysed": 3, "frames_with_uniform": 1}
    assert V.overall([no, nobody, None, nobody])["verdict"] == "no"
    assert V.overall([nobody, nobody])["reason"] == "no_person"
    assert V.overall([nobody, V.make("not_assessed", "upper_body_not_visible")])["reason"] == "upper_body_not_visible"
    assert V.overall([None, None]) | {} == V.make("not_assessed", "no_frame_analysed") | {
        "frames_total": 2, "frames_analysed": 0, "frames_with_uniform": 0}


def test_existing_image_endpoint_gains_only_a_verdict(client):
    m = client.post("/api/media", files={"file": ("dvr_grid.jpg", (MEDIA / "dvr_grid.jpg").read_bytes())}).json()
    a = client.post("/api/analyses", json={"media_id": m["id"], "area": {"rect": [0, 0, 1, 1]}}).json()
    assert a["state"] == "done" and a["verdict"] == V.from_status(a["status"])
    assert {"status", "status_title", "persons", "files", "alert_list"} <= set(a)        # existing fields kept


# ------------------------------------------------------------------ image
def test_image_same_analysis_csv_and_s3(client, calls, fake):
    r = post(client, "dvr_grid.jpg", card_id=50)
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["media_type"] == "image" and d["duration_sec"] is None and len(d["frames"]) == 1 and len(calls) == 1
    f = d["frames"][0]
    assert f["id"] == calls[0] and f["source"] == "analyze_media"
    stored = client.get(f"/api/analyses/{f['id']}").json()                       # an ordinary image analysis
    assert {k: stored[k] for k in ("status", "people", "uniformed", "non_uniform")} == {k: f[k] for k in ("status", "people", "uniformed", "non_uniform")}
    assert f["verdict"] == V.from_status(f["status"]) and d["overall_verdict"]["verdict"] == f["verdict"]["verdict"]
    assert client.get(f["annotated_image_url"]).status_code == 200
    # local verdict CSV
    (row,) = verdict_rows()
    assert (row["level"], row["verdict"], row["analysis_id"]) == ("image", f["verdict"]["verdict"], f["id"])
    assert row["needs_review"] == str(f["verdict"]["needs_review"]).lower()
    # S3: one row in the day's CSV (blank Time Stamp: an image has no position in a video) + its annotated image
    assert d["s3"]["state"] == "completed" and d["s3"]["key"] == KEY and d["s3"]["images_uploaded"] == 1
    header, *rows = list(csv.reader(io.StringIO(fake.objects[KEY].decode())))
    assert header == cart_report.HEADERS and len(rows) == 1
    assert rows[0][0] == "50" and rows[0][3] == "" and rows[0][4] == "pic1" and rows[0][6].startswith("1. ")
    assert IMG in fake.objects and d["s3"]["bucket"] == "ai-training-bot"
    assert d["success"] is True and d["message"].endswith(f"s3://ai-training-bot/{BASE}img/.")
    assert "s3_records" not in d and "path" not in str(d["s3"])                  # no local paths in the response


# ------------------------------------------------------------------ video
def test_video_four_frames_verdict_and_s3_retry(client, calls, fake):
    r = post(client, "dvr_grid.mp4", seed=7)                                     # no Card ID: S3 folder unknown
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["media_type"] == "video" and d["duration_sec"] == pytest.approx(20, abs=0.1) and len(d["frames"]) == 4
    assert len(calls) == 4                                                        # each frame: the image analysis
    for k, f in enumerate(d["frames"]):
        assert f["frame_no"] == k + 1 and f["frame_quality"] == "ok" and f["retries"] == 0
        assert f["segment_start_sec"] == pytest.approx(5 * k) and f["segment_start_sec"] <= f["frame_at_sec"] < f["segment_end_sec"]
        assert f["id"] in calls and f["verdict"] == V.from_status(f["status"]) and f["frame_at"].startswith("00:00:")
    assert d["overall_verdict"] == V.overall([f["verdict"] for f in d["frames"]])
    assert [x["level"] for x in verdict_rows()] == ["frame"] * 4 + ["video"]
    assert d["s3"]["state"] == "not_uploaded" and "Card ID" in d["s3"]["error"] and not fake.objects
    # the same seed picks the same frames (repeatable; another day, so it is not a repeated request)
    again = post(client, "dvr_grid.mp4", seed=7, captured_date="01-01-2026").json()
    assert [f["frame_at_sec"] for f in again["frames"]] == [f["frame_at_sec"] for f in d["frames"]]
    # retry with the Card ID: 4 rows (video positions as Time Stamp) + 4 images; a second retry appends nothing
    out = client.post(f"/api/analyze/media/{d['id']}/s3/retry", json={"card_id": 50}).json()
    assert out["s3"]["state"] == "completed" and out["s3"]["images_uploaded"] == 4
    _, *rows = list(csv.reader(io.StringIO(fake.objects[KEY].decode())))
    assert [x[4] for x in rows] == ["pic1", "pic2", "pic3", "pic4"] and all(x[3].startswith("video 00:00:") for x in rows)
    client.post(f"/api/analyze/media/{d['id']}/s3/retry", json={})
    assert len(list(csv.reader(io.StringIO(fake.objects[KEY].decode())))) == 5
    assert client.get(f"/api/analyze/media/{d['id']}").json()["s3"]["state"] == "completed"
    assert client.post(f"/api/analyze/media/{d['id']}/s3/retry", json={"card_id": 99}).status_code == 422


# ------------------------------------------------------------------ calls from another project (cron)
def test_api_key_required(client, monkeypatch):
    data = (MEDIA / "dvr_grid.jpg").read_bytes()
    monkeypatch.delitem(client.headers, "X-API-Key")
    assert client.post("/api/analyze/media", files={"file": ("a.jpg", data)}).status_code == 401
    assert client.post("/api/analyze/media", files={"file": ("a.jpg", data)}, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/api/analyze/media/am-x", headers={"X-API-Key": "wrong"}).status_code == 401
    monkeypatch.delenv("ANALYZE_MEDIA_API_KEY")                              # not configured: switched off
    assert client.post("/api/analyze/media", files={"file": ("a.jpg", data)}, headers={"X-API-Key": API_KEY}).status_code == 503


def test_repeated_request_is_not_analysed_or_appended_again(client, calls, fake):
    first = post(client, "dvr_grid.jpg", card_id=50).json()
    again = post(client, "dvr_grid.jpg", card_id=50)                          # e.g. a cron retry after a timeout
    assert again.status_code == 200
    d = again.json()
    assert d["id"] == first["id"] and d["duplicate"] is True and first["duplicate"] is False and d["success"] is True
    assert d["message"].startswith(f"Already processed as {first['id']}")
    assert len(calls) == 1 and len(verdict_rows()) == 1
    assert len(list(csv.reader(io.StringIO(fake.objects[KEY].decode())))) == 2   # header + one row
    other = post(client, "dvr_grid.jpg", card_id=50, captured_date="01-01-2026").json()   # another day: new run
    assert other["id"] != first["id"] and len(calls) == 2


def test_failed_upload_is_502_and_repeat_resumes_it(client, calls, monkeypatch):
    s3b = client.app.state.app_state.s3_batches

    def down():
        raise s3.S3Unavailable("S3 is down")

    monkeypatch.setattr(s3b, "client_factory", down)
    r = post(client, "dvr_grid.jpg", card_id=50)
    assert r.status_code == 502
    d = r.json()
    assert d["success"] is False and d["s3"]["state"] == "failed" and f"/api/analyze/media/{d['id']}/s3/retry" in d["message"]
    f = FakeS3({})
    monkeypatch.setattr(s3b, "client_factory", lambda: f)
    r = post(client, "dvr_grid.jpg", card_id=50)                              # the cron job tries again
    assert r.status_code == 200 and r.json()["id"] == d["id"] and r.json()["s3"]["state"] == "completed"
    assert len(calls) == 1 and IMG in f.objects


def test_limits_apply_to_this_endpoint_only(client, monkeypatch):
    monkeypatch.setenv("ANALYZE_MEDIA_MAX_VIDEO_SEC", "10")
    r = post(client, "dvr_grid.mp4")
    assert r.status_code == 413 and "20 seconds long" in r.json()["detail"] and "10 seconds" in r.json()["detail"]
    monkeypatch.setenv("ANALYZE_MEDIA_MAX_VIDEO_MB", "0.01")
    r = post(client, "dvr_grid.mp4")
    assert r.status_code == 413 and "larger than 0.01 MB" in r.json()["detail"]
    assert post(client, "notes.txt", b"hello").status_code == 415
    assert post(client, "dvr_grid.jpg", card_id=99).status_code == 422          # unknown card: refused up front
    assert post(client, "dvr_grid.jpg", captured_date="2026-12-08").status_code == 422
    # the dashboard's upload (POST /api/media -> /api/extractions) keeps its own, unchanged limits
    assert client.post("/api/media", files={"file": ("v.mp4", (MEDIA / "dvr_grid.mp4").read_bytes())}).status_code == 200


def test_blurry_or_dark_frames_are_replaced_within_their_segment(tmp_path):
    def board(lo, hi, shift):                           # sharp checkerboard: survives video compression
        yy, xx = np.mgrid[0:240, 0:320]
        return np.where(((yy // 8) + (xx + shift) // 8) % 2 == 0, lo, hi).astype(np.uint8)[..., None].repeat(3, axis=2)
    bright = [board(60, 200, i) for i in range(40)]
    dark = [board(0, 30, i) for i in range(10)]         # textured, but too dark (mean 15)
    path = tmp_path / "clip.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for f in dark + bright[:30]:                        # segment 1 (frames 0-9) is all dark
        w.write(f)
    w.release()
    meta = {"fps": 10.0, "frames": 40, "duration_sec": 4.0}
    lim = media_analysis.limits()
    picks = media_analysis.pick_frames(str(path), meta, random.Random(3), lim)
    assert [p["segment"] for p in picks] == [1, 2, 3, 4]
    assert picks[0]["frame_quality"] == "too_dark" and picks[0]["retries"] == 5 and picks[0]["image"] is not None
    # (a compressed dark frame can also be flat enough for frame_quality's blank-frame check: unreadable)
    assert {r["issue"] for r in picks[0]["rejected_frames"]} <= {"too_dark", "unreadable"}
    assert all(p["frame_quality"] == "ok" and p["retries"] == 0 for p in picks[1:])
    assert all(p["segment_start_sec"] <= p["frame_at_sec"] < p["segment_end_sec"] for p in picks)
    yy, xx = np.mgrid[0:240, 0:320]                     # soft shapes, no edges: not blank, but blurry
    blurred = (128 + 80 * np.sin(xx / 10) * np.cos(yy / 10)).astype(np.uint8)[..., None].repeat(3, axis=2)
    assert media_analysis.frame_issue(blurred, lim) == "blurry" and media_analysis.frame_issue(bright[4], lim) is None


# ------------------------------------------------------------------ the dashboard's video path (POST /api/extractions)
def test_video_results_gain_frame_verdicts_and_overall(client, real_model, monkeypatch):  # noqa: F811
    outputs = iter([[Person((40, 40, 140, 400), "non_uniform", 0.1)], [],
                    [Person((40, 40, 140, 400), "uncertain", 0.5, "too small / far")],
                    [Person((40, 40, 140, 400), "uniform", 0.9), Person((300, 50, 400, 420), "non_uniform", 0.2)]])
    monkeypatch.setattr(detect, "classify_frame", lambda *a: next(outputs))
    j, run = run_job(client, {"random_seed": 31, "camera_id": "CAM-VERDICT"})
    c = client.get(f"/api/extractions/{j['id']}/uniform-compliance").json()
    got = [(r["verdict"]["verdict"], r["verdict"]["reason"]) for r in c["records"]]
    assert got == [("no", None), ("not_assessed", "no_person"), ("not_assessed", "upper_body_not_visible"), ("yes", None)]
    assert [r["frame_at_sec"] for r in c["records"]] == sorted(r["frame_at_sec"] for r in c["records"])
    assert c["overall_verdict"]["verdict"] == "yes" and c["overall_verdict"]["frames_with_uniform"] == 1
    assert {"row", "image_id", "processing_status", "evidence_url"} <= set(c["records"][0])   # existing fields kept
