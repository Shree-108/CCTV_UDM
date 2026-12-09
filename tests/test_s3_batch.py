"""S3 cart batches (POST /api/s3/process) against an in-memory S3 stand-in: which keys are read, what
is written to detection/.../uniform-detection, and that missing credentials / failed analyses are reported, never hidden."""
import base64
import csv
import hashlib
import io
from datetime import date, datetime, time as clock
import time

import openpyxl
import pytest
from botocore.exceptions import ClientError, NoCredentialsError

from backend.core import s3
from backend.extraction import cart_report, detect
from tests.test_compliance_reports import Person
from tests.test_extraction import MEDIA
from tests.test_frame_detection import real_model  # noqa: F401  (fixture re-used)

HEADER = ["cart_id", "Store Name ", "Date ", "Time Stamp ", "img name ", "confidence score ", "remark (Example)"]
BUCKET = "ai-training-bot"
DAY = "training_bot/10-2026/30-10-2026"                                    # the input day folder


def out_prefix(card: int) -> str:
    """Output folder of the processing day (today, Asia/Kolkata) - never the input day."""
    t = s3.today()
    return f"detection/{t:%m-%Y}/{t:%d-%m-%Y}/{card}/uniform-detection/"


def local_sheet(batch_id: str, cart: str):
    """The cart batch's xlsx, which stays on local disk (only the CSV goes to S3)."""
    from backend.extraction.s3_batch import BATCHES
    ws = openpyxl.load_workbook(BATCHES / batch_id / cart / f"{cart}.xlsx").active
    return [[c.value for c in r] for r in ws.iter_rows()]


class FakeS3:
    def __init__(self, objects: dict[str, bytes], credentials: bool = True, bucket_exists: bool = True):
        self.objects, self.credentials, self.bucket_exists = dict(objects), credentials, bucket_exists
        self.content_types: dict[str, str] = {}
        self.checksums: dict[str, str] = {}
        self.puts: list[str] = []
        self.fail_put = lambda key: False

    def head_bucket(self, Bucket):
        if not self.credentials:
            raise NoCredentialsError()
        if not self.bucket_exists:
            raise ClientError({"Error": {"Code": "404"}}, "HeadBucket")

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        fake = self

        class Pager:
            def paginate(self, Bucket, Prefix, **kw):
                yield {"Contents": [{"Key": k} for k in fake.objects if k.startswith(Prefix)]}
        return Pager()

    def download_file(self, bucket, key, path):
        with open(path, "wb") as f:
            f.write(self.objects[key])

    def upload_file(self, path, bucket, key, ExtraArgs=None):
        with open(path, "rb") as f:
            self.objects[key] = f.read()
        self.content_types[key] = (ExtraArgs or {}).get("ContentType")

    def list_objects_v2(self, Bucket, Prefix="", MaxKeys=1000, **kw):
        keys = sorted(k for k in self.objects if k.startswith(Prefix))[:MaxKeys]
        return {"KeyCount": len(keys), "Contents": [{"Key": k, "Size": len(self.objects[k])} for k in keys]}

    def keys(self, prefix):
        return sorted(k for k in self.objects if k.startswith(prefix))

    # conditional PUT with a SHA-256 check and HEAD with checksums, as S3 does them (verified CSV uploads)
    def put_object(self, Bucket, Key, Body, ContentType, IfNoneMatch=None, IfMatch=None, ChecksumSHA256=None,
                   Metadata=None):
        if self.fail_put(Key):
            raise ClientError({"Error": {"Code": "InternalError", "Message": "S3 is down"}}, "PutObject")
        if IfNoneMatch == "*" and Key in self.objects:
            raise ClientError({"Error": {"Code": "PreconditionFailed"}}, "PutObject")
        if IfMatch is not None and (Key not in self.objects or self.etag(Key) != IfMatch):
            raise ClientError({"Error": {"Code": "PreconditionFailed" if Key in self.objects else "NoSuchKey"}},
                              "PutObject")
        data = Body if isinstance(Body, bytes) else Body.read()
        if ChecksumSHA256 != base64.b64encode(hashlib.sha256(data).digest()).decode():
            raise ClientError({"Error": {"Code": "BadDigest"}}, "PutObject")
        self.objects[Key], self.checksums[Key], self.content_types[Key] = data, ChecksumSHA256, ContentType
        self.puts.append(Key)

    def etag(self, key):
        return '"' + hashlib.md5(self.objects[key]).hexdigest() + '"'

    def get_object(self, Bucket, Key):
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        return {"Body": io.BytesIO(self.objects[Key]), "ETag": self.etag(Key)}

    def head_object(self, Bucket, Key, ChecksumMode=None):
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        h = {"ContentLength": len(self.objects[Key])}
        if Key in self.checksums:
            h["ChecksumSHA256"] = self.checksums[Key]
        return h


@pytest.fixture(autouse=True)
def scan_key(client, monkeypatch):
    """/api/s3/process and /api/v1/scan need X-API-Key = SCAN_API_KEY (conftest sets it)."""
    monkeypatch.setitem(client.headers, "X-API-Key", "test-scan-key")      # removed again after the test


@pytest.fixture()
def fake_s3(client, monkeypatch):
    def install(fake):
        monkeypatch.setattr(client.app.state.app_state.s3_batches, "client_factory", lambda: fake)
        return fake
    return install


def wait_batch(client, bid, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        b = client.get(f"/api/s3/process/{bid}").json()
        if b["state"] not in ("queued", "running"):
            return b
        time.sleep(0.25)
    raise AssertionError("batch did not finish")


def test_paths_and_validation(client, fake_s3):
    from datetime import date
    d = s3.parse_day("30-10-2026")
    assert s3.input_prefix(d, "cart_78") == "training_bot/10-2026/30-10-2026/78/"
    assert s3.output_prefix(d, "cart_78") == "detection/10-2026/30-10-2026/78/uniform-detection/"
    assert s3.daily_csv_key(date(2026, 11, 8), "cart_50") == "detection/11-2026/08-11-2026/50/uniform-detection/card50_2026_11_08.csv"
    assert d == date(2026, 10, 30) and s3.cart_name("78") == "cart_78" and s3.cart_name("cart_46") == "cart_46"
    fake_s3(FakeS3({}))
    assert client.post("/api/s3/process", json={"date": "2026-10-30", "carts": ["cart_78"]}).status_code == 422
    assert client.post("/api/s3/process", json={"date": "30-10-2026", "carts": ["../x"]}).status_code == 422
    assert client.post("/api/s3/process", json={"date": "30-10-2026", "carts": []}).status_code == 422


def test_missing_credentials_are_reported(client, fake_s3):
    fake_s3(FakeS3({}, credentials=False))
    st = client.get("/api/s3/status").json()
    assert st["ok"] is False and st["credentials"] is False and "AWS_ACCESS_KEY_ID" in st["message"]
    r = client.post("/api/s3/process", json={"date": "30-10-2026", "carts": ["cart_78"]})
    assert r.status_code == 503 and "No AWS credentials" in r.json()["detail"]
    fake_s3(FakeS3({}, bucket_exists=False))
    r = client.post("/api/s3/process", json={"date": "30-10-2026", "carts": ["cart_78"]})
    assert r.status_code == 503 and "does not exist" in r.json()["detail"]


def _rec(types, scores=None, status="ok"):
    scores = scores or [None] * len(types)
    return {"processing_status": status, "people": [{"type": t, "confidence": c} for t, c in zip(types, scores)]}


def test_report_wording_and_score():
    u, n, q = "uniform_shirt", "not_uniform", "uncertain"
    assert cart_report.remark(_rec([u])) == "person1 wearing the dress"
    assert cart_report.remark(_rec([n])) == "person1 not wearing the dress"
    assert cart_report.remark(_rec([])) == "no person detected in frame"
    assert cart_report.remark(_rec([u, u])) == "both persons are wearing the dress"
    assert cart_report.remark(_rec([u, u, u])) == "all 3 persons are wearing the dress"
    assert cart_report.remark(_rec([u, n, u])) == "person2 is not wearing the dress, others wearing"
    assert cart_report.remark(_rec([n, n, u])) == "person1 and person2 are not wearing the dress, others wearing"
    assert cart_report.remark(_rec([u, q])) == "person2 needs manual review, others wearing"   # never "not wearing"
    assert cart_report.remark(_rec([], status="failed")).startswith("uniform status could not be determined")
    assert cart_report.score(_rec([u, n], [0.9, 0.1])) == 50
    assert cart_report.score(_rec([])) == 0 and cart_report.score(_rec([], status="detection_failed")) is None
    assert cart_report.recording_start("20261029_20261029183009_20261029183120_183009.mp4") == "2026-10-29T18:30:09"
    assert cart_report.recording_start("video1.mp4") is None
    assert cart_report.cart_id("cart_50") == 50 and cart_report.store_name("cart_50") == "IOCL Khandwa naka"


def sheet(fake, key):
    ws = openpyxl.load_workbook(io.BytesIO(fake.objects[key])).active
    return [[c.value for c in r] for r in ws.iter_rows()]


def test_cart_batch_end_to_end(client, real_model, fake_s3, monkeypatch):  # noqa: F811
    monkeypatch.setattr(detect, "classify_frame", lambda *a: [Person((100, 80, 220, 460), "uniform", 0.9),
                                                              Person((300, 50, 400, 420), "non_uniform", 0.1)])
    video = (MEDIA / "dvr_grid.mp4").read_bytes()
    timed = "20261029_20261029183009_20261029183120_183009.mp4"
    fake = fake_s3(FakeS3({f"{DAY}/50/": b"",                    # folder placeholder
                           f"{DAY}/50/video1.mp4": video,          # no recording time in the name
                           f"{DAY}/50/{timed}": video,
                           f"{DAY}/50/notes.txt": b"hello",
                           f"{DAY}/46/cam1.mp4": video}))          # a cart that was not asked for
    r = client.post("/api/s3/process", json={"date": "30-10-2026", "carts": ["50", "cart_78"]})
    assert r.status_code == 202, r.text
    b = wait_batch(client, r.json()["id"])
    assert b["state"] == "done" and [c["cart"] for c in b["carts"]] == ["cart_50", "cart_78"]
    c50, c78 = b["carts"]
    out = out_prefix(50)
    daily = s3.daily_csv_key(s3.today(), "cart_50")
    assert c50["state"] == "done" and c50["report"] == f"s3://{BUCKET}/{daily}"
    assert c50["summary"] == {"files": 3, "analysed": 2, "failed": 0, "skipped": 1, "screenshots": 8}
    assert c78["state"] == "failed" and "No files found" in c78["error"]
    # today's CSV (both videos' rows appended) + a detection image per CSV row; the xlsx stays local
    videos = [f for f in c50["files"] if f["state"] == "done"]
    assert len(videos) == 2 and all(f["s3_csv"] == f"s3://{BUCKET}/{daily}" for f in videos)
    stem = daily.rsplit(".", 1)[0]
    assert fake.keys(out) == sorted([daily] + [f"{stem}_pic{i}.jpg" for i in range(1, 9)])
    assert not fake.keys("cart50")
    assert not fake.keys("detection/10-2026/30-10-2026/")   # nothing under the input day          # nothing in the input day's folder
    header_csv, *csv_rows = list(csv.reader(io.StringIO(fake.objects[daily].decode())))
    assert header_csv == HEADER and len(csv_rows) == 8 and all(r[5] == "50" for r in csv_rows)
    assert [r[4] for r in csv_rows] == [f"pic{i}" for i in range(1, 9)]
    assert not fake.keys(out_prefix(46)) and not fake.keys(out_prefix(78))

    header, *rows = local_sheet(b["id"], "cart_50")
    assert header == HEADER and len(rows) == 8
    timed_rows, untimed = rows[:4], rows[4:]                  # known recording times first, in time order
    for i, (cid, store, day, t, img, score, remark) in enumerate(rows, 1):
        assert (cid, store, img, score) == (50, "IOCL Khandwa naka", f"pic{i}", 50)
        assert remark == f"{i}. person2 is not wearing the dress, others wearing"
    for row in timed_rows:                                    # date and clock time from the file name
        assert row[2] == datetime(2026, 10, 29) and isinstance(row[3], clock) and row[3] >= clock(18, 30, 9)
    assert [r[3] for r in timed_rows] == sorted(r[3] for r in timed_rows)
    for row in untimed:                                       # unknown recording time: never invented
        assert row[2] is None and row[3].startswith("video 00:")
    ext = client.get(f"/api/extractions/{c50['files'][0]['extraction_id']}").json()
    assert ext["source"] == "s3" and ext["store_id"] == "cart_50"


def test_failed_analysis_is_not_non_uniform(client, fake_s3):
    """Without trained weights detection is refused: the screenshots are listed with a blank score."""
    fake = fake_s3(FakeS3({f"{DAY}/9/cam1.mp4": (MEDIA / "dvr_grid.mp4").read_bytes()}))
    b = wait_batch(client, client.post("/api/s3/process", json={"date": "30-10-2026", "carts": ["cart_9"]}).json()["id"])
    (c,) = b["carts"]
    assert c["files"][0]["state"] == "failed" and "weights not found" in c["files"][0]["error"]
    assert not fake.keys(out_prefix(9)) and c["report"] is None        # nothing uploaded: no CSV for a failed run
    header, *rows = local_sheet(b["id"], "cart_9")
    assert rows and all(r[1] is None and r[5] is None and "could not be determined" in r[6] for r in rows)
