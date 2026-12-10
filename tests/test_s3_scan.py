"""POST /api/v1/scan against the in-memory S3 stand-in: every cart folder of
s3://ai-training-bot/training_bot/<MM-YYYY>/<DD-MM-YYYY>/<cart_id>/ is found, ONLY its selfie images are read,
their rows and result images go to detection/<MM-YYYY>/<DD-MM-YYYY>/<cart_id>/uniform-detection/ (the scanned
day), and a second scan of the same day only adds new selfies."""
import csv
import io
import time
from datetime import date

import pytest

from backend.core import s3
from backend.extraction import detect, s3_batch
from tests.test_compliance_reports import Person
from tests.test_extraction import MEDIA
from tests.test_frame_detection import real_model  # noqa: F401  (fixture re-used)
from tests.test_s3_batch import BUCKET, HEADER, FakeS3, fake_s3, out_prefix, scan_key  # noqa: F401  (fixture re-used)

SCAN_DAY = "training_bot/12-2026/08-12-2026"


@pytest.fixture()
def ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(s3_batch, "LEDGER", tmp_path / "scanned.jsonl")


def wait_scan(client, bid, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        b = client.get(f"/api/v1/scan/{bid}").json()
        if b["state"] not in ("queued", "running"):
            return b
        time.sleep(0.25)
    raise AssertionError("scan did not finish")


OUT_DAY = "detection/12-2026/08-12-2026"                  # results: the scanned day, not today


def daily_rows(fake, cart):
    key = s3.daily_csv_key(date(2026, 12, 8), cart)
    return list(csv.reader(io.StringIO(fake.objects[key].decode())))


def test_layout_helpers():
    d = date(2026, 12, 9)
    assert s3.bucket_name() == "ai-training-bot"
    assert s3.cart_prefix(d, "cart_54") == s3.input_prefix(d, "54") == "training_bot/12-2026/09-12-2026/54/"
    assert s3.output_prefix(d, "cart_54") == "detection/12-2026/09-12-2026/54/uniform-detection/"
    assert s3.daily_csv_key(d, "cart_54") == "detection/12-2026/09-12-2026/54/uniform-detection/card54_2026_12_09.csv"
    assert s3.parse_scan_day("2026-12-08") == s3.parse_scan_day("08-12-2026") == date(2026, 12, 8)
    assert s3.is_selfie("a/54/selfie_8e0853bb78a3dc56.jpg") and s3.is_selfie("SELFIE.PNG")
    assert not s3.is_selfie("a/54/counter_f98.jpg") and not s3.is_selfie("a/54/selfie_notes.txt")
    fake = FakeS3({f"{SCAN_DAY}/54/a.jpg": b"", f"{SCAN_DAY}/54/sub/x.csv": b"",
                   f"{SCAN_DAY}/7/b.jpg": b"", f"{SCAN_DAY}/notes/": b"", "training_bot/12-2026/09-12-2026/9/c.jpg": b""})
    assert s3.list_carts(fake, BUCKET, date(2026, 12, 8)) == ["cart_7", "cart_54"]
    assert s3.input_keys(fake, BUCKET, date(2026, 12, 8), "cart_54") == [f"{SCAN_DAY}/54/a.jpg"]


def test_scan_routes_need_the_api_key(client, fake_s3, ledger, monkeypatch):
    fake = fake_s3(FakeS3({f"{SCAN_DAY}/54/selfie_a.jpg": b"x"}))
    for method, url, body in (("post", "/api/v1/scan", {"date": "2026-12-08"}),
                              ("post", "/api/s3/process", {"date": "08-12-2026", "carts": ["54"]}),
                              ("get", "/api/s3/status", None), ("get", "/api/s3/process", None)):
        call = getattr(client, method)
        kw = {"json": body} if body else {}
        assert call(url, headers={"X-API-Key": "wrong"}, **kw).status_code == 401, url
        monkeypatch.delitem(client.headers, "X-API-Key")
        assert call(url, **kw).status_code == 401, url
        monkeypatch.setitem(client.headers, "X-API-Key", "test-scan-key")
    monkeypatch.setenv("SCAN_API_KEY", "")
    assert client.post("/api/v1/scan", json={"date": "2026-12-08"}).status_code == 503      # switched off
    assert fake.puts == []                                                                  # nothing written


def test_scan_result_is_readable_without_the_key(client, fake_s3, ledger, monkeypatch):
    fake_s3(FakeS3({f"{SCAN_DAY}/54/notes.txt": b"x"}))
    bid = client.post("/api/v1/scan", json={"date": "2026-12-08"}).json()["id"]           # started WITH the key
    monkeypatch.delitem(client.headers, "X-API-Key")
    r = client.get(f"/api/v1/scan/{bid}")                                                  # read WITHOUT it
    assert r.status_code == 200 and r.json()["id"] == bid
    assert client.get("/api/v1/scan/nope").status_code == 404


def test_scan_validation(client, fake_s3, ledger):
    fake_s3(FakeS3({}))
    assert client.post("/api/v1/scan", json={"date": "08/12/2026"}).status_code == 422
    r = client.post("/api/v1/scan", json={"date": "2026-12-08"})
    assert r.status_code == 404 and f"s3://{BUCKET}/{SCAN_DAY}/" in r.json()["detail"]
    assert client.get("/api/v1/scan/nope").status_code == 404
    fake_s3(FakeS3({}, credentials=False))
    assert client.post("/api/v1/scan", json={"date": "2026-12-08"}).status_code == 503


def test_scan_reads_only_selfies(client, real_model, fake_s3, ledger, monkeypatch):  # noqa: F811
    monkeypatch.setattr(detect, "classify_frame", lambda *a: [Person((100, 80, 220, 460), "uniform", 0.9)])
    jpg = (MEDIA / "store_uniform.jpg").read_bytes()
    fake = fake_s3(FakeS3({f"{SCAN_DAY}/54/selfie_a1.jpg": jpg,
                           f"{SCAN_DAY}/54/selfie_c3.jpg": b"not an image",
                           f"{SCAN_DAY}/54/counter_x.jpg": jpg,                 # not a selfie: never read
                           f"{SCAN_DAY}/54/front_x.jpg": jpg,
                           f"{SCAN_DAY}/54/clip.mp4": b"video",
                           f"{SCAN_DAY}/54/old/selfie_old.jpg": jpg,            # a subfolder: never read
                           f"{SCAN_DAY}/7/selfie_d4.jpg": jpg,
                           f"{SCAN_DAY}/8/counter_only.jpg": jpg}))             # no selfie in this cart
    downloads = []
    real_download = fake.download_file
    fake.download_file = lambda b, k, p: (downloads.append(k), real_download(b, k, p))
    r = client.post("/api/v1/scan", json={"date": "2026-12-08"})
    assert r.status_code == 202, r.text
    assert r.json()["poll"] == f"/api/v1/scan/{r.json()['id']}"
    b = wait_scan(client, r.json()["id"])
    assert b["state"] == "done" and b["kind"] == "scan"
    assert [c["cart"] for c in b["carts"]] == ["cart_7", "cart_8", "cart_54"]
    c7, c8, c54 = b["carts"]
    assert sorted(downloads) == [f"{SCAN_DAY}/54/selfie_a1.jpg", f"{SCAN_DAY}/54/selfie_c3.jpg", f"{SCAN_DAY}/7/selfie_d4.jpg"]
    assert c8["state"] == "failed" and "No selfie image" in c8["error"]
    assert [f["name"] for f in c54["files"]] == ["selfie_a1.jpg", "selfie_c3.jpg"]
    assert c54["summary"] == {"files": 2, "analysed": 1, "failed": 1, "skipped": 0, "screenshots": 2}
    assert c54["report"] == f"s3://{BUCKET}/{OUT_DAY}/54/uniform-detection/card54_2026_12_08.csv"

    header, *rows = daily_rows(fake, "cart_54")
    assert header == HEADER and [r[4] for r in rows] == ["pic1", "pic2"]
    assert all(r[2] == "08-12-2026" and r[3] == "" for r in rows)     # day folder; a photo has no clock time
    (good,) = [r for r in rows if r[5]]
    assert good[5] == "90" and "wearing the dress" in good[6]
    (bad,) = [r for r in rows if not r[5]]                             # unreadable: blank score, never non-uniform
    assert "could not be determined" in bad[6]
    assert fake.keys(f"{OUT_DAY}/54/") == [f"{OUT_DAY}/54/uniform-detection/card54_2026_12_08{s}"
                                          for s in (".csv", "_pic1.jpg", "_pic2.jpg")]
    assert not [k for k in fake.objects if k.startswith("training_bot/") and "uniform-detection" in k]

    # the same day again: nothing new -> nothing appended; a new selfie -> only its row
    again = wait_scan(client, client.post("/api/v1/scan", json={"date": "2026-12-08", "carts": ["54"]}).json()["id"])
    assert [c["cart"] for c in again["carts"]] == ["cart_54"] and again["carts"][0]["state"] == "failed"
    assert all(f["state"] == "skipped" for f in again["carts"][0]["files"])
    assert len(daily_rows(fake, "cart_54")) == 3
    fake.objects[f"{SCAN_DAY}/54/selfie_e5.jpg"] = jpg
    fake.objects[f"{SCAN_DAY}/54/left_e5.jpg"] = jpg
    third = wait_scan(client, client.post("/api/v1/scan", json={"date": "2026-12-08", "carts": ["54"]}).json()["id"])
    assert third["carts"][0]["summary"]["analysed"] == 1
    assert [r[4] for r in daily_rows(fake, "cart_54")[1:]] == ["pic1", "pic2", "pic3"]
