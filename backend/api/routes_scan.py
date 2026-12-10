"""POST /api/v1/scan - scan one day in S3 and run uniform detection on every cart's selfie images.

    curl --location 'http://127.0.0.1:8010/api/v1/scan' --header 'Content-Type: application/json'          --header "X-API-Key: $SCAN_API_KEY" --data '{"date": "2026-12-09"}'

Reads   s3://ai-training-bot/training_bot/<MM-YYYY>/<DD-MM-YYYY>/<cart_id>/   - ONLY images whose file name contains
        "selfie" (counter_ / front_ / left_ / right_ images and any other file are never read)
Writes  s3://ai-training-bot/detection/<MM-YYYY>/<DD-MM-YYYY>/<cart_id>/uniform-detection/
            card<N>_YYYY_MM_DD.csv            one row per selfie (appended; earlier rows never changed)
            card<N>_YYYY_MM_DD_pic<K>.jpg     the annotated result image of row pic<K>
        under the SCANNED day. Same backend and S3BatchRunner as POST /api/s3/process
(backend/extraction/s3_batch.py). Selfies already scanned are skipped, so scanning the same day again only adds
new ones. Runs in the background: poll GET /api/v1/scan/{id}.
POST needs header X-API-Key = SCAN_API_KEY (it writes to S3); the read-only GET does not.
"""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from backend.core import s3
from backend.core.auth import require_scan_key

router = APIRouter(prefix="/api/v1")


class ScanIn(BaseModel):
    date: str = Field(description="The day to scan, YYYY-MM-DD (e.g. 2026-12-08); DD-MM-YYYY is accepted too")
    carts: Optional[list[str]] = Field(default=None, max_length=500,
                                       description="Only these carts (e.g. [\"54\"]); default: every cart folder of the day")
    threshold: Optional[float] = Field(default=None, ge=0.5, le=0.99, description="Detection threshold (default: Settings)")


def runner(request: Request):
    return request.app.state.app_state.s3_batches


@router.post("/scan", status_code=202, dependencies=[Depends(require_scan_key)])   # X-API-Key = SCAN_API_KEY
def scan(request: Request, body: ScanIn):
    r = runner(request)
    try:
        day = s3.parse_scan_day(body.date)
        wanted = list(dict.fromkeys(s3.cart_name(c) for c in body.carts)) if body.carts else None
    except ValueError as e:
        raise HTTPException(422, str(e))
    bucket = s3.bucket_name()
    check = r.check(bucket)
    if not check["ok"]:
        raise HTTPException(503, check["message"])
    folder = f"s3://{bucket}/{s3.day_prefix(day)}"
    try:
        found = s3.list_carts(r.client_factory(), bucket, day)
    except Exception as e:  # noqa: BLE001 - S3 errors carry no credentials
        raise HTTPException(502, f"Could not list {folder}: {e}")
    carts = [c for c in found if wanted is None or c in wanted]
    if not carts:
        missing = f" (asked for {', '.join(s3.card_number(c) for c in wanted)})" if wanted else ""
        raise HTTPException(404, f"No cart folders found in {folder}{missing}")
    batch = r.create(day, carts, bucket, body.threshold, skip_scanned=True, kind="scan")
    return batch | {"poll": f"/api/v1/scan/{batch['id']}"}


@router.get("/scan/{bid}")
def get_scan(request: Request, bid: str):
    """A scan's progress / result. Read-only, so no X-API-Key: only starting a scan (POST) writes to S3."""
    b = runner(request).get(bid)
    if not b:
        raise HTTPException(404, "Scan not found")
    return b
