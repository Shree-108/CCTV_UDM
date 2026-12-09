"""S3 cart batches: analyse the images / videos in a cart's folder training_bot/<MM-YYYY>/<DD-MM-YYYY>/<cart_id>/
and write the results to detection/.../<cart_id>/uniform-detection/ (backend/extraction/s3_batch.py)."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from backend.core import s3
from backend.core.auth import require_scan_key

router = APIRouter(prefix="/api/s3", dependencies=[Depends(require_scan_key)])   # X-API-Key = SCAN_API_KEY


def st(request: Request):
    return request.app.state.app_state


class ProcessIn(BaseModel):
    date: str = Field(description="Day folder, DD-MM-YYYY, e.g. 30-10-2026 (the month folder 10-2026 is derived)")
    carts: list[str] = Field(min_length=1, max_length=100, description="e.g. [\"54\", \"cart_50\"]; the S3 folder is the bare number")
    bucket: Optional[str] = Field(default=None, max_length=63, description="Default: SU_S3_BUCKET or ai-training-bot")
    threshold: Optional[float] = Field(default=None, ge=0.5, le=0.99, description="Detection threshold (default: Settings)")


@router.get("/status")
def s3_status(request: Request, bucket: Optional[str] = None):
    """Whether AWS credentials are present and the bucket is reachable (the credentials are never returned)."""
    return st(request).s3_batches.check(bucket or s3.bucket_name())


@router.post("/process", status_code=202)
def process(request: Request, body: ProcessIn):
    """Queue a batch: for each cart, every image / video in training_bot/<MM-YYYY>/<DD-MM-YYYY>/<cart_id>/ is
    analysed and its rows are appended to today's detection/<MM-YYYY>/<DD-MM-YYYY>/<cart_id>/uniform-detection/
    card<N>_YYYY_MM_DD.csv (+ images).
    Poll GET /api/s3/process/{id}."""
    runner = st(request).s3_batches
    try:
        day = s3.parse_day(body.date)
        carts = list(dict.fromkeys(s3.cart_name(c) for c in body.carts))
    except ValueError as e:
        raise HTTPException(422, str(e))
    bucket = (body.bucket or "").strip() or s3.bucket_name()
    check = runner.check(bucket)
    if not check["ok"]:
        raise HTTPException(503, check["message"])
    return runner.create(day, carts, bucket, body.threshold)


@router.get("/process")
def list_batches(request: Request):
    return {"batches": st(request).s3_batches.list()}


@router.get("/process/{bid}")
def get_batch(request: Request, bid: str):
    b = st(request).s3_batches.get(bid)
    if not b:
        raise HTTPException(404, "Batch not found")
    return b
