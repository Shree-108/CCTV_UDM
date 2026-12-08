"""POST /api/analyze/media - standalone API: one image or one short video -> uniform verdict.
See backend/analysis/media_analysis.py. The existing endpoints (POST /api/media, /api/analyses, /api/extractions)
are unchanged; this one calls the same image analysis (runner.start_analysis -> pipeline.analyze_image)."""
from __future__ import annotations

import hashlib
import hmac
import os
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from backend.analysis import media_analysis
from backend.analysis.media import kind_of, new_upload_path
from backend.api.routes import analysis_detail, st
from backend.core import s3



def require_api_key(x_api_key: Optional[str] = Header(None)) -> None:
    """Every /api/analyze/media route needs the X-API-Key header = ANALYZE_MEDIA_API_KEY from .env (read per request).
    Without a configured key the routes refuse every request."""
    expected = os.environ.get("ANALYZE_MEDIA_API_KEY", "").strip()
    if not expected:
        raise HTTPException(503, "This API is switched off: ANALYZE_MEDIA_API_KEY is not set in .env.")
    if not x_api_key or not hmac.compare_digest(x_api_key.strip().encode(), expected.encode()):
        raise HTTPException(401, "Missing or wrong X-API-Key header.")


router = APIRouter(prefix="/api", dependencies=[Depends(require_api_key)])


def _reply(out: dict) -> JSONResponse:
    """502 when the analysis finished but its S3 upload failed (the body still has the result and the retry
    endpoint), so a caller that only checks the status code notices; 200 otherwise."""
    return JSONResponse(out, status_code=502 if out["s3"].get("state") == "failed" else 200)


async def _receive(file: UploadFile, path, limit_mb: float, kind: str) -> tuple[int, str]:
    """Stream the upload to `path`; refused as soon as it passes the limit (nothing half-written is kept)."""
    limit, size, digest = int(limit_mb * 2 ** 20), 0, hashlib.sha256()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "wb") as f:
            while chunk := await file.read(2 ** 20):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, f"This {kind} is larger than {limit_mb:g} MB, the limit for {kind}s.")
                f.write(chunk)
                digest.update(chunk)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return size, digest.hexdigest()


@router.post("/analyze/media")
async def analyze_media(request: Request, file: UploadFile = File(...), card_id: Optional[int] = Form(None),
                        captured_date: Optional[str] = Form(None, description="DD-MM-YYYY; default today (Asia/Kolkata)"),
                        seed: Optional[int] = Form(None, description="frame choice of a video, for a repeatable run")):
    name = file.filename or ""
    kind = kind_of(name)
    if not kind:
        raise HTTPException(415, "Please choose an image (JPG, JPEG, PNG, WEBP) or a video (MP4, MOV, AVI, MKV, WEBM).")
    try:
        if captured_date:
            s3.parse_day(captured_date)
        if card_id is not None:
            media_analysis.check_card(card_id)
    except ValueError as e:
        raise HTTPException(422, str(e))
    lim = media_analysis.limits()
    path = new_upload_path(name)
    size, sha = await _receive(file, path, lim["max_image_mb" if kind == "image" else "max_video_mb"], kind)
    try:
        return _reply(await run_in_threadpool(media_analysis.run, st(request), path, name, kind, size, sha,
                                              lambda aid: analysis_detail(request, aid),
                                              card_id=card_id, captured_date=captured_date, seed=seed))
    except media_analysis.Rejected as e:
        raise HTTPException(e.status, str(e))


@router.get("/analyze/media/{mid}")
def get_media_analysis(mid: str):
    doc = media_analysis.load(mid)
    if not doc:
        raise HTTPException(404, "Media analysis not found")
    return media_analysis.public(doc)


class RetryIn(BaseModel):
    card_id: Optional[int] = None


@router.post("/analyze/media/{mid}/s3/retry")
async def retry_media_analysis_s3(request: Request, mid: str, body: RetryIn | None = None):
    """Upload (again) the rows and annotated images of a media analysis whose S3 output failed or had no Card ID."""
    doc = media_analysis.load(mid)
    if not doc:
        raise HTTPException(404, "Media analysis not found")
    card_id = body.card_id if body else None
    if card_id is not None:
        try:
            media_analysis.check_card(card_id)
        except ValueError as e:
            raise HTTPException(422, str(e))
    try:
        return _reply(await run_in_threadpool(media_analysis.upload, st(request), doc, card_id))
    except media_analysis.Rejected as e:
        raise HTTPException(e.status, str(e))
