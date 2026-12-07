"""GET /api/dashboard - the consolidated Result Dashboard (backend/extraction/dashboard.py)."""
from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, Query, Request

from backend.extraction.dashboard import dashboard

router = APIRouter(prefix="/api")


@router.get("/dashboard")
def get_dashboard(request: Request, date: Optional[str] = Query(default=None, max_length=10),
                  type: Optional[Literal["image", "video"]] = None):
    """Image and video analyses with persons wearing / not wearing the uniform and compliance %.
    `date` = analysis date (YYYY-MM-DD, Asia/Kolkata); omitted = all dates."""
    return dashboard(request.app.state.app_state.db, date or None, type)


@router.get("/dashboard/items/{item_id}")
def get_dashboard_item(request: Request, item_id: str):
    """One analysis (image analysis id or video job id) in the dashboard's terms - polled by the analysis pages."""
    for it in dashboard(request.app.state.app_state.db)["items"]:
        if it["id"] == item_id:
            return it
    raise HTTPException(404, "Analysis not found")
