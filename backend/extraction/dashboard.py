"""The consolidated Result Dashboard: every image and video analysis, counted in PERSONS.

One item per analysis (newest first), from the persisted records only - nothing is estimated:
  image          analyses table (kind image): each detected person once
  video          quick sampled analysis (extractions + their latest detection run): the same person seen in several
                 screenshots is counted ONCE - detection_results.csv `person_track` links them
                 (backend/extraction/associate.py: same place + same clothing); the person's decision is the
                 majority of their screenshots (ties: their mean P(uniform) against the decision threshold).
                 Runs recorded before person linking existed have no `person_track`: their persons are the most
                 people judged in any single screenshot (`counting` says so), never the sum over screenshots.
  video (full)   analyses table (kind video): tracked people, already counted once each by the tracker.

Persons are UNIFORM DETECTED or UNIFORM NOT DETECTED. A person whose upper body could not be seen at all (hidden,
too far, cut off) is not given a uniform status; they are reported as `not_assessed` (an assessment-quality figure),
never as compliant or non-compliant. Compliance % = wearing / (wearing + not wearing).
Dates are the analysis date in Asia/Kolkata.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from backend.core.s3 import IST

from backend.database.db import DB
from backend.extraction.results import latest_run, results_rows

JUDGED = {"uniform_shirt": "uniform", "not_uniform": "non_uniform"}


def ist_date(iso: str | None) -> str:
    if not iso:
        return ""
    try:
        return datetime.fromisoformat(iso).astimezone(IST).date().isoformat()
    except ValueError:
        return iso[:10]


def today() -> str:
    return datetime.now(IST).date().isoformat()


def _pct(u: int, n: int) -> float | None:
    return round(100.0 * u / n, 1) if n else None


def video_people(rows: list[dict], threshold: float = 0.5) -> dict:
    """Unique persons of one quick-analysis run from its detection_results rows."""
    people = [r for r in rows if r.get("detection_index") not in ("", None)]
    if not people:
        return {"persons": 0, "uniform": 0, "non_uniform": 0, "not_assessed": 0, "counting": "unique"}
    if all(r.get("person_track") for r in people):
        tracks: dict[str, list[dict]] = defaultdict(list)
        for r in people:
            tracks[r["person_track"]].append(r)
        n = Counter()
        for members in tracks.values():
            votes = Counter(JUDGED[m["detection_type"]] for m in members if m["detection_type"] in JUDGED)
            if not votes:
                n["not_assessed"] += 1
                continue
            if votes["uniform"] != votes["non_uniform"]:
                n[votes.most_common(1)[0][0]] += 1
                continue
            ps = [float(m["confidence"]) for m in members if m["detection_type"] in JUDGED and m.get("confidence")]
            n["uniform" if ps and sum(ps) / len(ps) >= threshold else "non_uniform"] += 1
        return {"persons": n["uniform"] + n["non_uniform"], "uniform": n["uniform"], "non_uniform": n["non_uniform"],
                "not_assessed": n["not_assessed"], "counting": "unique"}
    # recorded before person linking: the most people seen at once, per status
    per_img: dict[str, Counter] = defaultdict(Counter)
    for r in people:
        per_img[r["image_id"]][JUDGED.get(r["detection_type"], "not_assessed")] += 1
    u = max(c["uniform"] for c in per_img.values())
    nu = max(c["non_uniform"] for c in per_img.values())
    na = max(c["not_assessed"] for c in per_img.values())
    return {"persons": u + nu, "uniform": u, "non_uniform": nu, "not_assessed": na, "counting": "per_screenshot_max"}


def _item(**k) -> dict:
    k["compliance"] = _pct(k.get("uniform", 0), k.get("persons", 0))
    return k


def image_items(db: DB, limit: int = 500) -> list[dict]:
    out = []
    for kind in ("image", "video"):
        rows, _ = db.analyses(limit=limit, kind=kind)
        for a in rows:
            state = a["state"]
            status = "completed" if state == "done" else "processing" if state in ("queued", "running") else "failed"
            u, nu = int(a.get("uniformed") or 0), int(a.get("non_uniform") or 0)
            files = a.get("files") or {}
            ev = []
            if kind == "image" and files.get("annotated"):
                ev = [f"/api/analyses/{a['id']}/files/annotated"]
            elif files.get("keyframe"):
                ev = [f"/api/analyses/{a['id']}/files/keyframe"]
            out.append(_item(id=a["id"], type=kind, pipeline="full" if kind == "video" else "image",
                             created_at=a["created_at"], date=ist_date(a["created_at"]), name=a.get("filename") or "",
                             status=status, progress=float(a.get("progress") or 0), error=a.get("error"),
                             persons=u + nu if status == "completed" else 0, uniform=u if status == "completed" else 0,
                             non_uniform=nu if status == "completed" else 0,
                             not_assessed=int(a.get("uncertain") or 0) if status == "completed" else 0,
                             counting="unique", evidence=ev,
                             link=(f"/analysis/image?analysis={a['id']}" if kind == "image" else f"/analysis/video/full?analysis={a['id']}")))
    return out


def video_items(db: DB, limit: int = 500) -> list[dict]:
    out = []
    for e in db.extractions(limit=limit):
        run = latest_run(db, e["id"])
        bad = ("failed", "cancelled", "interrupted")
        if e["state"] in bad or (run and run["state"] in bad):
            status = "failed"
        elif run and run["state"] == "done":
            status = "completed"
        elif not run and e["state"] == "done":
            continue                                      # screenshots only, no uniform analysis requested
        else:
            status = "processing"
        progress = 0.5 * float(e.get("progress") or 0) + 0.5 * float((run or {}).get("progress") or 0)
        counts = {"persons": 0, "uniform": 0, "non_uniform": 0, "not_assessed": 0, "counting": "unique"}
        ev: list[str] = []
        if run and run["state"] == "done":
            rows = results_rows(run, e)
            thr = next((float(r["confidence_threshold"]) for r in rows if r.get("confidence_threshold")), 0.5)
            counts = video_people(rows, thr)
            seen = []
            for r in rows:
                if r.get("annotated_image_path") and r["image_id"] not in seen:
                    seen.append(r["image_id"])
                    ev.append(f"/api/detection-runs/{run['id']}/annotated/{Path(r['annotated_image_path']).name}")
        out.append(_item(id=e["id"], type="video", pipeline="sampled", created_at=e["created_at"],
                         date=ist_date(e["created_at"]), name=e.get("source_video") or "", status=status,
                         progress=round(min(1.0, progress), 3), error=(run or {}).get("error") or e.get("error"),
                         evidence=ev[:4], link=f"/analysis/video?job={e['id']}", **counts))
    return out


def dashboard(db: DB, date: str | None = None, kind: str | None = None) -> dict:
    items = sorted(image_items(db) + video_items(db), key=lambda x: x["created_at"], reverse=True)
    dates = sorted({i["date"] for i in items if i["date"]}, reverse=True)
    sel = [i for i in items if (not date or i["date"] == date) and (not kind or i["type"] == kind)]
    done = [i for i in sel if i["status"] == "completed"]
    tot = {k: sum(i[k] for i in done) for k in ("persons", "uniform", "non_uniform", "not_assessed")}
    return {"today": today(), "date": date or "", "dates": dates,
            "summary": tot | {"analyses": len(done), "images": sum(i["type"] == "image" for i in done),
                              "videos": sum(i["type"] == "video" for i in done),
                              "processing": sum(i["status"] == "processing" for i in sel),
                              "failed": sum(i["status"] == "failed" for i in sel),
                              "compliance": _pct(tot["uniform"], tot["persons"])},
            "items": sel}
