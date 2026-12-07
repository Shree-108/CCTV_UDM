"""Combine clothing evidence for the SAME person across the screenshots of ONE video (quick sampled analysis).

The screenshots are minutes apart, so there is no frame-to-frame tracker. Two people in different screenshots are
the same person only when BOTH hold:
  * same place      - their person boxes overlap (IoU >= MIN_IOU): staff stay at the counter / till;
  * same clothing   - the colour distribution of the analysed shirt region matches
                      (Bhattacharyya distance of H-S + V histograms <= MAX_DIST).
Matching is one-to-one per pair of screenshots (closest clothing first); groups are built transitively.

Evidence is only ever MOVED to an inconclusive screenshot, never invented:
  * a person the classifier could not decide on (label uncertain) takes the group's decision only when the group
    has confident decisions of ONE kind (no uniform-vs-non_uniform conflict), and when this screenshot's own
    classifier output, if there is one, leans the same way (P of the decided class > P of the other);
  * the person keeps its own P(uniform) - the CSV confidence score stays the model's output on THIS screenshot
    (blank when the shirt could not be classified here);
  * person_reason says which screenshot(s) supplied the decision and why this one alone was inconclusive.
Confident decisions are never changed.
"""
from __future__ import annotations

import cv2
import numpy as np

MIN_IOU = 0.30
MAX_DIST = 0.35
WINDOW = 3                      # compare each screenshot with the next 3 (all of them in a 4-screenshot job)
JUDGED = ("uniform", "non_uniform")


def region_of(p) -> tuple[int, int, int, int]:
    """The analysed shirt region, or the middle of the person box when the shirt was not located."""
    if p.extra.get("shirt_box"):
        return tuple(int(v) for v in p.extra["shirt_box"])
    x1, y1, x2, y2 = p.box
    w, h = x2 - x1, y2 - y1
    return int(x1 + 0.2 * w), int(y1 + 0.3 * h), int(x2 - 0.2 * w), int(y1 + 0.75 * h)


def descriptor(img: np.ndarray, p) -> np.ndarray | None:
    H, W = img.shape[:2]
    x1, y1, x2, y2 = region_of(p)
    crop = img[max(0, y1):min(H, y2), max(0, x1):min(W, x2)]
    if crop.shape[0] < 8 or crop.shape[1] < 8:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hs = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256]).flatten()
    v = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()
    d = np.concatenate([hs / max(hs.sum(), 1), v / max(v.sum(), 1)]).astype(np.float32)
    return d / d.sum()


def distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def groups(frames: list[dict]) -> list[list[tuple[int, int]]]:
    """frames[i] = {"people": [...], "desc": [descriptor or None per person]}. Returns groups of
    (frame index, person index) with 2+ members."""
    parent: dict[tuple[int, int], tuple[int, int]] = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(frames)):
        for j in range(i + 1, min(len(frames), i + 1 + WINDOW)):
            cand = []
            for a, (pa, da) in enumerate(zip(frames[i]["people"], frames[i]["desc"])):
                for b, (pb, db) in enumerate(zip(frames[j]["people"], frames[j]["desc"])):
                    if da is None or db is None or iou(pa.box, pb.box) < MIN_IOU:
                        continue
                    dist = distance(da, db)
                    if dist <= MAX_DIST:
                        cand.append((dist, a, b))
            used_a, used_b = set(), set()
            for _, a, b in sorted(cand):
                if a not in used_a and b not in used_b:
                    used_a.add(a); used_b.add(b)
                    parent[find((i, a))] = find((j, b))
    out: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for x in list(parent):
        out.setdefault(find(x), []).append(x)
    return [sorted(g) for g in out.values() if len(g) > 1]


def share_evidence(frames: list[dict]) -> set[int]:
    """Resolve inconclusive people from the confident decisions of the same person in other screenshots.
    frames[i] also carries "when" (the screenshot's video timestamp). Returns the indices of changed frames."""
    changed: set[int] = set()
    for g in groups(frames):
        members = [(fi, frames[fi]["people"][pi]) for fi, pi in g]
        decided = {p.label for _, p in members if p.label in JUDGED}
        if len(decided) != 1:
            continue                                     # nothing confident, or a conflict: leave as it is
        label = decided.pop()
        other = "non_uniform" if label == "uniform" else "uniform"
        sources = sorted({frames[fi]["when"] for fi, p in members if p.label == label})
        for fi, p in members:
            if p.label != "uncertain":
                continue
            probs = p.extra.get("probs")
            if probs and probs.get(label, 0.0) <= probs.get(other, 0.0):
                continue                                 # this screenshot's own evidence points the other way
            why = p.reason or "low confidence"
            p.extra["evidence_from"] = sources
            p.label = label
            p.conf = float(probs.get(label, 0.0)) if probs else 0.0
            p.reason = (f"this screenshot alone was inconclusive ({why}); the same person in the same clothing "
                        f"was judged in the screenshot(s) at {', '.join(sources)}")
            changed.add(fi)
    return changed
