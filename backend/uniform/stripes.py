"""Uniform-specific evidence on a shirt crop: black-and-white colour + VERTICAL stripe pattern.

The prescribed uniform is a black-and-white, vertically striped shirt / T-shirt. Neither colour nor pattern alone is
enough, so both are measured explicitly and independently of the CNN:

  colour   achromatic   share of shirt pixels without colour (black / white / grey, CCTV colour cast tolerated)
           bw_balance   share of the smaller of the two luminance clusters (Otsu): a plain shirt has ~0, stripes ~0.3-0.5
           bw_contrast  separation of the dark and light clusters relative to their spread
  pattern  energy       gradient energy (plain shirts are low)
           stripe_power share of the luminance-profile spectrum held by the strongest stripe frequency, measured across
                        the dominant stripe direction - regular stripes ~0.3-0.7, prints / folds / noise low
           along_axis   share of gradient energy whose stripes run ALONG the body axis (within 30 deg)  -> vertical stripes
           across_axis  share whose stripes run ACROSS the body axis (within 30 deg)                 -> horizontal stripes
           crossed      energy in the orientation 90 deg from the dominant one / dominant energy: checks ~1, stripes low
           coherence    orientation coherence of the gradients (structure tensor): stripes high, prints low

The body axis is image-vertical for a standing person; for seated / leaning / bending people it comes from the pose
keypoints (shoulders -> hips), so the stripes of a uniform worn by someone leaning over the counter still count as
vertical, and horizontal stripes on the same person do not.

`features(crop, axis_deg)` is used both at inference (backend/uniform/classifier.py) and by the fusion fitting /
evaluation script (training/fusion_fit.py), so the two always match.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

SIZE = 128                         # analysis resolution of the shirt crop
PAD_GREY = 114                     # letterbox padding of garment crops (backend/uniform/garment.py)
FEATURES = ("achromatic", "bw_balance", "bw_contrast", "energy", "stripe_power", "along_axis", "across_axis",
            "crossed", "coherence")


def _content_mask(img: np.ndarray) -> np.ndarray:
    """Pixels that are not letterbox padding, restricted to the central chest area (sleeves / background at the sides
    and the collar / belt are less reliable)."""
    h, w = img.shape[:2]
    pad = (np.abs(img.astype(np.int16) - PAD_GREY).sum(axis=2) < 6)
    m = ~pad
    ys, xs = np.where(m)
    if ys.size == 0:
        return m
    y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    core = np.zeros_like(m)
    ch, cw = y2 - y1, x2 - x1
    core[y1 + int(0.12 * ch):y1 + int(0.92 * ch), x1 + int(0.18 * cw):x1 + int(0.82 * cw)] = True
    return m & core


def _rotate(img: np.ndarray, deg: float) -> np.ndarray:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def features(crop: np.ndarray, axis_deg: float = 0.0) -> dict[str, float]:
    """Evidence on one BGR shirt crop. axis_deg = body axis tilt from image-vertical (degrees, + = clockwise)."""
    if crop is None or crop.size == 0 or min(crop.shape[:2]) < 6:
        return {k: 0.0 for k in FEATURES}
    img = cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    mask = _content_mask(img)
    if mask.sum() < 0.08 * SIZE * SIZE:
        return {k: 0.0 for k in FEATURES}

    # ---- colour: black / white / grey vs coloured. Grey-world on the crop would neutralise a blue shirt, so only a
    # mild cast correction is applied (half of the median chroma), then chroma is measured.
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[..., 0], lab[..., 1] - 128.0, lab[..., 2] - 128.0
    am, bm = np.median(a[mask]), np.median(b[mask])
    chroma = np.hypot(a - 0.5 * am, b - 0.5 * bm)
    achromatic = float((chroma[mask] < 14.0).mean())

    lv = L[mask].astype(np.uint8)
    t, _ = cv2.threshold(lv.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark, light = lv[lv <= t].astype(np.float32), lv[lv > t].astype(np.float32)
    if dark.size and light.size:
        bw_balance = float(min(dark.size, light.size) / lv.size)
        spread = math.sqrt((dark.var() * dark.size + light.var() * light.size) / lv.size) + 4.0
        bw_contrast = float((light.mean() - dark.mean()) / spread)
    else:
        bw_balance, bw_contrast = 0.0, 0.0

    # ---- orientation (structure tensor, doubled-angle histogram of gradient directions)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(gray, (0, 0), 0.8)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    inner = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if inner.sum() < 50:
        inner = mask
    mag2 = (gx * gx + gy * gy)[inner]
    ang = np.arctan2(gy[inner], gx[inner])                    # gradient direction; stripes run perpendicular to it
    tot = float(mag2.sum()) + 1e-6
    energy = float(np.sqrt(mag2.mean()) / 255.0)
    coherence = float(abs((mag2 * np.exp(2j * ang)).sum()) / tot)
    # gradient angle relative to the body axis' normal: stripes ALONG the axis have gradients ACROSS it
    axis = np.deg2rad(axis_deg)
    rel = np.angle(np.exp(1j * (ang - axis)))                # 0 = gradient horizontal in body frame (vertical stripes)
    d_along = np.abs(np.angle(np.exp(2j * rel))) / 2         # 0..pi/2 distance from "vertical stripes"
    along_axis = float(mag2[d_along < np.deg2rad(30)].sum() / tot)
    across_axis = float(mag2[d_along > np.deg2rad(60)].sum() / tot)
    dom = 0.5 * np.angle((mag2 * np.exp(2j * ang)).sum())     # dominant gradient direction
    d_dom = np.abs(np.angle(np.exp(2j * (ang - dom)))) / 2
    e_dom = float(mag2[d_dom < np.deg2rad(22)].sum())
    e_orth = float(mag2[d_dom > np.deg2rad(68)].sum())
    crossed = e_orth / (e_dom + 1e-6)

    # ---- periodicity across the dominant stripe direction: rotate the stripes upright, high-pass, column profile
    rot = _rotate(gray, np.rad2deg(dom))                      # dominant gradient -> x axis (stripes vertical)
    rmask = _rotate(mask.astype(np.uint8) * 255, np.rad2deg(dom)) > 127
    hp = rot - cv2.blur(rot, (15, 1))
    hp[~rmask] = 0.0
    cols = rmask.sum(axis=0)
    good = cols > 0.3 * SIZE
    stripe_power = 0.0
    if good.sum() >= 24:
        prof = hp[:, good].sum(axis=0) / cols[good]
        prof = prof - prof.mean()
        spec = np.abs(np.fft.rfft(prof * np.hanning(prof.size))) ** 2
        n = prof.size
        lo, hi = max(2, int(n / 40)), max(3, int(n / 3))     # stripe periods 3 .. 40 px at 128 px analysis size
        band = spec[lo:hi + 1]
        if band.size and spec[1:].sum() > 0:
            k = int(np.argmax(band))
            stripe_power = float(band[max(0, k - 1):k + 2].sum() / (spec[1:].sum() + 1e-6))
    return {"achromatic": achromatic, "bw_balance": bw_balance, "bw_contrast": bw_contrast, "energy": energy,
            "stripe_power": stripe_power, "along_axis": along_axis, "across_axis": across_axis,
            "crossed": float(min(crossed, 3.0)), "coherence": coherence}


def axis_from_keypoints(kp: np.ndarray | None, conf: float = 0.35) -> float | None:
    """Body-axis tilt from image-vertical (degrees) from YOLO pose keypoints: shoulder midpoint -> hip midpoint, or
    perpendicular to the shoulder line when the hips are hidden. None when it cannot be estimated."""
    if kp is None:
        return None
    vis = kp[:, 2] >= conf
    sh = [kp[i, :2] for i in (5, 6) if vis[i]]
    hips = [kp[i, :2] for i in (11, 12) if vis[i]]
    if sh and hips:
        s, h = np.mean(sh, axis=0), np.mean(hips, axis=0)
        dx, dy = h[0] - s[0], h[1] - s[1]
        if math.hypot(dx, dy) >= 6:
            return float(np.rad2deg(math.atan2(-dx, dy)))
    if len(sh) == 2:
        (x1, y1), (x2, y2) = sh if sh[0][0] <= sh[1][0] else sh[::-1]
        if abs(x2 - x1) >= 6:
            return float(np.rad2deg(math.atan2(y2 - y1, x2 - x1)))
    return None
