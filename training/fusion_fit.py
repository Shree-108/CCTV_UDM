"""Fit and evaluate the binary uniform decision head (CNN score + explicit uniform evidence).

    python -m training.fusion_fit features     # build the strict-rule dataset, cache features (runs/fusion/features.csv)
    python -m training.fusion_fit fit          # fit the head on TRAIN, pick the threshold on VAL, report on TEST
    python -m training.fusion_fit report       # re-print the last report

The prescribed uniform is a BLACK-AND-WHITE, VERTICALLY striped shirt. data/striped_v1 was labelled for "ANY
black-and-white stripes", so its labels are remapped to the strict rule first:

  real   vertical stripes -> uniform        no stripes (plain, check, coloured, jacket ...) -> not uniform
  synthetic (data/striped_v1, train only)   vertical -> uniform; horizontal, crossed (checked), coloured,
         stripes-beside-the-person -> not uniform; diagonal / irregular -> left out (a leaning uniform looks diagonal)
  probe  (synthetic re-texture of TEST-video people)  rotated 90 deg (= horizontal) -> not uniform;
         45 / 135 deg -> reported separately, not in the strict metrics
  hard negatives generated here (training/striped_dataset.retexture on real plain-shirted people, TRAIN videos for
         training, VAL / TEST videos for evaluation - never the same people): plain black, plain white, horizontal
         black-and-white, black-and-white check, multicoloured stripes, coloured check, print -> not uniform;
         black-and-white vertical stripes on those same people -> uniform (so the decision follows the pattern, not
         the person)

The head is a logistic regression over the CNN logit and stripes.FEATURES (9 numbers, standardised). It is
small on purpose: the real data has few distinct people (see training/DATA_COLLECTION_PLAN.md). The CNN weights
(models/uniform_best.pt) are NOT changed. Output: models/uniform/fusion_head.json (coefficients, threshold, metrics).
Nothing is activated by this script: config/uniform_config.yaml `fusion.path` decides whether the head is used.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.uniform import stripes  # noqa: E402

DS = ROOT / "data" / "striped_v1"
OUT = ROOT / "runs" / "fusion"
HEAD = ROOT / "models" / "uniform" / "fusion_head.json"
PAD = 114
# synthetic patterns generated on real plain-shirted people (label: 1 uniform, 0 not uniform)
GEN = {"bw_vertical": 1, "plain_black": 0, "plain_white": 0, "bw_horizontal": 0, "bw_check": 0,
       "colour_stripes": 0, "colour_check": 0, "print": 0}
COLOURS = [((40, 40, 200), (230, 230, 230)), ((160, 70, 20), (230, 230, 230)), ((40, 140, 40), (200, 230, 240)),
           ((30, 90, 200), (40, 200, 230)), ((120, 40, 120), (220, 220, 220)), ((40, 40, 120), (230, 200, 160))]


def unletterbox(img: np.ndarray) -> np.ndarray:
    m = (np.abs(img.astype(np.int16) - PAD).sum(axis=2) >= 6)
    ys, xs = np.where(m)
    return img if ys.size == 0 else img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def torso_mask(img: np.ndarray) -> np.ndarray:
    """The shirt of a garment crop by geometry: garment crops run collar -> hips with the torso centred
    (backend/uniform/garment.py), so a central ellipse inside the non-padding content is the shirt front / back."""
    content = (np.abs(img.astype(np.int16) - PAD).sum(axis=2) >= 6).astype(np.uint8)
    ys, xs = np.where(content)
    m = np.zeros(img.shape[:2], np.uint8)
    if ys.size == 0:
        return m
    y1, y2, x1, x2 = ys.min(), ys.max(), xs.min(), xs.max()
    cx, cy = (x1 + x2) // 2, int(y1 + 0.58 * (y2 - y1))
    cv2.ellipse(m, (cx, cy), (max(4, int(0.34 * (x2 - x1))), max(4, int(0.40 * (y2 - y1)))), 0, 0, 360, 1, -1)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)               # keep faces / arms out where they are obviously skin
    skin = cv2.inRange(hsv, (0, 40, 60), (22, 170, 255)) > 0
    return (m & content & (~skin).astype(np.uint8))


def _stripe_field(h: int, w: int, angle: float, period: float, duty: float) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = np.deg2rad(angle)
    u = xx * np.cos(t) + yy * np.sin(t)
    return ((u % period) / period) < duty


def _generate(img: np.ndarray, kind: str, rng: random.Random, axis: float = 0.0) -> np.ndarray | None:
    """`kind` texture on the shirt (torso_mask), drawn in the BODY frame (axis from keypoints), real shading kept."""
    m = torso_mask(img)
    if m.sum() < 0.08 * m.size:
        return None
    h, w = img.shape[:2]
    period, duty = rng.uniform(8, 22), rng.uniform(0.38, 0.6)
    jit = rng.uniform(-6, 6)
    dark, light = (rng.randint(15, 40),) * 3, (rng.randint(215, 245),) * 3
    if kind in ("colour_stripes", "colour_check"):
        dark, light = rng.choice(COLOURS)
    if kind == "plain_black" or kind == "plain_white":
        v = rng.randint(18, 45) if kind == "plain_black" else rng.randint(205, 240)
        pat = np.full((h, w, 3), v, np.float32)
    elif kind == "print":
        pat = cv2.resize(np.random.default_rng(rng.randint(0, 1 << 30)).integers(0, 255, (h // 12 + 1, w // 12 + 1, 3))
                         .astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float32)
    else:
        if kind in ("bw_vertical", "colour_stripes"):
            on = _stripe_field(h, w, axis + jit, period, duty)
        elif kind == "bw_horizontal":
            on = _stripe_field(h, w, axis + 90 + jit, period, duty)
        else:                                                # checks: both directions
            on = _stripe_field(h, w, axis + jit, period, duty) ^ _stripe_field(h, w, axis + 90 + jit, period * rng.uniform(0.8, 1.2), duty)
        pat = np.empty((h, w, 3), np.float32)
        pat[on], pat[~on] = dark, light
    lum = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 3)
    shade = np.clip(lum / max(1.0, float(np.percentile(lum[m > 0], 75))), 0.5, 1.12)[..., None]
    soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.2)[..., None]
    return np.clip(img.astype(np.float32) * (1 - soft) + pat * shade * soft, 0, 255).astype(np.uint8)


def _strict_rows() -> list[dict]:
    """(path or generated image, label, split, group, video)."""
    rows = []
    for r in csv.DictReader(open(DS / "manifest.csv", encoding="utf-8")):
        lab, pat, split, synth = r["label"], r["pattern"], r["split"], r["synthetic"] == "1"
        if split == "probe":
            if pat.startswith("rotated"):
                # the WHOLE crop is rotated (the person lies sideways): the stripes still run along the body, so
                # these are not horizontal-stripe negatives under the body-relative rule - reported only
                y, grp = -1, f"probe_rotated_{pat.split()[1]}"
            else:
                y, grp = 0, "probe_plain"
        elif lab == "striped":
            if pat == "vertical":
                y, grp = 1, "synthetic_vertical" if synth else "real_uniform"
            elif pat in ("horizontal", "crossed"):
                y, grp = 0, f"synthetic_{pat}"
            else:
                continue                                    # diagonal / irregular: ambiguous under body tilt
        else:
            y, grp = 0, f"synthetic_{pat}" if synth else "real_non_uniform"
        rows.append({"path": str(DS / r["file"]), "y": y, "split": split, "group": grp, "video": r["video"],
                     "view": r["view"], "pose": r["pose"]})
    return rows


def build_features(seed: int = 7) -> Path:
    from backend.core.model_config import uniform_model_path
    from backend.uniform.classifier import TrainedClassifier
    from backend.uniform.garment import PoseModel
    rng = random.Random(seed)
    rows = _strict_rows()
    # generated hard negatives / positives on the REAL people of every split (split kept = no identity leak)
    gen_dir = OUT / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)
    extra = []
    pose = PoseModel()
    axes: dict[str, float | None] = {}
    for r in [r for r in rows if r["group"] in ("real_non_uniform", "real_uniform")]:
        img = cv2.imread(r["path"])
        axes[r["path"]] = ax = stripes.axis_from_keypoints(pose.keypoints(img))
        kinds = list(GEN) if r["split"] != "train" or rng.random() < 0.5 else []
        if r["group"] == "real_uniform":
            # a patch on a uniform wearer leaves real vertical stripes around it: only the positive is valid
            kinds = [k for k in kinds if GEN[k] == 1]
        for kind in kinds:
            g = _generate(img, kind, rng, ax or 0.0)
            if g is None:
                continue
            p = gen_dir / f"{kind}__{Path(r['path']).name}"
            cv2.imwrite(str(p), g, [cv2.IMWRITE_JPEG_QUALITY, 92])
            extra.append(r | {"path": str(p), "y": GEN[kind], "group": f"gen_{kind}"})
    rows += extra
    clf = TrainedClassifier(str(uniform_model_path()), "cpu")
    by_name = {Path(k).name: v for k, v in axes.items()}
    out = []
    for i in range(0, len(rows), 32):
        chunk = rows[i:i + 32]
        imgs = [cv2.imread(r["path"]) for r in chunk]
        raw = [unletterbox(im) for im in imgs]
        probs = clf.predict(raw)                          # production CNN, production preprocessing (112 x 160)
        for r, im, rw, pr in zip(chunk, imgs, raw, probs):
            ax = axes[r["path"]] if r["path"] in axes else _axis_of(r, by_name, pose, im)
            f0 = stripes.features(im, 0.0)
            fa = stripes.features(im, ax) if ax is not None and abs(ax) > 1 else f0
            out.append({k: r[k] for k in ("path", "y", "split", "group", "video", "view", "pose")}
                       | {"p_cnn": round(pr.get("uniform", 0.0), 5), "axis": "" if ax is None else round(ax, 1)}
                       | {k: round(v, 5) for k, v in f0.items()} | {f"ax_{k}": round(v, 5) for k, v in fa.items()})
        print(f"{min(i + 32, len(rows))}/{len(rows)}", flush=True)
    path = OUT / "features.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("groups:", Counter((r["split"], r["group"]) for r in out))
    return path


def _axis_of(r: dict, by_name: dict, pose, im) -> float | None:
    """Generated crops share the body axis of their source crop; other crops get their own keypoints."""
    if r["group"].startswith("gen_"):
        return by_name.get(Path(r["path"]).name.split("__", 1)[1])
    return stripes.axis_from_keypoints(pose.keypoints(im))


# --------------------------------------------------------------------------- the head
def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def design(rows: list[dict], use_axis: bool = True) -> np.ndarray:
    pre = "ax_" if use_axis else ""
    cols = [logit(np.array([float(r["p_cnn"]) for r in rows]))]
    cols += [np.array([float(r[pre + k]) for r in rows]) for k in stripes.FEATURES]
    return np.stack(cols, axis=1)


def fit_logreg(X: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float = 1.0, iters: int = 3000) -> np.ndarray:
    """Weighted L2 logistic regression by Newton steps (no extra dependency). Returns [bias, coefs...]."""
    Xb = np.hstack([np.ones((len(X), 1)), X])
    beta = np.zeros(Xb.shape[1])
    R = l2 * np.eye(Xb.shape[1])
    R[0, 0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xb @ beta))
        g = Xb.T @ (w * (p - y)) + R @ beta
        H = (Xb * (w * p * (1 - p))[:, None]).T @ Xb + R
        step = np.linalg.solve(H, g)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break
    return beta


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    fn, tn = int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    n = len(y)
    return {"n": n, "pos": int((y == 1).sum()), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "accuracy": round((tp + tn) / n, 3) if n else None,
            "precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "recall": round(tp / (tp + fn), 3) if tp + fn else None,
            "false_positive_rate": round(fp / (fp + tn), 3) if fp + tn else None}


def baseline_decisions(rows: list[dict], uc: float = 0.70, nc: float = 0.60) -> list[str]:
    """The decision before this change (crop level): uniform / non_uniform / uncertain on the CNN alone."""
    out = []
    for r in rows:
        pu = float(r["p_cnn"])
        out.append("uniform" if pu >= uc else "non_uniform" if (1 - pu) >= nc else "uncertain")
    return out


def fit(l2: float = 1.0) -> dict:
    rows = list(csv.DictReader(open(OUT / "features.csv", encoding="utf-8")))
    uniform_src = {Path(r["path"]).name for r in rows if r["group"] == "real_uniform"}
    keep = []
    for r in rows:                        # caches written before the rules in _strict_rows / build_features changed
        r["y"] = int(r["y"])
        if r["group"] in ("probe_horizontal", "probe_diagonal"):
            r["y"], r["group"] = -1, "probe_rotated"
        if r["group"].startswith("gen_") and r["y"] == 0 and Path(r["path"]).name.split("__", 1)[1] in uniform_src:
            continue
        keep.append(r)
    rows = keep
    tr = [r for r in rows if r["split"] == "train" and r["y"] >= 0]
    va = [r for r in rows if r["split"] == "val" and r["y"] >= 0]
    X, y = design(tr), np.array([r["y"] for r in tr], float)
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-6
    # balance real vs synthetic and positives vs negatives: every (group) gets equal total weight within its class
    gcount = Counter(r["group"] for r in tr)
    w = np.array([1.0 / gcount[r["group"]] for r in tr])
    for c in (0, 1):
        w[y == c] *= len(y) / 2 / w[y == c].sum()
    beta = fit_logreg((X - mu) / sd, y, w, l2)

    def score(rs):
        Xs = (design(rs) - mu) / sd
        return 1 / (1 + np.exp(-(beta[0] + Xs @ beta[1:])))

    # threshold: on VAL (+ the generated val negatives), maximise balanced accuracy, ties -> higher threshold
    sv, yv = score(va), np.array([r["y"] for r in va])
    best = (0.0, 0.5)
    for t in np.linspace(0.2, 0.9, 71):
        pred = (sv >= t).astype(int)
        tpr = ((pred == 1) & (yv == 1)).sum() / max(1, (yv == 1).sum())
        tnr = ((pred == 0) & (yv == 0)).sum() / max(1, (yv == 0).sum())
        bal = 0.5 * (tpr + tnr)
        if bal >= best[0] - 1e-9:
            best = (bal, float(t))
    thr = round(best[1], 3)

    report = {"created": datetime.now().isoformat(timespec="seconds"), "threshold": thr, "l2": l2,
              "features": ["cnn_logit"] + list(stripes.FEATURES), "groups": {}, "splits": {}}
    for split in ("train", "val", "test", "probe"):
        rs = [r for r in rows if r["split"] == split]
        if not rs:
            continue
        s = score(rs)
        new = np.where(s >= thr, 1, 0)
        old = baseline_decisions(rs)
        y_all = np.array([r["y"] for r in rs])
        keep = y_all >= 0
        old_bin = np.array([1 if o == "uniform" else 0 for o in old])
        report["splits"][split] = {
            "after": metrics(y_all[keep], new[keep]),
            "before_uniform_vs_rest": metrics(y_all[keep], old_bin[keep]),
            "before_uncertain_rate": round(float(np.mean([o == "uncertain" for o, k in zip(old, keep) if k])), 3)}
        by = defaultdict(list)
        for i, r in enumerate(rs):
            by[r["group"]].append(i)
        for g, idx in sorted(by.items()):
            yy = y_all[idx]
            report["groups"][f"{split}/{g}"] = {
                "n": len(idx), "label": "uniform" if yy[0] == 1 else "not uniform" if yy[0] == 0 else "reported only",
                "after_uniform_rate": round(float(new[idx].mean()), 3),
                "before_uniform_rate": round(float(old_bin[idx].mean()), 3),
                "before_uncertain_rate": round(float(np.mean([old[i] == "uncertain" for i in idx])), 3)}
    head = {"version": "fusion-1.0", "created": report["created"], "cnn": "models/uniform_best.pt (unchanged)",
            "features": report["features"], "mean": mu.round(6).tolist(), "std": sd.round(6).tolist(),
            "bias": round(float(beta[0]), 6), "coef": beta[1:].round(6).tolist(), "threshold": thr,
            "trained_on": "data/striped_v1 train split remapped to the strict rule + generated hard negatives "
                          "(training/fusion_fit.py)", "metrics": report["splits"]}
    HEAD.parent.mkdir(parents=True, exist_ok=True)
    HEAD.write_text(json.dumps(head, indent=2), encoding="utf-8")
    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print(report)
    return report


def _print(report: dict) -> None:
    print(f"threshold {report['threshold']}  features {report['features']}")
    for s, m in report["splits"].items():
        print(f"\n[{s}] after : {m['after']}")
        print(f"[{s}] before: {m['before_uniform_vs_rest']}  uncertain rate {m['before_uncertain_rate']}")
    print("\nper group  (uniform rate after | before, uncertain before)")
    for g, m in report["groups"].items():
        print(f"  {g:38s} n={m['n']:4d} {m['label']:13s} after {m['after_uniform_rate']:.3f} | before "
              f"{m['before_uniform_rate']:.3f}  unc {m['before_uncertain_rate']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("features", "fit", "report"))
    ap.add_argument("--l2", type=float, default=1.0)
    a = ap.parse_args()
    if a.cmd == "features":
        build_features()
    elif a.cmd == "fit":
        fit(a.l2)
    else:
        _print(json.loads((OUT / "report.json").read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
