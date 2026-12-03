"""Scoring and drawing shared by bench.py, live_test.py and label.py."""
import json
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def words(text):
    """Upper-case, drop punctuation, split. 'Exit-Only!' -> ['EXIT', 'ONLY']."""
    return re.sub(r"[^A-Z0-9]+", " ", text.upper()).split()


def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def score_frame(pred_text, gt_text):
    """Compare OCR output to the correct text for one frame.

    Word order is ignored (engines read multi-line signs in different orders),
    so CER is computed on the sorted words.
    """
    gt, pred = words(gt_text), words(pred_text)
    matched = sum((Counter(gt) & Counter(pred)).values())
    r = {"gt_words": len(gt), "pred_words": len(pred), "matched": matched}
    if gt:
        g, p = " ".join(sorted(gt)), " ".join(sorted(pred))
        r["cer"] = min(1.0, levenshtein(p, g) / len(g))
        r["hit"] = matched == len(gt)
    else:
        r["false_alarm"] = bool(pred)
    return r


def blur_score(img):
    """Variance of the Laplacian: high = sharp, low (< ~100) = blurry."""
    return cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()


def list_frames(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXTS)


def load_labels(path):
    """labels.json maps file name -> "TEXT" or {"text": "TEXT", "tags": [...]}."""
    p = Path(path)
    raw = json.loads(p.read_text()) if p.exists() else {}
    return {
        k: v if isinstance(v, dict) else {"text": v, "tags": []}
        for k, v in raw.items()
    }


def score_color(score):
    if score >= 0.85:
        return (0, 200, 0)  # green: confident
    if score >= 0.6:
        return (0, 200, 255)  # yellow: unsure
    return (0, 0, 255)  # red: likely wrong


def draw_dets(img, dets):
    for d in dets:
        pts = d.box.astype(np.int32).reshape(-1, 1, 2)
        c = score_color(d.score)
        cv2.polylines(img, [pts], True, c, 2)
        x, y = pts[0, 0]
        label = f"{d.text} {d.score:.2f}"
        cv2.putText(img, label, (int(x), max(15, int(y) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(img, label, (int(x), max(15, int(y) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
    return img


def draw_lines(img, lines, origin=(10, 25), color=(255, 255, 255)):
    x, y = origin
    for line in lines:
        cv2.putText(img, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(img, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
        y += 24
    return img
