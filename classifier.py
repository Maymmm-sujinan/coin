from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class Profile:
    diameter_mm: float
    center_sat: float
    ring_sat: float


PROFILES: Dict[int, Profile] = {
    1: Profile(20.0, 25.0, 25.0),
    2: Profile(21.75, 110.0, 110.0),
    5: Profile(24.0, 25.0, 25.0),
    10: Profile(26.0, 25.0, 110.0),
}

SIGMA_DIAMETER_MM = 0.9
SIGMA_SAT = 30.0
OUTLIER_LOGLIK = -8.0
MIN_SUGGEST_CONF = 0.6
MIN_PIXELS = 30


@dataclass
class Suggestion:
    denom: Optional[int]
    confidence: float
    scores: Dict[int, float]


def extract_features(bgr: np.ndarray, x: float, y: float, r: float) -> Optional[Dict[str, float]]:
    h, w = bgr.shape[:2]
    x0, x1 = max(int(x - r), 0), min(int(x + r) + 1, w)
    y0, y1 = max(int(y - r), 0), min(int(y + r) + 1, h)
    if x1 <= x0 or y1 <= y0:
        return None
    roi = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dist = np.hypot(xx - x, yy - y) / r
    sat = roi[:, :, 1]
    center = sat[dist <= 0.5]
    ring = sat[(dist >= 0.7) & (dist <= 0.92)]
    if center.size < MIN_PIXELS or ring.size < MIN_PIXELS:
        return None
    return {
        "center_sat": float(np.median(center)),
        "ring_sat": float(np.median(ring)),
        "radius_px": float(r),
    }


def scale_from_coin(radius_px: float, denom: int) -> float:
    return 2.0 * radius_px / PROFILES[denom].diameter_mm


def classify(features: Optional[Dict[str, float]],
             px_per_mm: Optional[float] = None) -> Suggestion:
    if features is None:
        return Suggestion(None, 0.0, {})

    loglik: Dict[int, float] = {}
    for denom, p in PROFILES.items():
        ll = -0.5 * ((features["center_sat"] - p.center_sat) / SIGMA_SAT) ** 2
        ll += -0.5 * ((features["ring_sat"] - p.ring_sat) / SIGMA_SAT) ** 2
        if px_per_mm:
            diameter_mm = 2.0 * features["radius_px"] / px_per_mm
            ll += -0.5 * ((diameter_mm - p.diameter_mm) / SIGMA_DIAMETER_MM) ** 2
        loglik[denom] = ll

    best = max(loglik, key=loglik.get)
    if loglik[best] < OUTLIER_LOGLIK:
        return Suggestion(None, 0.0, {d: 0.0 for d in PROFILES})

    top = loglik[best]
    weights = {d: math.exp(v - top) for d, v in loglik.items()}
    total = sum(weights.values())
    probs = {d: w / total for d, w in weights.items()}
    confidence = probs[best]
    if confidence < MIN_SUGGEST_CONF:
        return Suggestion(None, confidence, probs)
    return Suggestion(best, confidence, probs)