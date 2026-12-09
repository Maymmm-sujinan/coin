from __future__ import annotations

import io
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

MAX_SIDE = 1024


def load_image(data: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    scale = MAX_SIDE / max(w, h)
    if scale < 1:
        img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def detect_coins(
    bgr: np.ndarray,
    min_radius_frac: float = 0.025,
    max_radius_frac: float = 0.16,
) -> List[Tuple[float, float, float]]:
    h, w = bgr.shape[:2]
    short = min(h, w)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 2)
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=short * 0.05,
        param1=120,
        param2=35,
        minRadius=int(short * min_radius_frac),
        maxRadius=int(short * max_radius_frac),
    )
    if circles is None:
        return []

    candidates = sorted(circles[0].tolist(), key=lambda c: -c[2])
    kept: List[Tuple[float, float, float]] = []
    for x, y, r in candidates:
        if not (0 <= x < w and 0 <= y < h):
            continue
        if any(np.hypot(x - kx, y - ky) < 0.5 * kr for kx, ky, kr in kept):
            continue
        kept.append((float(x), float(y), float(r)))
    kept.sort(key=lambda c: (round(c[1] / 40), c[0]))
    return kept