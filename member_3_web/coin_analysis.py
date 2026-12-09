"""Image analysis shared by the browser app and the HTTP API."""

import cv2
import numpy as np


try:
    from member_1_detection.coin_detection import detect_coins, find_coins, refine_circles
except ModuleNotFoundError as error:
    if error.name not in ("member_1_detection", "member_1_detection.coin_detection"):
        raise
    detect_coins = None

try:
    from member_2_classification import coin_tally
except ModuleNotFoundError as error:
    if error.name not in ("member_2_classification", "member_2_classification.coin_tally"):
        raise
    coin_tally = None


DENOMINATIONS = (1, 2, 5, 10)
# Royal Thai Mint specifications for current circulation coins.
COIN_DIAMETER_MM = {1: 20, 2: 21.75, 5: 24, 10: 26}
MIN_IMAGE_SHORT_SIDE = 480
QUALITY_MAX_SIDE = 640
DARK_MEAN_INTENSITY = 50
BRIGHT_MEAN_INTENSITY = 220
LOW_EDGE_VARIANCE = 60


def decode_image(data):
    if not data:
        return None
    try:
        image_bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image_bgr is not None:
            return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    except cv2.error:
        return None
    return None


def image_quality_warnings(image_rgb):
    """Check original pixel dimensions, then estimate lighting and edge detail."""
    height, width = image_rgb.shape[:2]
    warnings = []
    if min(height, width) < MIN_IMAGE_SHORT_SIDE:
        warnings.append("ภาพไม่ละเอียด")

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    if max(height, width) > QUALITY_MAX_SIDE:
        scale = QUALITY_MAX_SIDE / max(height, width)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)

    mean_intensity = float(gray.mean())
    if mean_intensity < DARK_MEAN_INTENSITY:
        warnings.append("มืดเกินไป")
    elif mean_intensity > BRIGHT_MEAN_INTENSITY:
        warnings.append("สว่างเกินไป")

    # Compare regional averages so texture alone cannot trigger a shadow warning.
    tiles = cv2.resize(gray, (6, 6), interpolation=cv2.INTER_AREA)
    dark, bright = np.percentile(tiles, (15, 85))
    if dark < 100 and bright - dark >= 65:
        warnings.append("อาจมีเงา")
    if cv2.Laplacian(gray, cv2.CV_64F).var() < LOW_EDGE_VARIANCE:
        warnings.append("ภาพไม่ชัด")
    return warnings


def coin_quality_warnings(image_rgb, coins):
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    warnings = []
    for coin in coins:
        x, y, radius = (int(coin[field]) for field in ("x", "y", "radius"))
        half = int(radius * 0.6)
        if half < 8 or not (0 <= x - half and x + half < width
                            and 0 <= y - half and y + half < height):
            continue
        patch = gray[y - half:y + half + 1, x - half:x + half + 1]
        if patch.mean() < DARK_MEAN_INTENSITY:
            warnings.append("มืดเกินไป")
        if np.mean(patch >= 248) >= 0.12:
            warnings.append("มีแสงสะท้อน")
        if patch.shape[0] > 96:
            patch = cv2.resize(patch, (96, 96), interpolation=cv2.INTER_AREA)
        if cv2.Laplacian(patch, cv2.CV_64F).var() < 25:
            warnings.append("ภาพไม่ชัด")

    if any(
        np.hypot(coin["x"] - other["x"], coin["y"] - other["y"])
        <= 1.08 * (coin["radius"] + other["radius"])
        for index, coin in enumerate(coins)
        for other in coins[index + 1:]
    ):
        warnings.append("เหรียญชิดกัน")
    return warnings


def verify_coin_outlines(image_rgb, coins):
    """Keep candidate circles with a coherent color boundary around their rim."""
    if not coins:
        return []
    lab = cv2.GaussianBlur(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB), (5, 5), 0)
    angles = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    horizontal, vertical = np.cos(angles), np.sin(angles)
    angles_index = np.arange(angles.size)
    accepted = []
    for coin in coins:
        x, y, radius = (coin[field] for field in ("x", "y", "radius"))
        distances = np.linspace(.8, 1.2, 31)[:, None] * radius
        step = min(3, radius * .14)
        samples = []
        for offset in (-step, step):
            radial = distances + offset
            samples.append(cv2.remap(
                lab,
                (x + radial * horizontal).astype(np.float32),
                (y + radial * vertical).astype(np.float32),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            ).astype(np.float32))
        change = samples[1] - samples[0]
        magnitude = np.linalg.norm(change, axis=2)
        # A rim produces a similar inside-to-outside change in most directions.
        # Independent texture edges can be strong but usually change in different directions.
        for start in range(len(distances) - 4):
            peak = start + magnitude[start:start + 5].argmax(axis=0)
            vectors = change[peak, angles_index]
            direction = vectors.sum(axis=0)
            norm = np.linalg.norm(direction)
            if norm and np.mean(vectors @ (direction / norm) >= 10) >= .72:
                accepted.append(coin)
                break
    return accepted


def coin_color(image_hsv, coin):
    x, y, radius = (int(coin[field]) for field in ("x", "y", "radius"))
    height, width = image_hsv.shape[:2]
    if radius < 8 or not (0 <= x - radius and x + radius < width
                          and 0 <= y - radius and y + radius < height):
        return "unknown"

    patch = image_hsv[y - radius:y + radius + 1, x - radius:x + radius + 1]
    offsets = np.arange(-radius, radius + 1) / radius
    distance_sq = offsets[:, None] ** 2 + offsets[None, :] ** 2
    hue, saturation, brightness = np.moveaxis(patch, -1, 0)
    # Require enough saturation so a warm tint on silver does not count as gold.
    gold = (hue >= 12) & (hue <= 42) & (saturation >= 65) & (brightness >= 60)
    core = distance_sq <= 0.48 ** 2
    ring = (distance_sq >= 0.77 ** 2) & (distance_sq <= 0.96 ** 2)
    core_gold = gold[core].mean()
    ring_gold = gold[ring].mean()
    ring_is_neutral = np.median(saturation[ring]) <= 45
    if core_gold >= 0.55 and ring_gold <= 0.30 and ring_is_neutral:
        return "two-tone"
    if core_gold >= 0.55 and ring_gold >= 0.55:
        return "gold"
    if (core_gold <= 0.20 and ring_gold <= 0.20
            and np.median(saturation[core]) <= 45 and ring_is_neutral):
        return "silver"
    return "unknown"


def classify_detected_coins(image_rgb, coins):
    """Estimate face values for current 1-, 2-, 5- and 10-baht coins."""
    image_hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    colors = [coin_color(image_hsv, coin) for coin in coins]
    values = []
    scales = []
    for coin, color in zip(coins, colors):
        value = coin.get("denom")
        if value not in DENOMINATIONS:
            value = {"two-tone": 10, "gold": 2}.get(color)
        values.append(value)
        if value is not None and coin["radius"] > 0:
            scales.append(2 * coin["radius"] / COIN_DIAMETER_MM[value])

    # A single silver coin gives no reference for the camera scale.
    if scales and max(scales) / min(scales) <= 1.12:
        pixels_per_mm = float(np.median(scales))
        for index, (coin, color) in enumerate(zip(coins, colors)):
            if values[index] is not None or color != "silver":
                continue
            diameter = 2 * coin["radius"] / pixels_per_mm
            nearest = min((1, 5), key=lambda value: abs(diameter - COIN_DIAMETER_MM[value]))
            if abs(diameter - COIN_DIAMETER_MM[nearest]) <= 1.5:
                values[index] = nearest

    return [dict(coin, denom=value) for coin, value in zip(coins, values)]


def summarize_detected_coins(coins):
    """Summarize classified coins using the team's tally when available."""
    values = [coin.get("denom") for coin in coins]
    values = [value if value in DENOMINATIONS else None for value in values]
    tally_class = getattr(coin_tally, "CoinTally", None)
    if tally_class is not None:
        tally = tally_class()
        for coin, value in zip(coins, values):
            tally.add_coin(coin["x"], coin["y"], coin["radius"], value)
        if hasattr(tally, "summary"):
            return tally.summary()

    unassigned = values.count(None)
    return {
        "counts": {value: values.count(value) for value in DENOMINATIONS},
        "assigned": len(values) - unassigned,
        "unassigned": unassigned,
        "total": sum(value for value in values if value is not None),
        "status": "empty" if not values else "partial" if unassigned else "complete",
    }


def enhance_coin_lighting(image_rgb):
    """Improve local contrast on the lightness channel before finding circles."""
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    lightness, green_red, blue_yellow = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    balanced = cv2.merge((clahe.apply(lightness), green_red, blue_yellow))
    return cv2.cvtColor(balanced, cv2.COLOR_LAB2RGB)


def detect_candidates(image_rgb, *, close_coins=True):
    """Use the team's two-pass detector by default, with an optional wider spacing."""
    if close_coins:
        return detect_coins(image_rgb)
    return refine_circles(image_rgb, find_coins(image_rgb, 0.15))


def analyze_coins(
    image_rgb, *, close_coins=True, enhance_lighting=False, sharpen=False, verify_outlines=True,
    fallback_coins=(),
):
    """Return classified coins and the number of rejected outlines."""
    analysis_image = enhance_coin_lighting(image_rgb) if enhance_lighting else image_rgb
    if sharpen:
        blurred = cv2.GaussianBlur(analysis_image, (0, 0), 1.2)
        analysis_image = cv2.addWeighted(analysis_image, 1.5, blurred, -0.5, 0)
    detected = (fallback_coins if detect_coins is None
                else detect_candidates(analysis_image, close_coins=close_coins))
    verified = verify_coin_outlines(analysis_image, detected) if verify_outlines else detected
    return classify_detected_coins(image_rgb, verified), len(detected) - len(verified)
