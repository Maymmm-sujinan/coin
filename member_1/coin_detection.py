import cv2
import numpy as np

def prepare_image(image_rgb):
    if not isinstance(image_rgb, np.ndarray):
        return None
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        return None
    if min(image_rgb.shape[:2]) < 20 or image_rgb.dtype != np.uint8:
        return None
    scale = min(1, 900 / min(image_rgb.shape[:2]))
    image = cv2.resize(image_rgb, None, fx=scale, fy=scale)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray = cv2.medianBlur(gray, 5)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(float)
    return gray, lab, scale

def find_coins(gray, lab):
    height, width = gray.shape
    side = min(height, width)
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, 1.2, side * 0.055,
        param1=120, param2=42,
        minRadius=int(side * 0.025), maxRadius=int(side * 0.18))
    candidates = [] if circles is None else list(circles[0])
    edges = cv2.Canny(gray, 35, 90)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0 or 4 * np.pi * area / perimeter**2 < 0.72:
            continue
        (x, y), radius = cv2.minEnclosingCircle(contour)
        if not side * 0.025 <= radius <= side * 0.18:
            continue
        if area / (np.pi * radius**2) < 0.75:
            continue
        candidates.append((x, y, radius))
    results = []
    for circle in candidates:
        coin = check_coin(circle, lab)
        if coin is not None:
            results.append(coin)
    return results

def check_coin(circle, lab):
    height, width = lab.shape[:2]
    x, y, radius = map(round, map(float, circle))
    gap = max(3, round(radius * 0.07))
    angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    best_score = 0
    best_radius = radius

    def sample_ring(distance):
        xs = np.rint(x + distance * np.cos(angles)).astype(int)
        ys = np.rint(y + distance * np.sin(angles)).astype(int)
        return lab[ys, xs]

    for trial_radius in range(max(1, radius-gap), radius+gap+1):
        margin = trial_radius + gap
        if x-margin < 0 or y-margin < 0 or x+margin >= width or y+margin >= height:
            continue
        difference = sample_ring(trial_radius-gap) - sample_ring(trial_radius+gap)
        color_score = np.mean(np.linalg.norm(difference, axis=1) >= 12)
        consistent_color = np.linalg.norm(np.median(difference, axis=0))
        if color_score < 0.65 or consistent_color < 18:
            continue

        quarters = np.split(np.linalg.norm(difference, axis=1) >= 12, 4)
        if min(np.mean(part) for part in quarters) < 0.40:
            continue
        score = color_score * min(consistent_color / 40, 1)
        if score > best_score:
            best_score, best_radius = score, trial_radius
    if best_score == 0:
        return None
    return {'x': x, 'y': y, 'radius': best_radius, 'score': best_score}

def remove_duplicates(coins):
    coins.sort(key=lambda coin: coin['score'], reverse=True)
    results = []
    for coin in coins:
        duplicate = False
        for old in results:
            distance = np.hypot(coin['x']-old['x'], coin['y']-old['y'])
            if distance < 0.8 * (coin['radius'] + old['radius']):
                duplicate = True
                break
        if not duplicate:
            results.append(coin)
    return results

def detect_coins(image_rgb):
    prepared = prepare_image(image_rgb)
    if prepared is None:
        return []
    gray, lab, scale = prepared
    coins = remove_duplicates(find_coins(gray, lab))
    coins.sort(key=lambda coin: (coin['y'], coin['x']))
    results = []
    for coin_id, coin in enumerate(coins, start=1):
        radius = round(coin['radius'] / scale)
        results.append({'id': coin_id, 'x': round(coin['x'] / scale),
                        'y': round(coin['y'] / scale), 'radius': radius,
                        'diameter': 2 * radius})
    return results
