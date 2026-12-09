import cv2
import numpy as np

def prepare_image(image_rgb):

    if image_rgb is None:
        return None
    if not isinstance(image_rgb, np.ndarray):
        return None
    if image_rgb.size == 0 or image_rgb.ndim != 3:
        return None
    if image_rgb.shape[2] != 3:
        return None
    image_height, image_width = image_rgb.shape[:2]
    if image_height < 20 or image_width < 20:
        return None

    shortest_image_side = min(image_height, image_width)
    min_coin_radius = max(8, int(shortest_image_side * 0.025))
    max_coin_radius = int(shortest_image_side * 0.14)
    max_large_radius = int(shortest_image_side * 0.18)
    gray_image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    blurred_image = cv2.medianBlur(gray_image, 5)
    edge_image = cv2.Canny(blurred_image, 60, 120)
    gradient_x = cv2.Sobel(blurred_image, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(blurred_image, cv2.CV_32F, 0, 1, ksize=3)
    lab_image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_image = cv2.GaussianBlur(lab_image, (5, 5), 0)

    contour_candidates = []
    scale = min(1.0, 1000.0 / shortest_image_side)
    small_gray = cv2.resize(gray_image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small_gray = cv2.GaussianBlur(small_gray, (5, 5), 0)
    enhanced_gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(small_gray)
    for contour_image, low, high in ((small_gray, 25, 60), (small_gray, 50, 100), (enhanced_gray, 35, 80)):
        contour_edges = cv2.Canny(contour_image, low, high)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        closed_edges = cv2.morphologyEx(contour_edges, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed_edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if len(contour) < 5:
                continue
            area = cv2.contourArea(contour)
            if area < np.pi * (min_coin_radius * scale) ** 2 * 0.55:
                continue
            (x, y), (axis_a, axis_b), angle = cv2.fitEllipse(contour)
            major, minor = (max(axis_a, axis_b), min(axis_a, axis_b))
            if major <= 0 or minor / major < 0.65:
                continue
            radius = np.sqrt(major * minor) / (2 * scale)
            if not min_coin_radius <= radius <= max_coin_radius:
                continue
            ellipse_area = np.pi * major * minor / 4
            if not 0.7 <= area / ellipse_area <= 1.25:
                continue
            candidate = (x / scale, y / scale, radius)
            if any((np.hypot(candidate[0] - c[0], candidate[1] - c[1]) < 0.1 * radius and abs(radius - c[2]) < 0.1 * radius for c in contour_candidates)):
                continue
            contour_candidates.append(candidate)
    return (image_height, image_width, shortest_image_side, min_coin_radius, max_coin_radius, max_large_radius, blurred_image, edge_image, gradient_x, gradient_y, lab_image, contour_candidates)


def find_coins(image_rgb, distance_ratio, prepared=None):
    if prepared is None:
        prepared = prepare_image(image_rgb)
    if prepared is None:
        return []
    (image_height, image_width, shortest_image_side, min_coin_radius, max_coin_radius, max_large_radius, blurred_image, edge_image, gradient_x, gradient_y, lab_image, contour_candidates) = prepared
    min_center_distance = int(shortest_image_side * distance_ratio)
    total_sample_points = 72
    total_sectors = 12
    points_per_sector = 6
    min_edges_per_sector = 2
    min_supported_sectors = 7
    min_gradient_alignment = 0.8
    min_edge_score = 0.5

    detected_circles = cv2.HoughCircles(blurred_image, cv2.HOUGH_GRADIENT, dp=1.2, minDist=min_center_distance, param1=120, param2=58, minRadius=min_coin_radius, maxRadius=max_coin_radius)
    primary = [] if detected_circles is None else list(detected_circles[0])
    large_circles = cv2.HoughCircles(blurred_image, cv2.HOUGH_GRADIENT, dp=1.2, minDist=min_center_distance, param1=120, param2=58, minRadius=max_coin_radius + 1, maxRadius=max_large_radius)
    large_candidates = [] if large_circles is None else list(large_circles[0])

    detected_circles = [primary + contour_candidates + large_candidates]
    valid_circles = []

    for candidate_id, detected_circle in enumerate(detected_circles[0], start=1):
        center_x, center_y, radius = np.round(detected_circle).astype(int)
        if center_x - radius < 0 or center_y - radius < 0 or center_x + radius >= image_width or (center_y + radius >= image_height):
            continue
        edge_support = []
        sector_support = [0] * total_sectors
        sample_angles = np.linspace(0, 2 * np.pi, total_sample_points, endpoint=False)
        for point_index, angle in enumerate(sample_angles):
            radial_x = np.cos(angle)
            radial_y = np.sin(angle)
            edge_found = False
            for radius_offset in range(-3, 4):
                sample_x = int(round(center_x + (radius + radius_offset) * radial_x))
                sample_y = int(round(center_y + (radius + radius_offset) * radial_y))
                if sample_x < 0 or sample_x >= image_width or sample_y < 0 or (sample_y >= image_height):
                    continue
                region_left = max(0, sample_x - 2)
                region_right = min(image_width, sample_x + 3)
                region_top = max(0, sample_y - 2)
                region_bottom = min(image_height, sample_y + 3)
                edge_region = edge_image[region_top:region_bottom, region_left:region_right]
                if not np.any(edge_region > 0):
                    continue
                region_gradient_x = gradient_x[region_top:region_bottom, region_left:region_right]
                region_gradient_y = gradient_y[region_top:region_bottom, region_left:region_right]
                gradient_magnitude = np.hypot(region_gradient_x, region_gradient_y)
                gradient_alignment = np.abs(region_gradient_x * radial_x + region_gradient_y * radial_y) / (gradient_magnitude + 1e-06)
                valid_edges = (edge_region > 0) & (gradient_alignment >= min_gradient_alignment)
                if np.any(valid_edges):
                    edge_found = True
                    break
            edge_support.append(edge_found)
            if edge_found:
                sector_index = point_index // points_per_sector
                sector_support[sector_index] += 1
        supported_edge_points = sum(edge_support)
        edge_score = supported_edge_points / total_sample_points
        supported_sectors = sum((1 for sector_count in sector_support if sector_count >= min_edges_per_sector))
        rejection_reasons = []
        if edge_score < min_edge_score:
            rejection_reasons.append('Low edge score')
        if supported_sectors < min_supported_sectors:
            rejection_reasons.append('Not enough supported sectors')
        radial_gap = max(3, int(radius * 0.045))

        def sample_ring(distance):
            xs = np.clip(np.rint(center_x + distance * np.cos(sample_angles)).astype(int), 0, image_width - 1)
            ys = np.clip(np.rint(center_y + distance * np.sin(sample_angles)).astype(int), 0, image_height - 1)
            return lab_image[ys, xs]
        inside = np.median([sample_ring(radius - radial_gap * k) for k in (1, 2, 3)], axis=0)
        outside = np.median([sample_ring(radius + radial_gap * k) for k in (1, 2, 3)], axis=0)
        boundary_difference = np.linalg.norm(inside - outside, axis=1)
        contrast_support = float(np.mean(boundary_difference >= 12))
        near_difference = np.linalg.norm(sample_ring(radius - radial_gap) - sample_ring(radius + radial_gap), axis=1)
        far_difference = np.linalg.norm(sample_ring(radius - 3 * radial_gap) - sample_ring(radius + 3 * radial_gap), axis=1)
        sharp_support = float(np.mean((near_difference >= 8) & (near_difference >= 0.6 * far_difference)))
        if contrast_support < 0.5 or sharp_support < 0.25:
            rejection_reasons.append('Weak object boundary or gradual reflection')
        strong_boundary_with_weak_edge = edge_score >= 0.19 and supported_sectors >= 3 and (contrast_support >= 0.68) and (sharp_support >= 0.45)
        if rejection_reasons and strong_boundary_with_weak_edge:
            rejection_reasons = [reason for reason in rejection_reasons if reason not in ('Low edge score', 'Not enough supported sectors')]
        if candidate_id > len(primary) + len(contour_candidates):
            regular_large_boundary = edge_score >= 0.5 and supported_sectors >= 9 and (contrast_support >= 0.6)
            strong_large_boundary = edge_score >= 0.6 and supported_sectors >= 8 and (contrast_support >= 0.85) and (sharp_support >= 0.7)
            if not (regular_large_boundary or strong_large_boundary):
                rejection_reasons.append('Insufficient large-circle boundary support')
        color_difference = inside - outside
        median_chroma_difference = float(np.median(np.linalg.norm(color_difference[:, 1:], axis=1)))
        median_lightness_shift = abs(float(np.median(color_difference[:, 0])))
        if median_chroma_difference < 3.0 and median_lightness_shift < 15.0:
            rejection_reasons.append('Weak consistent color and lightness boundary')
        if rejection_reasons:
            continue
        valid_circles.append({'candidate_id': candidate_id, 'x': int(center_x), 'y': int(center_y), 'radius': int(radius), 'score': edge_score, 'sectors': supported_sectors, 'boundary_quality': (contrast_support + sharp_support) / 2})

    valid_circles.sort(key=lambda circle: (0.5 * circle['score'] + 0.5 * circle['boundary_quality'], circle['sectors']), reverse=True)
    for outer in valid_circles:
        for inner in valid_circles:
            if outer is inner:
                continue
            distance = np.hypot(outer['x'] - inner['x'], outer['y'] - inner['y'])
            if inner['radius'] < 0.7 * outer['radius'] and distance < 0.4 * outer['radius'] and (distance + inner['radius'] <= outer['radius']):
                inner['nested'] = True
    valid_circles.sort(key=lambda circle: not circle.get('nested', False), reverse=True)
    filtered_circles = []
    for current_circle in valid_circles:
        duplicate_found = False
        for accepted_circle in filtered_circles:
            center_distance = np.hypot(current_circle['x'] - accepted_circle['x'], current_circle['y'] - accepted_circle['y'])
            smaller_radius = min(current_circle['radius'], accepted_circle['radius'])
            larger_radius = max(current_circle['radius'], accepted_circle['radius'])
            radius_difference = abs(current_circle['radius'] - accepted_circle['radius'])
            same_center = center_distance < smaller_radius * 0.5
            similar_radius = radius_difference < larger_radius * 0.3
            overlap_area, _ = cv2.intersectConvexConvex(cv2.ellipse2Poly((current_circle['x'], current_circle['y']), (current_circle['radius'], current_circle['radius']), 0, 0, 360, 5).astype(np.float32), cv2.ellipse2Poly((accepted_circle['x'], accepted_circle['y']), (accepted_circle['radius'], accepted_circle['radius']), 0, 0, 360, 5).astype(np.float32))
            overlap_ratio = overlap_area / (np.pi * smaller_radius ** 2)
            overlapping_same_coin = overlap_ratio > 0.65 and center_distance < larger_radius * 0.5
            if same_center and similar_radius or overlapping_same_coin:
                duplicate_found = True
                break
        if not duplicate_found:
            filtered_circles.append(current_circle)
    filtered_circles.sort(key=lambda circle: (circle['y'], circle['x']))

    results = []
    for coin_id, circle in enumerate(filtered_circles, start=1):
        results.append({'id': coin_id, 'x': circle['x'], 'y': circle['y'], 'radius': circle['radius'], 'diameter': circle['radius'] * 2})
    return results



def refine_circles(image_rgb, results):
    if not results:
        return results
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    angles = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    cos_angles, sin_angles = np.cos(angles), np.sin(angles)
    height, width = gray.shape
    for coin in results:
        x, y, radius = coin['x'], coin['y'], coin['radius']
        search = max(3, round(radius * 0.08))
        distances = radius + np.arange(-search - 1, search + 2)
        xs = (x + cos_angles[:, None] * distances).astype(np.float32)
        ys = (y + sin_angles[:, None] * distances).astype(np.float32)
        samples = cv2.remap(gray, xs, ys, cv2.INTER_LINEAR).astype(float)
        strength = np.abs(samples[:, 2:] - samples[:, :-2])
        best = np.argmax(strength, axis=1)
        rows = np.arange(len(angles))
        good = (strength[rows, best] >= 12) & (best > 0) & (best < 2 * search)
        if good.sum() < 72:
            continue
        edge_radius = radius + best[good] - search
        points_x = cos_angles[good] * edge_radius
        points_y = sin_angles[good] * edge_radius
        matrix = np.column_stack((2 * points_x, 2 * points_y, np.ones(len(points_x))))
        dx, dy, constant = np.linalg.lstsq(matrix, points_x**2 + points_y**2, rcond=None)[0]
        new_radius = np.sqrt(max(0, constant + dx**2 + dy**2))
        old_error = np.median(np.abs(edge_radius - radius))
        new_error = np.median(np.abs(np.hypot(points_x - dx, points_y - dy) - new_radius))
        if np.hypot(dx, dy) > 0.05 * radius or abs(new_radius - radius) > 0.05 * radius:
            continue
        if new_error >= old_error * 0.8:
            continue
        new_x, new_y, new_radius = round(x + dx), round(y + dy), round(new_radius)
        if new_x - new_radius < 0 or new_y - new_radius < 0 or new_x + new_radius >= width or new_y + new_radius >= height:
            continue
        coin.update(x=new_x, y=new_y, radius=new_radius, diameter=2 * new_radius)
    return results

def detect_coins(image_rgb):
    prepared = prepare_image(image_rgb)
    if prepared is None:
        return []
    results = find_coins(image_rgb, 0.15, prepared)
    extra_coins = find_coins(image_rgb, 0.08, prepared)

    for coin in extra_coins:
        if any(np.hypot(coin["x"] - old["x"], coin["y"] - old["y"])
               < 0.85 * (coin["radius"] + old["radius"]) for old in results):
            continue
        results.append(coin)

    results = [coin for coin in results if not any(
        coin["radius"] < 0.65 * outer["radius"]
        and np.hypot(coin["x"] - outer["x"], coin["y"] - outer["y"]) + coin["radius"] <= 1.05 * outer["radius"]
        for outer in results if outer is not coin)]
    results.sort(key=lambda coin: (coin["y"], coin["x"]))
    for coin_id, coin in enumerate(results, start=1):
        coin["id"] = coin_id
    return refine_circles(image_rgb, results)
