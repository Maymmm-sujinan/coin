import cv2
import numpy as np


def detect_coins(image_rgb):
    """ตรวจจับเหรียญจากภาพ RGB และคืนพิกัดวงกลมอ้างอิงภาพต้นฉบับ

    Args:
        image_rgb: ภาพ RGB ในรูปแบบ NumPy array

    Returns:
        list[dict]: เช่น [{"id": 1, "x": 80, "y": 120, "radius": 25}]
    """
    if image_rgb is None or not isinstance(image_rgb, np.ndarray):
        return []

    if image_rgb.size == 0 or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        return []

    height, width = image_rgb.shape[:2]

    if height < 20 or width < 20:
        return []

    # แปลงภาพ RGB เป็นภาพขาวดำ และลดสัญญาณรบกวน
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.medianBlur(gray, 5)

    # ตรวจจับวงกลมด้วย Hough Circle Transform
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=int(min(height, width) * 0.18),
        param1=120,
        param2=50,
        minRadius=max(8, int(min(height, width) * 0.025)),
        maxRadius=int(min(height, width) * 0.12),
    )

    detected = []

    if circles is not None:
        circles = np.round(circles[0]).astype(int)

        for x, y, radius in circles:

            # ตรวจสอบขอบเขตภาพ
            if radius <= 0:
                continue

            if x - radius < 0 or y - radius < 0:
                continue

            if x + radius >= width or y + radius >= height:
                continue

            # ป้องกันการตรวจจับเหรียญซ้ำ
            duplicate = False

            for old_x, old_y, old_radius in detected:
                distance = np.hypot(x - old_x, y - old_y)

                if distance < min(radius, old_radius) * 0.65:
                    duplicate = True
                    break

            if not duplicate:
                detected.append((int(x), int(y), int(radius)))

    # เรียงจากบนลงล่าง และซ้ายไปขวา
    detected.sort(key=lambda coin: (coin[1], coin[0]))

    return [
        {
            "id": index,
            "x": x,
            "y": y,
            "radius": radius
        }
        for index, (x, y, radius) in enumerate(detected, start=1)
    ]