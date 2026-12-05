from hashlib import sha256

import cv2
import numpy as np
import streamlit as st


try:
    from coin_detection import detect_coins
except ModuleNotFoundError as error:
    if error.name != "coin_detection":
        raise
    detect_coins = None

try:
    import coin_tally
except ModuleNotFoundError as error:
    if error.name != "coin_tally":
        raise
    coin_tally = None


DENOMINATIONS = (1, 2, 5, 10)
# Royal Thai Mint specifications for current circulation coins.
COIN_DIAMETER_MM = {1: 20, 2: 21.75, 5: 24, 10: 26}
MIN_IMAGE_SHORT_SIDE = 480
QUALITY_MAX_SIDE = 640
PREVIEW_MAX_WIDTH = 640
PREVIEW_MAX_HEIGHT = 440

PAGE_STYLE = """
<style>
.st-key-coin_header {
    border-inline-start: 4px solid #2ca375;
    padding-inline-start: 1rem;
}
.st-key-coin_upload {
    border-radius: 16px;
}
.st-key-coin_result {
    border-radius: 16px;
}
.st-key-coin_result [data-testid="stImage"] {
    display: flex;
    justify-content: center;
}
.st-key-coin_result img {
    border-radius: 12px;
}
</style>
"""
DARK_MEAN_INTENSITY = 50
BRIGHT_MEAN_INTENSITY = 220
LOW_EDGE_VARIANCE = 60


def make_sample():
    """Create an overhead sample with seven separated coins and known positions."""
    image = np.full((400, 640, 3), (43, 57, 67), dtype=np.uint8)
    coins = []
    positions = [(95, 105), (245, 105), (395, 105), (545, 105),
                 (170, 280), (320, 280), (470, 280)]
    radii = (36, 36, 43, 43, 43, 47, 47)
    for coin_id, ((x, y), radius) in enumerate(zip(positions, radii), start=1):
        coins.append({"id": coin_id, "x": x, "y": y, "radius": radius})
        cv2.circle(image, (x, y), radius, (176, 181, 189), -1, cv2.LINE_AA)
        if coin_id >= 6:
            cv2.circle(image, (x, y), radius - 11, (205, 164, 86), -1, cv2.LINE_AA)
    return image, coins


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
        warnings.append(
            f"ความละเอียดภาพต่ำ ({width} × {height} พิกเซล) "
            f"แนะนำให้ด้านสั้นยาวอย่างน้อย {MIN_IMAGE_SHORT_SIDE} พิกเซล"
        )

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    if max(height, width) > QUALITY_MAX_SIDE:
        scale = QUALITY_MAX_SIDE / max(height, width)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)

    mean_intensity = float(gray.mean())
    if mean_intensity < DARK_MEAN_INTENSITY:
        warnings.append("ภาพมืดเกินไป ลองเพิ่มแสงให้ส่องทั่วเหรียญ")
    elif mean_intensity > BRIGHT_MEAN_INTENSITY:
        warnings.append("ภาพสว่างเกินไป ลองลดแสงจ้าหรือเลี่ยงแสงสะท้อน")

    # Compare regional averages so texture alone cannot trigger a shadow warning.
    tiles = cv2.resize(gray, (4, 4), interpolation=cv2.INTER_AREA)
    dark, bright = np.percentile(tiles, (15, 85))
    if dark < 100 and bright - dark >= 65:
        warnings.append(
            "แสงไม่สม่ำเสมอหรืออาจมีเงา ลองย้ายให้แสงส่องทั่วภาพและใช้พื้นหลังสีเรียบ"
        )
    if cv2.Laplacian(gray, cv2.CV_64F).var() < LOW_EDGE_VARIANCE:
        warnings.append("ภาพอาจเบลอหรือรายละเอียดต่ำ ลองแตะโฟกัสที่เหรียญและถือกล้องให้นิ่ง")
    return warnings


def coin_quality_warnings(image_rgb, coins):
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    dark_ids, glare_ids, soft_ids = [], [], []
    for coin in coins:
        x, y, radius = (int(coin[field]) for field in ("x", "y", "radius"))
        half = int(radius * 0.6)
        if half < 8 or not (0 <= x - half and x + half < width
                            and 0 <= y - half and y + half < height):
            continue
        patch = gray[y - half:y + half + 1, x - half:x + half + 1]
        if patch.mean() < DARK_MEAN_INTENSITY:
            dark_ids.append(coin["id"])
        if np.mean(patch >= 248) >= 0.12:
            glare_ids.append(coin["id"])
        if patch.shape[0] > 96:
            patch = cv2.resize(patch, (96, 96), interpolation=cv2.INTER_AREA)
        if cv2.Laplacian(patch, cv2.CV_64F).var() < 25:
            soft_ids.append(coin["id"])

    warnings = []
    for ids, message in (
        (dark_ids, "แสงน้อยบริเวณเหรียญหมายเลข {} ลองเพิ่มแสงให้ทั่ว"),
        (glare_ids, "อาจมีแสงสะท้อนบริเวณเหรียญหมายเลข {} ลองเลี่ยงแฟลชหรือเปลี่ยนทิศทางแสง"),
        (soft_ids, "รายละเอียดต่ำบริเวณเหรียญหมายเลข {} ลองเช็กโฟกัส"),
    ):
        if ids:
            warnings.append(message.format(", ".join(map(str, ids))))

    if any(
        np.hypot(coin["x"] - other["x"], coin["y"] - other["y"])
        <= 1.08 * (coin["radius"] + other["radius"])
        for index, coin in enumerate(coins)
        for other in coins[index + 1:]
    ):
        warnings.append("เหรียญบางคู่ชิดกัน ลองเว้นช่องว่างให้เห็นขอบของแต่ละเหรียญชัดเจน")
    return warnings


def annotate_image(image_rgb, coins):
    marked = image_rgb.copy()
    for coin in coins:
        x, y, radius = (int(coin[field]) for field in ("x", "y", "radius"))
        cv2.circle(marked, (x, y), radius, (34, 235, 135), 3, cv2.LINE_AA)
        label = str(coin["id"])
        (width, height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        origin = (max(0, x - width // 2), max(height, y - radius - 6))
        cv2.putText(marked, label, origin, cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(marked, label, origin, cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return marked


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
    gold = (hue >= 12) & (hue <= 42) & (saturation >= 48) & (brightness >= 60)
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
        return tally.counts(), tally.unassigned(), tally.total()
    return (
        {value: values.count(value) for value in DENOMINATIONS},
        values.count(None),
        sum(value for value in values if value is not None),
    )


def preview_image(image_rgb):
    height, width = image_rgb.shape[:2]
    scale = min(PREVIEW_MAX_WIDTH / width, PREVIEW_MAX_HEIGHT / height, 1)
    if scale == 1:
        return image_rgb
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image_rgb, size, interpolation=cv2.INTER_AREA)


def hide_sample():
    st.session_state.show_sample = False


def select_image():
    upload = st.file_uploader(
        "อัปโหลดภาพ JPG หรือ PNG",
        type=("jpg", "jpeg", "png"),
        on_change=hide_sample,
    )
    show_sample = st.session_state.get("show_sample", False)
    label = "ซ่อนภาพตัวอย่าง" if show_sample else "กดเพื่อดูภาพตัวอย่าง"
    if st.button(label, key="toggle_sample"):
        st.session_state.show_sample = not show_sample
        st.rerun()
    if show_sample:
        return "sample", None
    if upload is None:
        return "no-upload", None
    data = upload.getvalue()
    return ("upload", upload.name, sha256(data).hexdigest()), data


def reset_on_image_change(image_key):
    if st.session_state.get("active_image") == image_key:
        return
    st.session_state.active_image = image_key
    st.session_state.pop("detected_coins", None)


def main():
    st.set_page_config(page_title="Coin · นับเหรียญไทยจากภาพ")
    st.html(PAGE_STYLE)
    with st.container(key="coin_header"):
        st.title("นับเหรียญไทยจากภาพ")
        st.caption("ถ่ายจากด้านบน ใช้พื้นหลังสีเรียบ และเว้นระยะระหว่างเหรียญ")

    if detect_coins is None:
        st.info("โหมดเดโม · ใช้ตำแหน่งเหรียญจำลองในรูปตัวอย่าง")

    with st.container(border=True, key="coin_upload"):
        image_key, data = select_image()
    reset_on_image_change(image_key)

    sample_coins = []
    if image_key == "sample":
        image_rgb, sample_coins = make_sample()
    elif data is None:
        return
    else:
        image_rgb = decode_image(data)
        if image_rgb is None:
            st.error("เปิดรูปไม่ได้ กรุณาเลือกไฟล์ JPG หรือ PNG ที่เปิดได้")
            return
    quality_warnings = image_quality_warnings(image_rgb) if image_key != "sample" else []

    if detect_coins is None and image_key != "sample":
        with st.container(border=True, key="coin_result"):
            st.image(preview_image(image_rgb), caption="ภาพที่อัปโหลด")
            for warning in quality_warnings:
                st.warning(warning)
            st.warning("ยังตรวจจับเหรียญในภาพอัปโหลดไม่ได้ในโหมดเดโม ลองกดดูภาพตัวอย่างด้านบน")
        return

    if "detected_coins" not in st.session_state:
        detected = sample_coins if detect_coins is None else detect_coins(image_rgb)
        st.session_state.detected_coins = classify_detected_coins(image_rgb, detected)
    coins = st.session_state.detected_coins
    if image_key != "sample" and coins:
        quality_warnings.extend(coin_quality_warnings(image_rgb, coins))

    with st.container(border=True, key="coin_result"):
        st.metric("เหรียญที่ตรวจพบ", f"{len(coins)} เหรียญ")
        st.image(
            preview_image(annotate_image(image_rgb, coins)),
            caption="ภาพพร้อมวงและหมายเลขเหรียญ",
        )
        for warning in quality_warnings:
            st.warning(warning)
        if not coins:
            st.warning("ไม่พบเหรียญในภาพ")
            return

    st.subheader("สรุปมูลค่า")
    st.caption("ประเมินจากสีและขนาดสัมพัทธ์ของเหรียญไทย 1, 2, 5 และ 10 บาท")
    counts, unassigned, total = summarize_detected_coins(coins)
    if unassigned == len(coins):
        st.caption("ยังระบุชนิดเหรียญไม่ได้ ลองถ่ายจากด้านบนและให้เห็นสีเหรียญชัดเจน")
        return
    if unassigned:
        st.metric("ยอดเฉพาะเหรียญที่ระบุชนิดได้", f"{total} บาท")
        st.caption(f"ยังระบุชนิดไม่ได้ {unassigned} เหรียญ")
    else:
        st.metric("ยอดรวม", f"{total} บาท")
    for column, value in zip(st.columns(4), DENOMINATIONS):
        column.metric(f"เหรียญ {value} บาท", counts[value])


if __name__ == "__main__":
    main()
