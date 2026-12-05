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
MIN_IMAGE_SHORT_SIDE = 480
QUALITY_MAX_SIDE = 640
DARK_MEAN_INTENSITY = 50
BRIGHT_MEAN_INTENSITY = 220
LOW_EDGE_VARIANCE = 60


def make_sample():
    """Create an overhead sample with seven separated coins and known positions."""
    image = np.full((400, 640, 3), (43, 57, 67), dtype=np.uint8)
    coins = []
    positions = [(95, 105), (245, 105), (395, 105), (545, 105),
                 (170, 280), (320, 280), (470, 280)]
    radii = (34, 34, 42, 42, 42, 49, 49)
    for coin_id, ((x, y), radius) in enumerate(zip(positions, radii), start=1):
        coins.append({"id": coin_id, "x": x, "y": y, "radius": radius})
        cv2.circle(image, (x, y), radius, (176, 181, 189), -1, cv2.LINE_AA)
        cv2.circle(image, (x, y), radius - 5, (119, 126, 140), 2, cv2.LINE_AA)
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

    if cv2.Laplacian(gray, cv2.CV_64F).var() < LOW_EDGE_VARIANCE:
        warnings.append("รายละเอียดขอบในภาพต่ำ ลองเช็กโฟกัสและถือกล้องให้นิ่ง")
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


def summarize_detected_coins(coins):
    """Use the detector's optional denom field and the team's tally when available."""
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
    st.set_page_config(page_title="นับเหรียญไทยจากภาพ")
    st.title("นับเหรียญไทยจากภาพ")
    st.caption("ถ่ายภาพจากด้านบน ใช้พื้นหลังเรียบ และวางเหรียญแยกจากกัน")

    if detect_coins is None:
        st.info("โหมดเดโม · ใช้ตำแหน่งเหรียญจำลองในรูปตัวอย่าง")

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
        for warning in image_quality_warnings(image_rgb):
            st.warning(warning)

    if detect_coins is None and image_key != "sample":
        st.image(image_rgb, caption="ภาพที่อัปโหลด")
        st.warning("ยังตรวจจับเหรียญในภาพอัปโหลดไม่ได้ในโหมดเดโม ลองกดดูภาพตัวอย่างด้านบน")
        return

    if "detected_coins" not in st.session_state:
        st.session_state.detected_coins = (
            sample_coins if detect_coins is None else detect_coins(image_rgb)
        )
    coins = st.session_state.detected_coins
    st.metric("เหรียญที่ตรวจพบ", f"{len(coins)} เหรียญ")
    st.image(annotate_image(image_rgb, coins), caption="ภาพพร้อมวงและหมายเลขเหรียญ")
    if not coins:
        st.warning("ไม่พบเหรียญในภาพ")
        return

    if image_key == "sample" and detect_coins is None:
        return

    counts, unassigned, total = summarize_detected_coins(coins)
    if unassigned == len(coins):
        st.caption("ยอดเงินจะแสดงเมื่อระบบระบุชนิดเหรียญได้")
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
