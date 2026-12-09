from base64 import b64encode
from datetime import datetime
from hashlib import sha256
from html import escape
import os
from sqlite3 import Error as DatabaseError
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import streamlit as st
import requests


from member_3_web.coin_analysis import (
    COIN_DIAMETER_MM,
    DENOMINATIONS,
    analyze_coins,
    coin_quality_warnings,
    coin_tally,
    decode_image,
    detect_coins,
    enhance_coin_lighting,
    image_quality_warnings,
    summarize_detected_coins,
)
from member_3_web.coin_history import get_analysis, get_analysis_image, list_analyses, save_analysis


PREVIEW_MAX_WIDTH = 640
PREVIEW_MAX_HEIGHT = 320
EXPANDED_MAX_WIDTH = 960
EXPANDED_MAX_HEIGHT = 900

PAGE_STYLE = """
<style>
:root { --coin-font: Tahoma, "Leelawadee UI", "Thonburi", Arial, sans-serif; }
html, body, [data-testid="stApp"], [data-testid="stApp"] :is(
    h1, h2, h3, h4, p, button, label, input, small, figcaption, li,
    [data-testid="stMetricValue"], [data-testid="stMetricLabel"]
) {
    font-family: var(--coin-font);
}
[data-testid="stAppViewContainer"] {
    background: radial-gradient(ellipse at 15% 0%, #174d37 0%, #102e23 34%, #080d0c 78%);
    color: #eaf7f0;
}
[data-testid="stHeader"] { background: transparent; color: #eaf7f0; }
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"], #MainMenu { display: none; }
[data-testid="stMain"] :is(h1, h2, h3, [data-testid="stMetricValue"]) { color: #f4fbf6; }
[data-testid="stMain"] :is([data-testid="stCaptionContainer"], [data-testid="stMetricLabel"], figcaption),
[data-testid="stMain"] :is([data-testid="stCaptionContainer"], [data-testid="stMetricLabel"]) p {
    color: #daeee3;
    opacity: 1;
}
[data-testid="stMain"] :is(
    [data-testid="stCheckbox"] label,
    [data-testid="stSelectbox"] [data-testid="stWidgetLabel"]
) p { color: #eaf7f0; }
/* Set foreground and background together for Streamlit controls. */
:is([data-testid="stMain"], [data-testid="stDialog"]) :where(
    [data-testid="stButton"], [data-testid="stDownloadButton"],
    [data-testid="stCameraInput"]
) button {
    background: #edf8f1;
    color: #173a2c;
    border-color: #9bc7ad;
    font-weight: 600;
}
:is([data-testid="stMain"], [data-testid="stDialog"]) :where(
    [data-testid="stButton"], [data-testid="stDownloadButton"],
    [data-testid="stCameraInput"]
) button:hover {
    background: #ccebd8;
    color: #112f24;
}
:is([data-testid="stMain"], [data-testid="stDialog"]) button p { color: inherit; }
[data-testid="stMain"] [data-testid="stExpander"] summary {
    color: #f1faf4;
    background: #23493b;
}
[data-testid="stMain"] [data-testid="stExpander"] summary p { color: inherit; }
[data-testid="stMain"] [data-testid="stExpander"] summary:hover p { color: #ffffff; }
[data-testid="stMain"] [data-testid="stCameraInput"] video {
    max-height: 340px;
    object-fit: contain;
    background: #0b1511;
}
[data-testid="stMainBlockContainer"] {
    max-width: 76rem;
    padding: clamp(1rem, 3vw, 2rem) clamp(1rem, 3vw, 2rem) 1.25rem;
}
.st-key-coin_header h1 {
    font-size: clamp(1.55rem, 3vw, 2.25rem);
    padding: 0;
}
.st-key-coin_header p { margin-bottom: 0; }
.st-key-coin_upload [data-testid="stFileUploaderDropzone"] {
    min-height: 0;
    padding: .55rem .7rem;
}
.st-key-coin_result [data-testid="stMetricValue"] { font-size: 1.8rem; }
.st-key-coin_summary h3 { padding: 0; }
.st-key-coin_header {
    border-inline-start: 4px solid #57d495;
    padding-inline-start: 1rem;
}
.st-key-coin_upload, .st-key-coin_result, .st-key-coin_example {
    background: #102a22;
    border: 1px solid #315547;
    border-radius: 16px;
    padding: 1rem;
}
.st-key-coin_upload [data-testid="stWidgetLabel"] p { color: #eaf7f0; }
.st-key-coin_upload [data-testid="stFileUploaderDropzone"] {
    background: #1b3b30;
    color: #eaf7f0;
    border: 1px dashed #5e8d78;
}
.st-key-coin_upload [data-testid="stFileUploaderDropzoneInstructions"] {
    color: #e7f7ee;
}
.st-key-coin_upload [data-testid="stFileUploaderDropzoneInstructions"] :is(span, small, p) {
    color: #e7f7ee;
}
.st-key-coin_upload [data-testid="stFileUploaderDropzone"] button {
    color: #153b2b;
    background: #f0fff6;
    border-color: #f0fff6;
    font-weight: 600;
}
.st-key-coin_upload [data-testid="stFileUploaderDropzone"] button:hover {
    color: #0b2b1a;
    background: #bceecd;
}
.st-key-coin_upload button[aria-label="Add files"] { display: none; }
.st-key-toggle_sample button {
    background: #86e3af;
    border: 1px solid #86e3af;
    color: #0b2b1a;
    font-weight: 600;
}
.st-key-toggle_sample button:hover {
    background: #adf2c9;
    border-color: #adf2c9;
    color: #0b2b1a;
}
.st-key-sample_open .st-key-toggle_sample button {
    background: #ffd790;
    border-color: #ffd790;
    color: #3d2b10;
}
.st-key-sample_open .st-key-toggle_sample button:hover {
    background: #ffe7bb;
    border-color: #ffe7bb;
    color: #3d2b10;
}
.coin-preview { margin: 0; text-align: center; }
.coin-preview img {
    display: block;
    max-width: 100%;
    height: auto;
    margin-inline: auto;
    border-radius: 12px;
}
.coin-preview figcaption {
    margin-top: .5rem;
    font-size: .85rem;
}
.st-key-toggle_preview button {
    background: #e4f8ec;
    border-color: #e4f8ec;
    color: #113b29;
    font-weight: 600;
}
.st-key-toggle_preview button:hover {
    background: #bdf0d0;
    color: #113b29;
}
.coin-quality-heading {
    color: #ff9b9b;
    font-size: .72rem;
    font-style: italic;
    text-align: center;
    margin: 0 0 .35rem;
}
ul.coin-quality {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: .35rem;
    list-style: none;
    margin: 0;
    padding: 0;
}
.coin-quality li {
    background: #3b2f18;
    border: 1px solid #74592d;
    border-radius: .9rem;
    color: #ffe0a5;
    font-size: .78rem;
    line-height: 1.45;
    margin: 0;
    padding: .24rem .6rem;
}
.st-key-coin_summary {
    background: #102a22;
    border: 1px solid #416854;
    border-radius: 16px;
    padding: 1rem;
}
.st-key-coin_summary [data-testid="stMetricValue"] { color: #aaf2c5 !important; }
.st-key-coin_summary [data-testid="stMetricLabel"] p { white-space: normal; }
.coin-chart-title {
    color: #e8f7ee;
    font-size: .85rem;
    margin: 0 0 .5rem;
    font-weight: 600;
}
ul.coin-chart, ul.coin-breakdown {
    list-style: none;
    margin: 0;
    padding: 0;
}
.coin-chart li {
    display: grid;
    grid-template-columns: 3.25rem minmax(1rem, 1fr) auto;
    align-items: center;
    gap: .5rem;
    color: #e7f7ee;
    font-size: .8rem;
    margin: 0 0 .4rem;
}
.coin-chart-track {
    height: .5rem;
    border-radius: 1rem;
    overflow: hidden;
    background: #244c3e;
}
.coin-chart-fill {
    display: block;
    height: 100%;
    border-radius: inherit;
    background: #86e3af;
}
.coin-chart strong {
    color: #d9f9e6;
    font-variant-numeric: tabular-nums;
}
.coin-breakdown {
    list-style: none;
    padding: 0;
    margin: 0;
    display: grid;
    gap: .4rem;
}
.coin-breakdown li {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto auto;
    align-items: center;
    gap: .5rem;
    padding: .35rem .5rem;
    background: #193a30;
    border-radius: .6rem;
    color: #f1fff6;
    font-size: .9rem;
}
.coin-breakdown .coin-quantity { color: #dcf3e7; }
.coin-breakdown strong {
    color: #aaf2c5;
    min-width: 3rem;
    text-align: end;
}

.coin-unassigned {
    display: inline-block;
    padding: .25rem .65rem;
    border: 1px solid #947044;
    border-radius: .9rem;
    background: #392b1c;
    color: #ffda9c;
    font-size: .82rem;
    font-weight: 600;
    margin: 0;
}
.st-key-coin_guide, .st-key-coin_history {
    background: #102a22;
    border: 1px solid #416854;
    border-radius: 14px;
    padding: .85rem 1rem;
}
.st-key-coin_guide h2, .st-key-coin_history h3 {
    color: #f1fbf4;
    font-size: 1.08rem;
    padding: 0;
}
.st-key-coin_history [data-testid="stTable"] :is(th, td, th *, td *) {
    color: #f1fbf4;
    font-family: var(--coin-font);
}
.st-key-coin_history [data-testid="stTable"] th {
    background: #254d3d;
    font-weight: 700;
}
.st-key-coin_history [data-testid="stTable"] td {
    background: #17362b;
}
.st-key-coin_history [data-testid="stTable"] tbody tr:nth-child(even) td {
    background: #1d4033;
}
.st-key-coin_history [data-testid="stTable"] :is(th, td) {
    border-color: #456b59;
}
.coin-photo-tips {
    color: #dbf0e3;
    padding-inline-start: 1.3rem;
    margin: .5rem 0 0;
    font-size: .95rem;
    line-height: 1.65;
}
</style>
"""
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


def show_quality_warnings(warnings):
    if warnings:
        items = "".join(f"<li>{escape(warning)}</li>" for warning in dict.fromkeys(warnings))
        st.html(
            '<p class="coin-quality-heading">*ผลอาจคลาดเคลื่อนเนื่องจาก*</p>'
            f'<ul class="coin-quality" aria-label="คำเตือนคุณภาพภาพ">{items}</ul>'
        )


def preview_image(image_rgb, max_width=PREVIEW_MAX_WIDTH, max_height=PREVIEW_MAX_HEIGHT):
    height, width = image_rgb.shape[:2]
    scale = min(max_width / width, max_height / height, 1)
    if scale == 1:
        return image_rgb
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image_rgb, size, interpolation=cv2.INTER_AREA)


def toggle_preview():
    st.session_state.preview_expanded = not st.session_state.get("preview_expanded", False)


def jpeg_bytes(image_rgb):
    ok, buffer = cv2.imencode(".jpg", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("แปลงภาพเพื่อบันทึกไม่สำเร็จ")
    return buffer.tobytes()


def show_image(image_rgb, caption, *, zoomable=True):
    expanded = zoomable and st.session_state.get("preview_expanded", False)
    if zoomable:
        st.button("ย่อภาพ" if expanded else "ขยายภาพ", key="toggle_preview", on_click=toggle_preview)
    max_width = EXPANDED_MAX_WIDTH if expanded else PREVIEW_MAX_WIDTH
    max_height = EXPANDED_MAX_HEIGHT if expanded else PREVIEW_MAX_HEIGHT
    fitted = preview_image(image_rgb, max_width, max_height)
    data = b64encode(jpeg_bytes(fitted)).decode("ascii")
    description = escape(caption)
    st.html(
        '<figure class="coin-preview">'
        f'<img src="data:image/jpeg;base64,{data}" alt="{description}" '
        f'width="{fitted.shape[1]}" height="{fitted.shape[0]}">'
        f'<figcaption>{description}</figcaption></figure>'
    )


def select_image():
    from_camera = st.toggle("ใช้กล้องแทนไฟล์")
    if from_camera:
        st.caption("จัดเหรียญให้อยู่ในภาพ แล้วกด Take Photo (ถ่ายภาพ) เพื่อเริ่มนับ")
        upload = st.camera_input("ถ่ายภาพเหรียญ")
    else:
        upload = st.file_uploader(
            "อัปโหลดภาพ 1 ไฟล์ (JPG หรือ PNG)",
            type=("jpg", "jpeg", "png"),
            accept_multiple_files=False,
        )
        if upload is not None:
            st.caption("ต้องการเปลี่ยนภาพ ให้กด × ที่ไฟล์เดิมแล้วเลือกภาพใหม่")
    show_sample = st.session_state.get("show_sample", False)
    label = "ซ่อนภาพตัวอย่าง" if show_sample else "กดเพื่อดูภาพตัวอย่าง"
    with st.container(key="sample_open" if show_sample else "sample_closed"):
        if st.button(label, key="toggle_sample"):
            st.session_state.show_sample = not show_sample
            st.rerun()
    if upload is None:
        return ("sample" if show_sample else "no-upload"), None
    data = upload.getvalue()
    return ("camera" if from_camera else "upload", upload.name, sha256(data).hexdigest()), data


def coin_value_label(value):
    return "ยังระบุชนิดไม่ได้" if value is None else f"{value} บาท"


def review_coins(image_rgb, coins):
    revision = st.session_state.analysis_revision
    edits = st.session_state.setdefault("coin_reviews", {})
    by_id = {coin["id"]: coin for coin in coins}
    values = {coin_id: edits.get(coin_id, (coin["denom"], ""))[0]
              for coin_id, coin in by_id.items()}
    unknown = [coin_id for coin_id, value in values.items() if value is None]
    selection_key = f"review_selection_{revision}"
    if selection_key not in st.session_state:
        st.session_state[selection_key] = unknown[0] if unknown else next(iter(by_id))

    def status(coin_id):
        value = values[coin_id]
        if value is None:
            return "รอตรวจ · ยังระบุชนิดไม่ได้"
        source = edits.get(coin_id, (None, "ระบบประเมิน"))[1]
        return f"{source} · {coin_value_label(value)}"

    with st.expander("ดูภาพและแก้ชนิดรายเหรียญ", expanded=True):
        st.caption("เลือกหมายเลขตามภาพด้านบน แล้วตรวจจากภาพซูม")
        st.write(f"ยังระบุชนิดไม่ได้ {len(unknown)} จาก {len(coins)} เหรียญ")
        selected = st.selectbox(
            "เลือกเหรียญเพื่อตรวจหรือแก้",
            tuple(by_id),
            format_func=lambda coin_id: f"เหรียญ {coin_id} · {status(coin_id)}",
            key=selection_key,
        )
        if unknown:
            next_id = next((coin_id for coin_id in unknown if coin_id > selected), unknown[0])
            st.button(
                "ไปเหรียญถัดไปที่ยังไม่ทราบชนิด",
                on_click=st.session_state.update,
                args=({selection_key: next_id},),
                disabled=next_id == selected,
            )

        coin = by_id[selected]
        x, y, radius = (int(coin[field]) for field in ("x", "y", "radius"))
        half = max(1, round(radius * 1.18))
        height, width = image_rgb.shape[:2]
        crop = image_rgb[max(y - half, 0):min(y + half + 1, height),
                         max(x - half, 0):min(x + half + 1, width)]
        photo, editor = st.columns([1, 2])
        with photo:
            show_image(crop, f"เหรียญ {selected}", zoomable=False)
        with editor:
            if values[selected] is None:
                st.warning(status(selected))
            else:
                st.markdown(f"**{status(selected)}**")
            st.caption(f"ผลเดิมจากระบบ · {coin_value_label(coin['denom'])}")
            if values[selected] is None and coin.get("suggested") is not None:
                st.caption(
                    f"แนะนำ {coin['suggested']} บาท · คะแนน {coin['confidence']:.0%}"
                )

            value_key = f"review_value_{revision}_{selected}"
            if value_key not in st.session_state:
                st.session_state[value_key] = values[selected] or 0

            def update_value():
                edits[selected] = (st.session_state[value_key] or None, "แก้ด้วยตนเอง")

            st.selectbox(
                "มูลค่าเหรียญ",
                (0, *DENOMINATIONS),
                format_func=lambda value: coin_value_label(value or None),
                key=value_key,
                on_change=update_value,
            )

        if values[selected] is not None and unknown:
            def apply_reference():
                pixels_per_mm = 2 * coin["radius"] / COIN_DIAMETER_MM[values[selected]]
                for coin_id in unknown:
                    size = 2 * by_id[coin_id]["radius"] / pixels_per_mm
                    nearest = min(DENOMINATIONS, key=lambda value: abs(size - COIN_DIAMETER_MM[value]))
                    if abs(size - COIN_DIAMETER_MM[nearest]) <= 0.65:
                        edits[coin_id] = (nearest, "ประเมินจากเหรียญอ้างอิง")

            st.button("ใช้เหรียญนี้ช่วยประเมินเหรียญที่ยังไม่ทราบชนิด", on_click=apply_reference)

    return [dict(coin, denom=values[coin["id"]]) for coin in coins]


def show_history(home_page):
    with st.container(key="coin_header"):
        st.title("ประวัติผลนับ")
        st.caption("เลือกผลนับเพื่อดูภาพและสรุปยอดที่บันทึกไว้")
        if st.button("กลับไปหน้านับเหรียญ"):
            st.switch_page(home_page)
    try:
        records = list_analyses()
    except DatabaseError:
        st.error("เปิดประวัติผลนับไม่ได้")
        return
    if not records:
        st.info("ยังไม่มีผลนับที่บันทึก")
        return

    labels = {}
    for record in records:
        date = datetime.fromisoformat(record["created_at"]).astimezone(ZoneInfo("Asia/Bangkok"))
        labels[record["id"]] = f"#{record['id']} · {date:%d/%m/%Y %H:%M} · {record['source']}"
    selected = st.selectbox("เลือกรายการที่บันทึก", tuple(labels), format_func=labels.get)
    try:
        record = get_analysis(selected)
        saved_image = get_analysis_image(selected)
    except DatabaseError:
        st.error("เปิดรายละเอียดประวัติไม่ได้")
        return
    if record is None:
        st.warning("ไม่พบผลนับ")
        return

    summary_panel, image_panel = st.columns([5, 4], gap="medium")
    with image_panel, st.container(key="coin_result"):
        st.subheader("ภาพที่บันทึก")
        image_rgb = decode_image(saved_image)
        if image_rgb is None:
            st.info("รายการนี้ไม่มีภาพที่บันทึกไว้")
        else:
            show_image(image_rgb, "ภาพพร้อมวงและหมายเลขเหรียญ", zoomable=False)

    with summary_panel, st.container(key="coin_history"):
        st.subheader("สรุปผลที่บันทึก")
        count = record["total_coins"]
        unknown = record["unassigned"]
        partial = record.get("status", "partial" if unknown else "complete") == "partial"
        total = f"{record['total_baht']} บาท" if count > unknown else "ยังไม่ทราบ"
        amount, found, unresolved = st.columns(3)
        amount.metric("ยอดที่ระบุได้" if partial else "ยอดรวม", total)
        found.metric("จำนวนที่พบ", f"{count} เหรียญ")
        unresolved.metric("ยังไม่ทราบชนิด", f"{unknown} เหรียญ")

        rows = []
        for value in DENOMINATIONS:
            quantity = record["counts"].get(str(value), 0)
            if quantity:
                rows.append({
                    "ชนิดเหรียญ": f"{value} บาท",
                    "จำนวน": f"{quantity} เหรียญ",
                    "ยอดย่อย": f"{quantity * value} บาท",
                })
        if unknown:
            rows.append({
                "ชนิดเหรียญ": "ยังระบุชนิดไม่ได้",
                "จำนวน": f"{unknown} เหรียญ",
                "ยอดย่อย": "—",
            })
        st.table(rows)
        with st.expander("ดูหมายเลขเหรียญจากภาพ"):
            st.table([
                {"หมายเลขบนภาพ": f"เหรียญ {coin['id']}", "ชนิดเหรียญ": coin_value_label(coin["value"])}
                for coin in record["coins"]
            ])


def coin_api_url():
    return os.environ.get("COIN_API_URL", "http://127.0.0.1:8000").rstrip("/")


def analyze_for_web(image_rgb, data, *, close_coins, enhance_lighting, sharpen, fallback_coins=()):
    options = {
        "close_coins": close_coins,
        "enhance_lighting": enhance_lighting,
        "sharpen": sharpen,
    }
    service_url = coin_api_url()
    if data is None or not service_url:
        return analyze_coins(
            image_rgb, verify_outlines=data is not None, fallback_coins=fallback_coins, **options
        )

    image_to_send = enhance_coin_lighting(image_rgb) if enhance_lighting else image_rgb
    if sharpen:
        blurred = cv2.GaussianBlur(image_to_send, (0, 0), 1.2)
        image_to_send = cv2.addWeighted(image_to_send, 1.5, blurred, -0.5, 0)
    response = requests.post(
        f"{service_url}/api/detect",
        files={"file": ("coin-image.jpg", jpeg_bytes(image_to_send), "image/jpeg")},
        timeout=(3, 30),
    )
    response.raise_for_status()
    result = response.json()
    height, width = image_rgb.shape[:2]
    # The original API detects in its resized image. Convert back for overlays and crops.
    scale_x = width / result["image"]["width"]
    scale_y = height / result["image"]["height"]
    radius_scale = (scale_x + scale_y) / 2
    coins = [
        dict(coin, id=index, x=coin["x"] * scale_x, y=coin["y"] * scale_y,
             radius=coin["r"] * radius_scale)
        for index, coin in enumerate(result["coins"], start=1)
    ]
    return coins, 0


def show_lighting_comparison(image_rgb, data, coins, *, close_coins, enhanced_lighting, sharpen):
    """Compare the same image with the standard and enhanced-lighting pipeline."""
    alternative_mode = (close_coins, not enhanced_lighting, sharpen)
    cached = st.session_state.get("lighting_comparison")
    if cached is None or cached[0] != alternative_mode:
        alternative, _ = analyze_for_web(
            image_rgb, data, close_coins=close_coins, enhance_lighting=not enhanced_lighting, sharpen=sharpen,
        )
        st.session_state.lighting_comparison = (alternative_mode, alternative)
    else:
        alternative = cached[1]

    before, after = (alternative, coins) if enhanced_lighting else (coins, alternative)
    st.subheader("เปรียบเทียบการปรับแสง")
    for panel, title, image, detected in zip(
        st.columns(2, gap="small"),
        ("ภาพเดิม", "หลังปรับแสง"),
        (image_rgb, enhance_coin_lighting(image_rgb)),
        (before, after),
    ):
        with panel:
            assigned = sum(coin.get("denom") is not None for coin in detected)
            show_image(annotate_image(image, detected), title, zoomable=False)
            st.caption(f"พบ {len(detected)} เหรียญ · ระบุชนิดได้ {assigned}")
    st.caption("ยอดรวมด้านซ้ายใช้ผลตามตัวเลือกปรับแสงที่เปิดอยู่")


def reset_on_image_change(image_key):
    if st.session_state.get("active_image") == image_key:
        return
    st.session_state.active_image = image_key
    st.session_state.pop("coin_analysis", None)
    st.session_state.pop("lighting_comparison", None)
    st.session_state.preview_expanded = False


def show_unassigned_status(count):
    st.html(f'<p class="coin-unassigned">ยังระบุชนิดไม่ได้ {count} เหรียญ</p>')


def show_coin_chart(counts):
    max_count = max(counts.values())
    bars = []
    for value in DENOMINATIONS:
        quantity = counts[value]
        width = 100 * quantity / max_count
        bars.append(
            f'<li><span>{value} บาท</span>'
            f'<span class="coin-chart-track" aria-hidden="true">'
            f'<span class="coin-chart-fill" style="width:{width:.1f}%"></span></span>'
            f'<strong>{quantity}</strong></li>'
        )
    st.html(
        '<h4 class="coin-chart-title">จำนวนเหรียญแยกตามมูลค่า</h4>'
        '<ul class="coin-chart" aria-label="จำนวนเหรียญแยกตามมูลค่า">'
        + "".join(bars) + "</ul>"
    )


def show_photo_tips(result):
    with result, st.container(key="coin_guide"):
        st.html(
            '<h2>ถ่ายรูปยังไงให้นับง่าย</h2>'
            '<ul class="coin-photo-tips">'
            '<li>ถ่ายจากด้านบนให้เห็นเหรียญครบทุกวง</li>'
            '<li>ใช้พื้นหลังสีเรียบและให้แสงส่องทั่วภาพ</li>'
            '<li>วางเหรียญให้แยกกันและโฟกัสที่เหรียญ</li>'
            '</ul>'
        )



def show_counter(history_page):
    with st.container(key="coin_header"):
        st.title("นับเหรียญไทยจากภาพ")
        st.caption("อัปโหลดหรือถ่ายภาพเพื่อดูจำนวนเหรียญและประเมินยอดเงิน")
        if st.button("เปิดประวัติผลนับ"):
            st.switch_page(history_page)

    if detect_coins is None:
        st.info("โหมดเดโม · ใช้ตำแหน่งเหรียญจำลองในรูปตัวอย่าง")

    controls, result = st.columns([5, 4], gap="medium")
    with controls, st.container(border=True, key="coin_upload"):
        image_key, data = select_image()
    reset_on_image_change(image_key)

    if data is not None and st.session_state.get("show_sample", False):
        with result:
            if not st.session_state.preview_expanded:
                result, example = st.columns(2, gap="small")
            else:
                result = st.container()
                example = st.container()
        with example, st.container(border=True, key="coin_example"):
            st.markdown("**ภาพตัวอย่าง**")
            example_rgb, example_coins = make_sample()
            show_image(
                annotate_image(example_rgb, example_coins),
                f"ภาพจำลอง {len(example_coins)} เหรียญ",
                zoomable=False,
            )

    sample_coins = []
    if image_key == "sample":
        image_rgb, sample_coins = make_sample()
    elif data is None:
        show_photo_tips(result)
        return
    else:
        image_rgb = decode_image(data)
        if image_rgb is None:
            if image_key[0] == "camera":
                controls.error("อ่านภาพจากกล้องไม่ได้ กรุณาถ่ายใหม่")
            else:
                controls.error("เปิดรูปไม่ได้ กรุณาเลือกไฟล์ JPG หรือ PNG ที่เปิดได้")
            return
    quality_warnings = image_quality_warnings(image_rgb) if image_key != "sample" else []

    if detect_coins is None and image_key != "sample":
        with result, st.container(border=True, key="coin_result"):
            show_image(image_rgb, "ภาพที่อัปโหลด")
            show_quality_warnings(quality_warnings)
            st.warning("ยังตรวจจับเหรียญในภาพอัปโหลดไม่ได้ในโหมดเดโม ลองกดดูภาพตัวอย่างด้านบน")
        return

    close_coins = True
    enhanced_lighting = compare_lighting = sharpen = False
    if data is not None:
        with controls, st.expander("ตัวเลือกช่วยตรวจจับ"):
            if not coin_api_url():
                close_coins = st.checkbox("ตรวจเหรียญที่วางชิดกัน", value=True)
            enhanced_lighting = st.checkbox("ปรับแสงเฉพาะจุด (CLAHE)")
            compare_lighting = st.checkbox("เปรียบเทียบก่อน–หลังปรับแสง")
            sharpen = st.checkbox("ปรับความคมก่อนตรวจจับ")
    options = (close_coins, enhanced_lighting, sharpen)

    if ("coin_analysis" not in st.session_state
            or st.session_state.get("coin_analysis_options") != options):
        try:
            st.session_state.coin_analysis = analyze_for_web(
                image_rgb, data,
                close_coins=close_coins,
                enhance_lighting=enhanced_lighting,
                sharpen=sharpen,
                fallback_coins=sample_coins,
            )
        except requests.RequestException:
            result.error("ติดต่อเซิร์ฟเวอร์วิเคราะห์ไม่ได้ หรือเซิร์ฟเวอร์อ่านภาพไม่สำเร็จ")
            return
        st.session_state.coin_analysis_options = options
        st.session_state.analysis_revision = st.session_state.get("analysis_revision", 0) + 1
        st.session_state.coin_reviews = {}
    coins, excluded = st.session_state.coin_analysis
    if image_key != "sample" and coins:
        quality_warnings.extend(coin_quality_warnings(image_rgb, coins))

    with result, st.container(border=True, key="coin_result"):
        st.metric("เหรียญที่ตรวจพบ", f"{len(coins)} เหรียญ")
        if image_key == "sample":
            caption, source_label = "ภาพตัวอย่างพร้อมวงเหรียญ", "รูปตัวอย่าง"
        elif image_key[0] == "camera":
            caption, source_label = "ภาพจากกล้องพร้อมวงเหรียญ", "ถ่ายจากกล้อง"
        else:
            caption, source_label = "ภาพอัปโหลดพร้อมวงเหรียญ", "อัปโหลดภาพ"
        show_image(annotate_image(image_rgb, coins), caption)
        show_quality_warnings(quality_warnings)
        if compare_lighting:
            try:
                show_lighting_comparison(
                    image_rgb, data, coins, close_coins=close_coins,
                    enhanced_lighting=enhanced_lighting, sharpen=sharpen,
                )
            except requests.RequestException:
                st.error("โหลดผลเปรียบเทียบจากเซิร์ฟเวอร์ไม่ได้")
        if not coins:
            st.warning("ยังไม่มีวงที่ยืนยันได้" if excluded else "ไม่พบเหรียญในภาพ")
            return
        coins = review_coins(image_rgb, coins)

    summary = summarize_detected_coins(coins)
    counts, unassigned, total = summary["counts"], summary["unassigned"], summary["total"]
    with controls, st.container(key="coin_summary"):
        st.subheader("สรุปมูลค่า")
        export_csv = getattr(coin_tally, "export_summary_csv", None)
        if export_csv is not None:
            st.download_button(
                "ดาวน์โหลดสรุปยอด CSV",
                data=export_csv(summary, partial_detection=bool(excluded)),
                file_name="coin-summary.csv",
                mime="text/csv",
                on_click="ignore",
            )
        st.caption("เก็บยอดและภาพพร้อมวงเหรียญไว้ในประวัติ")
        if st.button("บันทึกผลนับ"):
            try:
                saved_preview = preview_image(annotate_image(image_rgb, coins), 1280, 1280)
                record = save_analysis(
                    source_label,
                    [{"id": coin["id"], "value": coin["denom"]} for coin in coins],
                    is_demo=image_key == "sample",
                    partial_detection=bool(excluded),
                    image_jpeg=jpeg_bytes(saved_preview),
                )
            except (DatabaseError, ValueError, cv2.error) as error:
                st.error(f"บันทึกผลนับไม่ได้ · {error}")
            else:
                st.success(f"บันทึกผลนับ #{record['id']} แล้ว")
        if summary["assigned"] == 0:
            st.metric("ยอดเงิน", "ยังไม่ทราบ")
            show_unassigned_status(unassigned)
            return
        summary_column, chart_column = st.columns([3, 2], gap="medium")
        with summary_column:
            label = "ยอดจากเหรียญที่ระบุได้" if summary["status"] != "complete" or excluded else "ยอดรวม"
            st.metric(label, f"{total} บาท")
            if unassigned:
                show_unassigned_status(unassigned)

            rows = []
            for value in DENOMINATIONS:
                quantity = counts[value]
                if quantity:
                    rows.append(
                        f'<li><span>เหรียญ {value} บาท</span>'
                        f'<span class="coin-quantity">× {quantity} เหรียญ</span>'
                        f'<strong>{value * quantity} บาท</strong></li>'
                    )
            st.html(
                '<ul class="coin-breakdown" aria-label="จำนวนและยอดเงินแยกตามชนิดเหรียญ">'
                + "".join(rows) + "</ul>"
            )
        with chart_column:
            show_coin_chart(counts)


def main():
    st.set_page_config(page_title="Coin · นับเหรียญไทยจากภาพ", layout="wide")
    st.html(PAGE_STYLE)

    def render_counter():
        show_counter(history_page)

    def render_history():
        show_history(counter_page)

    counter_page = st.Page(render_counter, title="นับเหรียญ", default=True)
    history_page = st.Page(render_history, title="ประวัติผลนับ", url_path="history")
    st.navigation([counter_page, history_page], position="hidden").run()


if __name__ == "__main__":
    main()
