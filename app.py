from base64 import b64encode
from hashlib import sha256
from html import escape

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
PREVIEW_MAX_HEIGHT = 320
EXPANDED_MAX_WIDTH = 960
EXPANDED_MAX_HEIGHT = 900

PAGE_STYLE = """
<style>
@import url("https://fonts.googleapis.com/css2?family=Noto+Sans+Thai:wght@400;500;600;700&display=swap");
:root { --coin-font: "Noto Sans Thai", "Thonburi", "Leelawadee UI", Arial, sans-serif; }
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


def show_image(image_rgb, caption, *, zoomable=True):
    expanded = zoomable and st.session_state.get("preview_expanded", False)
    if zoomable:
        st.button("ย่อภาพ" if expanded else "ขยายภาพ", key="toggle_preview", on_click=toggle_preview)
    max_width = EXPANDED_MAX_WIDTH if expanded else PREVIEW_MAX_WIDTH
    max_height = EXPANDED_MAX_HEIGHT if expanded else PREVIEW_MAX_HEIGHT
    fitted = preview_image(image_rgb, max_width, max_height)
    _, encoded = cv2.imencode(".jpg", cv2.cvtColor(fitted, cv2.COLOR_RGB2BGR))
    data = b64encode(encoded.tobytes()).decode("ascii")
    description = escape(caption)
    st.html(
        '<figure class="coin-preview">'
        f'<img src="data:image/jpeg;base64,{data}" alt="{description}" '
        f'width="{fitted.shape[1]}" height="{fitted.shape[0]}">'
        f'<figcaption>{description}</figcaption></figure>'
    )


def select_image():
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
    return ("upload", upload.name, sha256(data).hexdigest()), data


def reset_on_image_change(image_key):
    if st.session_state.get("active_image") == image_key:
        return
    st.session_state.active_image = image_key
    st.session_state.pop("coin_analysis", None)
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


def main():
    st.set_page_config(page_title="Coin · นับเหรียญไทยจากภาพ", layout="wide")
    st.html(PAGE_STYLE)
    with st.container(key="coin_header"):
        st.title("นับเหรียญไทยจากภาพ")
        st.caption("ถ่ายจากด้านบน ใช้พื้นหลังสีเรียบ และเว้นระยะระหว่างเหรียญ")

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
        return
    else:
        image_rgb = decode_image(data)
        if image_rgb is None:
            controls.error("เปิดรูปไม่ได้ กรุณาเลือกไฟล์ JPG หรือ PNG ที่เปิดได้")
            return
    quality_warnings = image_quality_warnings(image_rgb) if image_key != "sample" else []

    if detect_coins is None and image_key != "sample":
        with result, st.container(border=True, key="coin_result"):
            show_image(image_rgb, "ภาพที่อัปโหลด")
            show_quality_warnings(quality_warnings)
            st.warning("ยังตรวจจับเหรียญในภาพอัปโหลดไม่ได้ในโหมดเดโม ลองกดดูภาพตัวอย่างด้านบน")
        return

    if "coin_analysis" not in st.session_state:
        detected = sample_coins if detect_coins is None else detect_coins(image_rgb)
        verified = verify_coin_outlines(image_rgb, detected) if data is not None else detected
        st.session_state.coin_analysis = (
            classify_detected_coins(image_rgb, verified),
            len(detected) - len(verified),
        )
    coins, excluded = st.session_state.coin_analysis
    if image_key != "sample" and coins:
        quality_warnings.extend(coin_quality_warnings(image_rgb, coins))

    with result, st.container(border=True, key="coin_result"):
        st.metric("เหรียญที่ตรวจพบ", f"{len(coins)} เหรียญ")
        caption = "ภาพตัวอย่างพร้อมวงเหรียญ" if image_key == "sample" else "ภาพอัปโหลดพร้อมวงเหรียญ"
        show_image(annotate_image(image_rgb, coins), caption)
        show_quality_warnings(quality_warnings)
        if not coins:
            st.warning("ยังไม่มีวงที่ยืนยันได้" if excluded else "ไม่พบเหรียญในภาพ")
            return

    summary = summarize_detected_coins(coins)
    counts, unassigned, total = summary["counts"], summary["unassigned"], summary["total"]
    with controls, st.container(key="coin_summary"):
        st.subheader("สรุปมูลค่า")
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


if __name__ == "__main__":
    main()
