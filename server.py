"""A request-scoped endpoint for the integrated Streamlit app."""

from statistics import median

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from classifier import classify, extract_features, scale_from_coin
from coin_analysis import DENOMINATIONS, analyze_coins, decode_image


MAX_UPLOAD = 20 * 1024 * 1024
app = FastAPI(title="Coin Analysis")


@app.post("/api/streamlit/analyze")
def analyze_upload(
    file: UploadFile = File(...),
    close_coins: bool = Form(True),
    enhance_lighting: bool = Form(False),
    sharpen: bool = Form(False),
):
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "ไฟล์ภาพใหญ่เกินไป")
    image = decode_image(data)
    if image is None:
        raise HTTPException(400, "อ่านไฟล์ภาพไม่ได้")

    coins, excluded = analyze_coins(
        image,
        close_coins=close_coins,
        enhance_lighting=enhance_lighting,
        sharpen=sharpen,
    )
    scales = [
        scale_from_coin(coin["radius"], coin["denom"])
        for coin in coins
        if coin["denom"] in DENOMINATIONS and coin["radius"] > 0
    ]
    scale = median(scales) if scales and max(scales) / min(scales) <= 1.12 else None
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    for coin in coins:
        if coin["denom"] is None:
            suggestion = classify(
                extract_features(bgr, coin["x"], coin["y"], coin["radius"]), scale
            )
            coin["suggested"] = suggestion.denom
            coin["confidence"] = suggestion.confidence
    return {"coins": coins, "excluded": excluded}
