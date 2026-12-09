"""Send uploaded images to the optional team FastAPI service."""

import os

import requests

from coin_analysis import analyze_coins


def analyze_for_web(image_rgb, data, *, close_coins, enhance_lighting, sharpen, fallback_coins=()):
    options = {
        "close_coins": close_coins,
        "enhance_lighting": enhance_lighting,
        "sharpen": sharpen,
    }
    service_url = os.environ.get("COIN_API_URL", "").rstrip("/")
    if data is None or not service_url:
        return analyze_coins(
            image_rgb, verify_outlines=data is not None, fallback_coins=fallback_coins, **options
        )

    response = requests.post(
        f"{service_url}/api/streamlit/analyze",
        files={"file": ("coin-image", data)},
        data={key: str(value).lower() for key, value in options.items()},
        timeout=(3, 30),
    )
    response.raise_for_status()
    result = response.json()
    return result["coins"], result["excluded"]
