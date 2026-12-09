from __future__ import annotations

import argparse
import asyncio
import io
import json
import socket
import statistics
import threading
from pathlib import Path
from typing import Optional, Set

import cv2
import numpy as np
import qrcode
import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel

from classifier import classify, extract_features, scale_from_coin
from coin_tally import CoinTally
from detector import detect_coins, load_image

BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"
MAX_UPLOAD = 20 * 1024 * 1024
DEFAULT_AUTO_ASSIGN = 0.85


class DenomBody(BaseModel):
    denom: Optional[int]


class CoinBody(BaseModel):
    x: float
    y: float
    r: float
    denom: Optional[int] = None


class _State:
    def __init__(self, auto_assign: Optional[float]) -> None:
        self.tally = CoinTally()
        self.lock = threading.RLock()
        self.version = 0
        self.auto_assign = auto_assign
        self.user_set: Set[int] = set()
        self.px_per_mm: Optional[float] = None
        self.image_bgr: Optional[np.ndarray] = None
        self.image_jpeg: Optional[bytes] = None
        self.image_size = (0, 0)
        self.image_version = 0
        self.tally.subscribe(self._bump)

    def _bump(self, _tally: CoinTally) -> None:
        self.version += 1


def _refresh(s: _State) -> None:
    with s.lock:
        coins = s.tally.coins
        confirmed = [
            scale_from_coin(c.r, c.denom)
            for c in coins
            if c.id in s.user_set and c.denom is not None
        ]
        s.px_per_mm = statistics.median(confirmed) if confirmed else None
        if s.image_bgr is None:
            return
        for c in coins:
            suggestion = classify(
                extract_features(s.image_bgr, c.x, c.y, c.r), s.px_per_mm
            )
            s.tally.set_suggestion(c.id, suggestion.denom, suggestion.confidence)
            if c.id in s.user_set:
                continue
            target = None
            if (
                s.auto_assign is not None
                and suggestion.denom is not None
                and suggestion.confidence >= s.auto_assign
            ):
                target = suggestion.denom
            s.tally.set_denom(c.id, target)


def _reset_image(s: _State) -> None:
    s.user_set = set()
    s.px_per_mm = None
    s.image_bgr = None
    s.image_jpeg = None
    s.image_size = (0, 0)


def _payload(s: _State) -> dict:
    with s.lock:
        image = None
        if s.image_jpeg is not None:
            image = {
                "width": s.image_size[0],
                "height": s.image_size[1],
                "version": s.image_version,
            }
        return {
            "version": s.version,
            "image": image,
            "scale": {"px_per_mm": s.px_per_mm},
            "coins": [
                {
                    "id": c.id,
                    "x": c.x,
                    "y": c.y,
                    "r": c.r,
                    "denom": c.denom,
                    "suggested": c.suggested,
                    "confidence": round(c.confidence, 3),
                    "auto": c.id not in s.user_set and c.denom is not None,
                }
                for c in s.tally.coins
            ],
            "summary": s.tally.summary(),
        }


def lan_ip() -> str:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("10.255.255.255", 1))
        return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def create_app(auto_assign: Optional[float] = DEFAULT_AUTO_ASSIGN) -> FastAPI:
    state = _State(auto_assign)
    app = FastAPI(title="Coin Tally")
    app.state.coin_state = state
    app.state.public_url = None

    @app.get("/")
    def index():
        for path in (STATIC_DIR / "index.html", BASE_DIR / "index.html"):
            if path.exists():
                return FileResponse(path)
        raise HTTPException(
            404, "ไม่พบ index.html ให้วางไว้ในโฟลเดอร์ static หรือโฟลเดอร์เดียวกับ server.py"
        )

    @app.get("/api/coins")
    def get_coins():
        return _payload(state)

    @app.get("/api/summary")
    def get_summary():
        with state.lock:
            return state.tally.summary()

    @app.post("/api/coins")
    def add_coin(body: CoinBody):
        with state.lock:
            try:
                coin_id = state.tally.add_coin(body.x, body.y, body.r, body.denom)
            except ValueError as e:
                raise HTTPException(422, str(e))
            state.user_set.add(coin_id)
            _refresh(state)
        return {"id": coin_id, **_payload(state)}

    @app.put("/api/coins/{coin_id}")
    def set_denom(coin_id: int, body: DenomBody):
        with state.lock:
            try:
                state.tally.set_denom(coin_id, body.denom)
            except KeyError:
                raise HTTPException(404, "ไม่พบเหรียญนี้")
            except ValueError as e:
                raise HTTPException(422, str(e))
            state.user_set.add(coin_id)
            _refresh(state)
        return _payload(state)

    @app.delete("/api/coins")
    def clear_coins():
        with state.lock:
            state.tally.clear()
            _reset_image(state)
            state.version += 1
        return _payload(state)

    @app.post("/api/detect")
    def detect(file: UploadFile = File(...)):
        data = file.file.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "ไฟล์ภาพใหญ่เกินไป")
        try:
            bgr = load_image(data)
        except Exception:
            raise HTTPException(400, "อ่านไฟล์ภาพไม่ได้")
        found = detect_coins(bgr)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise HTTPException(500, "เข้ารหัสภาพไม่สำเร็จ")
        with state.lock:
            state.tally.clear()
            _reset_image(state)
            for x, y, r in found:
                state.tally.add_coin(x, y, r)
            state.image_bgr = bgr
            state.image_jpeg = buf.tobytes()
            state.image_size = (bgr.shape[1], bgr.shape[0])
            state.image_version += 1
            _refresh(state)
            state.version += 1
        return _payload(state)

    @app.get("/api/image")
    def get_image():
        with state.lock:
            data = state.image_jpeg
        if data is None:
            raise HTTPException(404, "ยังไม่มีภาพ")
        return Response(data, media_type="image/jpeg",
                        headers={"Cache-Control": "no-store"})

    @app.get("/api/stream")
    async def stream():
        async def events():
            last = -1
            idle = 0
            while True:
                current = state.version
                if current != last:
                    last = current
                    idle = 0
                    yield f"data: {json.dumps({'version': current})}\n\n"
                else:
                    idle += 1
                    if idle >= 50:
                        idle = 0
                        yield ": ping\n\n"
                await asyncio.sleep(0.3)

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/qr.png")
    def qr_png(request: Request):
        url = app.state.public_url or f"http://{lan_ip()}:{request.url.port or 8000}"
        buf = io.BytesIO()
        qrcode.make(url).save(buf, format="PNG")
        return Response(buf.getvalue(), media_type="image/png")

    return app


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--auto-threshold", type=float, default=DEFAULT_AUTO_ASSIGN,
                        help="ความมั่นใจขั้นต่ำที่ให้ระบบระบุชนิดเอง (0-1)")
    parser.add_argument("--no-auto", action="store_true",
                        help="แสดงเฉพาะคำแนะนำ ไม่ระบุชนิดให้เอง")
    args = parser.parse_args()

    app.state.coin_state.auto_assign = None if args.no_auto else args.auto_threshold

    url = f"http://{lan_ip()}:{args.port}"
    app.state.public_url = url
    print(f"\nเปิดบนโทรศัพท์ (ต้องอยู่ Wi-Fi เดียวกัน): {url}")
    print(f"เปิดบนคอมพิวเตอร์: http://localhost:{args.port}\n")
    code = qrcode.QRCode(border=1)
    code.add_data(url)
    code.print_ascii(invert=True)
    uvicorn.run(app, host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()