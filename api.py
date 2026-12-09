"""HTTP endpoints for detection, tallying, and the complete coin analysis."""

from flask import Flask, abort, jsonify, request
from werkzeug.exceptions import HTTPException

from coin_history import get_analysis, list_analyses, save_analysis

from coin_analysis import (
    DENOMINATIONS,
    analyze_coins,
    coin_quality_warnings,
    coin_tally,
    decode_image,
    detect_coins,
    detect_candidates,
    enhance_coin_lighting,
    image_quality_warnings,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
app.json.ensure_ascii = False


@app.errorhandler(HTTPException)
def json_error(error):
    response = error.get_response()
    message = "คำขอใหญ่เกิน 16 MiB" if error.code == 413 else error.description
    response.data = app.json.dumps({"error": message})
    response.content_type = "application/json"
    return response


def read_image_request():
    if detect_coins is None:
        abort(503, description="โมดูลตรวจจับเหรียญไม่พร้อมใช้งาน")

    photos = request.files.getlist("image")
    if len(photos) != 1 or len(request.files) != 1 or not photos[0].filename:
        abort(400, description="กรุณาส่งภาพหนึ่งไฟล์ในช่อง image")

    options = {}
    for name in ("close_coins", "enhance_lighting"):
        value = request.form.get(name, "true" if name == "close_coins" else "false").lower()
        if value not in ("true", "false"):
            abort(400, description=f"{name} ต้องเป็น true หรือ false")
        options[name] = value == "true"

    data = photos[0].read()
    if not data.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")):
        abort(415, description="รองรับเฉพาะภาพ JPG หรือ PNG")
    image_rgb = decode_image(data)
    if image_rgb is None:
        abort(400, description="เปิดไฟล์ภาพไม่ได้")
    return image_rgb, options


@app.get("/api/health")
def health():
    ready = detect_coins is not None and coin_tally is not None
    return jsonify(status="ok" if ready else "unavailable"), 200 if ready else 503


@app.post("/api/detect")
def detect():
    """Person 1: return candidate circle coordinates in original pixels."""
    image_rgb, options = read_image_request()
    analysis_image = (
        enhance_coin_lighting(image_rgb) if options["enhance_lighting"] else image_rgb
    )
    candidates = detect_candidates(analysis_image, close_coins=options["close_coins"])
    height, width = image_rgb.shape[:2]
    return jsonify(
        image={"width": width, "height": height},
        candidate_count=len(candidates),
        candidates=candidates,
        options=options,
    )


@app.post("/api/tally")
def tally():
    """Person 2: validate a JSON list of face values and summarize it."""
    if coin_tally is None:
        abort(503, description="โมดูลสรุปยอดไม่พร้อมใช้งาน")
    body = request.get_json()
    values = body.get("values") if isinstance(body, dict) else None
    if not isinstance(values, list):
        abort(400, description="กรุณาส่ง values เป็นรายการชนิดเหรียญ")
    if any(value is not None and (type(value) is not int or value not in DENOMINATIONS)
           for value in values):
        abort(400, description="ชนิดเหรียญต้องเป็น 1, 2, 5, 10 หรือ null")
    return jsonify(coin_tally.summarize_denominations(values))


@app.post("/api/coins")
def count_coins():
    """Person 3: connect image quality checks, classification, and tallying."""
    if coin_tally is None:
        abort(503, description="โมดูลสรุปยอดไม่พร้อมใช้งาน")
    image_rgb, options = read_image_request()
    coins, excluded = analyze_coins(image_rgb, **options)
    summary = coin_tally.summarize_denominations(coin["denom"] for coin in coins)
    status = summary["status"]
    if status == "complete" and excluded:
        status = "partial"

    warnings = image_quality_warnings(image_rgb)
    if coins:
        warnings.extend(coin_quality_warnings(image_rgb, coins))
    height, width = image_rgb.shape[:2]
    return jsonify(
        status=status,
        image={"width": width, "height": height},
        detected=len(coins),
        assigned=summary["assigned"],
        unassigned=summary["unassigned"],
        total_baht=summary["total"] if summary["assigned"] else None,
        counts=summary["counts"],
        coins=coins,
        warnings=list(dict.fromkeys(warnings)),
        options=options,
    )


@app.get("/analyses")
def history_list():
    limit = request.args.get("limit", "20")
    before = request.args.get("before_id")
    try:
        limit = int(limit)
        before = int(before) if before is not None else None
    except ValueError:
        abort(400, description="limit และ before_id ต้องเป็นจำนวนเต็ม")
    if not 1 <= limit <= 100 or (before is not None and before < 1):
        abort(400, description="limit ต้องอยู่ระหว่าง 1 ถึง 100 และ before_id ต้องมากกว่า 0")
    return jsonify(list_analyses(limit, before))


@app.get("/analyses/<int:record_id>")
def history_detail(record_id):
    record = get_analysis(record_id)
    if record is None:
        abort(404, description="ไม่พบผลนับ")
    return jsonify(record)


@app.post("/analyses")
def history_save():
    body = request.get_json()
    if not isinstance(body, dict) or type(body.get("is_demo")) is not bool:
        abort(400, description="กรุณาส่ง source, is_demo และ coins")
    partial = body.get("partial_detection", False)
    if type(partial) is not bool:
        abort(400, description="partial_detection ต้องเป็น true หรือ false")
    try:
        record = save_analysis(
            body.get("source"), body.get("coins"),
            is_demo=body["is_demo"], partial_detection=partial,
        )
    except ValueError as error:
        abort(422, description=str(error))
    return jsonify(record), 201
