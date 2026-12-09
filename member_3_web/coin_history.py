"""Local SQLite history for the Streamlit app."""

from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import sqlite3

from member_2_classification.coin_tally import summarize_denominations

SOURCES = ("รูปตัวอย่าง", "อัปโหลดภาพ", "ถ่ายจากกล้อง")


def connect():
    path = os.environ.get("COIN_HISTORY_DB", str(Path(__file__).resolve().parents[1] / "coin_history.sqlite3"))
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    with connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, source TEXT NOT NULL,
                is_demo INTEGER NOT NULL, total_coins INTEGER NOT NULL,
                total_baht INTEGER NOT NULL, payload TEXT NOT NULL
            )"""
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS analysis_images (
                analysis_id INTEGER PRIMARY KEY REFERENCES analyses(id) ON DELETE CASCADE,
                jpeg BLOB NOT NULL
            )"""
        )
    return connection


def record_metadata(row):
    return {
        "id": row["id"],
        "created_at": row["created_at"],
        "source": row["source"],
        "is_demo": bool(row["is_demo"]),
        "total_coins": row["total_coins"],
        "total_baht": row["total_baht"],
    }


def save_analysis(source, coins, *, is_demo=False, partial_detection=False, image_jpeg=None):
    if source not in SOURCES or not isinstance(coins, list) or not 1 <= len(coins) <= 1000:
        raise ValueError("กรุณาระบุแหล่งภาพและเหรียญ 1–1000 รายการ")
    rows = []
    seen = set()
    for coin in coins:
        coin_id = coin.get("id") if isinstance(coin, dict) else None
        if type(coin_id) is not int or coin_id < 1 or coin_id in seen:
            raise ValueError("หมายเลขเหรียญต้องเป็นจำนวนเต็มบวกและไม่ซ้ำ")
        value = coin.get("value")
        if value is not None and type(value) is not int:
            raise ValueError("ชนิดเหรียญต้องเป็นจำนวนเต็มหรือ null")
        rows.append({"id": coin_id, "value": value})
        seen.add(coin_id)
    summary = summarize_denominations(row["value"] for row in rows)
    payload = {
        "coins": rows,
        "counts": summary["counts"],
        "unassigned": summary["unassigned"],
        "status": "partial" if partial_detection else summary["status"],
    }
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(connect()) as connection, connection:
        cursor = connection.execute(
            """INSERT INTO analyses
               (created_at, source, is_demo, total_coins, total_baht, payload)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (created_at, source, int(is_demo), len(rows), summary["total"], json.dumps(payload)),
        )
        record_id = cursor.lastrowid
        if image_jpeg is not None:
            connection.execute(
                "INSERT INTO analysis_images (analysis_id, jpeg) VALUES (?, ?)",
                (record_id, image_jpeg),
            )
        row = connection.execute("SELECT * FROM analyses WHERE id = ?", (record_id,)).fetchone()
    return {**record_metadata(row), **payload}


def list_analyses(limit=20, before_id=None):
    with closing(connect()) as connection:
        rows = connection.execute(
            """SELECT id, created_at, source, is_demo, total_coins, total_baht
               FROM analyses WHERE (? IS NULL OR id < ?) ORDER BY id DESC LIMIT ?""",
            (before_id, before_id, limit),
        ).fetchall()
    return [record_metadata(row) for row in rows]


def get_analysis(record_id):
    with closing(connect()) as connection:
        row = connection.execute("SELECT * FROM analyses WHERE id = ?", (record_id,)).fetchone()
    if row is None:
        return None
    return {**record_metadata(row), **json.loads(row["payload"])}


def get_analysis_image(record_id):
    with closing(connect()) as connection:
        row = connection.execute(
            "SELECT jpeg FROM analysis_images WHERE analysis_id = ?", (record_id,),
        ).fetchone()
    return row["jpeg"] if row is not None else None
