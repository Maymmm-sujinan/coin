# ไฟล์นี้คือ "ตรรกะ" ล้วน ๆ: เก็บเหรียญ กำหนดชนิด และคำนวณจำนวน/ยอดเงิน (ไม่ยุ่งกับกล้องหรือหน้าจอ)
from __future__ import annotations  # ให้เขียน type hint แบบใหม่ได้แม้ใช้ Python รุ่นเก่า

import csv
from io import StringIO
from dataclasses import dataclass  # ตัวช่วยสร้างคลาสเก็บข้อมูลโดยไม่ต้องเขียน __init__ เอง
from typing import Callable, Dict, List, Optional  # ชนิดข้อมูลที่ใช้ระบุใน type hint

SUPPORTED_DENOMS = (1, 2, 5, 10)  # ชนิดเหรียญที่รองรับ (บาท) เก็บเป็น tuple เพื่อไม่ให้ถูกแก้ระหว่างรัน

STATUS_EMPTY = "empty"  # สถานะ: ยังไม่มีเหรียญ
STATUS_PARTIAL = "partial"  # สถานะ: ยอดบางส่วน (ยังมีเหรียญที่ระบุชนิดไม่ได้)
STATUS_COMPLETE = "complete"  # สถานะ: ยอดรวมครบ (ทุกเหรียญระบุชนิดแล้ว)


@dataclass  # บอก Python ว่าคลาสนี้เป็นที่เก็บข้อมูล ให้สร้าง __init__ และ __repr__ ให้อัตโนมัติ
class Coin:  # ข้อมูลของเหรียญหนึ่งวง
    id: int  # หมายเลขประจำเหรียญ ใช้อ้างอิงตอนแก้ชนิด
    x: float  # พิกัดแกน x ของจุดศูนย์กลางวงกลม (พิกเซล)
    y: float  # พิกัดแกน y ของจุดศูนย์กลางวงกลม (พิกเซล)
    r: float  # รัศมีวงกลม (พิกเซล)
    denom: Optional[int] = None  # ชนิดเหรียญ ถ้าเป็น None แปลว่ายังไม่ได้ระบุชนิด


class CoinTally:  # ตัวเก็บเหรียญทั้งหมดและคำนวณสรุปผล
    def __init__(self) -> None:  # ตัวสร้างออบเจ็กต์ ทำงานตอน CoinTally() ถูกเรียก
        self._coins: Dict[int, Coin] = {}  # dict เก็บเหรียญ โดย key คือ id และ value คือเหรียญ
        self._next_id = 0  # ตัวนับสำหรับแจก id ให้เหรียญใหม่ เริ่มที่ 0
        self._listeners: List[Callable[["CoinTally"], None]] = []  # รายการฟังก์ชันที่จะถูกเรียกเมื่อข้อมูลเปลี่ยน

    # ---------- จัดการเหรียญ ----------
    @staticmethod  # เมธอดนี้ไม่ต้องใช้ self จึงประกาศเป็น static
    def _check(denom: Optional[int]) -> None:  # ตรวจว่าชนิดที่ส่งมาถูกต้องไหม
        if denom is not None and denom not in SUPPORTED_DENOMS:  # ถ้าไม่ใช่ None และไม่อยู่ใน 1, 2, 5, 10
            raise ValueError(  # โยน error เพื่อหยุดการทำงานทันที ข้อมูลจะไม่ถูกแก้
                f"ชนิดเหรียญต้องเป็น {SUPPORTED_DENOMS} หรือ None ไม่ใช่ {denom!r}"  # ข้อความบอกว่าค่าไหนผิด
            )  # ปิดการเรียก ValueError

    def add_coin(self, x: float, y: float, r: float,
                 denom: Optional[int] = None) -> int:  # เพิ่มเหรียญใหม่ คืน id ของเหรียญนั้น
        self._check(denom)  # ตรวจชนิดก่อน ถ้าผิดจะ error และไม่เพิ่มเหรียญ
        coin_id = self._next_id  # หยิบ id ถัดไปมาใช้กับเหรียญนี้
        self._next_id += 1  # เลื่อนตัวนับ เพื่อให้เหรียญถัดไปได้ id ใหม่ไม่ซ้ำ
        self._coins[coin_id] = Coin(coin_id, x, y, r, denom)  # สร้างเหรียญแล้วเก็บลง dict
        self._notify()  # แจ้งผู้ที่ subscribe ไว้ว่าข้อมูลเปลี่ยนแล้ว
        return coin_id  # ส่ง id กลับไปให้ผู้เรียกเก็บไว้แก้ชนิดภายหลัง

    def set_denom(self, coin_id: int, denom: Optional[int]) -> None:  # กำหนดหรือแก้ชนิดของเหรียญ
        """กำหนด/แก้ชนิดเหรียญ ส่ง None เพื่อล้างชนิด"""  # คำอธิบายฟังก์ชัน
        self._check(denom)  # ตรวจชนิดใหม่ก่อน ถ้าผิดจะ error และค่าเดิมไม่ถูกแตะ
        coin = self._coins[coin_id]  # ดึงเหรียญจาก id ถ้าไม่มี id นี้จะเกิด KeyError
        if coin.denom != denom:  # แก้เฉพาะเมื่อค่าใหม่ต่างจากค่าเดิมจริง
            coin.denom = denom  # เปลี่ยนชนิดของเหรียญ
            self._notify()  # แจ้งผู้ฟังเฉพาะตอนมีการเปลี่ยนจริง ไม่แจ้งซ้ำโดยเปล่าประโยชน์

    def clear(self) -> None:  # ล้างเหรียญทั้งหมด ใช้ตอนเริ่มนับรอบใหม่
        self._coins.clear()  # ลบทุกรายการใน dict
        self._notify()  # แจ้งผู้ฟังว่าข้อมูลเปลี่ยน

    @property  # ทำให้เรียก tally.coins ได้เหมือนตัวแปร ไม่ต้องใส่วงเล็บ
    def coins(self) -> List[Coin]:  # คืนรายการเหรียญทั้งหมด
        return list(self._coins.values())  # คืนสำเนาลิสต์ เพื่อไม่ให้ภายนอกแก้ dict ตรง ๆ

    def coin_at(self, px: float, py: float) -> Optional[int]:  # หาว่าจุดที่คลิกอยู่ในเหรียญวงไหน
        """คืน id ของเหรียญที่จุดนี้อยู่ข้างใน (ถ้าซ้อนกันเลือกที่ใกล้จุดศูนย์กลางสุด)"""  # คำอธิบายฟังก์ชัน
        best, best_d2 = None, None  # เริ่มโดยยังไม่เจอเหรียญที่เหมาะสม
        for c in self._coins.values():  # วนดูเหรียญทีละวง
            d2 = (px - c.x) ** 2 + (py - c.y) ** 2  # ระยะจากจุดคลิกถึงศูนย์กลางเหรียญ ยกกำลังสอง (ไม่ต้องถอดรากเพื่อความเร็ว)
            if d2 <= c.r ** 2 and (best_d2 is None or d2 < best_d2):  # จุดอยู่ในวง และใกล้ศูนย์กลางกว่าที่เจอก่อนหน้า
                best, best_d2 = c.id, d2  # จำเหรียญนี้และระยะไว้เป็นตัวที่ดีที่สุดตอนนี้
        return best  # คืน id ของเหรียญที่เลือก หรือ None ถ้าคลิกโดนพื้นที่ว่าง

    # ---------- ผลคำนวณ ----------
    def counts(self) -> Dict[int, int]:  # นับจำนวนเหรียญแยกตามชนิด
        result = {d: 0 for d in SUPPORTED_DENOMS}  # เริ่มทุกชนิดที่ 0 เพื่อให้ชนิดที่ไม่มีเหรียญยังแสดง 0
        for c in self._coins.values():  # วนดูเหรียญทุกวง
            if c.denom is not None:  # นับเฉพาะเหรียญที่ระบุชนิดแล้ว
                result[c.denom] += 1  # บวกจำนวนของชนิดนั้นทีละ 1
        return result  # คืน dict เช่น {1: 0, 2: 3, 5: 1, 10: 2}

    def unassigned(self) -> int:  # นับเหรียญที่ยังไม่ได้ระบุชนิด
        return sum(1 for c in self._coins.values() if c.denom is None)  # บวก 1 ให้ทุกเหรียญที่ denom เป็น None

    def total(self) -> int:  # คำนวณยอดเงินรวม
        """ยอดเงินรวมเฉพาะเหรียญที่ระบุชนิดแล้ว (บาท)"""  # คำอธิบายฟังก์ชัน
        return sum(c.denom for c in self._coins.values() if c.denom is not None)  # รวมมูลค่าของเหรียญที่มีชนิด ข้ามตัวที่เป็น None

    def assigned(self) -> int:  # นับเหรียญที่ระบุชนิดได้แล้ว
        return sum(1 for c in self._coins.values() if c.denom is not None)  # บวก 1 ให้ทุกเหรียญที่ denom ไม่ใช่ None

    def status(self) -> str:  # บอกสถานะยอดรวมให้หน้าแอปใช้ตัดสินว่าจะแสดงแบบไหน
        if not self._coins:  # ถ้ายังไม่มีเหรียญเลย
            return STATUS_EMPTY  # สถานะ "empty" (ยังไม่มีอะไรให้รวม)
        if self.unassigned() > 0:  # ถ้ายังมีเหรียญที่ไม่ได้ระบุชนิดเหลืออยู่
            return STATUS_PARTIAL  # สถานะ "partial" = ยอดบางส่วน เพราะยอดอาจยังไม่ครบ
        return STATUS_COMPLETE  # ทุกเหรียญระบุชนิดแล้ว สถานะ "complete" = ยอดรวมครบ

    def summary(self) -> Dict[str, object]:  # รวมทุกอย่างที่หน้าแอปต้องใช้ไว้ในก้อนเดียว
        return summarize_denominations(c.denom for c in self._coins.values())

    # ---------- แจ้งเตือนเมื่อมีการเปลี่ยนแปลง (ใช้อัปเดตหน้าจอทันที) ----------
    def subscribe(self, callback: Callable[["CoinTally"], None]) -> None:  # ลงทะเบียนฟังก์ชันที่อยากให้ถูกเรียกเมื่อข้อมูลเปลี่ยน
        self._listeners.append(callback)  # เก็บฟังก์ชันไว้ในรายการ

    def _notify(self) -> None:  # เรียกฟังก์ชันที่ลงทะเบียนไว้ทุกตัว
        for cb in self._listeners:  # วนทีละฟังก์ชัน
            cb(self)  # เรียกโดยส่ง tally ตัวนี้ไปให้ ผู้ฟังจะอ่านยอดใหม่ได้เอง


def summarize_denominations(values):
    """Summarize face values without needing image coordinates."""
    counts = dict.fromkeys(SUPPORTED_DENOMS, 0)
    unassigned = 0
    for value in values:
        CoinTally._check(value)
        if value is None:
            unassigned += 1
        else:
            counts[value] += 1

    assigned = sum(counts.values())
    total = sum(value * count for value, count in counts.items())
    if unassigned:
        status = STATUS_PARTIAL
        label = f"ยอดบางส่วน {total} บาท เหลือ {unassigned} เหรียญที่ยังระบุชนิดไม่ได้"
    elif assigned:
        status = STATUS_COMPLETE
        label = f"ยอดรวมครบ {total} บาท"
    else:
        status = STATUS_EMPTY
        label = "ยังไม่มีเหรียญ"

    return {
        "assigned": assigned,
        "unassigned": unassigned,
        "total": total,
        "counts": counts,
        "status": status,
        "label": label,
    }


def export_summary_csv(summary, *, partial_detection=False):
    """Export the tally as a Thai UTF-8 CSV with an explicit total status."""
    output = StringIO(newline="")
    report = csv.writer(output)
    report.writerow(("รายการ", "จำนวนเหรียญ", "ยอดเงิน (บาท)"))
    for value in SUPPORTED_DENOMS:
        count = summary["counts"][value]
        report.writerow((f"เหรียญ {value} บาท", count, count * value))
    report.writerow(("ยังระบุชนิดไม่ได้", summary["unassigned"], ""))
    if not summary["assigned"]:
        label, total = "ยอดเงินยังไม่ทราบ", ""
    elif summary["status"] == STATUS_COMPLETE and not partial_detection:
        label, total = "ยอดรวม", summary["total"]
    else:
        label, total = "ยอดบางส่วน", summary["total"]
    report.writerow((label, summary["assigned"], total))
    return output.getvalue().encode("utf-8-sig")
