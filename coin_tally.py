from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

SUPPORTED_DENOMS = (1, 2, 5, 10)


@dataclass
class Coin:
    id: int
    x: float
    y: float
    r: float
    denom: Optional[int] = None  # None = ยังไม่ได้ระบุชนิด


class CoinTally:
    def __init__(self) -> None:
        self._coins: Dict[int, Coin] = {}
        self._next_id = 0
        self._listeners: List[Callable[["CoinTally"], None]] = []

    # ---------- จัดการเหรียญ ----------
    @staticmethod
    def _check(denom: Optional[int]) -> None:
        if denom is not None and denom not in SUPPORTED_DENOMS:
            raise ValueError(
                f"ชนิดเหรียญต้องเป็น {SUPPORTED_DENOMS} หรือ None ไม่ใช่ {denom!r}"
            )

    def add_coin(self, x: float, y: float, r: float,
                 denom: Optional[int] = None) -> int:
        self._check(denom)
        coin_id = self._next_id
        self._next_id += 1
        self._coins[coin_id] = Coin(coin_id, x, y, r, denom)
        self._notify()
        return coin_id

    def set_denom(self, coin_id: int, denom: Optional[int]) -> None:
        """กำหนด/แก้ชนิดเหรียญ ส่ง None เพื่อล้างชนิด"""
        self._check(denom)
        coin = self._coins[coin_id]  # KeyError ถ้าไม่มี id นี้
        if coin.denom != denom:
            coin.denom = denom
            self._notify()

    def clear(self) -> None:
        self._coins.clear()
        self._notify()

    @property
    def coins(self) -> List[Coin]:
        return list(self._coins.values())

    def coin_at(self, px: float, py: float) -> Optional[int]:
        """คืน id ของเหรียญที่จุดนี้อยู่ข้างใน (ถ้าซ้อนกันเลือกที่ใกล้จุดศูนย์กลางสุด)"""
        best, best_d2 = None, None
        for c in self._coins.values():
            d2 = (px - c.x) ** 2 + (py - c.y) ** 2
            if d2 <= c.r ** 2 and (best_d2 is None or d2 < best_d2):
                best, best_d2 = c.id, d2
        return best

    # ---------- ผลคำนวณ ----------
    def counts(self) -> Dict[int, int]:
        result = {d: 0 for d in SUPPORTED_DENOMS}
        for c in self._coins.values():
            if c.denom is not None:
                result[c.denom] += 1
        return result

    def unassigned(self) -> int:
        return sum(1 for c in self._coins.values() if c.denom is None)

    def total(self) -> int:
        """ยอดเงินรวมเฉพาะเหรียญที่ระบุชนิดแล้ว (บาท)"""
        return sum(c.denom for c in self._coins.values() if c.denom is not None)

    # ---------- แจ้งเตือนเมื่อมีการเปลี่ยนแปลง (ใช้อัปเดตหน้าจอทันที) ----------
    def subscribe(self, callback: Callable[["CoinTally"], None]) -> None:
        self._listeners.append(callback)

    def _notify(self) -> None:
        for cb in self._listeners:
            cb(self)