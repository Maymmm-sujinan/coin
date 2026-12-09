from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

SUPPORTED_DENOMS = (1, 2, 5, 10)

STATUS_EMPTY = "empty"
STATUS_PARTIAL = "partial"
STATUS_COMPLETE = "complete"


@dataclass
class Coin:
    id: int
    x: float
    y: float
    r: float
    denom: Optional[int] = None
    suggested: Optional[int] = None
    confidence: float = 0.0


class CoinTally:
    def __init__(self) -> None:
        self._coins: Dict[int, Coin] = {}
        self._next_id = 0
        self._listeners: List[Callable[["CoinTally"], None]] = []

    @staticmethod
    def _check(denom: Optional[int]) -> None:
        if denom is not None and denom not in SUPPORTED_DENOMS:
            raise ValueError(
                f"ชนิดเหรียญต้องเป็น {SUPPORTED_DENOMS} หรือ None ไม่ใช่ {denom!r}"
            )

    def add_coin(self, x: float, y: float, r: float,
                 denom: Optional[int] = None,
                 suggested: Optional[int] = None,
                 confidence: float = 0.0) -> int:
        self._check(denom)
        self._check(suggested)
        coin_id = self._next_id
        self._next_id += 1
        self._coins[coin_id] = Coin(coin_id, x, y, r, denom, suggested, confidence)
        self._notify()
        return coin_id

    def set_denom(self, coin_id: int, denom: Optional[int]) -> None:
        self._check(denom)
        coin = self._coins[coin_id]
        if coin.denom != denom:
            coin.denom = denom
            self._notify()

    def set_suggestion(self, coin_id: int, suggested: Optional[int],
                       confidence: float) -> None:
        self._check(suggested)
        coin = self._coins[coin_id]
        if coin.suggested != suggested or coin.confidence != confidence:
            coin.suggested = suggested
            coin.confidence = confidence
            self._notify()

    def clear(self) -> None:
        self._coins.clear()
        self._notify()

    @property
    def coins(self) -> List[Coin]:
        return list(self._coins.values())

    def coin_at(self, px: float, py: float) -> Optional[int]:
        best, best_d2 = None, None
        for c in self._coins.values():
            d2 = (px - c.x) ** 2 + (py - c.y) ** 2
            if d2 <= c.r ** 2 and (best_d2 is None or d2 < best_d2):
                best, best_d2 = c.id, d2
        return best

    def counts(self) -> Dict[int, int]:
        result = {d: 0 for d in SUPPORTED_DENOMS}
        for c in self._coins.values():
            if c.denom is not None:
                result[c.denom] += 1
        return result

    def unassigned(self) -> int:
        return sum(1 for c in self._coins.values() if c.denom is None)

    def total(self) -> int:
        return sum(c.denom for c in self._coins.values() if c.denom is not None)

    def assigned(self) -> int:
        return sum(1 for c in self._coins.values() if c.denom is not None)

    def status(self) -> str:
        if not self._coins:
            return STATUS_EMPTY
        if self.unassigned() > 0:
            return STATUS_PARTIAL
        return STATUS_COMPLETE

    def summary(self) -> Dict[str, object]:
        status = self.status()
        total = self.total()
        left = self.unassigned()
        if status == STATUS_COMPLETE:
            label = f"ยอดรวมครบ {total} บาท"
        elif status == STATUS_PARTIAL:
            label = f"ยอดบางส่วน {total} บาท เหลือ {left} เหรียญที่ยังระบุชนิดไม่ได้"
        else:
            label = "ยังไม่มีเหรียญ"
        return {
            "assigned": self.assigned(),
            "unassigned": left,
            "total": total,
            "counts": self.counts(),
            "status": status,
            "label": label,
        }

    def subscribe(self, callback: Callable[["CoinTally"], None]) -> None:
        self._listeners.append(callback)

    def _notify(self) -> None:
        for cb in self._listeners:
            cb(self)
