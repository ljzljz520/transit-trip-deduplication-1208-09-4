"""核心数据模型与纯函数工具。

身份分层：

* ``RawEvent`` 是回传信封里的一条上下车记录；``raw_id`` / ``region`` /
  ``push_seq`` 等信封字段每次重送都可能变化，不参与业务去重。
* 业务身份 ``business_key`` 刻画“哪一趟车、在哪个站、哪一次上下车、多少人”，
  重送记录的该元组完全一致。
* 车次身份 ``trip_key`` 由线路 + 车次号 + 时刻 + 服务日构成，正好对应
  “按车次号和时刻反查”的查询键；同线路上时刻不同的两班真车因此天然是两个簇。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

#: 判准：两场训练按实体站对比留出预测的最大允许偏差。
EQUIV_TOL = 0.0004

#: 性能底线：50 万事件（含 8% 重送）的最低稳定吞吐（事件/秒）。
PERF_MIN_TPS = 20_000


def stable_hash(*parts: Any) -> str:
    """跨进程稳定的 SHA-256（不依赖 PYTHONHASHSEED）。"""
    h = hashlib.sha256()
    for part in parts:
        h.update(str(part).encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()


def fingerprint_of(*parts: Any) -> str:
    """16 位稳定指纹，用于样本/车次的可追溯编号。

    单次 SHA-256（拼接后一次更新），避免热路径上逐字段 encode/update。
    """
    blob = "\x1f".join(str(p) for p in parts)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def trip_key_of(line_id: str, train_no: str, depart_time: str, service_day: str = "") -> tuple[str, str, str, str]:
    return (str(line_id), str(train_no), str(depart_time), str(service_day or ""))


def business_key_of(ev: "RawEvent") -> tuple:
    """业务去重键：排除回传信封字段后的完整业务载荷。"""
    return (
        ev.line_id,
        ev.train_no,
        ev.depart_time,
        ev.service_day,
        ev.station_id,
        int(ev.stop_index),
        ev.kind,
        int(ev.passengers),
        ev.event_uid,
    )


@dataclass(frozen=True, slots=True)
class RawEvent:
    """一条原始上下车事件（回传记录）。"""

    raw_id: str
    line_id: str
    train_no: str
    depart_time: str
    station_id: str
    stop_index: int
    kind: str  # "board"（上车）或 "alight"（下车）
    passengers: int
    region: str = "P0"          # 回传分区 / 数据区
    push_seq: int = 0           # 回传顺序号
    service_day: str = ""
    event_uid: str = ""         # 上游业务事件号；重送保持不变
    received_at: str = ""
    train_capacity: int = 0     # 车次定员/运力提示（新车次随回传主数据带出）
    train_status: str = ""      # 车次状态提示：scheduled | extra

    def business_key(self) -> tuple:
        return business_key_of(self)

    def trip_key(self) -> tuple[str, str, str, str]:
        return trip_key_of(self.line_id, self.train_no, self.depart_time, self.service_day)

    def envelope(self) -> dict[str, Any]:
        return {
            "raw_id": self.raw_id,
            "region": self.region,
            "push_seq": self.push_seq,
            "received_at": self.received_at,
        }


@dataclass(slots=True)
class PushCopy:
    """一条被折叠进规范样本的重送副本（保留完整追溯链）。"""

    raw_id: str
    region: str
    push_seq: int
    received_at: str = ""
    order_index: int = 0


@dataclass(slots=True)
class AttributionRecord:
    """车次归属的一次版本（首次导入或更正）。"""

    version: int
    trip_key: tuple[str, str, str, str]
    edge_id: str
    correction_id: str | None = None
    at: str = ""
    reason: str = ""


@dataclass(slots=True)
class CanonicalSample:
    """去重后的规范业务样本，聚合所有重送副本。"""

    sample_id: str
    fp: str
    key: tuple
    station_id: str
    stop_index: int
    kind: str
    passengers: int
    event_uid: str
    first_raw_id: str
    copies: list[PushCopy] = field(default_factory=list)
    attribution: AttributionRecord | None = None
    attribution_history: list[AttributionRecord] = field(default_factory=list)
    partition_owner: str | None = None

    @property
    def trip_key(self) -> tuple[str, str, str, str]:
        assert self.attribution is not None
        return self.attribution.trip_key

    @property
    def edge_id(self) -> str:
        assert self.attribution is not None
        return self.attribution.edge_id

    @property
    def attribution_version(self) -> int:
        return self.attribution.version if self.attribution else 1

    def add_copy(self, ev: RawEvent, order_index: int) -> None:
        self.copies.append(
            PushCopy(
                raw_id=ev.raw_id,
                region=ev.region,
                push_seq=ev.push_seq,
                received_at=ev.received_at,
                order_index=order_index,
            )
        )


@dataclass(frozen=True, slots=True)
class TrainRow:
    """进入训练的一行：样本 -> 某条边的一次流量观测。"""

    sample_id: str
    trip_key: tuple[str, str, str, str]
    edge_id: str
    y: float
    stop_index: int = 0
    kind: str = "board"


@dataclass(slots=True)
class CheckResult:
    """一条可判定的验收检查结果。"""

    name: str
    passed: bool
    detail: str
    metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "detail": self.detail,
            "metrics": self.metrics,
        }


def max_abs_diff(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"序列长度不一致: {len(a)} != {len(b)}")
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


def pairwise_station_diff(
    preds_a: dict[str, float], preds_b: dict[str, float]
) -> dict[str, float]:
    """按实体站逐个给出两个预测字典的绝对偏差。"""
    stations = sorted(set(preds_a) | set(preds_b))
    return {s: abs(float(preds_a.get(s, 0.0)) - float(preds_b.get(s, 0.0))) for s in stations}


def format_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    """轻量中文/ASCII 表格渲染，供 CLI 报告使用。"""
    rows = [list(r) for r in rows]
    widths = [len(str(h)) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))

    def line(cells: Sequence[Any]) -> str:
        return "  ".join(str(c).ljust(widths[i]) for i, c in enumerate(cells)).rstrip()

    sep = "  ".join("-" * w for w in widths)
    out = [line(headers), sep]
    out.extend(line(r) for r in rows)
    return "\n".join(out)
