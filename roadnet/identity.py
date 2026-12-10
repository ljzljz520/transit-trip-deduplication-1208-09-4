"""事件身份解析与去重索引。

热路径直接以业务元组为键（C 层哈希，50 万事件亚秒级）；稳定指纹仅用于
持久化编号与追溯。``DedupIndex`` 同时记录每个规范样本的全部重送副本。
"""

from __future__ import annotations

from typing import Iterator

from .model import CanonicalSample, PushCopy, RawEvent, fingerprint_of


def canonical_business_key(ev: RawEvent) -> tuple:
    return ev.business_key()


class DedupIndex:
    """业务键 -> 规范样本 的去重索引（单分区内或全局均可使用）。"""

    def __init__(self) -> None:
        self._by_key: dict[tuple, CanonicalSample] = {}
        self.raw_seen = 0
        self.duplicate_hits = 0

    def __len__(self) -> int:
        return len(self._by_key)

    def get(self, key: tuple) -> CanonicalSample | None:
        return self._by_key.get(key)

    def samples(self) -> list[CanonicalSample]:
        return list(self._by_key.values())

    def items(self) -> Iterator[tuple[tuple, CanonicalSample]]:
        return self._by_key.items()

    def business_keys(self) -> list[tuple]:
        return list(self._by_key.keys())

    def observe(self, ev: RawEvent, order_index: int = 0) -> tuple[CanonicalSample, bool]:
        """纳入一条原始事件。

        返回 ``(规范样本, 是否新建)``；重送命中时把信封信息追加为副本，
        不产生第二个训练样本。
        """
        self.raw_seen += 1
        key = ev.business_key()
        existing = self._by_key.get(key)
        if existing is not None:
            self.duplicate_hits += 1
            existing.add_copy(ev, order_index)
            return existing, False
        fp = fingerprint_of(*key)
        sample = CanonicalSample(
            sample_id=f"CS-{fp}",
            fp=fp,
            key=key,
            station_id=ev.station_id,
            stop_index=int(ev.stop_index),
            kind=ev.kind,
            passengers=int(ev.passengers),
            event_uid=ev.event_uid,
            first_raw_id=ev.raw_id,
            copies=[PushCopy(
                raw_id=ev.raw_id,
                region=ev.region,
                push_seq=ev.push_seq,
                received_at=ev.received_at,
                order_index=order_index,
            )],
        )
        self._by_key[key] = sample
        return sample, True

    def merge_from(self, other: "DedupIndex", *, owner_region: str | None = None) -> dict[str, int]:
        """把另一个分区的本地索引并入本索引（跨区重送在这一层被识别）。

        业务键相同即同一班车事件的跨区重发：保留先入样本，把对方副本追加到
        同一规范样本。返回合并统计 ``{"merged_cross_duplicates": n, ...}``。
        """
        cross_dupes = 0
        added = 0
        for key, sample in other.items():
            existing = self._by_key.get(key)
            if existing is None:
                self._by_key[key] = sample
                added += 1
                continue
            cross_dupes += 1
            for copy in sample.copies:
                existing.copies.append(copy)
            self.duplicate_hits += len(sample.copies)
        self.raw_seen += other.raw_seen
        self.duplicate_hits += other.duplicate_hits
        return {"added": added, "merged_cross_duplicates": cross_dupes}


def split_by_region(records: list[RawEvent]) -> dict[str, list[RawEvent]]:
    """按回传分区把原始记录拆成两个训练分区（保持原始顺序）。"""
    shards: dict[str, list[RawEvent]] = {}
    for ev in records:
        shards.setdefault(ev.region or "P0", []).append(ev)
    return shards


def assign_partition_owners(samples: list[CanonicalSample], regions: tuple[str, ...] = ("P0", "P1")) -> None:
    """为每个规范样本指定唯一训练属主分区（去重后每个样本只计一次）。

    归属规则确定性：取该样本全部副本中出现的最小分区名；这样跨区重发的
    样本在合并后只由一个分区计算梯度，等价于集中式唯一集合。
    """
    rank = {r: i for i, r in enumerate(regions)}
    for s in samples:
        owners = [c.region for c in s.copies if c.region in rank]
        s.partition_owner = min(owners, key=lambda r: rank[r]) if owners else regions[0]
