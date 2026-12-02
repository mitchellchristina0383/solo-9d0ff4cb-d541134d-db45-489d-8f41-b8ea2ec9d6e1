"""Top-K 查询引擎。

每座机房是一个分片（Shard），只暴露两个原语：

* scan_page(version, page) —— 按字节降序返回一页 [(service, bytes), ...]，
  页大小固定；页越界返回空列表。
* point_lookup(version, service) —— 按服务名点查，缺项返回 0。

引擎在两个分片上做带阈值的 Top-K 查询（缺失分片按 0 处理，同分按服务名升序），
一旦能提前定榜就停止读分页，并用点查补齐当前候选服务的缺失分片值。
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


class ShardReadError(RuntimeError):
    """分片读取失败（坏版本、注入故障、越界点查等）。"""


class Shard:
    """单个机房分片的只读封装，仅提供分页扫描与服务名点查。"""

    def __init__(
        self,
        shard_id: str,
        label: str,
        versions: Dict[str, object],
        page_size: int,
    ) -> None:
        self.shard_id = shard_id
        self.label = label
        self.page_size = page_size
        self._versions = versions
        # 每个版本一份（服务 -> 字节）索引，点查用；数据在加载时已按字节降序
        self._index: Dict[str, Dict[str, int]] = {}
        self._ordered: Dict[str, List[Tuple[str, int]]] = {}
        for version, payload in versions.items():
            if isinstance(payload, dict) and "error" in payload:
                continue  # 故障版本：任何读取都会抛错
            rows = [(row["service"], int(row["bytes"])) for row in payload]
            self._ordered[version] = rows
            self._index[version] = {service: value for service, value in rows}

    @property
    def versions(self) -> List[str]:
        return sorted(self._versions.keys())

    def _check_version(self, version: str) -> None:
        payload = self._versions.get(version)
        if payload is None:
            raise ShardReadError(
                f"分片 {self.shard_id} 不存在版本 {version!r}"
            )
        if isinstance(payload, dict) and "error" in payload:
            raise ShardReadError(str(payload["error"]))

    def scan_page(self, version: str, page: int) -> List[Tuple[str, int]]:
        """按字节降序取第 page 页（page 从 0 开始），越界返回空列表。"""
        self._check_version(version)
        if page < 0:
            raise ShardReadError(f"分片 {self.shard_id} 页号非法: {page}")
        start = page * self.page_size
        return self._ordered[version][start : start + self.page_size]

    def point_lookup(self, version: str, service: str) -> int:
        """按服务名点查；该分片无此服务时按缺失处理，返回 0。"""
        self._check_version(version)
        return self._index[version].get(service, 0)


@dataclass
class Candidate:
    """引擎内部候选服务：两个分片上的部分值与总量。"""

    service: str
    parts: Dict[str, Optional[int]]
    total: int = 0

    def add(self, shard_id: str, value: int) -> None:
        if self.parts.get(shard_id) is None:
            self.parts[shard_id] = value
            self.total += value


@dataclass
class TopKSession:
    """一轮 Top-K 查询的完整状态，可暂停/单步/继续。"""

    k: int
    shards: List[Shard]
    versions: Dict[str, str]  # shard_id -> 本轮开查时锁定的版本
    candidates: Dict[str, Candidate] = field(default_factory=dict)
    # 每个分片已经读到的最大字节值（下一页之前的阈值上界）
    last_read: Dict[str, int] = field(init=False)
    next_page: Dict[str, int] = field(init=False)
    exhausted: Dict[str, bool] = field(init=False)
    rows_read: Dict[str, int] = field(init=False)
    point_lookups: Dict[str, int] = field(init=False)
    seen_services: Dict[str, set] = field(init=False)
    looked_up: Dict[str, set] = field(init=False)
    # 点查确认"该分片无此服务"的集合（缺项按 0，但零流量不进榜）
    zero_lookups: Dict[str, set] = field(init=False)
    turn: int = 0
    phase: str = "scanning"  # scanning -> finalizing -> done / error
    status: str = "running"  # running / paused / done / error
    error: Optional[str] = None
    topk: List[Tuple[str, int, Dict[str, int]]] = field(default_factory=list)
    logs: List[str] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        ids = [s.shard_id for s in self.shards]
        self.last_read = {sid: float("inf") for sid in ids}  # type: ignore[dict-item]
        self.next_page = {sid: 0 for sid in ids}
        self.exhausted = {sid: False for sid in ids}
        self.rows_read = {sid: 0 for sid in ids}
        self.point_lookups = {sid: 0 for sid in ids}
        self.seen_services = {sid: set() for sid in ids}
        self.looked_up = {sid: set() for sid in ids}
        self.zero_lookups = {sid: set() for sid in ids}
        self.logs.append(
            "开查：K=%d，锁定版本 %s"
            % (self.k, ", ".join(f"{sid}={v}" for sid, v in self.versions.items()))
        )

    # ------------------------------------------------------------------ #
    # 对外快照
    # ------------------------------------------------------------------ #
    def snapshot(self) -> dict:
        with self._lock:
            ordered = sorted(
                self.candidates.values(),
                key=lambda c: (-c.total, c.service),
            )
            threshold = sum(
                0 if self.exhausted[sid] else self.last_read[sid]
                for sid in self.last_read
            )
            return {
                "k": self.k,
                "phase": self.phase,
                "status": self.status,
                "error": self.error,
                "versions": dict(self.versions),
                "turn": self.turn,
                "threshold": None if threshold == float("inf") else threshold,
                "stats": {
                    sid: {
                        "rows_read": self.rows_read[sid],
                        "point_lookups": self.point_lookups[sid],
                        "next_page": self.next_page[sid],
                        "exhausted": self.exhausted[sid],
                        "last_read": (
                            None
                            if self.last_read[sid] == float("inf")
                            else self.last_read[sid]
                        ),
                    }
                    for sid in self.last_read
                },
                "candidates": [
                    {
                        "service": c.service,
                        "total": c.total,
                        "parts": {
                            sid: 0 if c.parts.get(sid) is None else c.parts[sid]
                            for sid in self.last_read
                        },
                        "complete": all(
                            c.parts.get(sid) is not None for sid in self.last_read
                        ),
                    }
                    for c in ordered
                ],
                "topk": [
                    {"service": s, "total": t, "parts": parts}
                    for s, t, parts in self.topk
                ],
                "logs": list(self.logs),
            }

    # ------------------------------------------------------------------ #
    # 推进
    # ------------------------------------------------------------------ #
    def step(self) -> dict:
        """执行一个最小动作并返回该动作的日志条目；已结束则空转。"""
        with self._lock:
            if self.status in ("done", "error"):
                return {"turn": self.turn, "log": self.logs[-1] if self.logs else ""}
            try:
                if self.phase == "scanning":
                    entry = self._scan_step()
                else:
                    entry = self._finalize_step()
            except ShardReadError as exc:
                self.status = "error"
                self.phase = "error"
                self.error = str(exc)
                entry = f"读取失败，本轮报错终止：{exc}"
                self.logs.append(entry)
            return {"turn": self.turn, "log": entry}

    def _scan_step(self) -> str:
        shard = self.shards[self.turn % len(self.shards)]
        sid = shard.shard_id
        version = self.versions[sid]
        page = self.next_page[sid]
        rows = shard.scan_page(version, page)
        self.turn += 1
        if not rows:
            self.exhausted[sid] = True
            self.last_read[sid] = 0
            self.logs.append(
                f"[{sid}] 第 {page} 页为空，分片读完（累计实读 {self.rows_read[sid]} 行）"
            )
        else:
            for service, value in rows:
                self.seen_services[sid].add(service)
                cand = self.candidates.setdefault(
                    service, Candidate(service, {s.shard_id: None for s in self.shards})
                )
                cand.add(sid, value)
                self.rows_read[sid] += 1
                self.last_read[sid] = value
            services = ", ".join(f"{s}={v}" for s, v in rows)
            self.logs.append(
                f"[{sid}] 读第 {page} 页（{len(rows)} 行）：{services}；"
                f"累计实读 {self.rows_read[sid]} 行"
            )
            self.next_page[sid] = page + 1

        # 提前定榜判定：第 K 名候选总量严格大于"任何未见服务可能达到的最大总量"。
        ordered = sorted(
            self.candidates.values(), key=lambda c: (-c.total, c.service)
        )
        threshold = sum(
            0 if self.exhausted[s] else self.last_read[s] for s in self.last_read
        )
        if len(ordered) >= self.k and ordered[self.k - 1].total > threshold:
            self.phase = "finalizing"
            self.logs.append(
                f"阈值检查：第 {self.k} 名候选 {ordered[self.k - 1].service}"
                f"={ordered[self.k - 1].total} > 未见服务上界 {threshold}，"
                "成员已定，停止分页，转点查补齐"
            )
        elif all(self.exhausted.values()):
            self.phase = "finalizing"
            self.logs.append("两个分片均已读完，转点查补齐候选缺失项")
        return self.logs[-1]

    def _finalize_step(self) -> str:
        # 找一个还缺另一个分片值、且尚未点查过的候选
        target: Optional[Tuple[str, str]] = None
        for cand in sorted(self.candidates.values(), key=lambda c: (-c.total, c.service)):
            for shard in self.shards:
                sid = shard.shard_id
                if cand.parts.get(sid) is None and cand.service not in self.looked_up[sid]:
                    target = (cand.service, sid)
                    break
            if target is not None:
                break

        if target is None:
            return self._finish()

        service, sid = target
        shard = next(s for s in self.shards if s.shard_id == sid)
        value = shard.point_lookup(self.versions[sid], service)
        self.point_lookups[sid] += 1
        self.looked_up[sid].add(service)
        self.candidates[service].add(sid, value)
        self.turn += 1
        if value:
            note = "命中"
        else:
            note = "缺项按 0"
            self.zero_lookups[sid].add(service)
        self.logs.append(
            f"[{sid}] 点查 {service} -> {value}（{note}），"
            f"分片点查累计 {self.point_lookups[sid]} 次"
        )
        return self.logs[-1]

    def _finish(self) -> str:
        # 总量降序、同分服务名升序。
        # 若某候选在每个分片上都只是"点查缺项按 0"（没有任何真实读到的行），
        # 说明它没有任何出口流量，不进榜；真实数据里的 0 字节服务仍保留。
        def has_real_row(c: Candidate) -> bool:
            return any(
                c.service not in self.zero_lookups[sid]
                and c.parts.get(sid) is not None
                for sid in self.last_read
            )

        ranked = [c for c in self.candidates.values() if has_real_row(c)]
        ranked.sort(key=lambda c: (-c.total, c.service))
        top = ranked[: self.k]
        self.topk = [
            (
                c.service,
                c.total,
                {
                    sid: 0 if c.parts.get(sid) is None else c.parts[sid]
                    for sid in self.last_read
                },
            )
            for c in top
        ]
        self.phase = "done"
        self.status = "done"
        self.turn += 1
        totals = ", ".join(
            f"{sid} 实读 {self.rows_read[sid]} 行/点查 {self.point_lookups[sid]} 次"
            for sid in self.last_read
        )
        self.logs.append(f"出榜：{totals}")
        return self.logs[-1]
