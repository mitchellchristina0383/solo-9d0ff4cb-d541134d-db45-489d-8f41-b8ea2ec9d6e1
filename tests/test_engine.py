"""引擎层单元测试：提前定榜、缺项按 0、同分排序、版本锁定、读失败报错、
暂停/取代与慢分片读取的并发语义。"""

import threading
import time
import unittest

from app.engine import Shard, ShardReadError, TopKSession


def make_shard(shard_id, versions, page_size=2):
    return Shard(shard_id, f"机房{shard_id}", versions, page_size)


def run(session: TopKSession):
    while session.status not in ("done", "error"):
        session.step()
    return session


class EngineTests(unittest.TestCase):
    def test_sample_topk_early_stop_and_lookup_counts(self):
        """内置样例 v1，K=3：应提前定榜，且每片实读行数/点查次数确定。"""
        a = make_shard("A", {"v1": [
            {"service": "s1", "bytes": 100},
            {"service": "s2", "bytes": 80},
            {"service": "s3", "bytes": 30},
            {"service": "s4", "bytes": 5},
        ]})
        b = make_shard("B", {"v1": [
            {"service": "s2", "bytes": 50},
            {"service": "s4", "bytes": 2},
            {"service": "s1", "bytes": 2},
            {"service": "s5", "bytes": 1},
            {"service": "s6", "bytes": 1},
        ]})
        session = run(TopKSession(3, [a, b], {"A": "v1", "B": "v1"}))

        self.assertEqual(session.status, "done")
        self.assertEqual(
            [(s, t) for s, t, _ in session.topk],
            [("s2", 130), ("s1", 102), ("s3", 30)],
        )
        # s1 = 100+2，s2 = 80+50，s3 在 B 缺失按 0
        s1 = next(c for c in session.topk if c[0] == "s1")
        self.assertEqual(s1[2], {"A": 100, "B": 2})
        s3 = next(c for c in session.topk if c[0] == "s3")
        self.assertEqual(s3[2], {"A": 30, "B": 0})

        # 提前定榜：A 读 2 页(4行)、B 仅读 1 页(2行) 即停；
        # s1 在 B 落在未读页，必须点查（命中 2）；s3 在 B 缺项，点查按 0；
        # B 的后 3 行（s1/s5/s6）从不分页读取
        self.assertEqual(session.rows_read, {"A": 4, "B": 2})
        self.assertEqual(session.point_lookups, {"A": 0, "B": 2})
        self.assertFalse(session.exhausted["B"])
        # s1 = 100 + 点查命中的 2 = 102
        self.assertEqual(
            next(c.total for c in session.candidates.values() if c.service == "s1"),
            102,
        )
        # s4 = A 5 + B 已读到的 2 = 7
        self.assertEqual(
            next(c.total for c in session.candidates.values() if c.service == "s4"),
            7,
        )

    def test_tie_break_by_service_name(self):
        """同分按服务名升序。"""
        a = make_shard("A", {"v1": [
            {"service": "zeta", "bytes": 40},
            {"service": "alpha", "bytes": 20},
        ]}, page_size=5)
        b = make_shard("B", {"v1": [
            {"service": "alpha", "bytes": 20},
            {"service": "zeta", "bytes": 0},
        ]}, page_size=5)
        session = run(TopKSession(2, [a, b], {"A": "v1", "B": "v1"}))
        self.assertEqual([s for s, _, _ in session.topk], ["alpha", "zeta"])
        self.assertEqual([t for _, t, _ in session.topk], [40, 40])

    def test_missing_shard_value_counts_zero(self):
        """只出现在一个分片上的服务，另一分片按 0。"""
        a = make_shard("A", {"v1": [{"service": "only-a", "bytes": 5}]}, page_size=5)
        b = make_shard("B", {"v1": [{"service": "only-b", "bytes": 9}]}, page_size=5)
        session = run(TopKSession(2, [a, b], {"A": "v1", "B": "v1"}))
        self.assertEqual(
            [(s, t) for s, t, _ in session.topk], [("only-b", 9), ("only-a", 5)]
        )
        self.assertEqual(session.point_lookups["A"], 1)  # 点查 only-b -> 0
        self.assertEqual(session.point_lookups["B"], 1)  # 点查 only-a -> 0

    def test_k_larger_than_service_count(self):
        a = make_shard("A", {"v1": [{"service": "x", "bytes": 7}]}, page_size=5)
        b = make_shard("B", {"v1": [{"service": "y", "bytes": 3}]}, page_size=5)
        session = run(TopKSession(10, [a, b], {"A": "v1", "B": "v1"}))
        self.assertEqual(len(session.topk), 2)
        self.assertEqual([s for s, _, _ in session.topk], ["x", "y"])

    def test_full_scan_when_no_early_bound(self):
        """阈值始终不满足时，只能把两个分片都读光（exhausted）再出榜。"""
        # 两片完全相同；K 等于服务总数：候选数凑齐之前无法定榜，
        # 凑齐的那一刻两片也都读空了，必然走"均已读完"分支。
        rows = [
            {"service": "p", "bytes": 10},
            {"service": "q", "bytes": 9},
            {"service": "r", "bytes": 8},
        ]
        a = make_shard("A", {"v1": rows}, page_size=1)
        b = make_shard("B", {"v1": rows}, page_size=1)
        session = run(TopKSession(3, [a, b], {"A": "v1", "B": "v1"}))
        # 两个分片的全部数据行都被读完（共 6 行），没有任何提前停读，
        # 候选在数据行读全后即完整，无需点查
        self.assertEqual(session.rows_read, {"A": 3, "B": 3})
        self.assertEqual(session.point_lookups, {"A": 0, "B": 0})
        self.assertTrue(session.exhausted["A"])
        self.assertTrue(any("转点查补齐" in line for line in session.logs))
        self.assertEqual(
            [(s, t) for s, t, _ in session.topk],
            [("p", 20), ("q", 18), ("r", 16)],
        )

    def test_threshold_early_stop_before_exhaustion(self):
        """阈值严格成立时立即停读，未读完的分片保留未读页。"""
        a = make_shard("A", {"v1": [
            {"service": "big", "bytes": 100},
            {"service": "mid", "bytes": 50},
            {"service": "tail", "bytes": 1},
        ]}, page_size=1)
        b = make_shard("B", {"v1": [
            {"service": "big", "bytes": 100},
            {"service": "mid", "bytes": 50},
            {"service": "tail", "bytes": 1},
        ]}, page_size=1)
        session = run(TopKSession(1, [a, b], {"A": "v1", "B": "v1"}))
        # 时序：A 读 big、B 读 big 后阈值仍含 mid(50)；A 再读 mid 后
        # big=200 > 50+50 才成立，tail 页永不读取
        self.assertEqual(session.rows_read, {"A": 2, "B": 1})
        self.assertFalse(any(session.exhausted.values()))
        self.assertTrue(any("阈值检查" in line for line in session.logs))
        self.assertEqual(session.topk[0][:2], ("big", 200))

    def test_version_switch_next_round_only(self):
        """换版只影响下一轮；进行中的一轮沿用锁定版本。"""
        a = make_shard("A", {
            "v1": [{"service": "old", "bytes": 99}],
            "v2": [{"service": "new", "bytes": 99}],
        }, page_size=5)
        b = make_shard("B", {
            "v1": [{"service": "old", "bytes": 1}],
            "v2": [{"service": "new", "bytes": 1}],
        }, page_size=5)
        first = TopKSession(1, [a, b], {"A": "v1", "B": "v1"})
        first.status = "paused"
        first.step()  # 读 A v1
        # 外部"换版"不改变本轮快照
        second = run(TopKSession(1, [a, b], {"A": "v2", "B": "v2"}))
        self.assertEqual(first.versions, {"A": "v1", "B": "v1"})
        self.assertEqual(second.versions, {"A": "v2", "B": "v2"})
        self.assertEqual(second.topk[0][0], "new")

    def test_fail_version_raises_and_round_errors(self):
        a = make_shard("A", {
            "v1": [{"service": "x", "bytes": 1}],
            "vfail": {"error": "模拟分片 A 读取失败"},
        }, page_size=2)
        b = make_shard("B", {"v1": [{"service": "y", "bytes": 2}]}, page_size=2)
        session = TopKSession(1, [a, b], {"A": "vfail", "B": "v1"})
        session.step()
        self.assertEqual(session.status, "error")
        self.assertIn("读取失败", session.error)
        # 报错后空转，状态保持
        session.step()
        self.assertEqual(session.status, "error")

    def test_unknown_version_and_lookup_on_failure(self):
        a = make_shard("A", {"v1": [{"service": "x", "bytes": 1}]}, page_size=2)
        with self.assertRaises(ShardReadError):
            a.scan_page("nope", 0)
        with self.assertRaises(ShardReadError):
            a.point_lookup("nope", "x")
        # 点查缺项返回 0，不抛错
        self.assertEqual(a.point_lookup("v1", "ghost"), 0)


class GatedShard(Shard):
    """可读关卡的分片：scan_page 进入后置 entered，等 release 放行才返回。"""

    def __init__(self, shard_id, versions, page_size=2):
        super().__init__(shard_id, f"机房{shard_id}", versions, page_size)
        self.entered = threading.Event()
        self.release = threading.Event()

    def scan_page(self, version, page):
        self.entered.set()
        self.release.wait(5)
        return super().scan_page(version, page)


class ConcurrencyTests(unittest.TestCase):
    """暂停 / 取代 / 慢读交错：已发出的读取可完成，生效后不再发新读。"""

    def two_shard_session(self, k=1, a=None, b=None):
        a = a or make_shard("A", {"v1": [
            {"service": "x", "bytes": 9},
            {"service": "y", "bytes": 8},
        ]})
        b = b or make_shard("B", {"v1": [
            {"service": "x", "bytes": 1},
            {"service": "z", "bytes": 7},
        ]})
        return TopKSession(k, [a, b], {"A": "v1", "B": "v1"}, round_id=7)

    def test_pause_waits_for_inflight_read_then_blocks_new_reads(self):
        """暂停要等已发出的读取完成；暂停生效后实读行数不再增加。"""
        gated = GatedShard("A", {"v1": [
            {"service": "x", "bytes": 9},
            {"service": "y", "bytes": 8},
        ]})
        session = self.two_shard_session(a=gated)

        stepper = threading.Thread(target=session.auto_step)
        stepper.start()
        self.assertTrue(gated.entered.wait(2))  # 在途读取已开始（卡在分片侧）

        pause_done = threading.Event()

        def do_pause():
            session.pause()
            pause_done.set()

        pauser = threading.Thread(target=do_pause)
        pauser.start()
        # 在途读取未完成前，暂停不能返回（已发出的读取先完成）
        self.assertFalse(pause_done.wait(0.3))
        gated.release.set()
        stepper.join(2)
        pauser.join(2)
        self.assertTrue(pause_done.is_set())
        self.assertEqual(session.status, "paused")
        rows_at_pause = dict(session.rows_read)
        self.assertEqual(rows_at_pause["A"], 2)  # 在途那页已计入

        # 暂停生效后：自动推进不再发出任何新读取
        self.assertFalse(session.auto_step())
        self.assertEqual(dict(session.rows_read), rows_at_pause)
        self.assertEqual(session.rows_read["B"], 0)

        # 暂停中单步：一次调用恰好推进一步
        self.assertTrue(session.step_if_paused())
        self.assertEqual(session.rows_read["B"], 2)
        # 单步后仍是暂停，自动推进依旧不动
        self.assertFalse(session.auto_step())
        self.assertEqual(session.status, "paused")

    def test_pause_resume_status_guards(self):
        session = self.two_shard_session()
        self.assertFalse(session.resume())  # 未暂停，无法继续
        self.assertTrue(session.pause())
        self.assertFalse(session.pause())  # 重复暂停为空操作
        self.assertEqual(session.status, "paused")
        self.assertTrue(session.resume())
        self.assertEqual(session.status, "running")
        # 恢复后自动推进可用
        self.assertTrue(session.auto_step())

    def test_cancel_stops_auto_step_without_touching_state(self):
        """被新一轮取代后：在途读取可完成，之后推进线程空转退出。"""
        session = self.two_shard_session()
        session.cancel()
        self.assertFalse(session.auto_step())
        self.assertEqual(session.turn, 0)
        self.assertEqual(session.rows_read, {"A": 0, "B": 0})
        # 旧轮对象本身仍可被查快照（迟到结果只落在旧轮上）
        snap = session.snapshot()
        self.assertEqual(snap["round"], 7)
        self.assertEqual(snap["status"], "running")

    def test_latency_version_delays_reads(self):
        """可控延迟样例：声明 latency_ms 的版本每次读取都会变慢。"""
        slow = make_shard("A", {"vslow": {
            "latency_ms": 150,
            "rows": [{"service": "x", "bytes": 1}],
        }})
        t0 = time.monotonic()
        self.assertEqual(slow.scan_page("vslow", 0), [("x", 1)])
        self.assertGreaterEqual(time.monotonic() - t0, 0.12)
        t0 = time.monotonic()
        self.assertEqual(slow.point_lookup("vslow", "x"), 1)
        self.assertGreaterEqual(time.monotonic() - t0, 0.12)
        # 传统列表形式版本无延迟
        fast = make_shard("B", {"v1": [{"service": "y", "bytes": 1}]})
        t0 = time.monotonic()
        fast.scan_page("v1", 0)
        self.assertLess(time.monotonic() - t0, 0.1)


if __name__ == "__main__":
    unittest.main()
