"""Web API 层测试：在随机端口起真实 HTTP 服务，用 urllib 打接口。

覆盖：完整出榜、参数校验、暂停/单步/继续的轮次语义、版本锁定、
故障轮恢复、慢分片在途读取不阻塞开新轮、迟到旧轮不盖新轮。
"""

import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from app import server
from app.server import Handler


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = server.APP  # Handler 使用模块级 APP
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", _free_port()), Handler)
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.app.shutdown()
        cls.httpd.shutdown()

    def call(self, path, body=None, expect=200):
        data = json.dumps(body if body is not None else {}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        req = urllib.request.Request(self.base + path, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, expect)
                return payload
        except urllib.error.HTTPError as exc:
            payload = json.loads(exc.read().decode("utf-8"))
            self.assertEqual(exc.code, expect)
            return payload

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=10) as resp:
            self.assertEqual(resp.status, 200)
            return json.loads(resp.read().decode("utf-8"))

    def wait_status(self, wanted, timeout=15.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            sess = self.get("/api/state")["session"]
            if sess and sess["status"] == wanted:
                return sess
            time.sleep(0.1)
        self.fail(f"等待状态 {wanted} 超时")

    def set_versions(self, version):
        for sid in ("A", "B"):
            self.call("/api/version", {"shard_id": sid, "version": version})

    def test_failure_version_round_errors(self):
        self.set_versions("vfail")
        self.call("/api/start", {"k": 2})
        sess = self.wait_status("error")
        self.assertIn("读取失败", sess["error"])
        # 恢复正常版本，新一轮可成功
        self.set_versions("v1")
        self.call("/api/start", {"k": 1})
        self.wait_status("done")

    def test_invalid_k_and_bad_json(self):
        bad = self.call("/api/start", {"k": 0}, expect=400)
        self.assertIn("正整数", bad["error"])
        bad = self.call("/api/start", {"k": "3"}, expect=400)
        self.assertIn("正整数", bad["error"])
        # 控制接口缺 round 参数 -> 400
        bad = self.call("/api/pause", {}, expect=400)
        self.assertIn("round", bad["error"])
        req = urllib.request.Request(
            self.base + "/api/start",
            data=b"{not-json",
            headers={"Content-Type": "application/json"},
        )
        try:
            urllib.request.urlopen(req, timeout=10)
            self.fail("应返回 400")
        except urllib.error.HTTPError as exc:
            self.assertEqual(exc.code, 400)

    def test_meta_and_full_run_with_sample(self):
        meta = self.get("/api/meta")
        self.assertEqual(meta["page_size"], 2)
        self.assertEqual([s["id"] for s in meta["shards"]], ["A", "B"])
        for s in meta["shards"]:
            self.assertIn("vslow", s["versions"])

        snap = self.call("/api/start", {"k": 3})
        self.assertEqual(snap["session"]["status"], "running")
        self.assertIn("round", snap["session"])
        sess = self.wait_status("done")
        self.assertEqual(
            [r["service"] for r in sess["topk"]], ["s2", "s1", "s3"]
        )
        self.assertEqual(sess["stats"]["A"]["rows_read"], 4)
        self.assertEqual(sess["stats"]["B"]["rows_read"], 2)
        self.assertEqual(sess["stats"]["B"]["point_lookups"], 2)

    def test_pause_step_resume_and_version_switch(self):
        snap = self.call("/api/start", {"k": 3})
        rnd = snap["session"]["round"]
        self.call("/api/pause", {"round": rnd})
        s0 = self.get("/api/state")["session"]
        self.assertEqual(s0["status"], "paused")
        locked = dict(s0["versions"])

        # 暂停中单步：一次恰好推进一步，轮次恰好 +1
        self.call("/api/step", {"round": rnd})
        s1 = self.get("/api/state")["session"]
        self.assertEqual(s1["turn"], s0["turn"] + 1)
        self.assertEqual(s1["versions"], locked)  # 本轮版本不变
        self.assertEqual(s1["status"], "paused")  # 单步后仍是暂停

        # 暂停时换版：只改下一轮选择，本轮快照不动
        r = self.call("/api/version", {"shard_id": "A", "version": "v2"})
        self.assertEqual(r["selected_versions"]["A"], "v2")
        self.assertEqual(r["session"]["versions"], locked)
        self.call("/api/version", {"shard_id": "B", "version": "v2"})

        self.call("/api/resume", {"round": rnd})
        self.wait_status("done")

        # 下一轮读取新版，轮次递增，榜单变化（s4 超过 s3）
        snap = self.call("/api/start", {"k": 3})
        self.assertEqual(snap["session"]["round"], rnd + 1)
        self.assertEqual(
            snap["session"]["versions"], {"A": "v2", "B": "v2"}
        )
        sess = self.wait_status("done")
        # v2：s1=90+20=110，s2=70+40=110 同分，按服务名升序 s1 在 s2 前
        self.assertEqual(
            [r["service"] for r in sess["topk"]], ["s1", "s2", "s4"]
        )

    def test_round_mismatch_rejected(self):
        """暂停/继续/单步只对页面显示的那一轮生效，轮次已换返回 409。"""
        snap = self.call("/api/start", {"k": 2})
        rnd = snap["session"]["round"]
        for path in ("/api/pause", "/api/resume", "/api/step"):
            r = self.call(path, {"round": rnd + 99}, expect=409)
            self.assertIn("轮", r["error"])
            # 409 附当前最新状态，页面可直接刷新到最新一轮
            self.assertEqual(r["session"]["round"], rnd)
        # 正确轮次照常可用
        ok = self.call("/api/pause", {"round": rnd})
        self.assertEqual(ok["session"]["status"], "paused")
        self.call("/api/resume", {"round": rnd})
        self.wait_status("done")

    def test_slow_round_does_not_block_new_round(self):
        """vslow 慢读在途时：轮询不卡开新轮；迟到旧轮结果不盖新轮。"""
        self.set_versions("vslow")  # 每次读取模拟 2 秒延迟
        slow = self.call("/api/start", {"k": 3})
        self.assertEqual(slow["session"]["versions"], {"A": "vslow", "B": "vslow"})
        slow_round = slow["session"]["round"]

        # 等旧轮进入在途慢读（推进线程 0.8s 后发出第一读，读 2s）
        time.sleep(server.STEP_INTERVAL_SECONDS + 0.5)
        # 模拟页面轮询：旧实现里它会持 app 锁等在会话锁上，从而卡住开新轮
        poll_result = {}

        def _poll():
            poll_result["resp"] = self.get("/api/state")

        poller = threading.Thread(target=_poll)
        poller.start()
        time.sleep(0.2)  # 让轮询请求先到达服务器

        t0 = time.monotonic()
        nxt = self.call("/api/start", {"k": 3})  # 旧轮还在等分片返回，也要能开新轮
        elapsed = time.monotonic() - t0
        poller.join(timeout=10)

        self.assertLess(elapsed, 1.0, "旧轮慢读在途时开新轮被卡住")
        self.assertEqual(nxt["session"]["round"], slow_round + 1)
        # 轮询拿到的是它发出时的当前轮（旧轮），属正常；服务器状态未被拖住
        self.assertEqual(poll_result["resp"]["session"]["round"], slow_round)

        # 换回 v1 再开一轮收尾：旧轮（vslow）在途/迟到的读取不得污染新轮
        self.set_versions("v1")
        final = self.call("/api/start", {"k": 3})
        self.assertEqual(final["session"]["round"], slow_round + 2)
        sess = self.wait_status("done")
        self.assertEqual(sess["round"], slow_round + 2)
        self.assertEqual(sess["versions"], {"A": "v1", "B": "v1"})
        self.assertEqual([r["service"] for r in sess["topk"]], ["s2", "s1", "s3"])
        self.assertEqual(sess["stats"]["A"]["rows_read"], 4)
        self.assertEqual(sess["stats"]["B"]["rows_read"], 2)
        self.assertEqual(sess["stats"]["B"]["point_lookups"], 2)

    def test_static_index(self):
        with urllib.request.urlopen(self.base + "/", timeout=10) as resp:
            body = resp.read().decode("utf-8")
        self.assertIn("分片 Top-K", body)


if __name__ == "__main__":
    unittest.main()
