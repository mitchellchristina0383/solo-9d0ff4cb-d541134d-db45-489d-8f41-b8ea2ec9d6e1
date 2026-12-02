"""Web API 层测试：在随机端口起真实 HTTP 服务，用 urllib 打接口。"""

import json
import threading
import time
import unittest
import urllib.request
from http.server import ThreadingHTTPServer

from app.server import AppState, Handler


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.state = AppState()
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", _free_port()), Handler)
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.state.shutdown()
        cls.httpd.shutdown()

    def call(self, path, body=None, expect=200):
        data = json.dumps(body if body is not None else {}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        req = urllib.request.Request(self.base + path, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, expect)
                return payload
        except urllib.error.HTTPError as exc:
            payload = json.loads(exc.read().decode("utf-8"))
            self.assertEqual(exc.code, expect)
            return payload

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            return json.loads(resp.read().decode("utf-8"))

    def wait_status(self, wanted, timeout=10.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            sess = self.get("/api/state")["session"]
            if sess and sess["status"] == wanted:
                return sess
            time.sleep(0.1)
        self.fail(f"等待状态 {wanted} 超时")

    def test_meta_and_full_run_with_sample(self):
        meta = self.get("/api/meta")
        self.assertEqual(meta["page_size"], 2)
        self.assertEqual([s["id"] for s in meta["shards"]], ["A", "B"])

        snap = self.call("/api/start", {"k": 3})
        self.assertEqual(snap["session"]["status"], "running")
        sess = self.wait_status("done")
        self.assertEqual(
            [r["service"] for r in sess["topk"]], ["s2", "s1", "s3"]
        )
        self.assertEqual(sess["stats"]["A"]["rows_read"], 4)
        self.assertEqual(sess["stats"]["B"]["rows_read"], 2)
        self.assertEqual(sess["stats"]["B"]["point_lookups"], 2)

    def test_invalid_k_and_bad_json(self):
        bad = self.call("/api/start", {"k": 0}, expect=400)
        self.assertIn("正整数", bad["error"])
        bad = self.call("/api/start", {"k": "3"}, expect=400)
        self.assertIn("正整数", bad["error"])
        req = urllib.request.Request(
            self.base + "/api/start",
            data=b"{not-json",
            headers={"Content-Type": "application/json"},
        )
        try:
            urllib.request.urlopen(req, timeout=5)
            self.fail("应返回 400")
        except urllib.error.HTTPError as exc:
            self.assertEqual(exc.code, 400)

    def test_pause_step_resume_and_version_switch(self):
        self.call("/api/start", {"k": 3})
        self.call("/api/pause")
        s0 = self.get("/api/state")["session"]
        self.assertEqual(s0["status"], "paused")
        locked = dict(s0["versions"])

        # 暂停中单步：轮次恰好 +1
        self.call("/api/step")
        s1 = self.get("/api/state")["session"]
        self.assertEqual(s1["turn"], s0["turn"] + 1)
        self.assertEqual(s1["versions"], locked)  # 本轮版本不变

        # 暂停时换版：只改下一轮选择，本轮快照不动
        r = self.call("/api/version", {"shard_id": "A", "version": "v2"})
        self.assertEqual(r["selected_versions"]["A"], "v2")
        self.assertEqual(r["session"]["versions"], locked)
        self.call("/api/version", {"shard_id": "B", "version": "v2"})

        self.call("/api/resume")
        self.wait_status("done")

        # 下一轮读取新版，榜单变化（s4 超过 s3）
        snap = self.call("/api/start", {"k": 3})
        self.assertEqual(
            snap["session"]["versions"], {"A": "v2", "B": "v2"}
        )
        sess = self.wait_status("done")
        # v2：s1=90+20=110，s2=70+40=110 同分，按服务名升序 s1 在 s2 前
        self.assertEqual(
            [r["service"] for r in sess["topk"]], ["s1", "s2", "s4"]
        )

    def test_failure_version_round_errors(self):
        self.call("/api/version", {"shard_id": "A", "version": "vfail"})
        self.call("/api/version", {"shard_id": "B", "version": "vfail"})
        self.call("/api/start", {"k": 2})
        sess = self.wait_status("error")
        self.assertIn("读取失败", sess["error"])
        # 恢复正常版本，新一轮可成功
        self.call("/api/version", {"shard_id": "A", "version": "v1"})
        self.call("/api/version", {"shard_id": "B", "version": "v1"})
        self.call("/api/start", {"k": 1})
        self.wait_status("done")

    def test_static_index(self):
        with urllib.request.urlopen(self.base + "/", timeout=5) as resp:
            body = resp.read().decode("utf-8")
        self.assertIn("分片 Top-K", body)


if __name__ == "__main__":
    unittest.main()
