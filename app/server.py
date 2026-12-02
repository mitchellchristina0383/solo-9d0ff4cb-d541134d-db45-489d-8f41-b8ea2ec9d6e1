"""分片 Top-K 查询网页 —— 仅依赖 Python 标准库。

启动：python -m app.server （默认 0.0.0.0:8000）
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlparse

from .engine import Shard, TopKSession

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "shards.json"
STATIC_DIR = BASE_DIR / "static"
STEP_INTERVAL_SECONDS = 0.8


class AppState:
    def __init__(self) -> None:
        payload = json.loads(DATA_FILE.read_text(encoding="utf-8"))
        self.minute = payload["minute"]
        self.page_size = payload["page_size"]
        self.shards: List[Shard] = [
            Shard(
                shard_id=sid,
                label=cfg["label"],
                versions=cfg["versions"],
                page_size=self.page_size,
            )
            for sid, cfg in payload["shards"].items()
        ]
        # 下一轮开查时使用的版本（页面上可随时切换）
        self.selected_versions: Dict[str, str] = {
            s.shard_id: s.versions[0] for s in self.shards
        }
        self.session: Optional[TopKSession] = None
        # 用可重入锁：请求方法在持有 app 锁时可能需要读取 session 快照
        self.lock = threading.RLock()
        self._stop = threading.Event()
        self.worker = threading.Thread(target=self._pump, daemon=True)
        self.worker.start()

    # ------------------------------------------------------------------ #
    def meta(self) -> dict:
        return {
            "minute": self.minute,
            "page_size": self.page_size,
            "shards": [
                {
                    "id": s.shard_id,
                    "label": s.label,
                    "versions": s.versions,
                    "selected": self.selected_versions[s.shard_id],
                }
                for s in self.shards
            ],
        }

    def start(self, k: int) -> dict:
        with self.lock:
            versions = dict(self.selected_versions)
            self.session = TopKSession(k=k, shards=list(self.shards), versions=versions)
            return self._state_locked()

    def state(self) -> dict:
        with self.lock:
            return self._state_locked()

    def _state_locked(self) -> dict:
        return {
            "selected_versions": dict(self.selected_versions),
            "session": self.session.snapshot() if self.session else None,
        }

    def pause(self) -> dict:
        with self.lock:
            if self.session and self.session.status == "running":
                self.session.status = "paused"
                self.session.logs.append("已暂停（可换版，下一轮生效；本轮仍用开查版本）")
            return self._state_locked()

    def resume(self) -> dict:
        with self.lock:
            if self.session and self.session.status == "paused":
                self.session.status = "running"
                self.session.logs.append("继续查询（沿用开查时锁定的版本）")
            return self._state_locked()

    def step_once(self) -> dict:
        with self.lock:
            if self.session and self.session.status == "paused":
                self.session.step()
            return self._state_locked()

    def select_version(self, shard_id: str, version: str) -> dict:
        with self.lock:
            shard = next((s for s in self.shards if s.shard_id == shard_id), None)
            if shard is None or version not in shard.versions:
                raise KeyError(f"非法分片/版本：{shard_id}/{version}")
            self.selected_versions[shard_id] = version
            note = "当前轮正在运行，换版下一轮生效"
            if self.session and self.session.status in ("done", "error"):
                note = "本轮已结束，下一轮开查即用新版"
            elif self.session and self.session.status == "paused":
                note = "已暂停：本轮沿用开查版本，下一轮读新版"
            return {**self._state_locked(), "note": note}

    # ------------------------------------------------------------------ #
    def _pump(self) -> None:
        while not self._stop.wait(STEP_INTERVAL_SECONDS):
            # app 锁只用于取 session 引用；step 内部自带 session 锁，
            # 不能在持有 app 锁时执行（否则与请求线程形成锁顺序反转）。
            with self.lock:
                session = self.session
            if session is not None and session.status == "running":
                session.step()

    def shutdown(self) -> None:
        self._stop.set()


APP = AppState()

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
}


class Handler(BaseHTTPRequestHandler):
    server_version = "ShardTopK/1.0"

    def log_message(self, fmt: str, *args) -> None:  # 安静一点
        return

    # ------------------------------------------------------------------ #
    def _send_json(self, obj: dict, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        if not length:
            return {}
        raw = self.rfile.read(length)
        if not raw.strip():
            return {}
        try:
            data = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            raise ValueError("请求体不是合法 JSON")
        if not isinstance(data, dict):
            raise ValueError("请求体必须是 JSON 对象")
        return data

    def _send_static(self, rel: str) -> None:
        target = (STATIC_DIR / rel).resolve()
        if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
            self.send_error(404, "Not Found")
            return
        body = target.read_bytes()
        self.send_response(200)
        self.send_header(
            "Content-Type", CONTENT_TYPES.get(target.suffix, "application/octet-stream")
        )
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # ------------------------------------------------------------------ #
    def do_GET(self) -> None:  # noqa: N802
        try:
            path = urlparse(self.path).path
            if path == "/":
                self._send_static("index.html")
            elif path.startswith("/static/"):
                self._send_static(path[len("/static/") :])
            elif path == "/api/meta":
                self._send_json(APP.meta())
            elif path == "/api/state":
                self._send_json(APP.state())
            else:
                self.send_error(404, "Not Found")
        except Exception as exc:  # pragma: no cover - 兜底
            self._send_json({"error": f"服务器内部错误: {exc}"}, status=500)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            data = self._read_json()
            if path == "/api/start":
                k = data.get("k")
                if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
                    self._send_json({"error": "K 必须是正整数"}, status=400)
                    return
                self._send_json(APP.start(k))
            elif path == "/api/pause":
                self._send_json(APP.pause())
            elif path == "/api/resume":
                self._send_json(APP.resume())
            elif path == "/api/step":
                self._send_json(APP.step_once())
            elif path == "/api/version":
                shard_id = data.get("shard_id")
                version = data.get("version")
                if not isinstance(shard_id, str) or not isinstance(version, str):
                    self._send_json(
                        {"error": "shard_id/version 必须是字符串"}, status=400
                    )
                    return
                try:
                    self._send_json(APP.select_version(shard_id, version))
                except KeyError as exc:
                    self._send_json({"error": str(exc)}, status=400)
            else:
                self.send_error(404, "Not Found")
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=400)
        except Exception as exc:  # pragma: no cover - 兜底
            self._send_json({"error": f"服务器内部错误: {exc}"}, status=500)


def main() -> None:
    server = ThreadingHTTPServer(("0.0.0.0", 8000), Handler)
    print("Shard Top-K 服务监听 http://0.0.0.0:8000", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        APP.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
