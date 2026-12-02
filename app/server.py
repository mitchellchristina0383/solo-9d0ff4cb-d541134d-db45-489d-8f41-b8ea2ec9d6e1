"""分片 Top-K 查询网页 —— 仅依赖 Python 标准库。

启动：python -m app.server （默认 0.0.0.0:8000）
"""

from __future__ import annotations

import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlparse

from .engine import Shard, TopKSession

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "shards.json"
STATIC_DIR = BASE_DIR / "static"
STEP_INTERVAL_SECONDS = 0.8


class NoSessionError(RuntimeError):
    """当前没有任何查询轮次。"""


class RoundMismatchError(RuntimeError):
    """页面显示的轮次与服务器当前轮次不一致。"""


class AppState:
    """全局状态：当前轮次引用 + 下一轮版本选择。

    并发约定：
    * ``self.lock`` 只保护「当前 session 引用 / round_seq / 版本选择」，
      持锁期间绝不等待会话锁，因此旧轮的慢读不会卡住开新轮、轮询或换版；
    * 每轮查询有专属推进线程，会话内部状态由 TopKSession 自带锁保护；
    * 暂停/继续/单步先按轮次号找到会话，再在会话锁上原子地完成
      「检查状态 + 改状态/推进一步」。
    """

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
        self.round_seq = 0
        # 进程启动标识：前端据此识别服务器重启，重置轮次守卫
        self.boot_id = uuid.uuid4().hex[:8]
        self.lock = threading.RLock()

    # ------------------------------------------------------------------ #
    def meta(self) -> dict:
        with self.lock:
            selected = dict(self.selected_versions)
        return {
            "minute": self.minute,
            "page_size": self.page_size,
            "shards": [
                {
                    "id": s.shard_id,
                    "label": s.label,
                    "versions": s.versions,
                    "selected": selected[s.shard_id],
                }
                for s in self.shards
            ],
        }

    # ------------------------------------------------------------------ #
    # 状态快照
    # ------------------------------------------------------------------ #
    def state(self) -> dict:
        with self.lock:
            session = self.session
            selected = dict(self.selected_versions)
        # 快照在 app 锁外生成：慢分片的在途读取最多拖慢本次轮询响应，
        # 不会阻塞开新轮、暂停等其他请求（每个请求各有自己的线程）。
        return {
            "boot_id": self.boot_id,
            "selected_versions": selected,
            "session": session.snapshot() if session else None,
        }

    # ------------------------------------------------------------------ #
    # 开新轮
    # ------------------------------------------------------------------ #
    def start(self, k: int) -> dict:
        with self.lock:
            old = self.session
            if old is not None:
                # 旧轮在途的读取允许完成，但结果只落在旧轮对象上，
                # 不会盖掉新轮；旧轮推进线程随后自行退出。
                old.cancel()
            self.round_seq += 1
            session = self.session = TopKSession(
                k=k,
                shards=list(self.shards),
                versions=dict(self.selected_versions),
                round_id=self.round_seq,
            )
        # 每轮专属推进线程：旧轮的慢读占用的只是它自己的线程
        threading.Thread(target=self._pump, args=(session,), daemon=True).start()
        note = "第 %d 轮已开查（锁定版本 %s）" % (
            session.round_id,
            ", ".join(f"{sid}={v}" for sid, v in session.versions.items()),
        )
        return {**self.state(), "note": note}

    def _pump(self, session: TopKSession) -> None:
        # 只驱动自己这一轮；被取代或结束后退出
        while not session.cancelled.wait(STEP_INTERVAL_SECONDS):
            session.auto_step()
            if session.status in ("done", "error"):
                return

    # ------------------------------------------------------------------ #
    # 暂停 / 继续 / 单步（只对指定轮次生效）
    # ------------------------------------------------------------------ #
    def _require_round(self, round_id: int) -> TopKSession:
        with self.lock:
            session = self.session
        if session is None:
            raise NoSessionError("当前没有查询轮次，请先开查")
        if session.round_id != round_id:
            raise RoundMismatchError(
                f"页面显示的是第 {round_id} 轮，服务器当前是第 "
                f"{session.round_id} 轮，请刷新后再操作"
            )
        return session

    def pause(self, round_id: int) -> dict:
        session = self._require_round(round_id)
        # 不持 app 锁等待在途读取：开新轮与轮询不被慢读卡住
        changed = session.pause()
        note = (
            "已暂停：在途读取已完成，之后不再读新数据"
            if changed
            else "本轮不在查询中，无需暂停"
        )
        return {**self.state(), "note": note}

    def resume(self, round_id: int) -> dict:
        session = self._require_round(round_id)
        changed = session.resume()
        note = "已继续自动读取" if changed else "本轮不在暂停中，无法继续"
        return {**self.state(), "note": note}

    def step_once(self, round_id: int) -> dict:
        session = self._require_round(round_id)
        changed = session.step_if_paused()
        note = "单步推进了一步" if changed else "仅暂停中可单步"
        return {**self.state(), "note": note}

    def select_version(self, shard_id: str, version: str) -> dict:
        with self.lock:
            shard = next((s for s in self.shards if s.shard_id == shard_id), None)
            if shard is None or version not in shard.versions:
                raise KeyError(f"非法分片/版本：{shard_id}/{version}")
            self.selected_versions[shard_id] = version
            session = self.session
        status = session.status if session else None
        note = "当前轮正在运行，换版下一轮生效"
        if status in ("done", "error"):
            note = "本轮已结束，下一轮开查即用新版"
        elif status == "paused":
            note = "已暂停：本轮沿用开查版本，下一轮读新版"
        return {**self.state(), "note": note}

    # ------------------------------------------------------------------ #
    def shutdown(self) -> None:
        with self.lock:
            session = self.session
        if session is not None:
            session.cancel()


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

    def _control(self, path: str, data: dict) -> None:
        """暂停/继续/单步：必须携带页面当前显示的轮次号。"""
        round_id = data.get("round")
        if not isinstance(round_id, int) or isinstance(round_id, bool):
            self._send_json(
                {"error": "请求必须携带整数 round（页面当前显示的轮次）"}, status=400
            )
            return
        func = {
            "/api/pause": APP.pause,
            "/api/resume": APP.resume,
            "/api/step": APP.step_once,
        }[path]
        try:
            self._send_json(func(round_id))
        except (NoSessionError, RoundMismatchError) as exc:
            # 附上当前最新状态，页面收到后可直接刷新到最新一轮
            self._send_json({**APP.state(), "error": str(exc)}, status=409)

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
            elif path in ("/api/pause", "/api/resume", "/api/step"):
                self._control(path, data)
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
