"""Local, read-only monitoring dashboard for the unified assistant."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent


class DashboardServer:
    def __init__(self, jobs: Any, github: Any, hermes: Any, registry: Any, speech: Any, host: str = "127.0.0.1", port: int = 8765):
        self.jobs = jobs
        self.github = github
        self.hermes = hermes
        self.registry = registry
        self.speech = speech
        self.host = host
        self.port = port
        self.started_at = time.time()
        self.httpd: ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None
        self.cache: dict[str, Any] = {"at": 0.0, "github": {}, "hermes": {}}
        self.lock = threading.Lock()

    def snapshot(self) -> dict:
        with self.lock:
            if time.time() - self.cache["at"] > 8:
                try:
                    github = self.github.check()
                except Exception as error:
                    github = {"mode": "error", "error": str(error), "tool_count": 0}
                hermes = self.hermes.status()
                self.cache = {"at": time.time(), "github": github, "hermes": hermes}
            external = dict(self.cache)
        return {
            "uptime_seconds": round(time.time() - self.started_at),
            "github": external["github"],
            "hermes": external["hermes"],
            "jobs": self.jobs.list(),
            "registry": self.registry.public_status(),
            "voice": {
                "location": "local",
                "model": "Vosk English",
                "mode": "Enter to speak or interrupt",
                "tts": self.speech.status(),
            },
            "web": {"primary": "Groq Compound Mini", "fallback": "DuckDuckGo"},
        }

    def start(self) -> None:
        dashboard = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path == "/api/status":
                    body = json.dumps(dashboard.snapshot()).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path in ("/", "/index.html"):
                    body = (ROOT / "dashboard" / "index.html").read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_error(404)

            def log_message(self, format: str, *args: Any) -> None:
                return

        last_error = None
        for candidate in range(self.port, self.port + 4):
            try:
                self.httpd = ThreadingHTTPServer((self.host, candidate), Handler)
                self.port = candidate
                break
            except OSError as error:
                last_error = error
        if self.httpd is None:
            raise OSError(f"Could not start dashboard near port {self.port}: {last_error}")
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True, name="assistant-dashboard")
        self.thread.start()

    def stop(self) -> None:
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()
