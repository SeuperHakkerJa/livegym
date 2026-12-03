"""Local HTTP proxy that bills each program's LLM calls to its virtual clock.

Each slot receives per-slot base URLs so the runtime knows which program made
each request without modifying SDK code:

    OPENAI_BASE_URL        = http://127.0.0.1:<port>/p/<slot>/openai/v1
    ANTHROPIC_BASE_URL     = http://127.0.0.1:<port>/p/<slot>/anthropic
    GOOGLE_GEMINI_BASE_URL = http://127.0.0.1:<port>/p/<slot>/gemini
    LIVEGYM_LLM_URL        = http://127.0.0.1:<port>/p/<slot>

Responses are buffered before returning (streaming works, arriving whole).
"""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Dict, Optional

DEFAULT_UPSTREAMS = {
    "openai": "https://api.openai.com",
    "anthropic": "https://api.anthropic.com",
    "gemini": "https://generativelanguage.googleapis.com",
}

_HOP_HEADERS = {
    "host",
    "content-length",
    "connection",
    "accept-encoding",
    "transfer-encoding",
    "keep-alive",
}
_TOKEN_RE = re.compile(rb'"(?:output_tokens|completion_tokens|candidatesTokenCount)"\s*:\s*(\d+)')


def output_tokens(body: bytes) -> int:
    """Extract output token count from OpenAI, Anthropic, Gemini, or SSE responses."""
    try:
        data = json.loads(body)
        usage = data.get("usage") or data.get("usageMetadata") or {}
        for key in ("output_tokens", "completion_tokens", "candidatesTokenCount"):
            if key in usage:
                return int(usage[key])
    except Exception:
        pass
    matches = [int(m) for m in _TOKEN_RE.findall(body)]
    return max(matches) if matches else 0


class LLMProxy:
    """Threaded local reverse proxy tracking per-slot LLM latency and tokens."""

    def __init__(
        self,
        on_charge: Callable[[str, float, int], None],
        allow: Callable[[str], bool] = lambda key: True,
        upstreams: Optional[Dict[str, str]] = None,
        host: str = "127.0.0.1",
        port: int = 0,
        timeout_s: float = 600.0,
    ):
        self.on_charge = on_charge
        self.allow = allow
        self.upstreams = dict(DEFAULT_UPSTREAMS, **(upstreams or {}))
        self.timeout_s = timeout_s
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _handle(self):
                # Expected path: /p/<slot_key>/<upstream>/<rest...>
                parts = self.path.split("/", 4)
                if len(parts) < 4 or parts[1] != "p":
                    self._reply(404, b'{"error":"livegym proxy: use /p/<key>/<upstream>/..."}')
                    return

                key = parts[2]
                upstream_name = parts[3]
                rest = "/" + parts[4] if len(parts) > 4 else "/"

                base = proxy.upstreams.get(upstream_name)
                if base is None:
                    self._reply(404, json.dumps({"error": f"unknown upstream {upstream_name!r}"}).encode())
                    return

                if not proxy.allow(key):
                    self._reply(429, b'{"error":"livegym: LLM budget exhausted for this program"}')
                    return

                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else None
                headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP_HEADERS}
                req = urllib.request.Request(
                    base.rstrip("/") + rest,
                    data=body,
                    headers=headers,
                    method=self.command,
                )

                t0 = time.monotonic()
                try:
                    with urllib.request.urlopen(req, timeout=proxy.timeout_s) as resp:
                        status = resp.status
                        resp_headers = resp.headers
                        data = resp.read()
                except urllib.error.HTTPError as exc:
                    status = exc.code
                    resp_headers = exc.headers
                    data = exc.read()
                except Exception as exc:
                    # Network failures still cost the time spent waiting.
                    proxy.on_charge(key, time.monotonic() - t0, 0)
                    self._reply(502, json.dumps({"error": f"livegym proxy: {exc}"}).encode())
                    return

                proxy.on_charge(key, time.monotonic() - t0, output_tokens(data))
                self._reply(status, data, resp_headers)

            def _reply(self, status: int, data: bytes, resp_headers=None):
                self.send_response(status)
                items = resp_headers.items() if resp_headers else [("Content-Type", "application/json")]
                for k, v in items:
                    if k.lower() not in _HOP_HEADERS:
                        self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = _handle
            do_POST = _handle
            do_PUT = _handle
            do_DELETE = _handle
            do_PATCH = _handle

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.server.daemon_threads = True
        self.host, self.port = self.server.server_address[:2]
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self) -> "LLMProxy":
        self._thread.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def env_for(self, key: str) -> Dict[str, str]:
        root = f"http://{self.host}:{self.port}/p/{key}"
        return {
            "LIVEGYM_LLM_URL": root,
            "OPENAI_BASE_URL": f"{root}/openai/v1",
            "ANTHROPIC_BASE_URL": f"{root}/anthropic",
            "GOOGLE_GEMINI_BASE_URL": f"{root}/gemini",
        }
