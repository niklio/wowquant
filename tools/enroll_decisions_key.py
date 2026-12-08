#!/usr/bin/env python3
"""One-shot loopback form for enrolling a Decisions-only API key.

The key travels only from the local browser to 127.0.0.1 and is written to a
0600 file outside the repository. Request bodies are never logged.
"""
from __future__ import annotations

from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from pathlib import Path
import secrets
import tempfile
import time
from urllib.parse import parse_qs

from wowquant.openai_decisions import decisions_key_file


class Server(HTTPServer):
    token: str
    stored: bool = False


class Handler(BaseHTTPRequestHandler):
    server: Server

    def do_GET(self) -> None:
        if self.path != f"/enroll/{self.server.token}":
            self._page(404, "Not found", "This enrollment link is invalid.")
            return
        self._page(200, "WowQuant Decisions key", FORM.format(token=escape(self.server.token)))

    def do_POST(self) -> None:
        if self.path != f"/enroll/{self.server.token}":
            self._page(404, "Not found", "This enrollment link is invalid.")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if not 1 <= length <= 2048:
            self._page(400, "Invalid request", "The submitted form was not accepted.")
            return
        fields = parse_qs(self.rfile.read(length).decode("utf-8"), strict_parsing=True)
        key = fields.get("key", [""])[0].strip()
        token = fields.get("token", [""])[0]
        if not secrets.compare_digest(token, self.server.token):
            self._page(400, "Invalid request", "The enrollment token did not match.")
            return
        if not key.startswith("sk-") or not 20 <= len(key) <= 512 or any(c.isspace() for c in key):
            self._page(400, "Invalid key", "Enter a newly created OpenAI project key.")
            return
        _write_private(key)
        self.server.stored = True
        self._page(
            200,
            "Key stored",
            "The replacement key is stored locally with mode 0600. Return to Codex and say done.",
        )

    def _page(self, status: int, title: str, body: str) -> None:
        html = PAGE.format(title=escape(title), body=body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; base-uri 'none'",
        )
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(html)

    def log_message(self, format: str, *args: object) -> None:
        return


def _write_private(key: str) -> None:
    path = decisions_key_file()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        path.parent.chmod(0o700)
    except OSError:
        pass
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w") as handle:
            handle.write(key)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        path.chmod(0o600)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


PAGE = """<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
body {{ font: 16px system-ui; max-width: 42rem; margin: 4rem auto; padding: 0 1rem; color: #18212b; }}
main {{ border: 1px solid #ccd5df; border-radius: 12px; padding: 1.5rem; }}
input {{ box-sizing: border-box; width: 100%; padding: .8rem; margin: .5rem 0 1rem; }}
button {{ padding: .75rem 1rem; font-weight: 650; }}
.note {{ color: #4e5c69; }}
</style>
<main><h1>{title}</h1>{body}</main>
"""

FORM = """
<p>Paste a <strong>replacement</strong> OpenAI project key. Do not reuse the key that appeared in chat.</p>
<form method="post" autocomplete="off">
  <input type="hidden" name="token" value="{token}">
  <label for="key">Decisions-only API key</label>
  <input id="key" name="key" type="password" autocomplete="new-password" required autofocus>
  <button type="submit">Store locally</button>
</form>
<p class="note">The form posts only to 127.0.0.1. The key is written outside the repository with mode 0600 and is used only for <code>/v1/decisions</code>.</p>
"""


def main() -> None:
    server = Server(("127.0.0.1", 0), Handler)
    server.token = secrets.token_urlsafe(24)
    server.timeout = 0.5
    print(f"http://127.0.0.1:{server.server_port}/enroll/{server.token}", flush=True)
    deadline = time.monotonic() + 600
    try:
        while not server.stored and time.monotonic() < deadline:
            server.handle_request()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
