#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SparkOmni Studio Gateway (zero third-party Python dependencies).

Serves `web/index.html` and proxies all SparkOmni API calls to the native C++20
`sparkomni-server` / `glitter serve-sparkomni` server while seamlessly enriching
`/v1/duplex/step` and `/v1/audio/speak` with live 24 kHz PCM voice synthesis
when a Token2Wav vocoder service is running.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import mimetypes
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

MAX_BODY_BYTES = 64 * 1024 * 1024  # 64 MiB (matches native server)


def http_json(
    url: str,
    payload: Optional[dict[str, Any]] = None,
    timeout: float = 300.0,
    auth_header: Optional[str] = None,
) -> tuple[int, bytes, dict[str, str]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers: dict[str, str] = {}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if auth_header:
        headers["Authorization"] = auth_header
    req = urllib.request.Request(
        url, data=data, headers=headers, method="POST" if data is not None else "GET"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read(), dict(resp.headers.items())
    except urllib.error.HTTPError as e:
        return e.code, e.read(), dict(e.headers.items())


def make_handler(backend_url: str, token2wav_url: Optional[str], web_dir: str, demo_dir: Optional[str]):
    backend_parsed = urllib.parse.urlparse(backend_url)
    backend_host = backend_parsed.hostname or "127.0.0.1"
    backend_port = backend_parsed.port or (443 if backend_parsed.scheme == "https" else 80)
    web_root = os.path.realpath(web_dir)
    demo_root = os.path.realpath(demo_dir) if demo_dir and os.path.isdir(demo_dir) else None
    demo_pages_root = os.path.realpath(os.path.join(web_root, "..", "demo"))
    if not os.path.isdir(demo_pages_root):
        demo_pages_root = None

    class GatewayHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_bytes(
            self,
            code: int,
            ctype: str,
            data: bytes,
            extra_headers: Optional[dict[str, str]] = None,
        ) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Session-Id")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            if data:
                self.wfile.write(data)

        def _send_json(self, code: int, obj: Any) -> None:
            self._send_bytes(code, "application/json", json.dumps(obj).encode("utf-8"))

        def _read_body(self) -> Optional[bytes]:
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                chunks: list[bytes] = []
                total = 0
                while True:
                    line = self.rfile.readline(65536)
                    if not line:
                        return None
                    sz_str = line.split(b";", 1)[0].strip()
                    try:
                        chunk_len = int(sz_str, 16)
                    except ValueError:
                        return None
                    if chunk_len == 0:
                        # Consume trailing CRLF
                        self.rfile.readline(65536)
                        break
                    total += chunk_len
                    if total > MAX_BODY_BYTES:
                        self._send_json(413, {"error": {"message": "Request body too large"}})
                        return None
                    chunks.append(self.rfile.read(chunk_len))
                    self.rfile.read(2)  # CRLF
                return b"".join(chunks)

            try:
                clen = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": {"message": "Invalid Content-Length"}})
                return None
            if clen < 0 or clen > MAX_BODY_BYTES:
                self._send_json(413, {"error": {"message": "Request body too large"}})
                return None
            return self.rfile.read(clen) if clen > 0 else b"{}"

        def _session_id(self, payload: Optional[dict[str, Any]] = None) -> str:
            if payload and isinstance(payload.get("session_id"), str) and payload["session_id"].strip():
                return payload["session_id"].strip()[:128]
            hdr = self.headers.get("X-Session-Id")
            if hdr and hdr.strip():
                return hdr.strip()[:128]
            return "default"

        def _serve_file(self, root: str, rel: str) -> bool:
            rel = rel.lstrip("/")
            if not rel:
                rel = "index.html"
            if ".." in rel or "\x00" in rel:
                return False
            cand = os.path.realpath(os.path.join(root, rel))
            if not cand.startswith(root + os.sep) and cand != root:
                return False
            if not os.path.isfile(cand):
                return False
            ctype, _ = mimetypes.guess_type(cand)
            if cand.endswith(".html"):
                ctype = "text/html; charset=utf-8"
            elif cand.endswith(".js"):
                ctype = "application/javascript; charset=utf-8"
            elif cand.endswith(".css"):
                ctype = "text/css; charset=utf-8"
            with open(cand, "rb") as f:
                data = f.read()
            self._send_bytes(200, ctype or "application/octet-stream", data)
            return True

        def _proxy_stream_post(self, path: str, body: bytes) -> None:
            conn = http.client.HTTPConnection(backend_host, backend_port, timeout=300)
            try:
                hdrs = {"Content-Type": "application/json", "Content-Length": str(len(body))}
                if "Authorization" in self.headers:
                    hdrs["Authorization"] = self.headers["Authorization"]
                if "X-Session-Id" in self.headers:
                    hdrs["X-Session-Id"] = self.headers["X-Session-Id"]
                conn.request("POST", path, body=body, headers=hdrs)
                resp = conn.getresponse()
                ctype = resp.getheader("Content-Type") or "application/json"
                if "text/event-stream" in ctype:
                    self.send_response(resp.status)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while True:
                        line = resp.readline()
                        if not line:
                            break
                        self.wfile.write(line)
                        self.wfile.flush()
                else:
                    data = resp.read()
                    extra: dict[str, str] = {}
                    retry_after = resp.getheader("Retry-After")
                    if retry_after:
                        extra["Retry-After"] = retry_after
                    self._send_bytes(resp.status, ctype, data, extra or None)
            finally:
                conn.close()

        def do_OPTIONS(self) -> None:
            self._send_bytes(204, "text/plain", b"")

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            auth = self.headers.get("Authorization")

            if path == "/health" or path == "/v1/health":
                try:
                    code, raw, _ = http_json(f"{backend_url}/health", timeout=5.0, auth_header=auth)
                    info = json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    self._send_json(503, {"ok": False, "error": f"Glitter backend unreachable: {exc}"})
                    return
                t2w_info: dict[str, Any] = {"enabled": False}
                if token2wav_url:
                    try:
                        tc, traw, _ = http_json(f"{token2wav_url}/health", timeout=1.5)
                        if tc == 200:
                            t2w_info = json.loads(traw.decode("utf-8"))
                            t2w_info["enabled"] = True
                    except Exception:
                        t2w_info = {"enabled": False, "configured": True}
                info["gateway"] = True
                info["token2wav"] = t2w_info
                self._send_json(code, info)
                return

            if path == "/v1/models":
                try:
                    code, raw, _ = http_json(f"{backend_url}/v1/models", timeout=5.0, auth_header=auth)
                    self._send_bytes(code, "application/json", raw)
                except Exception as exc:
                    self._send_json(502, {"error": {"message": f"Gateway proxy error: {exc}"}})
                return

            if demo_root and path.startswith("/demo-assets/"):
                if self._serve_file(demo_root, path[len("/demo-assets/"):]):
                    return

            if demo_pages_root and path.startswith("/demo/"):
                if self._serve_file(demo_pages_root, path[len("/demo/"):]):
                    return

            if self._serve_file(web_root, path):
                return

            self._send_json(404, {"error": f"Not found: {path}"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            auth = self.headers.get("Authorization")
            raw_body = self._read_body()
            if raw_body is None:
                return

            try:
                # Special gateway route: swap Token2Wav voice reference live (auth-verified via backend)
                if path == "/v1/duplex/voice":
                    if not token2wav_url:
                        self._send_json(501, {"error": "Token2Wav vocoder is not enabled"})
                        return
                    m_code, m_raw, _ = http_json(f"{backend_url}/v1/models", timeout=5.0, auth_header=auth)
                    if m_code == 401:
                        self._send_bytes(401, "application/json", m_raw)
                        return
                    payload = json.loads(raw_body or b"{}")
                    payload.setdefault("session_id", self._session_id(payload))
                    code, raw, _ = http_json(f"{token2wav_url}/set_voice", payload, timeout=30.0)
                    self._send_bytes(code, "application/json", raw)
                    return

                # Special gateway route: synthesize WAV directly from text or audio codes
                if path == "/v1/audio/speak":
                    payload = json.loads(raw_body or b"{}")
                    sid = self._session_id(payload)
                    codes = payload.get("audio_codes") or payload.get("codes")
                    tts_ms = 0.0
                    if not codes:
                        c_code, c_raw, _ = http_json(
                            f"{backend_url}/v1/audio/codes", payload, timeout=60.0, auth_header=auth
                        )
                        if c_code != 200:
                            self._send_bytes(c_code, "application/json", c_raw)
                            return
                        c_obj = json.loads(c_raw.decode("utf-8"))
                        codes = c_obj.get("audio_codes", [])
                        tts_ms = float(c_obj.get("ms", 0.0))
                    else:
                        m_code, m_raw, _ = http_json(f"{backend_url}/v1/models", timeout=5.0, auth_header=auth)
                        if m_code == 401:
                            self._send_bytes(401, "application/json", m_raw)
                            return
                    if not token2wav_url:
                        self._send_json(200, {"audio_codes": codes, "tts_ms": tts_ms, "vocoder": False})
                        return
                    v_code, wav_raw, v_hdrs = http_json(
                        f"{token2wav_url}/synthesize",
                        {
                            "session_id": sid,
                            "codes": codes,
                            "finalize": True,
                            "reset": bool(payload.get("reset", False)),
                        },
                        timeout=60.0,
                    )
                    if v_code != 200:
                        self._send_bytes(v_code, "application/json", wav_raw)
                        return
                    self._send_bytes(
                        200,
                        "audio/wav",
                        wav_raw,
                        {"X-TTS-Ms": f"{tts_ms:.2f}", "X-Vocoder-Ms": v_hdrs.get("X-Vocoder-Ms", "0")},
                    )
                    return

                # Enriched full-duplex tick: Glitter duplex_step + live Token2Wav 24 kHz WAV!
                if path == "/v1/duplex/step":
                    t_wall0 = time.perf_counter()
                    payload = json.loads(raw_body or b"{}")
                    sid = self._session_id(payload)
                    code, raw, _ = http_json(
                        f"{backend_url}/v1/duplex/step", payload, timeout=120.0, auth_header=auth
                    )
                    if code != 200:
                        self._send_bytes(code, "application/json", raw)
                        return
                    resp = json.loads(raw.decode("utf-8"))
                    codes = resp.get("audio_codes") or []
                    eot = bool(resp.get("end_of_turn", False))
                    vocoder_ms = 0.0
                    if (codes or eot) and token2wav_url:
                        try:
                            vc, wav_raw, vhdr = http_json(
                                f"{token2wav_url}/synthesize",
                                {"session_id": sid, "codes": codes, "finalize": eot},
                                timeout=30.0,
                            )
                            if vc == 200 and len(wav_raw) > 44:
                                resp["audio_wav_b64"] = base64.b64encode(wav_raw).decode("ascii")
                                vocoder_ms = float(vhdr.get("X-Vocoder-Ms", "0"))
                        except Exception:
                            pass
                    timing = resp.setdefault("timing", {})
                    timing["vocoder_ms"] = round(vocoder_ms, 2)
                    timing["total_ms"] = round((time.perf_counter() - t_wall0) * 1000.0, 2)
                    self._send_json(200, resp)
                    return

                if path in ("/v1/duplex/reset", "/v1/duplex/prepare", "/v1/duplex/barge_in") and token2wav_url:
                    try:
                        payload = json.loads(raw_body or b"{}") if raw_body else {}
                    except Exception:
                        payload = {}
                    sid = self._session_id(payload if isinstance(payload, dict) else None)
                    try:
                        http_json(f"{token2wav_url}/reset", {"session_id": sid}, timeout=2.0)
                    except Exception:
                        pass

                # All other POST routes (including SSE /v1/chat/completions) stream straight through!
                self._proxy_stream_post(path, raw_body)
            except Exception as exc:
                self._send_json(502, {"error": {"message": f"Gateway proxy error: {exc}"}})

    return GatewayHandler


def main() -> int:
    ap = argparse.ArgumentParser(description="SparkOmni Studio Gateway")
    ap.add_argument("--backend", default="http://127.0.0.1:8018", help="SparkOmni engine URL")
    ap.add_argument("--token2wav", default="", help="Optional Token2Wav vocoder URL (e.g. http://127.0.0.1:8019)")
    ap.add_argument("--web-dir", default=os.path.join(os.path.dirname(os.path.dirname(__file__)), "web"))
    ap.add_argument("--demo-assets", default="", help="Optional directory exposed under /demo-assets/")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()

    srv = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(args.backend.rstrip("/"), args.token2wav.rstrip("/") or None, args.web_dir, args.demo_assets or None),
    )
    print(
        f"[sparkomni-gateway] studio at http://{args.host}:{args.port} "
        f"-> glitter={args.backend} token2wav={args.token2wav or 'off'}",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
