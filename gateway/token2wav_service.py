#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SparkOmni Token2Wav causal vocoder HTTP microservice (session-isolated).

Converts MiniCPM-o 5.5's 25 Hz Step-Audio2 acoustic codec tokens (0..6560)
into streaming 24 kHz 16-bit PCM WAV using the official CosyVoice2
CausalMaskedDiffWithXvec + CausalHiFTGenerator weights from
`minicpmo-5.5-nvfp4.sparkle/token2wav/`.

Endpoints:
  GET  /health        -> status, device, prompt voice, active sessions, latency stats
  POST /set_voice     -> {"session_id": "...", "wav_path": "..."} or {"wav_b64": "..."}
  POST /reset         -> {"session_id": "..."} reset streaming turn cache for that session
  POST /synthesize    -> {"session_id": "...", "codes": [int...], "finalize": bool, "reset": bool}
                         returns audio/wav (24 kHz mono int16) + X-Vocoder-Ms
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import struct
import tempfile
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

import numpy as np
import torch

MAX_BODY_BYTES = 32 * 1024 * 1024  # 32 MiB (generous for custom reference WAVs)


def pcm_f32_to_wav_bytes(wav_f32: np.ndarray, sample_rate: int = 24000) -> bytes:
    x = np.asarray(wav_f32, dtype=np.float32).reshape(-1)
    if x.size == 0:
        pcm = np.zeros(0, dtype=np.int16)
    else:
        x = np.clip(x, -1.0, 1.0)
        pcm = (x * 32767.0).astype(np.int16)
    raw = pcm.tobytes()
    buf = io.BytesIO()
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", 36 + len(raw)))
    buf.write(b"WAVE")
    buf.write(b"fmt ")
    buf.write(struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16))
    buf.write(b"data")
    buf.write(struct.pack("<I", len(raw)))
    buf.write(raw)
    return buf.getvalue()


def clone_state(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.clone()
    if isinstance(obj, dict):
        return {k: clone_state(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clone_state(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(clone_state(v) for v in obj)
    return obj


T2W_SILENCE_TOKEN = 4218
T2W_CHUNK_SIZE = 25
T2W_SILENCE_PREFIX = 3
T2W_FIRST_FLUSH_MIN = 10
T2W_SHORT_TURN_PAD_TO = 8


@dataclass
class Token2WavSession:
    ref_wav: Optional[str] = None
    flow_cache_base: Any = None
    hift_cache_base: Any = None
    stream_cache: Any = None
    hift_cache_dict: Any = None
    token_buf: list[int] = field(default_factory=lambda: [T2W_SILENCE_TOKEN] * T2W_SILENCE_PREFIX)
    turn_flushed: bool = False
    last_used: float = field(default_factory=time.monotonic)


class Token2WavEngine:
    def __init__(
        self,
        model_dir: str,
        ref_wav: Optional[str],
        float16: bool = True,
        n_timesteps: int = 10,
        max_sessions: int = 16,
    ):
        from stepaudio2 import Token2wav  # provided by minicpmo-utils / step-audio2

        self.model_dir = os.path.abspath(model_dir)
        self.float16 = float16
        self.n_timesteps = n_timesteps
        self.sample_rate = 24000
        self.max_sessions = max(1, max_sessions)
        self.lock = threading.Lock()
        self.default_ref_wav = os.path.abspath(ref_wav) if ref_wav and os.path.isfile(ref_wav) else None

        t0 = time.perf_counter()
        self.t2w = Token2wav(self.model_dir, float16=float16, n_timesteps=n_timesteps)
        self.default_flow_base = None
        self.default_hift_base = None
        self.pre_lookahead = int(getattr(getattr(self.t2w, "flow", None), "pre_lookahead_len", 3))
        self.sessions: dict[str, Token2WavSession] = {}
        self.load_secs = time.perf_counter() - t0
        self.total_calls = 0
        self.last_ms = 0.0

        if self.default_ref_wav and hasattr(self.t2w, "set_stream_cache"):
            fc, hc = self.t2w.set_stream_cache(self.default_ref_wav)
            self.default_flow_base = clone_state(fc)
            self.default_hift_base = clone_state(hc)
            self._get_session_locked("default")

    def _restore_session_locked(self, sess: Token2WavSession) -> None:
        if sess.flow_cache_base is not None:
            sess.stream_cache = clone_state(sess.flow_cache_base)
        if sess.hift_cache_base is not None:
            sess.hift_cache_dict = clone_state(sess.hift_cache_base)
        sess.token_buf = [T2W_SILENCE_TOKEN] * T2W_SILENCE_PREFIX
        sess.turn_flushed = False
        sess.last_used = time.monotonic()

    def _get_session_locked(self, session_id: str) -> Token2WavSession:
        sid = session_id or "default"
        sess = self.sessions.get(sid)
        if sess is not None:
            sess.last_used = time.monotonic()
            return sess
        if len(self.sessions) >= self.max_sessions:
            oldest = min(self.sessions.items(), key=lambda kv: kv[1].last_used)[0]
            del self.sessions[oldest]
        sess = Token2WavSession(
            ref_wav=self.default_ref_wav,
            flow_cache_base=clone_state(self.default_flow_base) if self.default_flow_base is not None else None,
            hift_cache_base=clone_state(self.default_hift_base) if self.default_hift_base is not None else None,
        )
        self._restore_session_locked(sess)
        self.sessions[sid] = sess
        return sess

    def set_voice_path(self, wav_path: str, session_id: str = "default") -> None:
        with self.lock:
            abs_p = os.path.abspath(wav_path)
            sess = self._get_session_locked(session_id)
            sess.ref_wav = abs_p
            if hasattr(self.t2w, "set_stream_cache"):
                fc, hc = self.t2w.set_stream_cache(abs_p)
                sess.flow_cache_base = clone_state(fc)
                sess.hift_cache_base = clone_state(hc)
                self._restore_session_locked(sess)
                if session_id == "default":
                    self.default_ref_wav = abs_p
                    self.default_flow_base = clone_state(fc)
                    self.default_hift_base = clone_state(hc)

    def reset_turn(self, session_id: str = "default") -> None:
        with self.lock:
            sess = self._get_session_locked(session_id)
            self._restore_session_locked(sess)

    def synthesize(
        self,
        codes: list[int],
        finalize: bool = True,
        reset: bool = False,
        session_id: str = "default",
    ) -> tuple[bytes, float]:
        # Filter valid Step-Audio2 speech codes [0..6560] (6561 is audio EOS)
        clean = [int(c) for c in codes if 0 <= int(c) < 6561]

        with self.lock:
            sess = self._get_session_locked(session_id)
            if reset:
                self._restore_session_locked(sess)

            if not clean and not (
                finalize and sess.token_buf and (sess.turn_flushed or len(sess.token_buf) > T2W_SILENCE_PREFIX)
            ):
                if finalize:
                    self._restore_session_locked(sess)
                return pcm_f32_to_wav_bytes(np.zeros(0, dtype=np.float32), self.sample_rate), 0.0

            t0 = time.perf_counter()

            # Official MiniCPM-o 5.5 streaming vocoder path (`t2w.stream(...)`) bound to this session!
            if hasattr(self.t2w, "stream") and sess.flow_cache_base is not None:
                self.t2w.stream_cache = sess.stream_cache
                self.t2w.hift_cache_dict = sess.hift_cache_dict
                sess.token_buf.extend(clean)
                pcm_parts: list[bytes] = []

                def call_stream(toks: list[int], last_chunk: bool = False) -> bytes:
                    out = self.t2w.stream(
                        toks, prompt_wav=sess.ref_wav, last_chunk=last_chunk, return_waveform=False
                    )
                    if isinstance(out, (bytes, bytearray)):
                        return bytes(out)
                    arr = (
                        out.detach().float().cpu().numpy()
                        if isinstance(out, torch.Tensor)
                        else np.asarray(out, dtype=np.float32)
                    )
                    return (np.clip(arr.reshape(-1), -1.0, 1.0) * 32767.0).astype("<i2").tobytes()

                if not sess.turn_flushed and not finalize and len(sess.token_buf) >= T2W_FIRST_FLUSH_MIN:
                    n_proc = min(T2W_CHUNK_SIZE + self.pre_lookahead, len(sess.token_buf))
                    if n_proc > self.pre_lookahead:
                        pcm_parts.append(call_stream(sess.token_buf[:n_proc], last_chunk=False))
                        step = min(T2W_CHUNK_SIZE, n_proc - self.pre_lookahead)
                        sess.token_buf = sess.token_buf[step:]
                        sess.turn_flushed = True

                while len(sess.token_buf) >= T2W_CHUNK_SIZE + self.pre_lookahead:
                    pcm_parts.append(
                        call_stream(sess.token_buf[: T2W_CHUNK_SIZE + self.pre_lookahead], last_chunk=False)
                    )
                    sess.token_buf = sess.token_buf[T2W_CHUNK_SIZE:]
                    sess.turn_flushed = True

                if finalize:
                    if not sess.turn_flushed and len(sess.token_buf) < T2W_SHORT_TURN_PAD_TO:
                        sess.token_buf.extend(
                            [T2W_SILENCE_TOKEN] * (T2W_SHORT_TURN_PAD_TO - len(sess.token_buf))
                        )
                    if sess.token_buf:
                        pcm_parts.append(call_stream(sess.token_buf, last_chunk=True))
                    self._restore_session_locked(sess)
                else:
                    sess.stream_cache = self.t2w.stream_cache
                    sess.hift_cache_dict = self.t2w.hift_cache_dict

                all_pcm = b"".join(pcm_parts)
                audio_np = (
                    np.frombuffer(all_pcm, dtype="<i2").astype(np.float32) / 32768.0
                    if all_pcm
                    else np.zeros(0, dtype=np.float32)
                )
                wav_bytes = pcm_f32_to_wav_bytes(audio_np, self.sample_rate)
                ms = (time.perf_counter() - t0) * 1000.0
                self.total_calls += 1
                self.last_ms = ms
                return wav_bytes, ms

            # Fallback one-shot Token2wav call
            if not clean:
                return pcm_f32_to_wav_bytes(np.zeros(0, dtype=np.float32), self.sample_rate), 0.0
            out = self.t2w(clean, sess.ref_wav) if sess.ref_wav else self.t2w(clean)
            if isinstance(out, (bytes, bytearray)):
                ms = (time.perf_counter() - t0) * 1000.0
                self.total_calls += 1
                self.last_ms = ms
                return bytes(out), ms
            audio_np = (
                out.detach().float().cpu().numpy()
                if isinstance(out, torch.Tensor)
                else np.asarray(out, dtype=np.float32)
            )
            wav_bytes = pcm_f32_to_wav_bytes(audio_np, self.sample_rate)
            ms = (time.perf_counter() - t0) * 1000.0
            self.total_calls += 1
            self.last_ms = ms
            return wav_bytes, ms


def make_handler(engine: Token2WavEngine):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Optional[dict[str, Any]]:
            n = int(self.headers.get("Content-Length", "0"))
            if n < 0 or n > MAX_BODY_BYTES:
                self._send_json(413, {"error": "request body too large"})
                return None
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8") or "{}")

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Session-Id")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "service": "sparkomni-token2wav",
                        "sample_rate": engine.sample_rate,
                        "float16": engine.float16,
                        "n_timesteps": engine.n_timesteps,
                        "ref_wav": os.path.basename(engine.default_ref_wav) if engine.default_ref_wav else None,
                        "active_sessions": len(engine.sessions),
                        "max_sessions": engine.max_sessions,
                        "load_secs": round(engine.load_secs, 3),
                        "total_calls": engine.total_calls,
                        "last_ms": round(engine.last_ms, 2),
                    },
                )
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            try:
                body = self._read_json()
                if body is None:
                    return
                sid = str(body.get("session_id") or self.headers.get("X-Session-Id") or "default").strip()[:128]
                if self.path == "/reset":
                    engine.reset_turn(session_id=sid)
                    self._send_json(200, {"ok": True, "session_id": sid})
                    return
                if self.path == "/set_voice":
                    if body.get("wav_path") and os.path.isfile(body["wav_path"]):
                        engine.set_voice_path(body["wav_path"], session_id=sid)
                    elif body.get("wav_b64"):
                        b64 = body["wav_b64"]
                        if "," in b64:
                            b64 = b64.split(",", 1)[1]
                        raw = base64.b64decode(b64)
                        fd, tmp_path = tempfile.mkstemp(prefix="sparkomni_voice_", suffix=".wav")
                        os.close(fd)
                        with open(tmp_path, "wb") as f:
                            f.write(raw)
                        engine.set_voice_path(tmp_path, session_id=sid)
                    else:
                        self._send_json(400, {"error": "missing wav_path or wav_b64"})
                        return
                    self._send_json(200, {"ok": True, "session_id": sid})
                    return
                if self.path == "/synthesize":
                    codes = body.get("codes") or body.get("audio_codes") or []
                    finalize = bool(body.get("finalize", True))
                    reset = bool(body.get("reset", False))
                    wav_bytes, ms = engine.synthesize(codes, finalize=finalize, reset=reset, session_id=sid)
                    self.send_response(200)
                    self.send_header("Content-Type", "audio/wav")
                    self.send_header("Content-Length", str(len(wav_bytes)))
                    self.send_header("X-Vocoder-Ms", f"{ms:.2f}")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(wav_bytes)
                    return
                self._send_json(404, {"error": "not found"})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="SparkOmni Token2Wav 24 kHz causal vocoder service")
    ap.add_argument("--model-dir", required=True, help="Path to token2wav_causal_vocoder directory")
    ap.add_argument("--ref-wav", default="", help="Optional default reference voice WAV (16k/24k)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8019)
    ap.add_argument("--fp32", action="store_true", help="Disable float16 inference")
    ap.add_argument("--steps", type=int, default=10, help="CFM ODE steps (default 10)")
    ap.add_argument("--max-sessions", type=int, default=16, help="Max concurrent voice sessions (default 16)")
    args = ap.parse_args()

    engine = Token2WavEngine(
        args.model_dir,
        args.ref_wav or None,
        float16=not args.fp32,
        n_timesteps=args.steps,
        max_sessions=args.max_sessions,
    )
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(
        f"[sparkomni-token2wav] listening on http://{args.host}:{args.port} "
        f"(24 kHz, fp16={not args.fp32}, steps={args.steps}, max_sessions={args.max_sessions}, "
        f"load={engine.load_secs:.2f}s)",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
