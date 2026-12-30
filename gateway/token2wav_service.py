#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SparkOmni Token2Wav causal vocoder HTTP microservice.

Converts MiniCPM-o 5.5's 25 Hz Step-Audio2 acoustic codec tokens (0..6560)
into streaming 24 kHz 16-bit PCM WAV using the official CosyVoice2
CausalMaskedDiffWithXvec + CausalHiFTGenerator weights from
`minicpmo-5.5-nvfp4.sparkle/token2wav/`.

Endpoints:
  GET  /health        -> status, device, prompt voice, latency stats
  POST /set_voice     -> {"wav_path": "..."} or {"wav_b64": "..."}
  POST /reset         -> reset streaming turn cache back to base voice prompt
  POST /synthesize    -> {"codes": [int...], "finalize": bool, "reset": bool}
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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

import numpy as np
import torch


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


class Token2WavEngine:
    def __init__(self, model_dir: str, ref_wav: Optional[str], float16: bool = True, n_timesteps: int = 10):
        from stepaudio2 import Token2wav  # provided by minicpmo-utils / step-audio2

        self.model_dir = os.path.abspath(model_dir)
        self.float16 = float16
        self.n_timesteps = n_timesteps
        self.sample_rate = 24000
        self.lock = threading.Lock()
        self.ref_wav = ref_wav

        t0 = time.perf_counter()
        self.t2w = Token2wav(self.model_dir, float16=float16, n_timesteps=n_timesteps)
        self.flow_cache_base = None
        self.hift_cache_base = None
        self.pre_lookahead = int(getattr(getattr(self.t2w, "flow", None), "pre_lookahead_len", 3))
        self.token_buf: list[int] = []
        self.turn_flushed = False
        self.load_secs = time.perf_counter() - t0
        self.total_calls = 0
        self.last_ms = 0.0

        if ref_wav and os.path.isfile(ref_wav):
            self.set_voice_path(ref_wav)

    def _restore_turn_locked(self) -> None:
        if self.flow_cache_base is not None:
            self.t2w.stream_cache = clone_state(self.flow_cache_base)
        if self.hift_cache_base is not None:
            self.t2w.hift_cache_dict = clone_state(self.hift_cache_base)
        self.token_buf = [T2W_SILENCE_TOKEN] * T2W_SILENCE_PREFIX
        self.turn_flushed = False

    def set_voice_path(self, wav_path: str) -> None:
        with self.lock:
            self.ref_wav = os.path.abspath(wav_path)
            if hasattr(self.t2w, "set_stream_cache"):
                fc, hc = self.t2w.set_stream_cache(self.ref_wav)
                self.flow_cache_base = clone_state(fc)
                self.hift_cache_base = clone_state(hc)
                self._restore_turn_locked()

    def reset_turn(self) -> None:
        with self.lock:
            self._restore_turn_locked()

    def synthesize(self, codes: list[int], finalize: bool = True, reset: bool = False) -> tuple[bytes, float]:
        # Filter valid Step-Audio2 speech codes [0..6560] (6561 is audio EOS)
        clean = [int(c) for c in codes if 0 <= int(c) < 6561]

        with self.lock:
            if reset:
                self._restore_turn_locked()

            if not clean and not (finalize and self.token_buf and (self.turn_flushed or len(self.token_buf) > T2W_SILENCE_PREFIX)):
                if finalize:
                    self._restore_turn_locked()
                return pcm_f32_to_wav_bytes(np.zeros(0, dtype=np.float32), self.sample_rate), 0.0

            t0 = time.perf_counter()

            # Official MiniCPM-o 5.5 streaming vocoder path (`t2w.stream(...)`) matching `utils.py:1914`!
            if hasattr(self.t2w, "stream") and self.flow_cache_base is not None:
                self.token_buf.extend(clean)
                pcm_parts: list[bytes] = []

                def call_stream(toks: list[int], last_chunk: bool = False) -> bytes:
                    out = self.t2w.stream(toks, prompt_wav=self.ref_wav, last_chunk=last_chunk, return_waveform=False)
                    if isinstance(out, (bytes, bytearray)):
                        return bytes(out)
                    arr = out.detach().float().cpu().numpy() if isinstance(out, torch.Tensor) else np.asarray(out, dtype=np.float32)
                    return (np.clip(arr.reshape(-1), -1.0, 1.0) * 32767.0).astype("<i2").tobytes()

                # First-flush low-latency policy on start of turn
                if not self.turn_flushed and not finalize and len(self.token_buf) >= T2W_FIRST_FLUSH_MIN:
                    n_proc = min(T2W_CHUNK_SIZE + self.pre_lookahead, len(self.token_buf))
                    if n_proc > self.pre_lookahead:
                        pcm_parts.append(call_stream(self.token_buf[:n_proc], last_chunk=False))
                        step = min(T2W_CHUNK_SIZE, n_proc - self.pre_lookahead)
                        self.token_buf = self.token_buf[step:]
                        self.turn_flushed = True

                while len(self.token_buf) >= T2W_CHUNK_SIZE + self.pre_lookahead:
                    pcm_parts.append(call_stream(self.token_buf[: T2W_CHUNK_SIZE + self.pre_lookahead], last_chunk=False))
                    self.token_buf = self.token_buf[T2W_CHUNK_SIZE:]
                    self.turn_flushed = True

                if finalize:
                    if not self.turn_flushed and len(self.token_buf) < T2W_SHORT_TURN_PAD_TO:
                        self.token_buf.extend([T2W_SILENCE_TOKEN] * (T2W_SHORT_TURN_PAD_TO - len(self.token_buf)))
                    if self.token_buf:
                        pcm_parts.append(call_stream(self.token_buf, last_chunk=True))
                    self._restore_turn_locked()

                all_pcm = b"".join(pcm_parts)
                audio_np = np.frombuffer(all_pcm, dtype="<i2").astype(np.float32) / 32768.0 if all_pcm else np.zeros(0, dtype=np.float32)
                wav_bytes = pcm_f32_to_wav_bytes(audio_np, self.sample_rate)
                ms = (time.perf_counter() - t0) * 1000.0
                self.total_calls += 1
                self.last_ms = ms
                return wav_bytes, ms

            # Fallback one-shot Token2wav call
            if not clean:
                return pcm_f32_to_wav_bytes(np.zeros(0, dtype=np.float32), self.sample_rate), 0.0
            out = self.t2w(clean, self.ref_wav) if self.ref_wav else self.t2w(clean)
            if isinstance(out, (bytes, bytearray)):
                ms = (time.perf_counter() - t0) * 1000.0
                self.total_calls += 1
                self.last_ms = ms
                return bytes(out), ms
            audio_np = out.detach().float().cpu().numpy() if isinstance(out, torch.Tensor) else np.asarray(out, dtype=np.float32)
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

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8") or "{}")

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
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
                        "ref_wav": os.path.basename(engine.ref_wav) if engine.ref_wav else None,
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
                if self.path == "/reset":
                    engine.reset_turn()
                    self._send_json(200, {"ok": True})
                    return
                if self.path == "/set_voice":
                    if body.get("wav_path") and os.path.isfile(body["wav_path"]):
                        engine.set_voice_path(body["wav_path"])
                    elif body.get("wav_b64"):
                        b64 = body["wav_b64"]
                        if "," in b64:
                            b64 = b64.split(",", 1)[1]
                        raw = base64.b64decode(b64)
                        fd, tmp_path = tempfile.mkstemp(prefix="sparkomni_voice_", suffix=".wav")
                        os.close(fd)
                        with open(tmp_path, "wb") as f:
                            f.write(raw)
                        engine.set_voice_path(tmp_path)
                    else:
                        self._send_json(400, {"error": "missing wav_path or wav_b64"})
                        return
                    self._send_json(200, {"ok": True, "ref_wav": os.path.basename(engine.ref_wav or "")})
                    return
                if self.path == "/synthesize":
                    codes = body.get("codes") or body.get("audio_codes") or []
                    finalize = bool(body.get("finalize", True))
                    reset = bool(body.get("reset", False))
                    wav_bytes, ms = engine.synthesize(codes, finalize=finalize, reset=reset)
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
    args = ap.parse_args()

    engine = Token2WavEngine(args.model_dir, args.ref_wav or None, float16=not args.fp32, n_timesteps=args.steps)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(
        f"[sparkomni-token2wav] listening on http://{args.host}:{args.port} "
        f"(loaded in {engine.load_secs:.2f}s, fp16={not args.fp32}, steps={args.steps})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
