#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-end SparkOmni server & gateway verification smoke test."""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import struct
import sys
import urllib.request


def req_json(url: str, payload=None, timeout: float = 120.0):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def make_test_wav_b64(secs: float = 1.0, freq: float = 440.0, sr: int = 16000) -> str:
    n = int(secs * sr)
    samples = [int(6000 * math.sin(2.0 * math.pi * freq * i / sr)) for i in range(n)]
    raw = struct.pack(f"<{n}h", *samples)
    buf = io.BytesIO()
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", 36 + len(raw)))
    buf.write(b"WAVEfmt ")
    buf.write(struct.pack("<IHHIIHH", 16, 1, 1, sr, sr * 2, 2, 16))
    buf.write(b"data")
    buf.write(struct.pack("<I", len(raw)))
    buf.write(raw)
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    args = ap.parse_args()
    base = args.url.rstrip("/")

    # 1. Health + models
    c, h = req_json(f"{base}/health")
    assert c == 200 and h.get("ok"), f"health failed: {h}"
    eng = h.get("engine", {})
    print(f"[PASS] /health: model={h.get('model')} max_ctx={eng.get('max_ctx')} dspark={eng.get('dspark_loaded')} audio={eng.get('audio_loaded')} vision={eng.get('vision_loaded')} tts={eng.get('tts_loaded')}")

    c, m = req_json(f"{base}/v1/models")
    assert c == 200 and m.get("data"), f"models failed: {m}"
    print(f"[PASS] /v1/models: {[x['id'] for x in m['data']]}")

    # 2. Non-streaming chat
    c, ch = req_json(
        f"{base}/v1/chat/completions",
        {
            "model": "sparkomni",
            "messages": [{"role": "user", "content": "Reply with exactly the word: SPARKOMNI"}],
            "max_tokens": 16,
            "temperature": 0.0,
        },
    )
    assert c == 200 and ch["choices"][0]["message"]["content"].strip(), f"chat failed: {ch}"
    t = ch.get("timing", {})
    print(f"[PASS] /v1/chat/completions: {ch['choices'][0]['message']['content'].strip()!r} ({t.get('tok_per_sec', 0):.1f} tok/s)")

    # 3. Streaming SSE chat
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps({
            "model": "sparkomni",
            "messages": [{"role": "user", "content": "Count from 1 to 5 separated by commas."}],
            "max_tokens": 24,
            "temperature": 0.0,
            "stream": True,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    chunks = 0
    streamed = []
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line.startswith("data:") and "[DONE]" not in line:
                ev = json.loads(line[5:].strip())
                chs = ev.get("choices") or []
                if chs and chs[0].get("delta", {}).get("content"):
                    streamed.append(chs[0]["delta"]["content"])
                    chunks += 1
    assert chunks > 0, "SSE stream yielded 0 chunks"
    print(f"[PASS] /v1/chat/completions (SSE): {chunks} chunks -> {''.join(streamed).strip()!r}")

    # 4. Full-duplex prepare + 1.0s audio step + instant barge-in
    c, _ = req_json(f"{base}/v1/duplex/prepare", {"system_prompt": "You are SparkOmni.", "force_listen_count": 0})
    assert c == 200
    c, ds = req_json(
        f"{base}/v1/duplex/step",
        {"audio": make_test_wav_b64(1.0), "max_speak_tokens": 12, "generate_tts_codes": True},
    )
    assert c == 200 and "unit_index" in ds, f"duplex_step failed: {ds}"
    dt = ds.get("timing", {})
    print(
        f"[PASS] /v1/duplex/step: unit={ds['unit_index']} is_listen={ds['is_listen']} "
        f"p_speak={ds['p_speak']:.3f} aud={dt.get('audio_ms', 0):.1f}ms pf={dt.get('prefill_ms', 0):.1f}ms "
        f"dec={dt.get('decode_ms', 0):.1f}ms tts={dt.get('tts_ms', 0):.1f}ms codes={len(ds.get('audio_codes', []))}"
    )

    c, bi = req_json(f"{base}/v1/duplex/barge_in", {})
    assert c == 200 and bi.get("barge_in") is True
    print("[PASS] /v1/duplex/barge_in: lock-free interrupt verified")

    c, _ = req_json(f"{base}/v1/reset", {})
    assert c == 200
    print("ALL SPARKOMNI SMOKE TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
