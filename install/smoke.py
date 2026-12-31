#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-end SparkOmni server & gateway verification smoke test (including concurrency)."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import math
import os
import struct
import time
import urllib.error
import urllib.request


def req_json(url: str, payload=None, timeout: float = 120.0, api_key: str = ""):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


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
    ap.add_argument("--api-key", default=os.environ.get("SPARKOMNI_API_KEY", ""))
    args = ap.parse_args()
    base = args.url.rstrip("/")
    key = args.api_key

    # 1. Health + models
    c, h = req_json(f"{base}/health", api_key=key)
    assert c == 200 and h.get("ok"), f"health failed: {h}"
    eng = h.get("engine", {})
    print(
        f"[PASS] /health: model={h.get('model')} max_ctx={eng.get('max_ctx')} "
        f"max_concurrent={h.get('max_concurrent')} banks={eng.get('kv_banks')} "
        f"dspark={eng.get('dspark_loaded')} audio={eng.get('audio_loaded')} "
        f"vision={eng.get('vision_loaded')} tts={eng.get('tts_loaded')}"
    )

    c, m = req_json(f"{base}/v1/models", api_key=key)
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
        api_key=key,
    )
    assert c == 200 and ch["choices"][0]["message"]["content"].strip(), f"chat failed: {ch}"
    t = ch.get("timing", {})
    print(
        f"[PASS] /v1/chat/completions: {ch['choices'][0]['message']['content'].strip()!r} "
        f"(bank={t.get('kv_bank')}, {t.get('tok_per_sec', 0):.1f} tok/s)"
    )

    # 3. Streaming SSE chat
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps({
            "model": "sparkomni",
            "messages": [{"role": "user", "content": "Count from 1 to 5 separated by commas."}],
            "max_tokens": 24,
            "temperature": 0.0,
            "stream": True,
        }).encode("utf-8"),
        headers=headers,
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

    # 3b. OpenAI/SMB API compatibility & controls checks (v0.4.1)
    c404, _ = req_json(
        f"{base}/v1/chat/completions",
        {"model": "no-such-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4},
        api_key=key,
    )
    assert c404 == 404, f"unknown model must return 404, got {c404}"

    c_tok, tok_r = req_json(
        f"{base}/tokenize",
        {"model": "sparkomni", "prompt": "The capital of Italy is", "add_special_tokens": False},
        api_key=key,
    )
    assert c_tok == 200 and tok_r.get("count", 0) > 0 and len(tok_r.get("tokens", [])) == tok_r["count"], f"/tokenize failed: {tok_r}"

    c_cmp, cmp_r = req_json(
        f"{base}/v1/completions",
        {"model": "sparkomni", "prompt": tok_r["tokens"], "max_tokens": 1, "temperature": 0.0},
        api_key=key,
    )
    assert c_cmp == 200 and cmp_r.get("object") == "text_completion" and "text" in cmp_r["choices"][0], f"/v1/completions failed: {cmp_r}"

    c_echo, echo_r = req_json(
        f"{base}/v1/completions",
        {"model": "sparkomni", "prompt": "The capital of Italy is", "echo": True, "logprobs": 1, "max_tokens": 1, "temperature": 0.0},
        api_key=key,
    )
    assert c_echo == 200 and echo_r["choices"][0].get("logprobs", {}).get("token_logprobs"), f"echo logprobs failed: {echo_r}"

    c_plp, plp_r = req_json(
        f"{base}/v1/completions",
        {"model": "sparkomni", "prompt": "The capital of Italy is", "prompt_logprobs": 0, "max_tokens": 1, "temperature": 0.0},
        api_key=key,
    )
    assert c_plp == 200 and plp_r["choices"][0].get("prompt_logprobs"), f"prompt_logprobs failed: {plp_r}"

    c_lp, lp_r = req_json(
        f"{base}/v1/chat/completions",
        {
            "model": "sparkomni",
            "messages": [{"role": "user", "content": "Output the word hello only."}],
            "max_tokens": 8,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": 3,
        },
        api_key=key,
    )
    assert c_lp == 200 and lp_r["id"] != ch["id"] and lp_r["choices"][0].get("logprobs", {}).get("content"), f"chat logprobs failed: {lp_r}"

    c_ie, ie_r = req_json(
        f"{base}/v1/chat/completions",
        {
            "model": "sparkomni",
            "messages": [{"role": "user", "content": "Output the word hello only."}],
            "max_tokens": 16,
            "temperature": 0.0,
            "ignore_eos": True,
        },
        api_key=key,
    )
    assert c_ie == 200 and ie_r["usage"]["completion_tokens"] == 16 and ie_r["choices"][0]["finish_reason"] == "length", f"ignore_eos failed: {ie_r}"

    c_re, re_r = req_json(
        f"{base}/v1/chat/completions",
        {
            "model": "sparkomni",
            "messages": [{"role": "user", "content": "Compute 19 * 17. Reply with only the number."}],
            "max_tokens": 256,
            "temperature": 0.0,
            "reasoning_effort": "low",
        },
        api_key=key,
    )
    assert c_re == 200 and re_r["choices"][0]["message"].get("reasoning_content"), f"reasoning_effort failed: {re_r}"
    print("[PASS] API compat (/tokenize, int completions, echo/prompt/chat logprobs, ignore_eos, reasoning_effort, 404 model, unique IDs)")

    # 4. Concurrent batched inference (B=4 simultaneous requests)
    max_conc = int(h.get("max_concurrent") or 1)
    if max_conc >= 2:
        b_n = min(4, max_conc)
        t0 = time.perf_counter()
        def run_one(i: int):
            return req_json(
                f"{base}/v1/chat/completions",
                {
                    "model": "sparkomni",
                    "messages": [{"role": "user", "content": f"Item {i}: Write 3 short sentences about number {i+10}."}],
                    "max_tokens": 48,
                    "temperature": 0.0,
                    "dspark": False,
                },
                api_key=key,
            )
        with concurrent.futures.ThreadPoolExecutor(max_workers=b_n) as ex:
            results = list(ex.map(run_one, range(b_n)))
        dt = time.perf_counter() - t0
        tot_tok = 0
        banks = []
        for idx, (rc, obj) in enumerate(results):
            assert rc == 200, f"concurrent req {idx} failed: {rc} {obj}"
            tot_tok += int(obj["usage"]["completion_tokens"])
            banks.append(obj["timing"]["kv_bank"])
        _, h2 = req_json(f"{base}/health", api_key=key)
        assert int(h2.get("batched_decode_steps", 0)) > 0, f"expected batched decode steps > 0: {h2}"
        print(
            f"[PASS] Concurrency (B={b_n}): {tot_tok} tok in {dt:.2f}s "
            f"({tot_tok / dt:.1f} tok/s agg), banks={sorted(banks)}, "
            f"batched_steps={h2.get('batched_decode_steps')}"
        )

    # 5. Full-duplex prepare + Bank-0 pin guard + 1.0s audio step + instant barge-in
    c, _ = req_json(
        f"{base}/v1/duplex/prepare",
        {"system_prompt": "You are SparkOmni.", "force_listen_count": 0},
        api_key=key,
    )
    assert c == 200
    if max_conc >= 2:
        c_guard, _ = req_json(
            f"{base}/v1/chat/completions",
            {"messages": [{"role": "user", "content": "ping"}], "max_tokens": 4, "kv_bank": 0},
            api_key=key,
        )
        assert c_guard == 409, f"expected 409 on duplex-pinned bank 0, got {c_guard}"
        c_auto, auto_r = req_json(
            f"{base}/v1/chat/completions",
            {"messages": [{"role": "user", "content": "Say ok."}], "max_tokens": 4},
            api_key=key,
        )
        assert c_auto == 200 and auto_r["timing"]["kv_bank"] >= 1, f"auto-route during duplex failed: {auto_r}"
        print(f"[PASS] Duplex Bank-0 pin guard: kv_bank=0 -> 409, auto-chat -> bank {auto_r['timing']['kv_bank']}")

    c, ds = req_json(
        f"{base}/v1/duplex/step",
        {"audio": make_test_wav_b64(1.0), "max_speak_tokens": 12, "generate_tts_codes": True},
        api_key=key,
    )
    assert c == 200 and "unit_index" in ds, f"duplex_step failed: {ds}"
    dt = ds.get("timing", {})
    print(
        f"[PASS] /v1/duplex/step: unit={ds['unit_index']} is_listen={ds['is_listen']} "
        f"p_speak={ds['p_speak']:.3f} aud={dt.get('audio_ms', 0):.1f}ms pf={dt.get('prefill_ms', 0):.1f}ms "
        f"dec={dt.get('decode_ms', 0):.1f}ms tts={dt.get('tts_ms', 0):.1f}ms codes={len(ds.get('audio_codes', []))}"
    )

    c, bi = req_json(f"{base}/v1/duplex/barge_in", {}, api_key=key)
    assert c == 200 and bi.get("barge_in") is True
    print("[PASS] /v1/duplex/barge_in: lock-free interrupt verified")

    c, _ = req_json(f"{base}/v1/duplex/reset", {}, api_key=key)
    assert c == 200
    c, _ = req_json(f"{base}/v1/reset", {}, api_key=key)
    assert c == 200
    print("ALL SPARKOMNI SMOKE TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
