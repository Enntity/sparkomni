#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SparkOmni CLI Client — streaming chat, HD vision, audio, 256K doc ingest, and full-duplex video."""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any, Optional


def encode_file_data_uri(path: str) -> str:
    ctype, _ = mimetypes.guess_type(path)
    if not ctype:
        ctype = "audio/wav" if path.lower().endswith(".wav") else "image/jpeg"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{ctype};base64,{b64}"


def make_headers(api_key: str) -> dict[str, str]:
    h = {"Content-Type": "application/json"}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h


def stream_chat(
    url: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    thinking: bool,
    dspark: bool,
    api_key: str = "",
) -> dict[str, Any]:
    payload = {
        "model": "sparkomni",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "enable_thinking": thinking,
        "dspark": dspark,
        "stream": True,
    }
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=make_headers(api_key),
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_ms = None
    full_text = []
    usage: dict[str, Any] = {}
    timing: dict[str, Any] = {}

    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            ev = json.loads(body)
            if "error" in ev:
                raise RuntimeError(ev["error"].get("message", str(ev["error"])))
            if "usage" in ev:
                usage = ev["usage"]
            if "timing" in ev:
                timing = ev["timing"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                rc = delta.get("reasoning_content")
                if rc:
                    sys.stdout.write(f"\033[90m{rc}\033[0m")
                    sys.stdout.flush()
                txt = delta.get("content")
                if txt:
                    if first_tok_ms is None:
                        first_tok_ms = (time.perf_counter() - t0) * 1000.0
                    full_text.append(txt)
                    sys.stdout.write(txt)
                    sys.stdout.flush()
    sys.stdout.write("\n")
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "text": "".join(full_text),
        "ttft_ms": first_tok_ms or wall_ms,
        "wall_ms": wall_ms,
        "usage": usage,
        "timing": timing,
    }


def post_json(url: str, payload: dict[str, Any], timeout: float = 300.0, api_key: str = "") -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=make_headers(api_key),
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} from {url}: {body}") from e


def write_pcm_wav(path: str, pcm_bytes: bytes, sr: int = 24000) -> None:
    with open(path, "wb") as f:
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + len(pcm_bytes)))
        f.write(b"WAVEfmt ")
        f.write(struct.pack("<IHHIIHH", 16, 1, 1, sr, sr * 2, 2, 16))
        f.write(b"data")
        f.write(struct.pack("<I", len(pcm_bytes)))
        f.write(pcm_bytes)


def run_duplex_video(
    url: str,
    video_path: str,
    max_secs: int,
    system_prompt: str,
    out_json: Optional[str],
    save_wav: Optional[str] = None,
    api_key: str = "",
) -> None:
    """Slice an MP4/MOV into 1.0 s (16 kHz mono WAV + 672px frame) TDM units and stream through /v1/duplex/step."""
    with tempfile.TemporaryDirectory(prefix="sparkomni_duplex_") as tmp:
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-i", video_path,
                "-t", str(max_secs), "-vf", "fps=1,scale=672:672:force_original_aspect_ratio=decrease",
                os.path.join(tmp, "frame_%03d.png"),
            ],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-i", video_path,
                "-t", str(max_secs), "-ac", "1", "-ar", "16000", "-f", "segment",
                "-segment_time", "1", "-c:a", "pcm_s16le",
                os.path.join(tmp, "aud_%03d.wav"),
            ],
            check=True,
        )

        post_json(
            f"{url}/v1/duplex/prepare",
            {"system_prompt": system_prompt, "force_listen_count": 1},
            api_key=api_key,
        )
        results = []
        pcm_chunks: list[bytes] = []
        for idx in range(max_secs):
            f_path = os.path.join(tmp, f"frame_{idx + 1:03d}.png")
            a_path = os.path.join(tmp, f"aud_{idx:03d}.wav")
            if not os.path.exists(f_path) and not os.path.exists(a_path):
                break
            req_body: dict[str, Any] = {"max_speak_tokens": 24, "generate_tts_codes": True}
            if os.path.exists(f_path):
                req_body["image"] = encode_file_data_uri(f_path)
            if os.path.exists(a_path):
                req_body["audio"] = encode_file_data_uri(a_path)
            res = post_json(f"{url}/v1/duplex/step", req_body, api_key=api_key)
            if save_wav and res.get("audio_wav_b64"):
                wav_raw = base64.b64decode(res["audio_wav_b64"])
                if len(wav_raw) > 44:
                    pcm_chunks.append(wav_raw[44:])
            t = res.get("timing", {})
            mode = "LISTEN" if res.get("is_listen") else "SPEAK "
            print(
                f"[t={idx:02d}s] {mode} p_speak={res.get('p_speak', 0):.2f} | "
                f"vis={t.get('vision_ms', 0):.1f}ms aud={t.get('audio_ms', 0):.1f}ms "
                f"pf={t.get('prefill_ms', 0):.1f}ms dec={t.get('decode_ms', 0):.1f}ms "
                f"tts={t.get('tts_ms', 0):.1f}ms codes={len(res.get('audio_codes', []))} | "
                f"{res.get('text', '')!r}"
            )
            results.append(res)
        post_json(f"{url}/v1/duplex/reset", {}, api_key=api_key)
        if save_wav and pcm_chunks:
            write_pcm_wav(save_wav, b"".join(pcm_chunks), sr=24000)
            print(f"[saved 24 kHz WAV -> {save_wav}]")
        if out_json:
            with open(out_json, "w") as f:
                json.dump(results, f, indent=2)


def main() -> int:
    ap = argparse.ArgumentParser(description="SparkOmni CLI Client")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="SparkOmni server or gateway URL")
    ap.add_argument("--api-key", default=os.environ.get("SPARKOMNI_API_KEY", ""), help="Optional Bearer API key")
    ap.add_argument("--prompt", default="", help="Single-shot prompt")
    ap.add_argument("--image", default="", help="Attach an image file")
    ap.add_argument("--audio", default="", help="Attach an audio file (WAV)")
    ap.add_argument("--doc", default="", help="Attach a large text/code document (up to 256K tokens)")
    ap.add_argument("--duplex-video", default="", help="Run a video file through 1 Hz full-duplex TDM")
    ap.add_argument("--duplex-secs", type=int, default=10)
    ap.add_argument("--save-wav", default="", help="Save synthesized 24 kHz duplex voice WAV to path")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--no-dspark", action="store_true")
    ap.add_argument("positional_prompt", nargs="*", help="Optional single-shot prompt")
    args = ap.parse_args()
    url = args.url.rstrip("/")
    prompt = args.prompt or " ".join(args.positional_prompt).strip()

    if args.duplex_video:
        run_duplex_video(
            url,
            args.duplex_video,
            args.duplex_secs,
            "You are SparkOmni, a helpful, concise full-duplex omni assistant who sees and hears live.",
            args.out_json or None,
            save_wav=args.save_wav or None,
            api_key=args.api_key,
        )
        return 0

    if prompt or args.image or args.audio or args.doc:
        parts: list[dict[str, Any]] = []
        if args.image:
            parts.append({"type": "image_url", "image_url": {"url": encode_file_data_uri(args.image)}})
        if args.audio:
            parts.append({"type": "input_audio", "input_audio": {"data": encode_file_data_uri(args.audio)}})
        txt = prompt or "Describe what you see and hear."
        if args.doc:
            with open(args.doc, "r", errors="replace") as f:
                txt = f"Document:\n{f.read()}\n\nQuestion: {txt}"
        parts.append({"type": "text", "text": txt})
        res = stream_chat(
            url,
            [{"role": "user", "content": parts}],
            args.max_tokens,
            args.thinking,
            not args.no_dspark,
            api_key=args.api_key,
        )
        t = res["timing"]
        u = res["usage"]
        print(
            f"\n[stats] prompt={u.get('prompt_tokens', 0)} (cached={u.get('prompt_tokens_details', {}).get('cached_tokens', 0)}) "
            f"out={u.get('completion_tokens', 0)} | prefill={t.get('prefill_ms', 0):.1f}ms "
            f"decode={t.get('tok_per_sec', 0):.1f} tok/s ttft={res['ttft_ms']:.1f}ms"
        )
        return 0

    # Interactive streaming chat REPL
    print(f"SparkOmni interactive CLI connected to {url} (type /reset, /quit)")
    messages: list[dict[str, Any]] = []
    while True:
        try:
            line = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line in ("/quit", "/exit"):
            break
        if line == "/reset":
            post_json(f"{url}/v1/reset", {}, api_key=args.api_key)
            messages.clear()
            print("[cache reset]")
            continue
        messages.append({"role": "user", "content": line})
        sys.stdout.write("sparkomni> ")
        sys.stdout.flush()
        res = stream_chat(
            url,
            messages,
            args.max_tokens,
            args.thinking,
            not args.no_dspark,
            api_key=args.api_key,
        )
        messages.append({"role": "assistant", "content": res["text"]})
        t = res["timing"]
        print(f"  [{t.get('prefill_ms', 0):.1f}ms prefill | {t.get('tok_per_sec', 0):.1f} tok/s]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
