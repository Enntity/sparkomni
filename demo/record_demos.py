#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Record LIVE 1080p SparkOmni demos against a running GB10 Glitter + Token2Wav stack
and assemble the release WOW video + README GIFs.

Usage:
    /Users/jmac/miniconda3/bin/python demo/record_demos.py --base http://127.0.0.1:18080

Requires:
  - Live SparkOmni gateway (`omni_gateway.py` -> `glitter serve-sparkomni` + `token2wav`)
  - Local sample media in `demo/out/assets/` (omni_duplex1.mp4, highway.png, user_audio.wav)
  - Python Playwright + Google Chrome (or Chromium) + ffmpeg + numpy
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import pathlib
import shutil
import subprocess
import tempfile
import urllib.request
import wave
from typing import Any

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out"
MEDIA = OUT / "assets"
DOCS_ASSETS = ROOT / "docs" / "assets"
FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
FFPROBE = FFMPEG.replace("ffmpeg", "ffprobe")
FPS = 30
SR = 48000
ENCODE = [
    "-c:v", "libx264", "-profile:v", "high", "-preset", "medium", "-crf", "18",
    "-pix_fmt", "yuv420p", "-color_range", "tv", "-colorspace", "bt709",
    "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart",
]

OVERLAY_JS = r"""
(() => {
  if (window.__ov) return;
  const st = document.createElement("style");
  st.textContent = `
    #ov-banner {
      position: fixed; left: 50%; bottom: 102px; transform: translateX(-50%) translateY(14px);
      z-index: 90; max-width: 1180px; padding: 13px 24px; border-radius: 18px;
      background: rgba(8, 12, 22, 0.86); border: 1px solid rgba(34, 211, 238, 0.36);
      backdrop-filter: blur(22px); box-shadow: 0 18px 48px rgba(0, 0, 0, 0.55);
      display: flex; align-items: baseline; gap: 15px; opacity: 0;
      transition: opacity .28s ease, transform .28s ease; pointer-events: none;
    }
    #ov-banner.on { opacity: 1; transform: translateX(-50%) translateY(0); }
    #ov-banner.top { bottom: auto; top: 148px; }
    #ov-banner .k {
      font: 700 13px ui-monospace, "SF Mono", Menlo, monospace; letter-spacing: .1em;
      text-transform: uppercase; color: #22d3ee; white-space: nowrap;
      padding: 4px 10px; border-radius: 99px; background: rgba(34,211,238,.14);
      border: 1px solid rgba(34,211,238,.32);
    }
    #ov-banner .t { font: 500 18.5px/1.32 "Inter", -apple-system, sans-serif; color: #f4f7fc; }
    #ov-live {
      position: fixed; top: 18px; left: 320px; z-index: 90;
      display: inline-flex; align-items: center; gap: 9px;
      padding: 7px 14px; border-radius: 99px;
      background: rgba(8, 12, 22, 0.78); border: 1px solid rgba(52, 211, 153, 0.38);
      font: 600 12px ui-monospace, "SF Mono", Menlo, monospace; color: #d1fae5;
      letter-spacing: .06em; pointer-events: none;
    }
    #ov-live i {
      width: 8px; height: 8px; border-radius: 50%; background: #34d399;
      box-shadow: 0 0 10px #34d399;
    }
    .chat-scroll { padding-bottom: 120px !important; }
  `;
  document.head.appendChild(st);
  const el = document.createElement("div");
  el.id = "ov-banner";
  el.innerHTML = '<span class="k"></span><span class="t"></span>';
  document.body.appendChild(el);
  const live = document.createElement("div");
  live.id = "ov-live";
  live.innerHTML = '<i></i><span>LIVE · ONE DGX SPARK (GB10) · 1× REAL TIME</span>';
  document.body.appendChild(live);
  window.__ov = {
    caption(kicker, text, top = false) {
      el.classList.toggle("top", !!top);
      el.querySelector(".k").textContent = kicker;
      el.querySelector(".t").textContent = text;
      el.classList.add("on");
    },
    hide() { el.classList.remove("on"); },
  };
})();
"""


def probe_duration(path: pathlib.Path) -> float:
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


def http_post(url: str, payload: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def data_uri(path: pathlib.Path, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def encode_screencast(frames: list[float], frames_dir: pathlib.Path, out_mp4: pathlib.Path,
                      skip_s: float = 0.25, fade: bool = True) -> tuple[float, float]:
    """Re-time CDP screencast timestamps to constant 30 fps H.264 BT.709.
    Returns (duration_s, t0_epoch_s) so live audio events align to frame 0!"""
    t0 = frames[0] + skip_s
    end = frames[-1]
    n_out = max(1, int((end - t0) * FPS))
    concat = frames_dir / "list.ffconcat"
    k = 0
    with open(concat, "w") as f:
        f.write("ffconcat version 1.0\n")
        last = 0
        for i in range(n_out):
            t = t0 + i / FPS
            while k + 1 < len(frames) and frames[k + 1] <= t:
                k += 1
            f.write(f"file {k:06d}.jpg\nduration {1 / FPS:.6f}\n")
            last = k
        f.write(f"file {last:06d}.jpg\n")
    dur = n_out / FPS
    vf = ["scale=1920:1080:in_range=pc:out_range=tv", "format=yuv420p"]
    if fade:
        vf = [f"fade=t=in:st=0:d=0.30", f"fade=t=out:st={max(0, dur - 0.35):.3f}:d=0.35"] + vf
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat),
         "-vf", ",".join(vf), "-r", str(FPS), *ENCODE, str(out_mp4)],
        check=True,
    )
    return dur, t0


def slice_duplex_video(video_path: pathlib.Path, tmp: pathlib.Path, max_secs: int = 8) -> list[tuple[str, str]]:
    """Slice video into 1-second 16 kHz mono WAV + 448px PNG frames."""
    dur = min(max_secs, int(probe_duration(video_path)))
    slices: list[tuple[str, str]] = []
    for sec in range(dur):
        wav_p = tmp / f"aud_{sec:02d}.wav"
        png_p = tmp / f"frm_{sec:02d}.png"
        subprocess.run(
            [FFMPEG, "-y", "-loglevel", "error", "-ss", str(sec), "-t", "1.0", "-i", str(video_path),
             "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav_p)],
            check=True,
        )
        subprocess.run(
            [FFMPEG, "-y", "-loglevel", "error", "-ss", f"{sec + 0.5:.2f}", "-i", str(video_path),
             "-frames:v", "1", "-vf", "scale=448:-2", str(png_p)],
            check=True,
        )
        slices.append((data_uri(wav_p, "audio/wav"), data_uri(png_p, "image/png")))
    return slices


def wav_bytes_to_stereo_48k(wav_bytes: bytes, tmp: pathlib.Path, tag: str) -> np.ndarray:
    raw = tmp / f"{tag}_in.wav"
    out = tmp / f"{tag}_48k.wav"
    raw.write_bytes(wav_bytes)
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-i", str(raw),
         "-ar", str(SR), "-ac", "2", "-c:a", "pcm_s16le", str(out)],
        check=True,
    )
    with wave.open(str(out), "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.reshape(-1, 2).astype(np.float32) / 32768.0


def file_to_stereo_48k(path: pathlib.Path, tmp: pathlib.Path, tag: str) -> np.ndarray:
    out = tmp / f"{tag}_48k.wav"
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-i", str(path),
         "-vn", "-ar", str(SR), "-ac", "2", "-c:a", "pcm_s16le", str(out)],
        check=True,
    )
    with wave.open(str(out), "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.reshape(-1, 2).astype(np.float32) / 32768.0


async def capture_scene(base_url: str, frames_dir: pathlib.Path, drive, channel: str | None = "chrome",
                        tail_ms: int = 800, timeout_s: int = 240):
    from playwright.async_api import async_playwright

    async with async_playwright() as p:
        args = [
            "--force-color-profile=srgb",
            "--disable-background-timer-throttling",
            "--disable-renderer-backgrounding",
            "--autoplay-policy=no-user-gesture-required",
        ]
        if channel:
            args.append("--window-size=1920,1080")
        try:
            browser = await p.chromium.launch(channel=channel, args=args)
        except Exception:
            browser = await p.chromium.launch(args=args)
        page = await browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        cdp = await page.context.new_cdp_session(page)
        frames: list[float] = []

        def on_frame(params):
            frames.append(params["metadata"]["timestamp"])
            idx = len(frames) - 1
            (frames_dir / f"{idx:06d}.jpg").write_bytes(base64.b64decode(params["data"]))
            ack = asyncio.ensure_future(cdp.send("Page.screencastFrameAck", {"sessionId": params["sessionId"]}))
            ack.add_done_callback(lambda t: t.cancelled() or t.exception())

        cdp.on("Page.screencastFrame", on_frame)
        await page.goto(base_url, wait_until="domcontentloaded")
        await page.wait_for_function("window.__ready === true", timeout=30000)
        await page.evaluate(OVERLAY_JS)
        await cdp.send("Page.startScreencast", {
            "format": "jpeg", "quality": 95, "maxWidth": 1920, "maxHeight": 1080, "everyNthFrame": 1,
        })
        await asyncio.sleep(0.35)
        meta = await asyncio.wait_for(drive(page, frames), timeout_s)
        await asyncio.sleep(tail_ms / 1000.0)
        await cdp.send("Page.stopScreencast")
        await browser.close()
    return frames, meta


async def record_duplex_scene(base_url: str, tmp: pathlib.Path) -> dict[str, Any]:
    """Act I: Live full-duplex video+audio streaming + real 24 kHz Token2Wav voice + instant barge-in."""
    video_path = MEDIA / "omni_duplex1.mp4"
    slices = slice_duplex_video(video_path, tmp, max_secs=8)
    # Pre-warm duplex reset
    http_post(f"{base_url}/v1/duplex/prepare", {"system_prompt": "", "force_listen_count": 0})
    fdir = tmp / "frames_duplex"
    fdir.mkdir()

    audio_events: list[dict[str, Any]] = []
    video_start_ts = {"t": 0.0}

    async def drive(page, frames):
        cap = lambda k, t, top=False: page.evaluate(f"window.__ov.caption({json.dumps(k)}, {json.dumps(t)}, {json.dumps(top)})")
        await page.evaluate("window.__sparkomniDemo.setMode('duplex')")
        await cap("Full-Duplex 1 Hz TDM", "Streaming live video + 16 kHz audio into SparkOmni on GB10", True)
        await asyncio.sleep(0.7)

        # Start showing the real elevator video in the Eye card!
        await page.evaluate('window.__sparkomniDemo.setDemoVideo("/demo-assets/omni_duplex1.mp4")')
        video_start_ts["t"] = frames[-1] if frames else 0.0

        spoken_acc = ""
        ai_voice_cursor_ts = 0.0
        for sec, (aud_uri, img_uri) in enumerate(slices):
            t_tick0 = asyncio.get_running_loop().time()
            # Run real LIVE GB10 duplex_step + Token2Wav 24 kHz synthesis!
            res = await asyncio.to_thread(
                http_post,
                f"{base_url}/v1/duplex/step",
                {
                    "audio": aud_uri,
                    "image": img_uri,
                    "max_speak_tokens": 28,
                    "speak_threshold": 0.50,
                    "generate_tts_codes": True,
                },
            )
            now_ts = frames[-1] if frames else 0.0
            # Mute browser WebAudio during headless capture (we mux exact 24 kHz PCM into the MP4 track!)
            res_ui = dict(res)
            wav_b64 = res_ui.pop("audio_wav_b64", None)
            if not res.get("is_listen", True) and res.get("text"):
                spoken_acc += res["text"]
                res_ui["text"] = spoken_acc
            await page.evaluate(f"window.__sparkomniDemo.applyDuplexResult({json.dumps(res_ui)})")

            if sec == 0:
                await cap("Listening & Watching", "P(speak) stays near 0.00 while the user asks how many floors to floor 24", True)
            elif not res.get("is_listen", True):
                t = res.get("timing") or {}
                v_ms = t.get("vocoder_ms", 0)
                if wav_b64:
                    start_t = max(now_ts, ai_voice_cursor_ts)
                    wav_bytes = base64.b64decode(wav_b64)
                    # Estimate wav duration (24 kHz 16-bit mono)
                    dur_w = max(0.0, (len(wav_bytes) - 44) / (24000.0 * 2.0))
                    audio_events.append({"ts": start_t, "wav_bytes": wav_bytes})
                    ai_voice_cursor_ts = start_t + dur_w
                await cap(
                    "Instant Turn-Take + 24 kHz Voice",
                    f"P(speak)={res.get('p_speak', 0):.2f} · counts elevator floors live · Token2Wav {v_ms:.0f} ms (24 kHz)",
                    True,
                )

            # Pace ticks smoothly at ~1.05 s so live video & audio play naturally at 1× real time
            dt = asyncio.get_running_loop().time() - t_tick0
            if dt < 0.98:
                await asyncio.sleep(0.98 - dt)

        # Let the final 24 kHz AI voice finish speaking, then demonstrate live lock-free barge-in!
        await asyncio.sleep(1.4)
        await cap("Lock-Free Barge-In", "Single atomic interrupt halts generation & playback mid-sentence in < 1 ms", True)
        await page.evaluate("window.__sparkomniDemo.triggerBargeIn()")
        await asyncio.sleep(1.8)
        await page.evaluate("window.__ov.hide()")
        return {"video_start_ts": video_start_ts["t"], "audio_events": audio_events}

    frames, meta = await capture_scene(base_url, fdir, drive, tail_ms=500)
    out_mp4 = OUT / "scene-duplex-video.mp4"
    dur, t0 = encode_screencast(frames, fdir, out_mp4, skip_s=0.25)

    # Build synced 48 kHz stereo audio track: real user speech from omni_duplex1.mp4 + real 24 kHz Token2Wav AI voice!
    n_samples = int(round(dur * SR))
    mix = np.zeros((n_samples, 2), dtype=np.float32)

    def place(sig: np.ndarray, t_rel: float, gain: float = 1.0):
        i0 = int(round(t_rel * SR))
        if i0 < 0:
            sig = sig[-i0:]
            i0 = 0
        i1 = min(n_samples, i0 + len(sig))
        if i1 > i0:
            mix[i0:i1] += sig[: i1 - i0] * gain

    user_pcm = file_to_stereo_48k(video_path, tmp, "duplex_user")
    # User speaks cleanly during the first ~4.5 s of omni_duplex1.mp4; gently fade user clip after 4.8 s so AI voice shines!
    u_lim = min(len(user_pcm), int(4.8 * SR))
    u_seg = user_pcm[:u_lim].copy()
    fade_n = min(len(u_seg), int(0.35 * SR))
    u_seg[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)[:, None]
    place(u_seg, meta["video_start_ts"] - t0, gain=0.92)

    for idx, ev in enumerate(meta["audio_events"]):
        ai_pcm = wav_bytes_to_stereo_48k(ev["wav_bytes"], tmp, f"ai_voice_{idx}")
        place(ai_pcm, ev["ts"] - t0, gain=1.08)

    mix = np.clip(mix, -0.96, 0.96)
    voice_wav = OUT / "scene-duplex-voice.wav"
    with wave.open(str(voice_wav), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((mix * 32767.0).astype(np.int16).tobytes())

    final_duplex = OUT / "sparkomni-duplex.mp4"
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-i", str(out_mp4), "-i", str(voice_wav),
         "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
         str(final_duplex)],
        check=True,
    )
    print(f"[demo] {final_duplex}: {dur:.1f}s ({len(meta['audio_events'])} live 24 kHz Token2Wav voice chunks)")
    return {"video": out_mp4, "voice_wav": voice_wav, "final": final_duplex, "dur": dur}


async def record_vision_spec_scene(base_url: str, tmp: pathlib.Path) -> dict[str, Any]:
    """Act II: HD dynamic-slice vision (highway.png) + Whisper-24L audio + 140+ tok/s DSpark-15 spec."""
    http_post(f"{base_url}/v1/reset", {})
    highway_uri = data_uri(MEDIA / "highway.png", "image/png")
    audio_uri = data_uri(MEDIA / "user_audio.wav", "audio/wav")
    fdir = tmp / "frames_vision"
    fdir.mkdir()

    async def drive(page, frames):
        cap = lambda k, t: page.evaluate(f"window.__ov.caption({json.dumps(k)}, {json.dumps(t)}, false)")
        await page.evaluate("window.__sparkomniDemo.setMode('chat')")
        await asyncio.sleep(0.6)

        await cap("HD Dynamic Vision", "MiniCPMV4_7 slices highway.png into HD grids (~85 ms) and reads distant street signs")
        await page.evaluate(
            f"""window.__sparkomniDemo.sendChat(
                "Read the exact road names shown on the green overhead exit sign in this highway photo. Be concise.",
                [{{ kind: "image", name: "highway.png", data: {json.dumps(highway_uri)} }}],
                {{ maxTokens: 96 }}
            )"""
        )
        await asyncio.sleep(1.5)

        await cap("Native Whisper-24L Speech", "Streaming 16 kHz audio straight into the same SM121 backbone — zero separate STT server")
        await page.evaluate("window.__sparkomniDemo.resetChat()")
        await page.evaluate(
            f"""window.__sparkomniDemo.sendChat(
                "Transcribe this speech clip and give a one-sentence English translation.",
                [{{ kind: "audio", name: "user_audio.wav", data: {json.dumps(audio_uri)} }}],
                {{ maxTokens: 110 }}
            )"""
        )
        await asyncio.sleep(1.5)

        await cap("DSpark-15 Speculative Decode", "Hot-49K FP8 drafter + L2 FP8 Markov + Dual-SAM Copy Drafter flying at 135–146 tok/s")
        await page.evaluate("window.__sparkomniDemo.resetChat()")
        await page.evaluate(
            """window.__sparkomniDemo.sendChat(
                "Write a clean Python function def fib(n): using iterative O(n) time and O(1) space, plus 3 assert tests.",
                [],
                { maxTokens: 180 }
            )"""
        )
        await asyncio.sleep(1.8)
        await page.evaluate("window.__ov.hide()")
        return {}

    frames, _ = await capture_scene(base_url, fdir, drive, tail_ms=600)
    out_mp4 = OUT / "sparkomni-vision-audio.mp4"
    dur, _ = encode_screencast(frames, fdir, out_mp4, skip_s=0.25)
    print(f"[demo] {out_mp4}: {dur:.1f}s ({len(frames)} frames)")
    return {"video": out_mp4, "dur": dur}


async def record_256k_niah_scene(base_url: str, tmp: pathlib.Path) -> dict[str, Any]:
    """Act III: LIVE 64K & 245K NIAH at 13,000+ tok/s flat prefill + 110 tok/s decode + Inspector."""
    http_post(f"{base_url}/v1/reset", {})
    fdir = tmp / "frames_256k"
    fdir.mkdir()

    async def drive(page, frames):
        cap = lambda k, t: page.evaluate(f"window.__ov.caption({json.dumps(k)}, {json.dumps(t)}, false)")
        await page.evaluate("window.__sparkomniDemo.setMode('chat')")
        await asyncio.sleep(0.6)

        await cap("Live 64K NIAH", "Prefilling 65,536 tokens at 13,400+ tok/s (~4.9 s) — watch the KV bar & decode speed")
        await page.evaluate("window.__sparkomniDemo.runNiah(65536)")
        await asyncio.sleep(1.6)

        await cap("Live 245K NIAH (94% of 262K)", "Quarter-million tokens prefilled at 13,000+ tok/s, decoded flat at 110 tok/s — nothing sped up")
        await page.evaluate("window.__sparkomniDemo.runNiah(245000)")
        await asyncio.sleep(1.8)

        await cap("Native Glitter SM121 Engine", "Full 262,144 context · DSpark-15 · Whisper-24L · MiniCPMV4_7 · 25 Hz TTS · 24 kHz Token2Wav")
        await page.evaluate("window.__sparkomniDemo.toggleDrawer(true)")
        await asyncio.sleep(3.2)
        await page.evaluate("window.__sparkomniDemo.toggleDrawer(false)")
        await page.evaluate("window.__ov.hide()")
        return {}

    frames, _ = await capture_scene(base_url, fdir, drive, tail_ms=600, timeout_s=300)
    out_mp4 = OUT / "sparkomni-256k-niah.mp4"
    dur, _ = encode_screencast(frames, fdir, out_mp4, skip_s=0.25)
    print(f"[demo] {out_mp4}: {dur:.1f}s ({len(frames)} frames)")
    return {"video": out_mp4, "dur": dur}


async def render_title_cards(tmp: pathlib.Path) -> dict[str, pathlib.Path]:
    from playwright.async_api import async_playwright

    cards = ["intro", "act-duplex", "act-vision", "act-256k", "benchmarks", "outro"]
    out: dict[str, pathlib.Path] = {}
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        for c in cards:
            await page.goto(f"{(HERE / 'cards.html').as_uri()}?card={c}")
            await page.wait_for_selector("body[data-ready]")
            png = tmp / f"card-{c}.png"
            await page.screenshot(path=str(png))
            out[c] = png
        await browser.close()
    return out


def make_still_clip(png: pathlib.Path, dur: float, out_mp4: pathlib.Path):
    vf = [
        f"fps={FPS}",
        "scale=1920:1080:in_range=pc:out_range=tv",
        "fade=t=in:st=0:d=0.35",
        f"fade=t=out:st={max(0, dur - 0.35):.2f}:d=0.35",
        "format=yuv420p",
    ]
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-loop", "1", "-t", f"{dur:.3f}", "-i", str(png),
         "-vf", ",".join(vf), "-r", str(FPS), *ENCODE, str(out_mp4)],
        check=True,
    )


def synth_ambient_bed(total_dur: float) -> np.ndarray:
    """Clean, cinematic D-minor electronic pulse bed (ducked under live duplex speech)."""
    n = int(round(total_dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    out = np.zeros((n, 2), dtype=np.float64)
    chords = [
        [146.83, 220.00, 261.63, 329.63],
        [116.54, 174.61, 220.00, 293.66],
        [174.61, 220.00, 261.63, 329.63],
        [130.81, 196.00, 261.63, 293.66],
    ]
    bar = 4.0 * 60.0 / 118.0
    for ci, freqs in enumerate(chords):
        mask = ((t // (bar * 2)) % len(chords)) == ci
        for fi, f in enumerate(freqs):
            pan = 0.32 + 0.36 * (fi / max(1, len(freqs) - 1))
            sig = np.sin(2 * math.pi * f * t) * 0.048
            out[mask, 0] += sig[mask] * (1.0 - pan)
            out[mask, 1] += sig[mask] * pan
    step = 60.0 / 118.0 / 4.0
    arp = [293.66, 349.23, 440.00, 523.25, 440.00, 349.23, 329.63, 440.00]
    phase = (t % step) / step
    env = np.exp(-phase * 7.8)
    idx = (t // step).astype(np.int64) % len(arp)
    freqs_t = np.array(arp)[idx]
    arp_sig = np.sin(2 * math.pi * np.cumsum(freqs_t) / SR) * env * 0.055
    out[:, 0] += arp_sig * 0.62
    out[:, 1] += arp_sig * 0.78
    return out.astype(np.float32)


def make_chime(freqs: list[float], dur: float = 1.3, gain: float = 0.032) -> np.ndarray:
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float64) / SR
    sig = np.zeros((n, 2), dtype=np.float64)
    for k, f in enumerate(freqs):
        env = np.minimum(1.0, t / 0.015) * np.exp(-t * (2.6 + 0.4 * k))
        w = (np.sin(2 * math.pi * f * t) + 0.22 * np.sin(2 * math.pi * f * 2.0 * t)) * env
        pan = 0.25 + 0.5 * (k / max(1, len(freqs) - 1))
        sig[:, 0] += w * (1.0 - pan)
        sig[:, 1] += w * pan
    return (sig * gain).astype(np.float32)


def make_gif(src: pathlib.Path, start: float, dur: float, fps: int, out_gif: pathlib.Path, width: int = 880):
    total = probe_duration(src)
    st = max(0.0, min(start, max(0.0, total - dur - 0.1)))
    d = min(dur, max(0.5, total - st))
    vf = (
        f"fps={fps},scale={width}:-1:flags=lanczos,split[s0][s1];"
        "[s0]palettegen=max_colors=128:stats_mode=diff[p];"
        "[s1][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle"
    )
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-ss", f"{st:.2f}", "-t", f"{d:.2f}", "-i", str(src),
         "-vf", vf, str(out_gif)],
        check=True,
    )
    sz = out_gif.stat().st_size / (1024 * 1024)
    print(f"[gif ] {out_gif}: {d:.1f}s @ {fps}fps ({sz:.2f} MB)")


def assemble_wow(cards: dict[str, pathlib.Path], duplex: dict[str, Any], vision: dict[str, Any],
                 niah: dict[str, Any], tmp: pathlib.Path):
    segments: list[tuple[str, pathlib.Path, float]] = []

    def add_card(name: str, dur: float):
        p = tmp / f"seg-{name}.mp4"
        make_still_clip(cards[name], dur, p)
        segments.append((name, p, dur))

    add_card("intro", 4.0)
    add_card("act-duplex", 2.8)
    segments.append(("duplex", duplex["video"], duplex["dur"]))
    add_card("act-vision", 2.8)
    segments.append(("vision", vision["video"], vision["dur"]))
    add_card("act-256k", 2.8)
    segments.append(("niah", niah["video"], niah["dur"]))
    add_card("benchmarks", 5.2)
    add_card("outro", 4.5)

    concat_list = tmp / "wow_concat.txt"
    with open(concat_list, "w") as f:
        for _, p, _ in segments:
            f.write(f"file '{p}'\n")

    video_only = tmp / "wow_video.mp4"
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat_list),
         "-c:v", "copy", str(video_only)],
        check=True,
    )
    total_dur = probe_duration(video_only)
    bed = synth_ambient_bed(total_dur)
    n_samples = len(bed)

    # Track exact segment start times so we duck music & layer real duplex speech + subtle chimes!
    cur = 0.0
    duplex_start = 0.0
    duplex_dur = 0.0
    chime_times: list[float] = []
    for name, p, _ in segments:
        d = probe_duration(p)
        if name in ("intro", "act-duplex", "act-vision", "act-256k", "benchmarks", "outro"):
            chime_times.append(cur + 0.05)
        if name == "duplex":
            duplex_start = cur
            duplex_dur = d
        cur += d

    # Smooth duck envelope (-13 dB) under Act I real duplex speech
    env = np.ones(n_samples, dtype=np.float32)
    d0 = int(round(duplex_start * SR))
    d1 = min(n_samples, int(round((duplex_start + duplex_dur) * SR)))
    ramp = int(0.45 * SR)
    if d1 > d0:
        env[d0:d1] = 0.22
        if d0 >= ramp:
            env[d0 - ramp : d0] = np.linspace(1.0, 0.22, ramp, dtype=np.float32)
        if d1 + ramp <= n_samples:
            env[d1 : d1 + ramp] = np.linspace(0.22, 1.0, ramp, dtype=np.float32)

    mix = bed * env[:, None]

    # Overlay real duplex stereo voice (user + real 24 kHz Token2Wav AI speech!)
    with wave.open(str(duplex["voice_wav"]), "rb") as w:
        vpcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, 2).astype(np.float32) / 32768.0
    i1 = min(n_samples, d0 + len(vpcm))
    if i1 > d0:
        mix[d0:i1] += vpcm[: i1 - d0] * 1.05

    # Subtle crystalline chimes on act cards
    for ct in chime_times:
        ch = make_chime([293.66, 440.00, 587.33])
        c0 = int(round(ct * SR))
        c1 = min(n_samples, c0 + len(ch))
        if c1 > c0:
            mix[c0:c1] += ch[: c1 - c0]

    # Clean fade-in / fade-out
    fi, fo = min(n_samples, int(0.25 * SR)), min(n_samples, int(0.55 * SR))
    mix[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
    mix[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]
    mix = np.clip(mix, -0.97, 0.97)

    raw_wav = tmp / "wow_audio_raw.wav"
    with wave.open(str(raw_wav), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((mix * 32767.0).astype(np.int16).tobytes())

    master_wav = tmp / "wow_audio_master.wav"
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-i", str(raw_wav),
         "-af", "loudnorm=I=-15:TP=-1.5:LRA=11", "-ar", str(SR), "-ac", "2", str(master_wav)],
        check=True,
    )

    wow_1080 = OUT / "sparkomni-wow.mp4"
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-i", str(video_only), "-i", str(master_wav),
         "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
         str(wow_1080)],
        check=True,
    )
    print(f"[WOW ] {wow_1080}: {total_dur:.1f}s ({wow_1080.stat().st_size / (1024*1024):.1f} MB)")

    wow_720 = OUT / "sparkomni-wow-share.mp4"
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-i", str(wow_1080),
         "-vf", "scale=1280:720", "-c:v", "libx264", "-profile:v", "high", "-preset", "medium",
         "-crf", "22", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
         str(wow_720)],
        check=True,
    )
    print(f"[720p] {wow_720}: {total_dur:.1f}s ({wow_720.stat().st_size / (1024*1024):.1f} MB)")

    DOCS_ASSETS.mkdir(parents=True, exist_ok=True)
    make_gif(duplex["final"], 1.0, 9.5, 9, DOCS_ASSETS / "demo-duplex.gif")
    make_gif(vision["video"], 0.8, 9.0, 9, DOCS_ASSETS / "demo-vision.gif")
    make_gif(niah["video"], max(0.0, niah["dur"] - 11.5), 10.5, 8, DOCS_ASSETS / "demo-256k.gif")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", default="http://127.0.0.1:18080")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    # Warm BOTH the GB10 Glitter engine AND Token2Wav 24 kHz vocoder before filming!
    http_post(f"{args.base}/v1/chat/completions", {
        "model": "sparkomni",
        "messages": [{"role": "user", "content": "Say OK."}],
        "max_tokens": 8,
        "temperature": 0.0,
    })
    try:
        req = urllib.request.Request(
            f"{args.base}/v1/audio/speak",
            data=json.dumps({"audio_codes": [100] * 25, "reset": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30.0) as r:
            r.read()
    except Exception:
        pass

    with tempfile.TemporaryDirectory(prefix="sparkomni-demo-") as td:
        tmp = pathlib.Path(td)
        cards = asyncio.run(render_title_cards(tmp))
        duplex = asyncio.run(record_duplex_scene(args.base, tmp))
        vision = asyncio.run(record_vision_spec_scene(args.base, tmp))
        niah = asyncio.run(record_256k_niah_scene(args.base, tmp))
        assemble_wow(cards, duplex, vision, niah, tmp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
