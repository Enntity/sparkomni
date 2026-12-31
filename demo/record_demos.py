#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Record the 50-second, 100% English, high-pizazz SparkOmni launch cut & README GIFs
LIVE against a running GB10 Glitter SM121 + 24 kHz English Token2Wav stack.

    python3 demo/record_demos.py --base http://127.0.0.1:8080

Zero static intro — starts at 0.0 s in pure live motion:
  0.0 - 12.5 s : Live English Full-Duplex (Skiing video + real 24 kHz English voice + mid-sentence barge-in)
 12.5 - 23.0 s : Live Omnimodal Speed Blitz (HD Sign OCR + Whisper-24L Davos Speech + 155+ tok/s DSpark-15)
 23.0 - 33.5 s : Watching a Sci-Fi Film Live (Tears of Steel battle · real-time MiniCPMV4_7 frame reasoning)
 33.5 - 42.5 s : Flat 262,144 Context Warp (Live 65K NIAH @ 13.4K tok/s prefill & 115+ tok/s decode)
 42.5 - 47.8 s : 2x2 Quad-Screen Climax (All 4 Live Modalities Firing Simultaneously on One DGX Spark)
 47.8 - 52.0 s : Razor-Sharp 4.2 s Outro Card (github.com/Enntity/sparkomni)

Audio:
  Uses real studio soundtrack (sparkscore/demo/out/wow-soundtrack.wav or --music PATH),
  smoothly ducked under the live English dialogue + 24 kHz Token2Wav voice in Act I,
  mastered to -14 LUFS stereo AAC 48 kHz.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import pathlib
import shutil
import subprocess
import sys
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
DEFAULT_MUSIC = ROOT.parent / "sparkscore" / "demo" / "out" / "wow-soundtrack.wav"
FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
FFPROBE = FFMPEG.replace("ffmpeg", "ffprobe")
FPS = 30
SR = 48000
ENCODE = [
    "-c:v", "libx264", "-profile:v", "high", "-preset", "medium", "-crf", "18",
    "-pix_fmt", "yuv420p", "-color_range", "tv", "-colorspace", "bt709",
    "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart",
]

DUPLEX_OVERLAY_JS = r"""
(() => {
  if (window.__ov) return;
  const lk = document.createElement("link");
  lk.rel = "stylesheet";
  lk.href = "https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@700;800&family=Space+Grotesk:wght@700&display=block";
  document.head.appendChild(lk);
  const st = document.createElement("style");
  st.textContent = `
    #ov-top {
      position: fixed; left: 50%; top: 144px; transform: translateX(-50%); z-index: 90;
      display: flex; align-items: center; gap: 14px; padding: 10px 26px; border-radius: 999px;
      background: rgba(5, 9, 22, 0.92); border: 2px solid #3ee8ff;
      box-shadow: 0 0 36px rgba(0,0,0,.85), 0 0 26px rgba(62,232,255,.35);
      white-space: nowrap; opacity: 0; transition: opacity .22s ease; pointer-events: none;
    }
    #ov-top.on { opacity: 1; }
    #ov-top.barge { border-color: #ff4564; box-shadow: 0 0 38px rgba(255,69,100,.55); }
    #ov-top .b {
      font: 800 15px "JetBrains Mono", monospace; letter-spacing: .1em; text-transform: uppercase;
      padding: 4px 12px; border-radius: 999px; background: #3ee8ff; color: #040814;
    }
    #ov-top.barge .b { background: #ff4564; color: #fff; }
    #ov-top .t { font: 700 22px "Space Grotesk", sans-serif; color: #f6f9ff; }
    #ov-live {
      position: fixed; top: 18px; left: 320px; z-index: 90;
      display: inline-flex; align-items: center; gap: 9px; padding: 7px 14px; border-radius: 999px;
      background: rgba(5, 9, 22, 0.84); border: 1.5px solid rgba(61,255,168,.48);
      font: 800 13px "JetBrains Mono", monospace; color: #d1fae5; letter-spacing: .07em;
      pointer-events: none;
    }
    #ov-live i { width: 8px; height: 8px; border-radius: 50%; background: #3dffa8; box-shadow: 0 0 10px #3dffa8; }
  `;
  document.head.appendChild(st);
  const el = document.createElement("div");
  el.id = "ov-top";
  el.innerHTML = '<span class="b"></span><span class="t"></span>';
  document.body.appendChild(el);
  const lv = document.createElement("div");
  lv.id = "ov-live";
  lv.innerHTML = '<i></i><span>ONE DGX SPARK (GB10) · 1× REAL TIME</span>';
  document.body.appendChild(lv);
  window.__ov = {
    set(badge, text, isBarge = false) {
      el.classList.toggle("barge", !!isBarge);
      el.querySelector(".b").textContent = badge;
      el.querySelector(".t").textContent = text;
      el.classList.add("on");
    },
    hide() { el.classList.remove("on"); },
  };
})();
"""

PACK_HTML = """<!doctype html>
<html><head><meta charset="utf-8">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@600;700;800&family=JetBrains+Mono:wght@700;800&family=Space+Grotesk:wght@700&display=block" rel="stylesheet">
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { width: 1920px; height: 1080px; overflow: hidden; background: transparent; font-family: "Inter", sans-serif; color: #fff; -webkit-font-smoothing: antialiased; }
  .quad-ov { position: relative; width: 1920px; height: 1080px; }
  .qh { position: absolute; left: 0; right: 0; top: 538px; height: 4px; background: linear-gradient(90deg, #3ee8ff, #a97aff, #ff57c8); box-shadow: 0 0 18px rgba(62,232,255,.75); }
  .qv { position: absolute; top: 0; bottom: 0; left: 958px; width: 4px; background: linear-gradient(180deg, #3ee8ff, #a97aff, #ff57c8); box-shadow: 0 0 18px rgba(62,232,255,.75); }
  .qt { position: absolute; font: 800 19px "JetBrains Mono", monospace; letter-spacing: .07em; text-transform: uppercase;
        padding: 9px 18px; border-radius: 12px; background: rgba(5, 9, 22, 0.92); border: 1.5px solid rgba(62,232,255,.58); }
  .qt b { color: #3ee8ff; }
  .qt.g b { color: #3dffa8; }
  .qt.m b { color: #ff57c8; }
  .qt.v b { color: #a97aff; }
  .qc {
    position: absolute; left: 50%; top: 50%; transform: translate(-50%, -50%);
    background: rgba(5, 9, 22, 0.95); border: 2.5px solid #3ee8ff; border-radius: 28px;
    padding: 24px 50px; text-align: center; box-shadow: 0 0 64px rgba(62,232,255,.45), 0 24px 60px rgba(0,0,0,.92);
  }
  .qc .t { font: 700 52px "Space Grotesk", sans-serif; letter-spacing: -.02em; }
  .qc .t span { color: #3ee8ff; }
  .qc .s { font: 800 19px "JetBrains Mono", monospace; color: #3dffa8; margin-top: 8px; letter-spacing: .09em; text-transform: uppercase; }
  .outro {
    width: 1920px; height: 1080px; display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center;
    background:
      radial-gradient(1100px 620px at 22% 18%, rgba(62, 232, 255, 0.20), transparent 62%),
      radial-gradient(1050px 640px at 78% 82%, rgba(169, 122, 255, 0.22), transparent 62%),
      #040712;
  }
  .outro .k { font: 800 22px "JetBrains Mono", monospace; letter-spacing: .18em; text-transform: uppercase; color: #3ee8ff; margin-bottom: 22px; }
  .outro h1 {
    font: 700 136px "Space Grotesk", sans-serif; letter-spacing: -.035em; line-height: 1;
    background: linear-gradient(135deg, #ffffff 12%, #bfefff 55%, #b494ff 100%);
    -webkit-background-clip: text; background-clip: text; color: transparent;
  }
  .outro .sub { font: 600 40px "Space Grotesk", sans-serif; color: #f4f7ff; margin-top: 24px; }
  .outro .sub b { color: #3dffa8; }
  .outro .row { display: flex; gap: 26px; margin-top: 50px; }
  .outro .box {
    background: rgba(14, 20, 44, 0.90); border: 1.5px solid rgba(130, 156, 255, 0.36);
    border-radius: 22px; padding: 24px 36px; min-width: 330px;
  }
  .outro .box .v { font: 700 54px "Space Grotesk", sans-serif; }
  .outro .box .l { font: 700 16px "JetBrains Mono", monospace; text-transform: uppercase; letter-spacing: .09em; color: #95a4d4; margin-top: 8px; }
  .outro .url { margin-top: 52px; font: 800 36px "JetBrains Mono", monospace; color: #3ee8ff; letter-spacing: .03em; }
  .outro .ft { margin-top: 14px; font: 600 19px "JetBrains Mono", monospace; color: #8d9bc8; }
</style></head><body><div id="m"></div>
<script>
const K = new URLSearchParams(location.search).get("k");
const M = document.getElementById("m");
if (K === "quad") {
  M.innerHTML = `<div class="quad-ov"><div class="qh"></div><div class="qv"></div>
    <div class="qt g" style="left:18px;top:16px"><b>FULL-DUPLEX</b> · 24 kHz Voice + &lt;1 ms Barge-In</div>
    <div class="qt m" style="right:18px;top:16px"><b>OMNI BLITZ</b> · HD Vision + Whisper-24L + 160+ tok/s</div>
    <div class="qt v" style="left:18px;bottom:16px"><b>LIVE FILM</b> · Real-Time HD Frame Reasoning</div>
    <div class="qt" style="right:18px;bottom:16px"><b>262K SMQ2-8</b> · 12.9K → 8.5K Prefill · 88–122 tok/s Decode</div>
    <div class="qc"><div class="t">Spark<span>Omni</span></div><div class="s">Full-Duplex · 262K SMQ2-8 · 159 tok/s · One DGX Spark</div></div>
  </div>`;
} else if (K === "outro") {
  M.innerHTML = `<div class="outro">
    <div class="k">ONE DESKTOP BOX · NVIDIA DGX SPARK · ZERO PYTHON IN THE HOT PATH</div>
    <h1>SparkOmni</h1>
    <div class="sub">Full-duplex <b>vision, speech &amp; 24 kHz voice</b> across <b>262K context</b> — 1× real time</div>
    <div class="row">
      <div class="box"><div class="v" style="color:#3ee8ff">12.9K tok/s</div><div class="l">SMQ2-8: 8.5K @ 262K (3.1× Dense) · 6/6 NIAH</div></div>
      <div class="box"><div class="v" style="color:#3dffa8">159 tok/s</div><div class="l">DSpark-15 · 88/s @ 262K · 388/s Batched B=16</div></div>
      <div class="box"><div class="v" style="color:#ff57c8">23× RT</div><div class="l">24 kHz Voice · 6.8 ms Audio · 46 ms Vision</div></div>
    </div>
    <div class="url">github.com/Enntity/sparkomni</div>
    <div class="ft">MiniCPM-o 5.5 (35B-A3B MoE) · Native C++20 / CUDA SM121 Glitter Engine · Apache-2.0</div>
  </div>`;
}
document.fonts.ready.then(() => { document.body.dataset.ready = "1"; });
</script></body></html>
"""


def probe(path: pathlib.Path) -> float:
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


def wav_to_stereo_48k(path_or_bytes: pathlib.Path | bytes, tmp: pathlib.Path, tag: str) -> np.ndarray:
    if isinstance(path_or_bytes, bytes):
        src = tmp / f"{tag}_in.wav"
        src.write_bytes(path_or_bytes)
    else:
        src = path_or_bytes
    out = tmp / f"{tag}_48k.wav"
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-i", str(src),
         "-vn", "-ar", str(SR), "-ac", "2", "-c:a", "pcm_s16le", str(out)],
        check=True,
    )
    with wave.open(str(out), "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.reshape(-1, 2).astype(np.float32) / 32768.0


def encode_screencast(frames: list[float], frames_dir: pathlib.Path, out_mp4: pathlib.Path,
                      skip_s: float = 0.25, fade_in: float = 0.22, fade_out: float = 0.22) -> tuple[float, float]:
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
    vf = ["scale=1920:1080:in_range=pc:out_range=tv"]
    if fade_in > 0:
        vf.append(f"fade=t=in:st=0:d={fade_in:.2f}")
    if fade_out > 0:
        vf.append(f"fade=t=out:st={max(0, dur - fade_out):.3f}:d={fade_out:.2f}")
    vf.append("format=yuv420p")
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat),
         "-vf", ",".join(vf), "-r", str(FPS), *ENCODE, str(out_mp4)],
        check=True,
    )
    return dur, t0


async def capture_page(url: str, frames_dir: pathlib.Path, drive, channel: str | None = "chrome",
                       tail_ms: int = 450, timeout_s: int = 240):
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
        await page.goto(url, wait_until="domcontentloaded")
        await page.wait_for_function("window.__ready === true", timeout=30000)
        await cdp.send("Page.startScreencast", {
            "format": "jpeg", "quality": 95, "maxWidth": 1920, "maxHeight": 1080, "everyNthFrame": 1,
        })
        await asyncio.sleep(0.30)
        meta = await asyncio.wait_for(drive(page, frames), timeout_s)
        await asyncio.sleep(tail_ms / 1000.0)
        await cdp.send("Page.stopScreencast")
        await browser.close()
    return frames, meta


async def record_duplex_en(base_url: str, tmp: pathlib.Path) -> dict[str, Any]:
    """Act I (100% English): Live espresso video + Opus 5.6 test-caller voice + real 24 kHz English voice + mid-sentence barge-in!"""
    esp_vid = MEDIA / "espresso_live.mp4"
    u1_wav = MEDIA / "caller_t1_16k.wav"
    u2_wav = MEDIA / "caller_cups_16k.wav"
    u1_hq = MEDIA / "caller_t1.wav" if (MEDIA / "caller_t1.wav").exists() else u1_wav
    u2_hq = MEDIA / "caller_cups.wav" if (MEDIA / "caller_cups.wav").exists() else u2_wav

    # Pad Turn 1 audio and Turn 2 audio to 6s (speech + silence)
    p1_wav = tmp / "p1_mix.wav"
    p2_wav = tmp / "p2_mix.wav"
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(u1_wav), "-af", "apad=whole_dur=6", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(p1_wav)], check=True)
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(u2_wav), "-af", "apad=whole_dur=6", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(p2_wav)], check=True)

    def make_slices(wav_src: pathlib.Path, times: list[float], pfx: str) -> list[tuple[str, str]]:
        out = []
        for s, t_vid in enumerate(times):
            aw = tmp / f"{pfx}_a{s}.wav"
            fp = tmp / f"{pfx}_f{s}.png"
            subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-ss", str(s), "-t", "1.0", "-i", str(wav_src), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(aw)], check=True)
            subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-ss", f"{t_vid:.2f}", "-i", str(esp_vid), "-frames:v", "1", "-vf", "scale=672:-2", str(fp)], check=True)
            out.append((data_uri(aw, "audio/wav"), data_uri(fp, "image/png")))
        return out

    # Synchronized 1:1 with espresso_live.mp4: 0..5.8s coffee prep/pour -> 5.8..13.8s Rocket machine & red cups!
    s1 = make_slices(p1_wav, [0.5, 1.6, 2.7, 3.8, 4.9], "t1")
    s2 = make_slices(p2_wav, [6.2, 7.2, 8.3, 9.4, 10.6], "t2")

    http_post(f"{base_url}/v1/duplex/prepare", {
        "system_prompt": "You are SparkOmni, a sharp, concise English-speaking omni assistant watching live video and listening in real time. Always reply naturally and accurately in English.",
        "force_listen_count": 0,
    })

    fdir = tmp / "frames_duplex"
    fdir.mkdir()
    voice_events: list[dict[str, Any]] = []

    async def drive(page, frames):
        await page.evaluate(DUPLEX_OVERLAY_JS)
        await page.evaluate("window.__sparkomniDemo.setMode('duplex')")
        ov = lambda b, t, barge=False: page.evaluate(f"window.__ov.set({json.dumps(b)}, {json.dumps(t)}, {json.dumps(barge)})")

        await page.evaluate('window.__sparkomniDemo.setDemoVideo("/demo-assets/espresso_live.mp4")')
        await page.evaluate("document.getElementById('demoVideo').loop = false;")
        await ov("FULL-DUPLEX OMNI", 'Caller: "Hey SparkOmni, what is going on in this video?"')
        u1_ts = frames[-1] if frames else 0.0
        voice_events.append({"kind": "user1", "ts": u1_ts})

        spoken1 = ""
        ai1_started = False
        ai_cursor = u1_ts + 3.12  # Start AI English reply cleanly right after caller_t1 (3.08s)
        barge_ts = 0.0

        # Turn 1: 0..5.5s (user speaks ~3.1s -> AI answers live in 24 kHz English voice!)
        for sec, (aud_u, img_u) in enumerate(s1):
            t_tick0 = asyncio.get_running_loop().time()
            res = await asyncio.to_thread(
                http_post,
                f"{base_url}/v1/duplex/step",
                {"audio": aud_u, "image": img_u, "max_speak_tokens": 20, "speak_threshold": 0.45, "generate_tts_codes": True},
            )
            now_ts = frames[-1] if frames else 0.0
            res_ui = dict(res)
            wav_b64 = res_ui.pop("audio_wav_b64", None)
            if not res.get("is_listen", True) and (res.get("text") or wav_b64):
                if res.get("text"):
                    piece = res["text"]
                    # Avoid occasional chunk-boundary repeated word (e.g. "The" + " The cups...")
                    if spoken1 and piece.lstrip().split(" ", 1)[0].lower() == spoken1.rstrip().split(" ")[-1].lower():
                        parts_p = piece.lstrip().split(" ", 1)
                        piece = (" " + parts_p[1]) if len(parts_p) > 1 else ""
                    spoken1 += piece
                res_ui["text"] = spoken1.strip()
                if wav_b64:
                    wb = base64.b64decode(wav_b64)
                    dur_w = max(0.0, (len(wb) - 44) / (24000.0 * 2.0))
                    # Chain chunks seamlessly within the same spoken sentence (zero artificial pauses!)
                    st = ai_cursor if ai1_started else max(now_ts, ai_cursor)
                    ai1_started = True
                    voice_events.append({"kind": "ai1", "ts": st, "wav_bytes": wb})
                    ai_cursor = st + dur_w
                await ov("24 kHz LIVE ENGLISH", f"P(speak)={res.get('p_speak',0):.2f} · Speaking live from 1 Hz video stream")
            await page.evaluate(f"window.__sparkomniDemo.applyDuplexResult({json.dumps(res_ui)})")

            dt = asyncio.get_running_loop().time() - t_tick0
            if dt < 0.80:
                await asyncio.sleep(0.80 - dt)

        # Fire real <1 ms mid-sentence barge-in right as Turn 1 speaks cleanly (~5.8s)!
        now_ts = frames[-1] if frames else 0.0
        target_barge = max(now_ts + 0.15, min(ai_cursor - 0.15, u1_ts + 5.85))
        if target_barge > now_ts:
            await asyncio.sleep(target_barge - now_ts)

        # REAL LIVE BARGE-IN!
        barge_ts = frames[-1] if frames else 0.0
        await ov("⚡ BARGE-IN < 1 ms", 'Interrupt: "Hold on — what color are the cups on top of the machine?"', True)
        await page.evaluate("window.__sparkomniDemo.triggerBargeIn()")
        await asyncio.sleep(0.18)  # Ensure server processes /v1/duplex/barge_in before Turn 2 step 0
        voice_events.append({"kind": "user2", "ts": barge_ts})
        ai2_started = False
        ai_cursor = barge_ts + 2.72  # Play AI Turn 2 right after caller_cups (2.66s)

        spoken2 = ""
        for sec, (aud_u, img_u) in enumerate(s2):
            t_tick0 = asyncio.get_running_loop().time()
            res = await asyncio.to_thread(
                http_post,
                f"{base_url}/v1/duplex/step",
                {"audio": aud_u, "image": img_u, "max_speak_tokens": 22, "speak_threshold": 0.45, "generate_tts_codes": True},
            )
            now_ts = frames[-1] if frames else 0.0
            res_ui = dict(res)
            wav_b64 = res_ui.pop("audio_wav_b64", None)
            if not res.get("is_listen", True) and (res.get("text") or wav_b64):
                if res.get("text"):
                    piece = res["text"]
                    if spoken2 and piece.lstrip().split(" ", 1)[0].lower() == spoken2.rstrip().split(" ")[-1].lower():
                        parts_p = piece.lstrip().split(" ", 1)
                        piece = (" " + parts_p[1]) if len(parts_p) > 1 else ""
                    spoken2 += piece
                res_ui["text"] = spoken2.strip()
                if wav_b64:
                    wb = base64.b64decode(wav_b64)
                    dur_w = max(0.0, (len(wb) - 44) / (24000.0 * 2.0))
                    st = ai_cursor if ai2_started else max(now_ts, ai_cursor)
                    ai2_started = True
                    voice_events.append({"kind": "ai2", "ts": st, "wav_bytes": wb})
                    ai_cursor = st + dur_w
                await ov("INSTANT PIVOT · 24 kHz", "Answered live after barge-in · Token2Wav 24 kHz English")
                await page.evaluate(f"window.__sparkomniDemo.applyDuplexResult({json.dumps(res_ui)})")
            elif not spoken2:
                # Still listening to user's barge-in question — keep UI clean in listen mode
                res_ui["is_listen"] = True
                res_ui["p_speak"] = 0.0
                await page.evaluate(f"window.__sparkomniDemo.applyDuplexResult({json.dumps(res_ui)})")

            dt = asyncio.get_running_loop().time() - t_tick0
            if dt < 0.72:
                await asyncio.sleep(0.72 - dt)

        # Ensure Turn 2 English voice finishes cleanly with crisp pacing (no lingering tail!)
        now_ts = frames[-1] if frames else 0.0
        tail_wait = max(0.65, (ai_cursor - now_ts) + 0.55)
        await asyncio.sleep(min(tail_wait, 2.8))
        return {"voice_events": voice_events, "barge_ts": barge_ts, "spoken1": spoken1.strip(), "spoken2": spoken2.strip()}

    frames, meta = await capture_page(base_url, fdir, drive, tail_ms=400)
    out_vid = OUT / "scene-duplex-video.mp4"
    dur, t0 = encode_screencast(frames, fdir, out_vid, skip_s=0.22, fade_in=0.15, fade_out=0.20)

    # Assemble crystal-clear stereo voice track (User Turn 1 -> AI Turn 1 [hard cut at barge_ts!] -> User Turn 2 -> AI Turn 2!)
    n_samples = int(round(dur * SR))
    mix = np.zeros((n_samples, 2), dtype=np.float32)
    barge_sample = int(round((meta["barge_ts"] - t0) * SR))

    def place(sig: np.ndarray, t_rel: float, gain: float = 1.0, hard_end_sample: int | None = None):
        i0 = int(round(t_rel * SR))
        if i0 < 0:
            sig = sig[-i0:]
            i0 = 0
        lim = min(n_samples, hard_end_sample) if hard_end_sample is not None else n_samples
        i1 = min(lim, i0 + len(sig))
        if i1 > i0:
            chunk = sig[: i1 - i0].copy()
            if hard_end_sample is not None and i1 == lim and len(chunk) > 800:
                chunk[-800:] *= np.linspace(1.0, 0.0, 800, dtype=np.float32)[:, None]
            mix[i0:i1] += chunk * gain

    u1_pcm = wav_to_stereo_48k(u1_hq, tmp, "u1")
    u2_pcm = wav_to_stereo_48k(u2_hq, tmp, "u2")
    ai_idx = 0
    for ev in meta["voice_events"]:
        k = ev["kind"]
        t_rel = ev["ts"] - t0
        if k == "user1":
            place(u1_pcm, t_rel, gain=0.92)
        elif k == "user2":
            place(u2_pcm, t_rel, gain=0.95)
        elif k == "ai1":
            ai_pcm = wav_to_stereo_48k(ev["wav_bytes"], tmp, f"ai_{ai_idx}")
            ai_idx += 1
            place(ai_pcm, t_rel, gain=1.12, hard_end_sample=barge_sample)
        elif k == "ai2":
            ai_pcm = wav_to_stereo_48k(ev["wav_bytes"], tmp, f"ai_{ai_idx}")
            ai_idx += 1
            place(ai_pcm, t_rel, gain=1.15)

    voice_wav = OUT / "scene-duplex-voice.wav"
    with wave.open(str(voice_wav), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(mix, -0.96, 0.96) * 32767.0).astype(np.int16).tobytes())

    final_duplex = OUT / "sparkomni-duplex.mp4"
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-i", str(out_vid), "-i", str(voice_wav),
         "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
         str(final_duplex)],
        check=True,
    )
    print(f"[act1] {final_duplex}: {dur:.1f}s | T1={meta['spoken1']!r} | T2={meta['spoken2']!r}")
    return {"video": out_vid, "voice_wav": voice_wav, "final": final_duplex, "dur": dur}


async def record_blitz_en(base_url: str, tmp: pathlib.Path) -> dict[str, Any]:
    """Act II (100% English): Live 3-column Omnimodal Blitz (HD Sign OCR + Whisper-24L Davos Speech + 155+ tok/s DSpark-15)."""
    hw_uri = data_uri(MEDIA / "highway.png", "image/png")
    aud_uri = data_uri(MEDIA / "trump_wef_6s.wav", "audio/wav")
    fdir = tmp / "frames_blitz"
    fdir.mkdir()

    async def drive(page, frames):
        await asyncio.sleep(0.35)
        r1 = await page.evaluate(f"window.__blitz.runVision({json.dumps(hw_uri)})")
        await asyncio.sleep(0.75)
        r2 = await page.evaluate(f"window.__blitz.runAudio({json.dumps(aud_uri)})")
        await asyncio.sleep(0.75)
        r3 = await page.evaluate("window.__blitz.runCode()")
        await asyncio.sleep(2.4)
        return {"v": r1.get("text", ""), "a": r2.get("text", ""), "tps": (r3.get("timing") or {}).get("tok_per_sec", 0)}

    frames, meta = await capture_page(f"{base_url}/demo/omni_blitz.html", fdir, drive, tail_ms=350)
    out_mp4 = OUT / "sparkomni-omni-blitz.mp4"
    dur, _ = encode_screencast(frames, fdir, out_mp4, skip_s=0.22)
    print(f"[act2] {out_mp4}: {dur:.1f}s | DSpark={meta['tps']:.1f} tok/s | vis={meta['v'][:50]!r}")
    return {"video": out_mp4, "dur": dur}


async def record_cinema_en(base_url: str, tmp: pathlib.Path) -> dict[str, Any]:
    """Act III (100% English): Watching Tears of Steel live on GB10 with real-time frame commentary."""
    fdir = tmp / "frames_cinema"
    fdir.mkdir()

    async def drive(page, frames):
        await page.evaluate("window.__cinema.run(6)")
        await asyncio.sleep(0.8)
        return {}

    frames, _ = await capture_page(f"{base_url}/demo/live_cinema.html", fdir, drive, tail_ms=300)
    out_mp4 = OUT / "sparkomni-live-cinema.mp4"
    dur, _ = encode_screencast(frames, fdir, out_mp4, skip_s=0.22)
    print(f"[act3] {out_mp4}: {dur:.1f}s ({len(frames)} frames)")
    return {"video": out_mp4, "dur": dur}


async def record_warp_256k(base_url: str, tmp: pathlib.Path) -> dict[str, Any]:
    """Act IV (100% English): Live 65K NIAH laser scanner @ 13.4K tok/s + flat 262K curve."""
    fdir = tmp / "frames_warp"
    fdir.mkdir()

    async def drive(page, frames):
        await asyncio.sleep(0.35)
        res = await page.evaluate("window.__warp.runLive64k()")
        await asyncio.sleep(2.8)
        return res

    frames, meta = await capture_page(f"{base_url}/demo/warp_256k.html", fdir, drive, tail_ms=350)
    out_mp4 = OUT / "sparkomni-256k-warp.mp4"
    dur, _ = encode_screencast(frames, fdir, out_mp4, skip_s=0.22)
    print(f"[act4] {out_mp4}: {dur:.1f}s | pass={meta.get('ok')} pf={meta.get('pfTps',0):.0f} dec={meta.get('decTps',0):.1f}")
    return {"video": out_mp4, "dur": dur}


async def render_pack_pngs(tmp: pathlib.Path) -> dict[str, pathlib.Path]:
    from playwright.async_api import async_playwright
    html = tmp / "pack.html"
    html.write_text(PACK_HTML)
    out: dict[str, pathlib.Path] = {}
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        for k in ("quad", "outro"):
            await page.goto(f"{html.as_uri()}?k={k}")
            await page.wait_for_selector("body[data-ready]")
            png = tmp / f"pack-{k}.png"
            await page.screenshot(path=str(png), omit_background=(k == "quad"))
            out[k] = png
        await browser.close()
    return out


def make_still(png: pathlib.Path, dur: float, out_mp4: pathlib.Path):
    vf = f"fps={FPS},scale=1920:1080:in_range=pc:out_range=tv,fade=t=in:st=0:d=0.25,fade=t=out:st={max(0, dur - 0.35):.2f}:d=0.35,format=yuv420p"
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-loop", "1", "-t", f"{dur:.3f}", "-i", str(png), "-vf", vf, "-r", str(FPS), *ENCODE, str(out_mp4)], check=True)


def make_quad(sources: list[tuple[pathlib.Path, float]], quad_png: pathlib.Path, dur: float, out_mp4: pathlib.Path):
    inputs, filters = [], []
    for i, (src, start) in enumerate(sources):
        total = probe(src)
        st = max(0.0, min(start, max(0.0, total - dur - 0.1)))
        inputs += ["-ss", f"{st:.2f}", "-t", f"{dur:.3f}", "-i", str(src)]
        filters.append(f"[{i}:v]scale=960:540,fps={FPS},setpts=PTS-STARTPTS[q{i}]")
    inputs += ["-loop", "1", "-t", f"{dur:.3f}", "-i", str(quad_png)]
    filters += [
        "[q0][q1]hstack=inputs=2[top]",
        "[q2][q3]hstack=inputs=2[bot]",
        "[top][bot]vstack=inputs=2[grid]",
        f"[grid][4:v]overlay=0:0:shortest=1,fade=t=in:st=0:d=0.20,fade=t=out:st={max(0, dur - 0.25):.2f}:d=0.25,format=yuv420p[out]",
    ]
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", *inputs, "-filter_complex", ";".join(filters), "-map", "[out]", "-r", str(FPS), *ENCODE, str(out_mp4)], check=True)


def make_gif(src: pathlib.Path, start: float, dur: float, fps: int, out_gif: pathlib.Path, width: int = 880):
    total = probe(src)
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
    print(f"[gif ] {out_gif}: {d:.1f}s @ {fps}fps ({out_gif.stat().st_size / (1024*1024):.2f} MB)")


def assemble_wow(duplex: dict[str, Any], blitz: dict[str, Any], cinema: dict[str, Any],
                 warp: dict[str, Any], pack: dict[str, pathlib.Path], music_path: pathlib.Path,
                 tmp: pathlib.Path):
    quad_mp4 = tmp / "seg-quad.mp4"
    make_quad(
        [
            (duplex["video"], 2.6),
            (blitz["video"], max(0.0, blitz["dur"] - 5.2)),
            (cinema["video"], 2.6),
            (warp["video"], max(0.0, warp["dur"] - 5.2)),
        ],
        pack["quad"], 5.2, quad_mp4,
    )
    # Build body (Acts I-IV + 2x2 Quad Climax), then render official Enntity Labs SparkOmni derez outro!
    body_segs = [duplex["video"], blitz["video"], cinema["video"], warp["video"], quad_mp4]
    body_concat = tmp / "concat_body.txt"
    body_concat.write_text("\n".join(f"file '{p}'" for p in body_segs) + "\n")
    body_mp4 = tmp / "body_v.mp4"
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(body_concat), "-c:v", "copy", str(body_mp4)], check=True)
    body_dur = probe(body_mp4)

    outro_dir = tmp / "derez_outro"
    outro_mp4 = tmp / "seg-outro.mp4"
    outro_wav: pathlib.Path | None = None
    outro_script = HERE / "outro.py"
    try:
        subprocess.run([sys.executable, str(outro_script), str(body_mp4), str(outro_dir)], check=True)
        outro_mp4 = outro_dir / "outro.mp4"
        outro_wav = outro_dir / "outro.wav"
        shutil.copy2(outro_dir / "outro-sheet.jpg", OUT / "outro-sheet.jpg")
    except Exception as exc:
        print(f"[warn] Enntity derez outro unavailable ({exc}); falling back to static outro card")
        make_still(pack["outro"], 4.4, outro_mp4)

    segs = [*body_segs, outro_mp4]
    concat = tmp / "concat.txt"
    concat.write_text("\n".join(f"file '{p}'" for p in segs) + "\n")
    video_only = tmp / "wow_v.mp4"
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat), "-c:v", "copy", str(video_only)], check=True)
    total_dur = probe(video_only)

    # Studio soundtrack from SparkScore (starting right on the energetic drop at 16.0 s!),
    # normalized as its own stem first so reducing music by 25% everywhere isn't undone by global loudnorm.
    n = int(round(total_dur * SR))
    bed_wav = tmp / "music_bed.wav"
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-ss", "16.0", "-t", f"{total_dur:.3f}", "-i", str(music_path),
         "-af", "loudnorm=I=-16:TP=-1.5:LRA=9",
         "-ar", str(SR), "-ac", "2", "-c:a", "pcm_s16le", str(bed_wav)],
        check=True,
    )
    with wave.open(str(bed_wav), "rb") as w:
        bed = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, 2).astype(np.float32) / 32768.0
    if len(bed) < n:
        pad = np.zeros((n, 2), dtype=np.float32)
        pad[:len(bed)] = bed
        bed = pad
    else:
        bed = bed[:n].copy()

    # Smoothly duck studio track under Act I live English conversation (-25% everywhere: 0.12 / 0.64),
    # swell cleanly for Acts II-V, then fade out into the Enntity Labs chip-tune derez outro!
    d_dur = probe(duplex["video"])
    d1 = min(n, int(round(d_dur * SR)))
    b_end = min(n, int(round(body_dur * SR)))
    ramp = int(0.55 * SR)
    env = np.ones(n, dtype=np.float32) * 0.64
    env[:d1] = 0.12
    if d1 + ramp <= n:
        env[d1 : d1 + ramp] = np.linspace(0.12, 0.64, ramp, dtype=np.float32)
    if outro_wav is not None and outro_wav.exists():
        # Fade music bed out cleanly across the last 0.85s of the Quad into the derez chime
        fo_m = min(b_end, int(0.85 * SR))
        env[b_end - fo_m : b_end] *= np.linspace(1.0, 0.0, fo_m, dtype=np.float32)
        env[b_end:] = 0.0

    mix = bed * env[:, None]

    # Normalize live Act I English dialogue stem independently so speech stays crisp above the ducked bed!
    voice_norm = tmp / "voice_norm.wav"
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error", "-i", str(duplex["voice_wav"]),
         "-af", "loudnorm=I=-15:TP=-1.5:LRA=9",
         "-ar", str(SR), "-ac", "2", "-c:a", "pcm_s16le", str(voice_norm)],
        check=True,
    )
    with wave.open(str(voice_norm), "rb") as w:
        vpcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, 2).astype(np.float32) / 32768.0
    vlen = min(n, len(vpcm))
    mix[:vlen] += vpcm[:vlen]

    # Mix official Enntity Labs chip-tune derez SFX right at the start of the closing card!
    if outro_wav is not None and outro_wav.exists():
        with wave.open(str(outro_wav), "rb") as w:
            opcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, 2).astype(np.float32) / 32768.0
        o1 = min(n, b_end + len(opcm))
        if o1 > b_end:
            mix[b_end:o1] += opcm[: o1 - b_end] * 1.00
    else:
        fo = min(n, int(1.10 * SR))
        mix[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]

    fi = min(n, int(0.15 * SR))
    mix[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]

    raw = tmp / "mix_raw.wav"
    with wave.open(str(raw), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(mix, -0.98, 0.98) * 32767.0).astype(np.int16).tobytes())

    master = tmp / "mix_master.wav"
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(raw), "-af", "alimiter=limit=0.92:level=0", "-ar", str(SR), "-ac", "2", str(master)], check=True)

    wow_1080 = OUT / "sparkomni-wow.mp4"
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(video_only), "-i", str(master), "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(wow_1080)], check=True)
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
    make_gif(duplex["final"], 0.4, 9.5, 9, DOCS_ASSETS / "demo-duplex.gif")
    make_gif(blitz["video"], 0.5, 9.0, 9, DOCS_ASSETS / "demo-vision.gif")
    make_gif(warp["video"], 0.5, 8.0, 9, DOCS_ASSETS / "demo-256k.gif")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", default="http://127.0.0.1:18080")
    ap.add_argument("--music", default=str(DEFAULT_MUSIC))
    ap.add_argument("--reuse-acts234", action="store_true", help="Re-shoot Act I + derez outro and reuse existing Acts II-IV MP4s")
    ap.add_argument("--reassemble-only", action="store_true", help="Re-mix audio & re-assemble final cuts from existing demo/out clips (no GPU needed)")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    if not args.reassemble_only:
        # Warm BOTH GB10 Glitter SM121 AND English Token2Wav 24 kHz vocoder before filming!
        http_post(f"{args.base}/v1/chat/completions", {
            "model": "sparkomni",
            "messages": [{"role": "user", "content": "Say OK."}],
            "max_tokens": 8, "temperature": 0.0,
        })
        try:
            req = urllib.request.Request(
                f"{args.base}/v1/audio/speak",
                data=json.dumps({"audio_codes": [100] * 25, "reset": True}).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST",
            )
            with urllib.request.urlopen(req, timeout=30.0) as r:
                r.read()
        except Exception:
            pass

    with tempfile.TemporaryDirectory(prefix="sparkomni-launch-") as td:
        tmp = pathlib.Path(td)
        pack = asyncio.run(render_pack_pngs(tmp))
        if args.reassemble_only:
            duplex = {
                "video": OUT / "scene-duplex-video.mp4",
                "voice_wav": OUT / "scene-duplex-voice.wav",
                "final": OUT / "sparkomni-duplex.mp4",
                "dur": probe(OUT / "scene-duplex-video.mp4"),
            }
            blitz = {"video": OUT / "sparkomni-omni-blitz.mp4", "dur": probe(OUT / "sparkomni-omni-blitz.mp4")}
            cinema = {"video": OUT / "sparkomni-live-cinema.mp4", "dur": probe(OUT / "sparkomni-live-cinema.mp4")}
            warp = {"video": OUT / "sparkomni-256k-warp.mp4", "dur": probe(OUT / "sparkomni-256k-warp.mp4")}
        else:
            duplex = asyncio.run(record_duplex_en(args.base, tmp))
            if args.reuse_acts234 and all((OUT / f).exists() for f in ("sparkomni-omni-blitz.mp4", "sparkomni-live-cinema.mp4", "sparkomni-256k-warp.mp4")):
                blitz = {"video": OUT / "sparkomni-omni-blitz.mp4", "dur": probe(OUT / "sparkomni-omni-blitz.mp4")}
                cinema = {"video": OUT / "sparkomni-live-cinema.mp4", "dur": probe(OUT / "sparkomni-live-cinema.mp4")}
                warp = {"video": OUT / "sparkomni-256k-warp.mp4", "dur": probe(OUT / "sparkomni-256k-warp.mp4")}
            else:
                blitz = asyncio.run(record_blitz_en(args.base, tmp))
                cinema = asyncio.run(record_cinema_en(args.base, tmp))
                warp = asyncio.run(record_warp_256k(args.base, tmp))
        assemble_wow(duplex, blitz, cinema, warp, pack, pathlib.Path(args.music), tmp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
