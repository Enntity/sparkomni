#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Enntity Labs arcade de-rez closing card for SparkOmni launch videos.

Imports the shared Enntity Labs arcade de-rez renderer (full-resolution type and
the Enntity mark de-rezzing into the Press Start 2P wordmark over chip-tune
de-rez effects) and sets it for SparkOmni at 30 fps.

    python3 demo/outro.py BODY.mp4 OUT_DIR
"""

from __future__ import annotations

import importlib.util
import os
import subprocess as sp
import sys
from pathlib import Path

from PIL import ImageDraw

HERE = Path(__file__).resolve().parent
DEFAULT_KIT = HERE.parent.parent / "sparkling" / "posts" / "lingsante-demo-kit" / "outro.py"
KIT = Path(os.environ.get("ENNTITY_OUTRO_KIT", str(DEFAULT_KIT)))

spec = importlib.util.spec_from_file_location("labs_outro", KIT)
assert spec is not None and spec.loader is not None, f"Missing outro kit: {KIT}"
o = importlib.util.module_from_spec(spec)
spec.loader.exec_module(o)

FPS = 30
TITLE, WARM, SUB = "SparkOmni", "Spark", "See, hear, speak."
FOOT_L = "github.com/Enntity/sparkomni"
FOOT_R = "SparkOmni v0.1.0    /    ONE DGX SPARK"


def build_card(video: str):
    card = o.backdrop()
    d = ImageDraw.Draw(card)
    for j, im in enumerate(o.stills(video)):
        card.paste(im, (70 + j * 256, 132))
    d.line((67, 1004, 1853, 1004), fill=(41, 51, 86), width=1)
    d.text((69, 1024), FOOT_L, font=o.font("mono", 20), fill=o.STEEL)
    d.text((1850, 1024), FOOT_R, font=o.font("mono", 20), fill=o.STEEL, anchor="rt")
    return card


def lines():
    px, big = o.font("pixel", 136), o.font("bold", 178)
    assert 78 + big.getlength(TITLE) < 1850 and 78 + px.getlength(TITLE) < 1850, "title does not fit"
    title = o.pair(
        o.layout(TITLE, big, 78, 397),
        o.layout(WARM, px, 78, 400) + o.layout(TITLE[len(WARM):], px, 78 + round(px.getlength(WARM)), 400),
    )
    sub = o.pair(
        o.layout(SUB, o.font("italic", 110), 82, 623),
        o.layout(SUB, o.font("pixel", 64), 83, 642),
    )
    logo_start = o.logo_mask(95)
    logo_end = (
        logo_start.resize((14, 16), o.Image.Resampling.BOX)
        .point(lambda v: 255 if v >= 120 else 0)
        .resize((84, 96), o.Image.Resampling.NEAREST)
    )
    wx = 83 + logo_start.width + int(95 * 0.32)
    labs = o.pair(
        o.layout("Enntity Labs", o.font("bold", 50), wx, 878),
        o.layout("Enntity Labs", o.font("pixel", 32), wx, 882),
    )
    return title, sub, labs, logo_start, logo_end


def render_outro(video: Path, out: Path) -> tuple[Path, Path]:
    out.mkdir(parents=True, exist_ok=True)
    card, parts = build_card(str(video)), lines()
    out_mp4 = out / "outro.mp4"
    out_wav = out / "outro.wav"
    enc = sp.Popen(
        [
            "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{o.W}x{o.H}", "-r", str(FPS), "-i", "-",
            "-vf", "scale=1920:1080:in_range=pc:out_range=tv,format=yuv420p",
            "-c:v", "libx264", "-profile:v", "high", "-preset", "medium", "-crf", "16",
            "-pix_fmt", "yuv420p", "-color_range", "tv", "-colorspace", "bt709",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart",
            "-an", str(out_mp4),
        ],
        stdin=sp.PIPE,
    )
    n = round(o.SECONDS * FPS)
    sheet = o.Image.new("RGB", (1500, 564))
    picks = [round(t * FPS) for t in (0.0, 0.6, 1.0, 1.4, 1.8, 3.2)]
    for j in range(n):
        im = o.frame(card, parts, j / FPS)
        if j in picks:
            k = picks.index(j)
            sheet.paste(im.resize((500, 282), o.Image.Resampling.LANCZOS), (k % 3 * 500, k // 3 * 282))
        enc.stdin.write(im.tobytes())
    enc.stdin.close()
    assert enc.wait() == 0, "ffmpeg outro encode failed"
    sheet.save(out / "outro-sheet.jpg", quality=92)
    o.sound(str(out_wav))
    return out_mp4, out_wav


if __name__ == "__main__":
    mp4, wav = render_outro(Path(sys.argv[1]), Path(sys.argv[2]))
    print(mp4, wav)
