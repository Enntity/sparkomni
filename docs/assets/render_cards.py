#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Render the SparkOmni arcade repo banner and GitHub social preview from cards.html.

    python3 docs/assets/render_cards.py

Writes banner.png (README hero, 2172 x 724), social-preview.png (1280 x 640),
and social-preview.jpg next to this file.
"""

import asyncio
import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
CARDS = {"banner": (2172, 724), "social": (1280, 640)}


async def render():
    from playwright.async_api import async_playwright

    async with async_playwright() as p:
        browser = await p.chromium.launch()
        for card, (w, h) in CARDS.items():
            page = await browser.new_page(viewport={"width": w, "height": h})
            await page.goto(f"{(HERE / 'cards.html').as_uri()}?card={card}")
            await page.wait_for_selector("body[data-ready]")
            problems = await page.evaluate("document.body.dataset.problems")
            if problems:
                print(f"WARN {card}: {problems}")
            out = HERE / ("banner.png" if card == "banner" else "social-preview.png")
            await page.screenshot(path=str(out))
            print(out)
        await browser.close()


def main():
    asyncio.run(render())
    png, jpg = HERE / "social-preview.png", HERE / "social-preview.jpg"
    subprocess.run(
        [
            sys.executable, "-c",
            "import sys; from PIL import Image; Image.open(sys.argv[1]).convert('RGB').save(sys.argv[2], quality=92)",
            str(png), str(jpg),
        ],
        check=True,
    )
    print(jpg, os.path.getsize(jpg), "bytes")


if __name__ == "__main__":
    main()
