#!/usr/bin/env python3
"""Describe a DS screenshot using a vision model (Gemini) or tesseract OCR.

Host-side helper: reads a PNG (e.g. saved by src/probe.py into tests/scr/)
and returns a text description — used to navigate the game autonomously.

Usage:
    python3 dev/screen.py tests/scr/menu.png [--ocr] [--q "specific question"]
Reads GEMINI_API_KEY from env or ../.env.local.
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        envf = HERE.parent / ".env.local"
        if envf.is_file():
            for line in envf.read_text().splitlines():
                if line.startswith("GEMINI_API_KEY="):
                    key = line.split("=", 1)[1].strip()
    return key


MODELS = ("gemini-2.5-flash-preview", "gemini-2.0-flash", "gemini-3-flash-preview")


def describe(img: Path, question: str) -> str:
    import google.genai as g

    from PIL import Image

    key = _load_key()
    if not key:
        raise SystemExit("GEMINI_API_KEY not found (env or .env.local)")
    im = Image.open(img).convert("RGB")
    big = im.resize((im.width * 3, im.height * 3), Image.LANCZOS)
    buf = io.BytesIO()
    big.save(buf, format="PNG")
    client = g.Client(api_key=key)
    last = None
    for model in MODELS:
        try:
            resp = client.models.generate_content(
                model=model,
                contents=[
                    question,
                    {"inline_data": {"mime_type": "image/png", "data": buf.getvalue()}},
                ],
            )
            return (resp.text or "").strip()
        except Exception as e:  # quota/404/rate-limit -> try next model
            last = e
    raise last


def ocr(img: Path) -> str:
    """Tesseract fallback (host has tesseract). Upscale 3x for the DS pixel font."""
    from PIL import Image

    im = Image.open(img).convert("L")
    big = im.resize((im.width * 3, im.height * 3), Image.NEAREST)
    tmp = Path("/tmp") / f"screen_{img.stem}.png"
    big.save(tmp)
    out = subprocess.run(
        ["tesseract", str(tmp), "stdout", "--psm", "6"], capture_output=True, text=True
    )
    return out.stdout.strip()


def main() -> int:
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return 1
    img = Path(args[0])
    if not img.is_file():
        print(f"not found: {img}", file=sys.stderr)
        return 1
    q = (
        "This is a Pokemon Mystery Dungeon: Explorers of Sky Nintendo DS screenshot "
        "(top screen on top, bottom screen below). Describe EXACTLY what is visible: "
        "all text (quote it verbatim), menu options with cursor position, dialogue, "
        "and the current game screen context. Be precise and complete."
    )
    if "--q" in args:
        q = args[args.index("--q") + 1]
    if "--ocr" in args:
        print(ocr(img))
        return 0
    try:
        print(describe(img, q))
    except Exception as e:  # fall back to OCR
        print(f"[screen] vision failed ({e}); falling back to OCR", file=sys.stderr)
        print(ocr(img))
    return 0


if __name__ == "__main__":
    sys.exit(main())
