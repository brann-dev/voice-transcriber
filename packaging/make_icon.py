#!/usr/bin/env python3
"""Draw the app's icon (the blue circle and white microphone of the tray and the page) as files.

    python packaging/make_icon.py FOLDER    ->  FOLDER/icon.ico, FOLDER/icon.png

Needs Pillow, which the build has for the tray icon anyway.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw


def draw(size: int = 1024) -> Image.Image:
    unit = size / 64.0                      # the drawing is laid out on a 64-unit square, as in launcher.py

    def box(*values: float) -> tuple[int, ...]:
        return tuple(round(value * unit) for value in values)

    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    pen = ImageDraw.Draw(image)
    white = (255, 255, 255, 255)
    stroke = round(4 * unit)
    pen.ellipse(box(2, 2, 62, 62), fill=(37, 99, 235, 255))
    pen.rounded_rectangle(box(25, 13, 39, 37), radius=round(7 * unit), fill=white)
    pen.arc(box(18, 22, 46, 46), start=0, end=180, fill=white, width=stroke)
    pen.line(box(32, 46, 32, 53), fill=white, width=stroke)
    pen.line(box(24, 53, 40, 53), fill=white, width=stroke)
    return image


def main() -> None:
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else ".build-assets")
    folder.mkdir(parents=True, exist_ok=True)
    big = draw()
    big.resize((512, 512), Image.LANCZOS).save(folder / "icon.png")
    big.resize((256, 256), Image.LANCZOS).save(
        folder / "icon.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print(f"icon written to {folder}")


if __name__ == "__main__":
    main()
