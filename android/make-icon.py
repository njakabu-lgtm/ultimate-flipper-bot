#!/usr/bin/env python3
"""Generate the Ultimate Flipper launcher icon at every density.

The artwork is a colourful diagonal gradient with the robot mascot from the
Twemoji set (CC-BY 4.0) sitting inside a dark circuit ring.
"""

from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
RES = ROOT / "res"
ROBOT = ROOT / "assets" / "robot.png"

SIZES = {
    "mipmap-mdpi": 48,
    "mipmap-hdpi": 72,
    "mipmap-xhdpi": 96,
    "mipmap-xxhdpi": 144,
    "mipmap-xxxhdpi": 192,
}

BASE = 1024
RADIUS = 232

STOPS = [
    (0.00, (74, 222, 128)),    # green
    (0.35, (34, 211, 238)),    # cyan
    (0.68, (139, 92, 246)),    # violet
    (1.00, (244, 114, 182)),   # pink
]


def diagonal_gradient(size: int) -> Image.Image:
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - numpy ships with Termux python
        np = None

    if np is not None:
        yy, xx = np.mgrid[0:size, 0:size]
        t = (xx + yy) / (2.0 * (size - 1))
        pixels = np.zeros((size, size, 3), dtype=np.uint8)
        for index in range(len(STOPS) - 1):
            start, first = STOPS[index]
            end, second = STOPS[index + 1]
            mask = (t >= start) & (t <= end)
            local = (t[mask] - start) / (end - start)
            for channel in range(3):
                pixels[mask, channel] = (
                    first[channel] * (1 - local) + second[channel] * local
                ).astype(np.uint8)
        return Image.fromarray(pixels, "RGB").convert("RGBA")

    image = Image.new("RGBA", (size, size))
    draw = ImageDraw.Draw(image)
    for y in range(size):
        for x in range(size):
            t = (x + y) / (2.0 * (size - 1))
            for index in range(len(STOPS) - 1):
                start, first = STOPS[index]
                end, second = STOPS[index + 1]
                if start <= t <= end:
                    local = (t - start) / (end - start)
                    color = tuple(
                        int(first[c] * (1 - local) + second[c] * local)
                        for c in range(3)
                    )
                    draw.point((x, y), fill=(*color, 255))
                    break
    return image


def main() -> None:
    gradient = diagonal_gradient(BASE)

    mask = Image.new("L", (BASE, BASE), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        [0, 0, BASE - 1, BASE - 1], radius=RADIUS, fill=255
    )

    icon = Image.new("RGBA", (BASE, BASE), (0, 0, 0, 0))
    icon.paste(gradient, (0, 0), mask)

    draw = ImageDraw.Draw(icon)
    ring_box = [BASE * 0.14, BASE * 0.14, BASE * 0.86, BASE * 0.86]
    draw.ellipse(ring_box, fill=(7, 10, 15, 238))
    draw.ellipse(
        ring_box, outline=(255, 255, 255, 55), width=max(2, BASE // 128)
    )

    if ROBOT.exists():
        robot = Image.open(ROBOT).convert("RGBA")
        target = int(BASE * 0.56)
        robot = robot.resize((target, target), Image.LANCZOS)
        icon.alpha_composite(
            robot, ((BASE - target) // 2, (BASE - target) // 2 - BASE // 64)
        )

    icon.save(ROOT / "icon-512.png")
    icon.resize((512, 512), Image.LANCZOS).save(ROOT / "icon-512.png")

    for folder, size in SIZES.items():
        out = RES / folder
        out.mkdir(parents=True, exist_ok=True)
        icon.resize((size, size), Image.LANCZOS).save(out / "ic_launcher.png")
        print(f"{out / 'ic_launcher.png'}  {size}x{size}")


if __name__ == "__main__":
    main()
