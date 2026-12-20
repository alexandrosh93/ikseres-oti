"""The seven-second Kouponaki greeting. No other captions or end card."""

import json
import math
import sys
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from make_pafos import ROOT, render, sheet
from make_video import FPS, H, W, ease, ease_out, place
from pafos_graphics import flare
from wishes_audio import mix

ART = ROOT / "posts/christmas_wishes"
OUT = ROOT.parent / "videos/hxeres_oti_christmas_wishes.mp4"
CONFIG = ROOT / "configs/christmas_wishes.json"
PI = math.pi
SIN = math.sin
COS = math.cos
GOLD = (255, 209, 111)
CREAM = (255, 250, 220)


def foil(s, sz):
    # A thin metallic bevel, based on the distance to the edges of the glyphs.
    face = ImageFont.truetype(str(ROOT / "fonts/GentiumPlus-BoldItalic.ttf"), sz * 2)
    l, t, r, b = face.getbbox(s)
    a = Image.new("L", (r - l + 44, b - t + 44))
    ImageDraw.Draw(a).text((22 - l, 22 - t), s, font=face, fill=255)
    a = a.resize((a.width // 2, a.height // 2), Image.Resampling.LANCZOS)
    y, x = np.mgrid[: a.height, : a.width].astype("f")
    relief = cv2.GaussianBlur(np.float32(a) / 255, (9, 9), 1.8)
    dy, dx = np.gradient(relief)
    bevel = -(dy + 0.59 * dx) * 230
    v = (y - 8) / (a.height - 16) + 0.028 * np.sin(0.018 * x)
    pal = np.array(
        [
            [253, 216, 139],
            [255, 253, 216],
            [255, 222, 146],
            [248, 184, 81],
            [255, 240, 179],
            [255, 204, 107],
        ]
    )
    rgb = np.stack([np.interp(v, [0, 0.21, 0.45, 0.57, 0.79, 1], p) for p in pal.T], 2)
    level = bevel + np.random.default_rng(42).normal(0, 3.8, x.shape)
    base = np.clip(rgb + level[:, :, None], 0, 255).astype("f")
    shadow = Image.new("RGBA", a.size, (10, 12, 6))
    shadow.putalpha(a.filter(ImageFilter.GaussianBlur(4.5)))
    back = Image.new("RGBA", a.size, (126, 70, 21))
    back.putalpha(a)
    out = Image.new("RGBA", a.size)
    out.alpha_composite(shadow, (1, 6))
    out.alpha_composite(back, (0, 2))

    def frame(progress):
        band = x / a.width + 0.12 * y / a.height - progress
        swath = np.exp(-((band / 0.084) ** 2)) * 0.82
        rgb = base + (255 - base) * swath[:, :, None]
        fg = Image.fromarray(np.uint8(rgb))
        fg.putalpha(a)
        im = out.copy()
        im.alpha_composite(fg)
        return im

    return frame


@lru_cache(40)
def particle(radius, bright):
    size = radius * 6 + 5
    y, x = np.mgrid[:size, :size].astype("f") - size // 2
    distance = (x * x + y * y) / (radius * radius)
    a = 0.66 * np.exp(-distance * 1.22) + 0.34 * np.exp(-distance * 0.29)
    im = Image.new("RGBA", (size, size), CREAM if bright else (241, 252, 255))
    im.putalpha(Image.fromarray(np.uint8(a * 255)))
    return im


def glitter(fr, x, y, rad, alpha=1):
    if rad < 1 or alpha < 0.02:
        return
    g = flare(203, 203, (255, 197, 72))
    place(fr, g, x, y, rad / 29, alpha * 0.625)
    s = round(rad * 3) + 1
    im = Image.new("RGBA", (s * 2, s * 2))
    d = ImageDraw.Draw(im)
    for i in range(8):
        angle = i * PI / 4
        dx, dy = COS(angle), SIN(angle)
        r = rad * (1.64 if i % 4 == 2 else 0.93 if i % 2 == 0 else 0.44)
        w = rad * (0.093 if i % 2 == 0 else 0.055)
        d.polygon(
            [
                (s - w * dy, s + w * dx),
                (s + r * dx, s + r * dy),
                (s + w * dy, s - w * dx),
            ],
            CREAM,
        )
    r = rad * 0.148
    d.ellipse((s - r, s - r, s + r, s + r), (255, 255, 255))
    place(fr, im, x, y, 1, alpha)


def ornament(fr, t):
    # Fine gold rules flanking the first word.
    q = ease_out(t / 0.82)
    d = ImageDraw.Draw(fr)
    for side in (-1, 1):
        cx = 540 + side * 292
        r = 95 * (0.3 + 0.7 * q)
        d.polygon(
            [
                (cx, 346),
                (cx + r * 0.51 * side, 344),
                (cx + r * side, 346),
                (cx + r * 0.51 * side, 348),
            ],
            GOLD,
        )
        glitter(fr, cx - 18 * side, 346, 10 + 2 * SIN(3 * t + side), 0.93)
    glitter(fr, 540, 184, 23 + 5 * SIN(2 * PI * t / 3.5))
    for i in (-1, 1):
        glitter(fr, 540 + 34 * i, 184 + 10 * i, 5.5, 0.9)


class Wishes:
    def __init__(self):
        self.cfg = json.loads(CONFIG.read_text())
        self.total = self.cfg["duration"]
        self.plate = cv2.cvtColor(
            cv2.imread(str(ART / "ground.png")), cv2.COLOR_BGR2RGBA
        )
        self.mark = Image.open(ROOT / "assets/kouponaki_logo.png").convert("RGBA")
        self.top = foil("Καλά", 194)
        self.second = foil("Χριστούγεννα!", 148)
        rng = np.random.default_rng(251225)
        self.flakes = [
            (
                rng.uniform(-20, 1100),
                rng.uniform(-20, 1940),
                rng.uniform(0, 1),
                rng.uniform(0, 2 * PI),
            )
            for _ in range(204)
        ]

    def snow(self, fr, t):
        for i, (x, y, z, phi) in enumerate(self.flakes):
            dx = (
                x + (12 + 24 * z) * SIN(0.92 * t + phi) - t * (7 + z * 13) + 50
            ) % 1180 - 50
            dy = (y + (44 + 174 * z * z) * t + 50) % 2020 - 50
            r = round(1.09 + 3.1 * z * z)
            alpha = (0.42 + 0.45 * z) * (0.71 + 0.24 * SIN(2.16 * t + phi))
            if 74 < dx < 1002 and 221 < dy < 781:
                alpha *= 0.31
            if (dx - 525) ** 2 + (0.87 * (dy - 1301)) ** 2 < 382**2:
                alpha *= 0.39
            if i % 15 == 1:
                r += 6
                alpha *= 0.55
            place(fr, particle(r, i % 4 == 0), dx, dy, 1, alpha)

    def frame(self, n):
        t = n / FPS
        h, w = self.plate.shape[:2]
        travel = 0.5 - 0.5 * COS(2 * PI * t / self.total)
        k = max(W / w, H / h) * (1.003 + 0.041 * travel)
        left = (W - k * w) * 0.452
        top = (H - k * h) * 0.69
        v = cv2.warpAffine(
            self.plate,
            np.float32([[k, 0, left], [0, k, top]]),
            (W, H),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        fr = Image.fromarray(v)

        def point(x, y):
            return left + k * x, top + k * y

        for i, (x, y) in enumerate([(49, 790), (891, 790)]):
            p = 0.26 + 0.14 * SIN(2.39 * t + i)
            place(fr, flare(335, 304, (255, 235, 173)), *point(x, y), 1, p)
        # Multiple depths of snowfall. Highlights are fixed to the lights on the pitch.
        self.snow(fr, t)
        lights = [
            (15, 1383),
            (82, 1426),
            (215, 1487),
            (303, 1544),
            (458, 1548),
            (625, 1502),
            (803, 1478),
            (924, 1384),
        ]
        for i, (x, y) in enumerate(lights):
            q = 0.5 + 0.5 * COS(2 * PI * t / 2.57 - i * 1.48)
            place(
                fr,
                flare(114, 114, (255, 191, 47)),
                *point(x, y),
                0.72 + 0.65 * q,
                0.49 * q,
            )
            glitter(fr, *point(x, y), 19 * q**6)
        for i, (x, y) in enumerate(
            [
                (75, 1036),
                (915, 976),
                (207, 954),
                (653, 1322),
                (446, 1156),
                (800, 978),
                (302, 1068),
                (80, 927),
                (362, 1282),
                (902, 904),
            ]
        ):
            u = (t * 0.303 + 0.331 * i) % 1
            q = SIN(PI * min(1, u / 0.28)) ** 3
            glitter(fr, *point(x, y), q * (19 if i % 3 else 30))
        ornament(fr, t)
        # The greeting is fully legible before the spoken line starts.
        p = ease_out(t / 0.79)
        q = ease_out((t - 0.05) / 0.93)
        a = (t - 0.34) / 1.45
        b = (t - 0.85) / 1.48 if t < 4 else (t - 4.27) / 1.81
        place(
            fr, self.top(a), 540, 339 + 20 * (1 - p), 0.948 + 0.052 * p, 0.91 + 0.09 * p
        )
        place(
            fr,
            self.second(b),
            540,
            538 + 39 * (1 - q),
            0.924 + 0.076 * q,
            0.8 + 0.2 * q,
        )
        fade = ease((t - 1.71) / 0.716)
        place(
            fr,
            self.mark,
            540,
            718 + 27 * (1 - fade),
            (0.89 + 0.11 * fade) * 418 / self.mark.width,
            fade,
        )
        for x, y, at, r in [
            (409, 283, 0.827, 17),
            (477, 495, 1.64, 16),
            (937, 483, 2.24, 21),
            (385, 701, 2.50, 13),
            (218, 506, 4.619, 17),
            (716, 487, 5.671, 20),
        ]:
            v = (t - at) / 0.67 + 0.5
            if 0 < v < 1:
                glitter(fr, x, y, r * SIN(PI * v) ** 3)
        return fr.convert("RGB")


if __name__ == "__main__":
    edit = Wishes()
    if "--preview" in sys.argv:
        sheet(edit, [0, 1.46, 2.48, 5.22], ROOT / ".cache/wishes.jpg", cols=4)
    else:
        render(edit, OUT, mix, gain=1.82)
