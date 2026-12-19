"""Kouponaki • The next two seats.  python make_christmas.py [--preview]"""

import bisect
import json
import math
import sys
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from christmas_art import (
    ART,
    CREAM,
    GOLD,
    SMOKE,
    album,
    flare,
    flourish,
    font,
    say,
    star,
    tickets,
)
from christmas_music import mix
from make_pafos import ROOT, render, sheet
from make_video import FPS, H, W, ease, ease_out, place

CFG = ROOT / "configs/christmas.json"
OUT = ROOT.parent / "videos/hxeres_oti_christmas.mp4"
GRIDS = {
    "childhood": ["young", "parcel", "eyes", "hands"],
    "reunion": ["adult", "dad", "gate", "seats"],
    "sundays": ["cheer", "work", "empty", "wrap"],
}
HIGHLIGHTS = {
    "young": [(0.698, 0.188), (0.59, 0.43), (0.805, 0.047), (0.19, 0.727)],
    "adult": [(0.625, 0.081), (0.481, 0.388), (0.547, 0.506), (0.754, 0.33)],
    "parcel": [(0.301, 0.127), (0.462, 0.51), (0.774, 0.127), (0.76, 0.652)],
    "eyes": [(0.374, 0.28), (0.66, 0.286), (0.028, 0.262), (0.906, 0.46)],
    "hands": [(0.324, 0.11), (0.65, 0.23), (0.439, 0.48)],
    "gate": [(0.316, 0.11), (0.713, 0.17), (0.544, 0.475)],
    "seats": [(0.117, 0.13), (0.906, 0.127), (0.51, 0.413)],
    "dad": [(0.858, 0.113), (0.196, 0.184), (0.098, 0.436), (0.716, 0.088)],
    "cheer": [(0.388, 0.031), (0.872, 0.11), (0.229, 0.025)],
    "work": [(0.932, 0.421)],
    "empty": [(0.287, 0.33)],
    "wrap": [(0.296, 0.115), (0.684, 0.087), (0.534, 0.469)],
}


@lru_cache(3)
def page(name):
    return cv2.cvtColor(cv2.imread(str(ART / (name + ".png"))), cv2.COLOR_BGR2RGB)


@lru_cache(19)
def still(key):
    source = {"album": "wrap", "tickets": "parcel", "end": "seats"}.get(key, key)
    pg = next(k for k in GRIDS if source in GRIDS[k])
    q = GRIDS[pg].index(source)
    raw = page(pg)
    h, w = raw.shape[0] // 2, raw.shape[1] // 2
    x, y = (q % 2) * w, (q // 2) * h
    im = raw[y + 4 : y + h - 4, x + 4 : x + w - 4]
    if key in ["album", "tickets", "end"]:
        im = cv2.GaussianBlur(im, (0, 0), 7.6 if key != "end" else 12)
        im = cv2.addWeighted(
            im, 0.48 if key == "tickets" else 0.34, np.full_like(im, SMOKE), 0.66, 0
        )
    return im


@lru_cache(2)
def veil(cold):
    y, x = np.mgrid[:H, :W].astype("f")
    a = np.interp(
        y,
        [0, 160, 301, 665, 902, 1095, 1215, 1320, 1420, H],
        [0.88, 0.27, 0.005, 0.006, 0.02, 0.22, 0.555, 0.868, 1, 1],
    )
    a = 1 - (1 - a) * (1 - 0.18 * ((x - 539) / 540) ** 2)
    arr = np.zeros((H, W, 3), "f") + [4, 17, 20]
    for dx, dy, col, r in [
        (957, 1310, [22, 21, 5], 147000),
        (105, 1430, [4, 22, 18], 127000),
        (210, 1850, [81, 18, 3] if not cold else [0, 20, 36], 132000),
        (961, 2004, [15, 35, 21], 179000),
    ]:
        arr += np.exp(-((x - dx) ** 2 + (y - dy) ** 2) / r)[:, :, None] * col
    arr += np.random.default_rng(16).normal(0, 1.35, (H, W, 1))
    return Image.fromarray(np.dstack((arr.clip(0, 255), 255 * a)).astype("uint8"))


@lru_cache(10)
def blob(r, color):
    im = Image.new("RGBA", (r * 2 + 16, r * 2 + 16))
    d = ImageDraw.Draw(im)
    d.ellipse(
        (9, 9, 2 * r + 7, 2 * r + 7),
        fill=color + (164,),
        outline=color + (235,),
        width=2,
    )
    return im.filter(ImageFilter.GaussianBlur(min(13, r * 0.26 + 0.6)))


def glints(fr, t, key, rect):
    x, y, w, h = rect
    for j, (sx, sy) in enumerate(HIGHLIGHTS.get(key, ())):
        xx, yy = x + w * sx, y + h * sy
        k = (0.5 + 0.5 * math.sin(3.12 * t + j * 4.2)) ** 3
        v = 0.85 if key not in ("work", "empty", "eyes") else 0.24
        place(
            fr,
            flare(292, 292, (255, 183, 67)),
            xx,
            yy,
            0.85 + k * 0.32,
            (0.19 + k * 0.52) * v,
        )
        if k > 0.2 and key not in ("work", "eyes", "empty"):
            star(ImageDraw.Draw(fr), xx, yy, k * 17, CREAM, 1.53)


def atmosphere(fr, t, key):
    # Foreground circles of confusion with independent speeds and focal planes.
    mellow = key in ("work", "empty")
    for j in range(32):
        side = j % 2
        y = ((j * 353 - 34 * t * (0.55 + (j % 8) * 0.16) + 200) % 2320) - 200
        x = 6 + ((j * 111) % 171) + 66 * math.sin(j + t * 0.34)
        if side:
            x = W - x
        if 1100 < y < 1610 and x > 92 and x < 985:
            continue
        r = [5, 14, 39, 26, 8, 66, 8, 19][j % 8]
        c = (
            [(255, 213, 122), (249, 175, 63), (255, 114, 52), (247, 242, 179)][j % 4]
            if not mellow
            else (175, 205, 232)
        )
        alpha = (0.22 + 0.143 * math.cos(j * 2.7 + t * 1.24)) * (0.4 if mellow else 1)
        place(fr, blob(r, c), x, y, 1, alpha)
    d = ImageDraw.Draw(fr)
    for j in range(67):
        x = (j * 439 + 36 * math.sin(t * 0.49 + j * 73)) % W
        y = (j * 255.37 + 177 - t * (12 + j % 23)) % H
        if 155 < x < 934 and 290 < y < 1600 and key not in ("end", "album", "tickets"):
            continue
        b = math.sin(t * (0.4 + j % 4 * 0.15) + j * 3.86) ** 10
        if b < 0.045:
            continue
        if j % 7 == 0:
            star(d, x, y, 7 * b, CREAM)
        else:
            r = 2.1 * b
            d.ellipse((x - r, y - r, x + r, y + r), fill=(234, 194, 122))


def rain(fr, t, mapping):
    # Rain streaks are confined to the painted window behind the son.
    x, y, w, h = mapping
    im = Image.new("RGBA", (W, 1030))
    d = ImageDraw.Draw(im)
    for j in range(205):
        sx = (j * 0.61803398) % 1
        sy = (j * 0.33 + t * (0.083 + ((j * 7) % 21) * 0.021)) % 0.69
        if sy > 0.18 and 0.17 < sx < 0.67:
            continue
        if sy > 0.39 and sx < 0.846:
            continue
        if sx > 0.81 and sy > 0.28:
            continue
        xx = x + w * sx
        yy = y + h * sy
        a = int(85 * (0.5 + 0.5 * math.sin(j + t * 2)))
        d.line(
            (xx, yy, xx - 2, yy + 22 + (j % 5) * 7), fill=(186, 213, 246, a), width=2
        )
    fr.alpha_composite(im)


def backdrop(shot, duration, u, t):
    _, key, z0, z1, fx, fy, _ = shot
    img = still(key)
    h, w = img.shape[:2]
    q = max(0, min(1, u / duration))
    f = 0.26 * ease(q) + 0.74 * q
    z = z0 + (z1 - z0) * f
    if key in ["album", "end", "tickets"]:
        z *= 1.43
    k = W / w * z
    x = max(W - w * k, min(0, 540 - fx * w * k + 17 * math.sin(u * 0.75)))
    y = min(0, max(1420 - h * k, 550 - fy * h * k + 21 * (1 - f)))
    data = cv2.warpAffine(
        img,
        np.float32([[k, 0, x], [0, k, y]]),
        (W, 1424),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    fr = Image.new("RGBA", (W, H), SMOKE)
    fr.paste(Image.fromarray(data), (0, 0))
    if key == "work":
        rain(fr, t, (x, y, k * w, k * h))
    glints(fr, t, key, (x, y, k * w, k * h))
    fr.alpha_composite(veil(key in ("work", "empty")))
    return fr


def memory(fr, t):
    # Intermittent dust, grain and gate weave for the early Sundays.
    rng = np.random.default_rng(round(t * 21) + 1)
    lay = Image.new("RGBA", (W, 1390))
    d = ImageDraw.Draw(lay)
    for j in range(90):
        x = rng.integers(10, 1060)
        y = rng.integers(34, 1360)
        d.ellipse(
            (x, y, x + 2, y + 2), fill=(255, 231, 168, int(rng.integers(32, 115)))
        )
    if int(t * 5) % 4 != 2:
        for j in [65, 968]:
            x = int(j + 3 * math.sin(t * 7) + rng.normal())
            d.line(
                (x, 108, x, 1323),
                fill=(252, 228, 176, int(rng.integers(10, 41))),
                width=2,
            )
    fr.alpha_composite(lay)
    place(
        fr, flare(477, 1172, (246, 110, 24)), 20, 690, 1, 0.22 + 0.1 * math.sin(t * 4.9)
    )


@lru_cache(150)
def line(s, style, idx):
    # Lock the letter positions as light passes from one spoken word to the next.
    size, f = {0: (74, 0), 1: (124, 1), 3: (161, 1)}[style]
    face = font(size, f)
    width = face.getlength(s)
    if width > 895:
        size = round(size * 895 / width)
        face = font(size, f)
        width = face.getlength(s)
    words = s.split()
    gap = face.getlength(" ")
    im = Image.new("RGBA", (int(width + 68), int(size * 1.68) + 28))
    d = ImageDraw.Draw(im)
    x = 33
    y = round(size * 1.14) + 7
    d.text((x, y + 5), s, font=face, anchor="ls", fill=(0, 8, 11, 245), stroke_width=5)
    im = im.filter(ImageFilter.GaussianBlur(9))
    d = ImageDraw.Draw(im)
    for j, word in enumerate(words):
        c = GOLD if j == idx or style == 3 else CREAM
        d.text((x, y), word, font=face, anchor="ls", fill=c)
        x += face.getlength(word) + gap
    return im


def caption(fr, t, row):
    start, end, s, style, times = row
    if not start <= t < end:
        return
    q = ease_out((t - start) / 0.203)
    a = ease_out((t - start + 0.039) / 0.135) * ease_out((end - t) / 0.119)
    active = max(0, bisect.bisect_right(times, t + 0.018) - 1)
    if style == 2:
        first, last = s.split("|")
        k = len(first.split())
        place(fr, line(first, 0, active), 540, 1307 + 16 * (1 - q), 0.96, a)
        p = ease_out((t - times[k] + 0.09) / 0.235)
        place(
            fr,
            line(last, 1, active - k),
            540,
            1437 + 18 * (1 - p),
            0.97 + 0.03 * p,
            a * p,
        )
    elif style < 4:
        place(fr, line(s, style, active), 540, 1370 + 26 * (1 - q), 0.96 + 0.04 * q, a)
    elif style == 4:
        say(
            fr, "Καλά", 540, 1224 + 13 * (1 - q), 111, CREAM, 1, op=a, z=0.96 + 0.04 * q
        )
        p = ease_out((t - 48.12) / 0.35)
        say(
            fr,
            "Χριστούγεννα",
            540,
            1366 + 21 * (1 - p),
            147,
            GOLD,
            1,
            940,
            a * p,
            0.95 + 0.05 * p,
        )
    else:
        say(fr, "από το Κουπονάκι!", 540, 1513 + 14 * (1 - q), 60, CREAM, 0, op=a)
    if style < 4:
        flourish(fr, 1544, 159, 0.85 * min(1, (t + 0.02) * 5))


def ending(fr, u, logo):
    q = ease_out(u / 0.65)
    place(fr, logo, 540, 470, 1.0 + 0.04 * q, q)
    flourish(fr, 614, 216, q)
    for j, (s, y, sz, c, f) in enumerate(
        [
            ("Εσένα ποιος", 782, 131, CREAM, 1),
            ("σε πήρε πρώτη φορά", 944, 97, CREAM, 2),
            ("γήπεδο;", 1131, 183, GOLD, 1),
        ]
    ):
        v = ease_out((u - 0.17 - j * 0.13) / 0.54)
        say(fr, s, 540, y + 39 * (1 - v), sz, c, f, 887, v, 0.98 + 0.02 * v)
    v = ease_out((u - 0.84) / 0.45)
    flourish(fr, 1315, 176, v)
    say(fr, "Γράψε μας στα σχόλια", 540, 1432, 57, CREAM, 0, op=v)
    say(fr, "και κάνε follow στο Kouponaki", 540, 1517, 47, GOLD, 0, op=v)


class Christmas:
    def __init__(self):
        self.cfg = json.loads(CFG.read_text())
        self.total = self.cfg["duration"]
        self.opening = self.cfg["opening"]
        self.lead_frames = round(self.opening["seconds"] * FPS)
        self.shots = self.cfg["shots"]
        self.cuts = [a[0] for a in self.shots] + [self.total - self.opening["seconds"]]
        self.logo = Image.open(ROOT / "assets/kouponaki_logo.png").convert("RGBA")
        self.rows = self.cfg["captions"]
        for _, _, s, _, tm in self.rows:
            assert len(s.replace("|", " ").split()) == len(tm)

    def scene(self, i, t):
        shot = self.shots[i]
        key = shot[1]
        u = t - shot[0]
        fr = backdrop(shot, self.cuts[i + 1] - self.cuts[i], u, t)
        if key == "album":
            album(fr, u, self.cfg["credits"])
        elif key == "tickets":
            tickets(fr, u)
        elif key == "end":
            ending(fr, u, self.logo)
        elif (3.17 < t < 18.96) or (40.68 < t < 42.1):
            memory(fr, t)
        return fr

    def cold_open(self, n):
        # The flash of childhood resolves into the adult walk to the same gates.
        beats = self.opening["beats"]
        starts = [round(row[0] * FPS) for row in beats] + [self.lead_frames]
        i = bisect.bisect_right(starts, n) - 1
        t = n / FPS
        u = (n - starts[i]) / FPS
        duration = (starts[i + 1] - starts[i]) / FPS
        _, key, words, z0, z1, fx, fy = beats[i]
        fr = backdrop([0, key, z0, z1, fx, fy, 0], duration, u, t)
        if i < 2:
            memory(fr, t)
        atmosphere(fr, t, key)
        place(fr, self.logo, 230, 130, 0.554)
        q = ease_out(u / 0.19)
        op = ease_out((duration - u) / 0.087)
        if i < 2:
            say(
                fr,
                words,
                540,
                1328 + 26 * (1 - q),
                224,
                GOLD,
                1,
                890,
                op,
                0.92 + 0.08 * q,
            )
        else:
            begin, end = words.split()
            say(
                fr,
                begin,
                540,
                1200 + 16 * (1 - q),
                153,
                CREAM,
                1,
                860,
                op,
                0.93 + 0.07 * q,
            )
            hit = ease_out((u - 0.17) / 0.16)
            say(
                fr,
                end,
                540,
                1380 + 27 * (1 - hit),
                210,
                GOLD,
                1,
                885,
                op * hit,
                0.87 + 0.13 * hit,
            )
        flourish(fr, 1555, 188, op)
        if i:
            # One brief amber light leak across the left edge on each cut.
            place(
                fr,
                flare(924, 1730, (255, 170, 57)),
                93 + u * 1300,
                700,
                1,
                0.50 * math.exp(-18 * u),
            )
        return fr.convert("RGB")

    def frame(self, n):
        if n < self.lead_frames:
            return self.cold_open(n)
        t = (n - self.lead_frames) / FPS
        i = bisect.bisect_right(self.cuts, t) - 1
        fr = self.scene(i, t)
        # Match the two envelopes, then the children's and parents' expressions.
        for k in [i, i + 1]:
            if k <= 0 or k >= len(self.shots):
                continue
            d = self.shots[k][-1]
            dt = t - self.cuts[k]
            if abs(dt) < d / 2:
                p = ease(0.5 + dt / d)
                if dt < 0:
                    fr = Image.blend(fr, self.scene(k, t), p)
                else:
                    fr = Image.blend(self.scene(k - 1, t), fr, p)
                if k not in [8, 9, 14, 17, 18]:
                    b = math.cos(math.pi * dt / d) ** 2
                    place(
                        fr,
                        flare(1320, 2060, (255, 167, 61)),
                        540 + dt / d * 2030,
                        781,
                        1,
                        b * 0.52,
                    )
                break
        atmosphere(fr, t, self.shots[i][1])
        if i < 18:
            place(fr, self.logo, 230, 130, 0.554, ease_out((50.37 - t) / 0.46))
        for row in self.rows:
            if row[0] <= t < row[1]:
                caption(fr, t, row)
        if t > 54.16:
            fr = Image.blend(
                fr, Image.new("RGBA", fr.size, SMOKE), 1.0 * ease((t - 54.16) / 0.54)
            )
        return fr.convert("RGB")


if __name__ == "__main__":
    (ROOT / ".cache").mkdir(exist_ok=True)
    edit = Christmas()
    if "--preview" in sys.argv:
        sheet(
            edit,
            [0, 0.5, 1.08, 1.70, 2.1]
            + [
                t + edit.opening["seconds"]
                for t in [
                    0.89,
                    2.81,
                    4.24,
                    6.11,
                    7.77,
                    9.52,
                    11.86,
                    14.18,
                    16.75,
                    18.3,
                    19.5,
                    21.64,
                    22.94,
                    24.5,
                    26.31,
                    29.88,
                    31.54,
                    33.42,
                    34.92,
                    36.4,
                    37.88,
                    39.36,
                    41.51,
                    42.96,
                    43.59,
                    44.38,
                    45.21,
                    46.84,
                    49.82,
                    53.35,
                ]
            ],
            ROOT / ".cache/december.jpg",
            cols=5,
        )
    else:
        render(edit, OUT, mix, gain=1.0)
