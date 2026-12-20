"""Christmas double booking. Run python make_christmas_derby.py [--preview]."""

import bisect
import json
import math
import sys
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from christmas_art import card, star, ticket
from derby_music import mix
from make_hybrid import Hybrid
from make_pafos import ROOT, bigball, render, sheet
from make_video import FPS, H, Intro, W, ease, ease_out, ease_out_back, place
from pafos_graphics import flare, font, say, tag, title

ART = ROOT / "posts/christmas_derby"
OUT = ROOT.parent / "videos/hxeres_oti_christmas_derby.mp4"
CONFIG = ROOT / "configs/christmas_derby.json"
INK = (6, 30, 42)
GOLD = (255, 216, 51)
CREAM = (255, 252, 226)
MINT = (57, 244, 204)
RED = (237, 37, 47)
PI = math.pi
SIN = math.sin
COS = math.cos

# Each source is an original 2x2 sheet. Camera settings refer to a single panel.
# index, centre of interest, starting and ending magnification, lower colour.
CAMERA = {
    "call": (0, 0.57, 0.34, 1.30, 1.033, 0),
    "wrap": (8, 0.50, 0.53, 1.035, 1.225, 1),
    "give": (1, 0.48, 0.54, 1.08, 1.015, 0),
    "laugh": (9, 0.41, 0.30, 1.02, 1.19, 1),
    "dad": (2, 0.62, 0.40, 1.18, 1.015, 0),
    "surprise": (3, 0.50, 0.34, 1.21, 1.005, 1),
    "score": (3, 0.50, 0.32, 1.024, 1.12, 0),
    "kitchen": (4, 0.41, 0.59, 1.01, 1.12, 1),
    "mom": (4, 0.60, 0.28, 1.34, 1.07, 0),
    "scarf": (5, 0.50, 0.34, 1.16, 1.01, 0),
    "goal": (10, 0.55, 0.44, 1.01, 1.19, 1),
    "capo": (6, 0.38, 0.43, 1.27, 1.012, 0),
    "pass": (11, 0.63, 0.36, 1.15, 1.01, 1),
    "family": (7, 0.5, 0.4, 1.055, 1.01, 0),
}


@lru_cache(3)
def page(name):
    return cv2.cvtColor(cv2.imread(str(ART / name)), cv2.COLOR_BGR2RGBA)


@lru_cache(12)
def panel(i):
    im = page(("home.png", "family.png", "gifts.png")[i // 4])
    h, w = (a // 2 for a in im.shape[:2])
    x, y = i % 2 * w, (i % 4) // 2 * h
    return im[y + 4 : y + h - 4, x + 4 : x + w - 4]


@lru_cache(2)
def veil(red):
    # Ink fades up under the live lettering. Printed dots soften the edge.
    y, x = np.mgrid[:H, :W].astype("f")
    a = np.clip((y - 873 + 38 * x / W) / 534, 0, 1)
    a = a * a * (3 - 2 * a)
    r = np.hypot((x - 470) / 920, (y - 1430) / 540)
    fade = np.clip(1.05 - r, 0, 1)
    halftone = (
        np.hypot(x % 23 - 11, (y + 11 * (x // 23 % 2)) % 23 - 11)
        < np.clip((r - 0.55) * 6, 0, 6)
    ) & (y > 1125)
    layer = np.empty((H, W, 4), np.uint8)
    base, lit = ((94, 9, 36), (206, 23, 42)) if red else ((1, 37, 49), (3, 111, 102))
    for k in range(3):
        layer[:, :, k] = base[k] + (lit[k] - base[k]) * fade + halftone * 15
    layer[:, :, 3] = np.maximum(a, 0.32 * np.maximum(0, 1 - y / 196) ** 2) * 255
    return Image.fromarray(layer)


@lru_cache(3)
def comic(red):
    y, x = np.mgrid[:H, :W].astype("f")
    r = np.hypot(x - 540, y - 774)
    theta = np.arctan2(y - 774, x - 540)
    ray = (np.sin(theta * 23 + r * 0.0007) > 0.25) * (
        1 - np.clip((r - 458) / 727, 0, 0.92)
    )
    dots = np.hypot(x % 24 - 12, (y + 12 * (x // 24 % 2)) % 24 - 12) < np.clip(
        (r - 218) / 93, 1, 7
    )
    amt = np.clip(0.82 - r / 1285 + ray * 0.18 + dots * 0.061, 0, 1)
    pal = [
        ((1, 41, 57), (3, 203, 160)),
        ((110, 5, 39), (255, 67, 50)),
        ((1, 28, 47), (8, 138, 116)),
    ]
    base, lit = pal[red]
    im = np.uint8(np.array(base) + (np.subtract(lit, base)) * amt[:, :, None])
    return Image.fromarray(im).convert("RGBA")


def background(key, u, span, t):
    i, cx, cy, z0, z1, red = CAMERA[key]
    im = panel(i)
    h, w = im.shape[:2]
    p = u / span
    z = z0 + (z1 - z0) * (0.36 * ease_out(u / 0.39) + 0.64 * p)
    if key == "goal":
        z += 0.077 * math.exp(-(((u - 0.61) / 0.103) ** 2))
    if key == "capo":
        z += 0.13 * ease((u - 1.06) / 0.32) * (1 - ease((u - 1.49) / 0.42))
        z += (
            0.041
            * max(0, SIN((u - 1.76) * 2 * PI / 0.399)) ** 2
            * ease((u - 1.56) / 0.18)
        )
    k = z * W / w
    left = (W - k * w) * cx
    top = (1438 - k * h) * cy
    # A gentle pan across the frame on the longer set-ups.
    left += min(13, (z - 1) * 150) * SIN(t * 2.7)
    if key == "kitchen":
        top -= (k * h - 1438) * 0.21 * (1 - p)
    img = cv2.warpAffine(
        im,
        np.float32([[k, 0, left], [0, k, top]]),
        (W, 1435),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    fr = Image.new("RGBA", (W, H), INK)
    fr.paste(Image.fromarray(img))
    fr.alpha_composite(veil(red))
    return fr


@lru_cache(1)
def hem():
    # A knitted Fair Isle border, drawn stitch by stitch.
    im = Image.new("RGBA", (1380, 244), RED)
    d = ImageDraw.Draw(im)
    for y in [10, 23, 177, 190]:
        d.line((0, y, 1380, y), CREAM, 6)
    for i in range(-1, 15):
        ox = i * 120
        if i % 2:
            for a in range(8):
                x, y = COS(PI * a / 4), SIN(PI * a / 4)
                d.line((ox, 102, ox + x * 44, 102 + y * 44), CREAM, 7)
                for side in (-1, 1):
                    d.line(
                        (
                            ox + x * 21,
                            102 + y * 21,
                            ox + x * 32 - y * side * 12,
                            102 + y * 32 + x * side * 12,
                        ),
                        CREAM,
                        6,
                    )
        else:
            for r in [49, 27]:
                d.line(
                    [
                        (ox, 101 - r),
                        (ox + r, 101),
                        (ox, 101 + r),
                        (ox - r, 101),
                        (ox, 101 - r),
                    ],
                    GOLD if r < 37 else CREAM,
                    7,
                )
        for y in (54, 101, 148):
            d.polygon(
                [(ox + 60, y - 8), (ox + 68, y), (ox + 60, y + 8), (ox + 52, y)], CREAM
            )
    for y in range(0, 244, 6):
        d.line((0, y, 1380, y), (106, 12, 35, 64), 1)
    return im


def trim(fr, t):
    place(
        fr,
        hem(),
        540 + 111 * math.sin(t * 0.76),
        1907 + 18 * math.cos(t * 2),
        1,
        1,
        3 * math.sin(t * 1.25),
    )


@lru_cache(1)
def logo():
    mark = Image.open(ROOT / "assets/kouponaki_logo.png").convert("RGBA")
    badge = Image.new("RGBA", (346, 90))
    d = ImageDraw.Draw(badge)
    d.rounded_rectangle((0, 0, 345, 89), 45, (4, 26, 34, 217))
    place(badge, mark, 173, 45, 282 / mark.width)
    return badge


@lru_cache(192)
def typeart(s, size, col, width, slant=0.075, face=0):
    # Pre-rendered pop lettering with a two-ink edge and a short extrusion.
    im = title(s, size, col, face, slant)
    if im.width > width:
        im = im.resize(
            (width, round(im.height * width / im.width)), Image.Resampling.LANCZOS
        )
    r = max(3, round(im.height * 0.047))
    out = Image.new("RGBA", (im.width + 44, im.height + 58))
    a = out.getchannel("A")
    a.paste(im.getchannel("A"), (22, 20))
    a = a.filter(ImageFilter.MaxFilter(2 * r + 1))
    edge = Image.new("RGBA", out.size, INK)
    edge.putalpha(a)
    for y in [round(r * 1.54), r, 0]:
        out.alpha_composite(edge, (0, y))
    out.alpha_composite(im, (22, 20))
    return out


def pop(fr, s, y, sz, col, age, *, x=520, w=864, rot=0, face=0):
    if age < 0:
        return
    q = ease_out_back(age / 0.234, 1.59)
    place(
        fr,
        typeart(s, sz, col, w, 0.084, face),
        x,
        y + 27 * (1 - q),
        0.71 + q * 0.29,
        min(1, 0.27 + age * 18),
        rot + (q - 1) * 5,
    )


def glint(fr, x, y, r):
    if r < 1:
        return
    place(fr, flare(164, 164, (255, 184, 52)), x, y, r / 31, 0.56)
    star(ImageDraw.Draw(fr), x, y, r, CREAM, 0.8)
    star(ImageDraw.Draw(fr), x, y, r * 0.54, (255, 255, 255), 1.85)


def glints(fr, t):
    for i, (x, y) in enumerate(
        [
            (923, 274),
            (112, 793),
            (69, 402),
            (981, 945),
            (187, 261),
            (940, 1206),
            (86, 1123),
            (737, 120),
        ]
    ):
        p = (t * 0.69 + i * 0.358) % 1
        if p < 0.44:
            glint(fr, x, y, 27 * SIN(PI * p / 0.44) ** 3)


def rays(fr, x, y, u, colour=GOLD, dir=1):
    if not 0 < u < 0.53:
        return
    d = ImageDraw.Draw(fr)
    for i in (-1, 0, 1):
        a = i * 0.68 - 0.2
        dx, dy = dir * COS(a), SIN(a)
        r = 20 + 72 * ease_out(u / 0.53)
        ln = 104 * (1 - 0.23 * abs(i)) * SIN(PI * u / 0.53) ** 0.7
        pts = [
            (x + r * dx, y + r * dy),
            (x + (r + ln) * dx - 17 * dy, y + (r + ln) * dy + 17 * dx),
            (x + (r + ln) * dx + 17 * dy, y + (r + ln) * dy - 17 * dx),
        ]
        d.polygon(pts, colour, INK, 4)


def shower(fr, u, amount=54, edges=False):
    if u < 0:
        return
    d = ImageDraw.Draw(fr)
    colors = [RED, GOLD, MINT, CREAM, (248, 97, 28)]
    for i in range(amount):
        speed = 340 + i * 137 % 365
        x = (i * 721.7 + 45 * SIN(u * 3.1 + i) + u * 52) % 1110
        y = ((u * speed + i * 341.1) % 2260) - 315
        if edges and 145 < x < 922:
            continue
        if 1100 < y < 1630 and 80 < x < 975:
            continue
        a = i * 19 + u * 5.25
        dx, dy = COS(a), SIN(a)
        r = 5 + 9 * (i * 17 % 11) / 11
        w = 1 + 0.38 * r * (1 + SIN(a * 1.62))
        d.polygon(
            [
                (x + j * r * dx - k * w * dy, y + j * r * dy + k * w * dx)
                for j, k in [(-1, -1), (-1, 1), (1, 1), (1, -1)]
            ],
            colors[i % 5],
        )


def call(fr, u, mum):
    cue = 0.61 if mum else 0.575
    word = "ΜΑΝΑ," if mum else "ΠΑΠΑ,"
    pop(fr, word, 1083, 192, CREAM, u + 0.158, rot=3)
    pop(fr, "ΝΤΥΘΟΥ!", 1273, 213, GOLD, u - cue, rot=3)
    rays(fr, 826, 485, u + 0.075)
    rays(fr, 258, 984, u - cue)
    if u > 1.24:
        q = ease_out_back((u - 1.24) / 0.28)
        last = 1.51 if mum else 1.54
        txt = "ΠΑΜΕ ΓΗΠΕΔΟ!" if u >= last else "ΠΑΜΕ"
        banner = tag(txt, 91, GOLD, 0)
        place(
            fr,
            banner,
            524,
            1481 + 128 * (1 - q),
            q * (1 + 0.07 * math.exp(-(((u - last) / 0.066) ** 2))),
            1,
            -3,
        )
        rays(fr, 855, 1443, u - last, CREAM)
        rays(fr, 182, 1526, u - last, CREAM, -1)


# Number of words on the first line. Every phrase fits above the social controls.
BREAKS = {
    1: 2,
    2: 3,
    3: 1,
    6: 2,
    7: 1,
    8: 2,
    9: 3,
    10: 1,
    12: 3,
    15: 2,
    16: 1,
    17: 2,
    20: 2,
    21: 1,
    22: 2,
    23: 1,
    24: 2,
    25: 2,
    26: 1,
    27: 2,
}


@lru_cache(120)
def layout(words, idx):
    # Fixed positions across highlights. The active word springs forward on cue.
    runs = []
    for row, (start, stop) in enumerate([(0, BREAKS[idx]), (BREAKS[idx], len(words))]):
        sz = (125, 178)[row]
        spans = [title(w, sz, CREAM, 0, 0.084).width for w in words[start:stop]]
        gap = sz * 0.213
        total = sum(spans) + gap * (len(spans) - 1)
        k = min(1, 845 / total)
        left = 516 - k * total / 2
        for j, w in zip(range(start, stop), spans):
            face = font(round(sz * k), 0)
            _, top, _, bottom = face.getbbox(words[j])
            _, a, _, b = face.getbbox("Άλφα")
            dy = (top + bottom - a - b) * 0.5
            runs.append((left + k * w / 2, 1251 + row * 166 + dy, round(sz * k), row))
            left += (w + gap) * k
    return runs


def lettering(fr, idx, phrase, t):
    start, text, *ts = phrase
    words = tuple(text.split())
    pos = bisect.bisect_right(ts, t)
    age = t - start
    for j, (x, y, sz, row) in enumerate(layout(words, idx)):
        v = age - row * 0.04
        if v < -0.04:
            continue
        incoming = ease_out_back((v + 0.04) / 0.229)
        c = GOLD if pos == j else CREAM
        hit = (
            1 + 0.065 * math.exp(-(((t - ([start] + ts)[j] - 0.066) / 0.065) ** 2))
            if j == pos
            else 1
        )
        im = typeart(words[j], sz, c, 887)
        place(
            fr,
            im,
            x,
            y + 0.015 * (520 - x) + (1 - incoming) * 43,
            (0.85 + incoming * 0.15) * hit,
            0.48 + incoming * 0.55,
            0.85,
        )
    if idx == 8:
        for i in [0, 1, 2]:
            pop(
                fr,
                "ΧΑ",
                449 - i * 119,
                84 + i * 14,
                GOLD if i % 2 else CREAM,
                age - 0.063 * i,
                x=811 + 39 * i,
                rot=-15 + i * 11,
            )
    if idx == 12:
        for side in [-1, 1]:
            pop(
                fr,
                "!",
                302,
                196,
                GOLD,
                age - 0.08,
                x=540 + 84 * side,
                rot=-side * 15,
                face=1,
            )
    if idx == 23:
        for j in range(3):
            rays(fr, 848, 502, (age - 0.15 * j) * 1.6, GOLD if j % 2 else CREAM)
    if idx == 25:
        for k in range(3):
            rays(fr, 760, 458, age - 0.395 * k, CREAM if k % 2 else GOLD)
    if idx == 26:
        glint(fr, 943, 283, 66 * SIN(PI * min(1, max(0, age / 0.72))) ** 2)


def ticket_pair(fr, u, second):
    # Two distinct pairs of tickets, one red envelope and one green.
    for j in range(2):
        v = u - j * (0.115 if second else 0.235)
        if v < 0:
            continue
        s = 2 * j - 1
        e = ease_out(v / (0.338 if second else 0.53))
        q = ease_out_back(v / (0.446 if second else 0.66), 1.13)
        x = 540 + s * (172 + 128 * (1 - q)) + 12 * SIN(v * 3)
        y = 736 + s * 31 - (1 - e) * 1243 + 17 * SIN(u * 4.5 + j)
        card(
            fr,
            ticket(7 + 2 * second + j),
            x,
            y,
            1.016 + 0.036 * COS(v * 3.1),
            43 * (1 - e) + 7 * SIN(v * 3),
            -54 * s * (1 - e) + 8 * COS(v * 3.1),
            s * (12 + 30 * (1 - e)) + 3 * SIN(u * 4.3),
            123 * (1 - e) + 26,
        )
        glint(fr, x + (149 * s), y - 251, 42 * SIN(PI * ease((v - 0.245) / 0.73)))
    if second:
        pop(fr, "2 ΕΙΣΙΤΗΡΙΑ.", 1339, 163, GOLD, u + 0.04, rot=2)
    else:
        pop(fr, "Του πήρα", 1245, 106, CREAM, u, rot=2)
        pop(fr, "2 εισιτήρια", 1392, 153, GOLD, u - 0.393, rot=2)
        q = ease_out_back((u - 1.071) / 0.27)
        place(fr, tag("ΓΙΑ ΤΟ ΝΤΕΡΜΠΙ!", 75, CREAM, 0), 520, 1555, q, 1, -2)


def score(fr, u):
    # Each number lands on a distinct woodblock beat.
    for j, (s, c) in enumerate([("4 ΕΙΣΙΤΗΡΙΑ.", GOLD), ("2 ΑΤΟΜΑ.", CREAM)]):
        a = u - [0.012, 1.25][j]
        pop(fr, s, 1181 + j * 212, 188, c, a, rot=3 - j * 5)
        if a > 0:
            rays(fr, 153, 1093 + 180 * j, a, GOLD, -1)
    if u > 1.3:
        for j, s in enumerate([-1, 1]):
            pop(
                fr,
                "?" if not j else "!",
                251 + 60 * j,
                157,
                CREAM,
                u - 1.32 - 0.09 * j,
                x=541 + s * 62,
                rot=17 * -s,
                face=1,
            )


def goal(fr, u):
    pop(fr, "Στο πρώτο", 1248, 123, CREAM, u + 0.07, rot=3)
    if u > 0.489:
        pop(fr, "ΓΚΟΟΟΛ!", 1432, 223, GOLD, u - 0.489, rot=3)
        rays(fr, 881, 1249, u - 0.489)
        rays(fr, 158, 1430, u - 0.489, CREAM, -1)


def wish(fr, u):
    pop(fr, "ΚΑΛΑ", 1172, 151, CREAM, u + 0.027, rot=3)
    pop(fr, "ΧΡΙΣΤΟΥΓΕΝΝΑ", 1326, 159, GOLD, u - 0.262, w=904, rot=3)
    p = ease_out_back((u - 1.073) / 0.25)
    if p > 0:
        say(fr, "από το", 234, 1505, 68, CREAM, f=2, w=218, z=p)
        place(fr, logo(), 634, 1506, p * 1.45)
    rays(fr, 753, 1169, u - 0.15)
    rays(fr, 263, 1161, u - 0.15, CREAM, -1)


class ChristmasDerby(Hybrid):
    def __init__(self):
        cfg = self.cfg = json.loads(CONFIG.read_text())
        self.total = cfg["duration"]
        self.shots = cfg["shots"]
        self.changes = [a for a, _ in self.shots]
        self.subs = cfg["captions"]
        self.times = [r[0] for r in self.subs]
        self.t_end = self.changes[-1]
        self.intro = Intro()
        self.vo = [self.subs[-1][1]]
        self.events = []
        self.build_end_card()
        self.outro = self.m_end_follow(cfg["end"])
        assert self.total == cfg["duration"]

    def dark_plate(self, path=None, opacity=0.2):
        return comic(2)

    def at(self, line, cue):
        return self.cfg["cues"][{"σχόλια": "comment", "φόλοου": "follow"}[cue["word"]]]

    def frame(self, n):
        t = n / FPS
        i = bisect.bisect_right(self.changes, t) - 1
        start, key = self.shots[i]
        u = t - start
        idx = max(0, bisect.bisect_right(self.times, t) - 1)
        if key == "outro":
            fr = Image.new("RGBA", (W, H), INK)
            self.outro(fr, t)
            pop(fr, "Εσύ ποιον θα έπαιρνες", 1378, 93, CREAM, u - 0.14, face=2, w=837)
            pop(fr, "μαζί στο ντέρμπι;", 1493, 116, GOLD, u - 0.25, face=1, w=835)
            shower(fr, u, 105, True)
            glints(fr, t)
        else:
            if key in ["tickets", "more"]:
                fr = comic(int(key == "tickets")).copy()
                shower(fr, t, 63)
                ticket_pair(fr, u, key == "more")
            else:
                fr = background(key, u, self.changes[i + 1] - start, t)
                if key in ("goal", "capo", "family"):
                    shower(fr, t, 86 if key == "capo" else 58, key == "family")
                if key in ("call", "mom", "scarf"):
                    call(fr, t if key == "call" else t - 20.03, key != "call")
                elif key == "score":
                    score(fr, u)
                elif key == "family":
                    wish(fr, u)
                elif key == "pass" and idx == 28:
                    pop(fr, "ΔΙΑΡΚΕΙΑΣ!", 1322, 211, GOLD, t - 30.747, rot=4)
                    shower(fr, t, 68, True)
                    glint(fr, 929, 304, 58 * SIN(PI * ease((t - 30.74) / 0.85)))
                elif key == "goal" and idx <= 19:
                    goal(fr, u)
                else:
                    idx = max(
                        {
                            "wrap": 1,
                            "give": 6,
                            "laugh": 7,
                            "dad": 9,
                            "surprise": 12,
                            "kitchen": 15,
                            "capo": 22,
                            "pass": 26,
                        }.get(key, 0),
                        idx,
                    )
                    if idx in BREAKS:
                        lettering(fr, idx, self.subs[idx], t)
            if key != "family":
                place(fr, logo(), 848 if key == "goal" else 212, 129, 0.883)
            glints(fr, t)
        trim(fr, t)
        for at in [2.37, 22.5, 33.87]:
            if abs(t - at) < 0.31:
                bigball(fr, t - at)
        return fr.convert("RGB")


if __name__ == "__main__":
    edit = ChristmasDerby()
    if "--preview" in sys.argv:
        sheet(
            edit,
            [
                0,
                0.9,
                1.91,
                3.2,
                4.52,
                6.42,
                7.44,
                8.52,
                9.43,
                10.64,
                11.86,
                12.41,
                13.71,
                14.82,
                15.92,
                17.33,
                18.55,
                19.65,
                20.95,
                21.98,
                23.22,
                24.27,
                24.95,
                25.79,
                26.62,
                27.28,
                28.46,
                29.83,
                30.23,
                31.28,
                32.51,
                33.4,
                34.32,
                35.22,
                36.07,
            ],
            ROOT / ".cache/derby.jpg",
            cols=5,
        )
    else:
        render(edit, OUT, mix, gain=-0.61)
