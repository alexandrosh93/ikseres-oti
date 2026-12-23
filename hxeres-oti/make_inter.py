"""Inter in Cyprus. Documentary reel in the Kouponaki Hybrid series."""

import hashlib
import json
import math
import sys
import urllib.request
from bisect import bisect_right
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw

from inter_audio import mix
from make_ael_2012 import film, sparkle
from make_apollon_2006 import crest, hero, ring, score, slab
from make_pafos import ROOT, Derby, bigball, render, sheet
from make_story import emoji_img
from make_title_2014 import flap
from make_video import FPS, H, W, ease, ease_out, ease_out_back, place
from pafos_graphics import WHITE, flare, say

CFG = ROOT / "configs/inter.json"
ART = ROOT / "posts/inter"
PHOTOS = ROOT / ".cache/inter"
OUT = ROOT.parent / "videos/hxeres_oti_inter.mp4"
GOLD = (255, 209, 94)
CYAN = (87, 222, 255)
INK = (4, 9, 23)
ROYAL = (13, 64, 233)
X = 519


def prepare():
    PHOTOS.mkdir(exist_ok=True, parents=True)
    for name, item in json.loads((ART / "photos.json").read_text()).items():
        path = PHOTOS / name
        if not path.exists():
            with urllib.request.urlopen(item["url"], timeout=30) as res:
                data = res.read()
            if hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ValueError(f"Unexpected file at {item['url']}")
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Source image changed: {path}")


@lru_cache(9)
def original(i):
    im = cv2.imread(str(PHOTOS / f"{i:02}.jpg"))
    if i == 49:
        im = im[34:, :]
    im = cv2.addWeighted(im, 1.22, cv2.GaussianBlur(im, (0, 0), 1.7), -0.22, 0)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGBA)


def photo(i, w, h, cx, cy, scale=1, slide=0, anchor=0.4):
    a = original(i)
    ih, iw = a.shape[:2]
    k = max(w / iw, h / ih) * scale
    x = min(0, max(w - iw * k, w * 0.5 + slide - cx * iw * k))
    # Pan within the gradient fades so the scoreboard stays below faces.
    top, bottom = (148, 295) if h == 1296 else (72, 0)
    y = min(top, max(h - ih * k - bottom, h * anchor - cy * ih * k))
    return Image.fromarray(
        cv2.warpAffine(
            a,
            np.float32([[k, 0, x], [0, k, y]]),
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
    )


@lru_cache(4)
def shade(kind):
    y, x = np.ogrid[:H, :W]
    a = np.interp(
        y,
        [0, 100, 188, 295, 575, 730, 900, 1080, 1290, H],
        [0.97, 0.78, 0.28, 0.036, 0.01, 0.16, 0.58, 0.94, 1, 1],
    )
    a = 1 - (1 - a) * (1 - 0.18 * ((x - X) / X) ** 2)
    if kind == "matte":
        a = 1 - (1 - a) * 0.64
    light = np.exp(-((x - 180) ** 2 + (y - 1070) ** 2) / 310000)
    if kind == "warm":
        rgb = [(4, 38), (11, 43), (26, 88)]
    else:
        rgb = [(3, 10), (10, 56), (27, 158)]
    vals = [lo + light * (hi - lo) for lo, hi in rgb]
    return Image.fromarray(np.dstack([*vals, a * 255]).astype("uint8"))


@lru_cache(6)
def symbol(size):
    im = Image.open(PHOTOS / "inter.png").convert("RGBA")
    return im.resize((size, size), Image.Resampling.LANCZOS)


def inter(fr, x, y, sz, v):
    if v < 0:
        return
    q = ease_out_back(v / 0.31)
    place(fr, flare(sz + 98, sz + 98, WHITE), x, y, 1, 0.48 * q)
    place(fr, symbol(sz), x, y, 0.24 + 0.76 * q, 0.2 + 0.8 * q, 16 * (q - 1))


def border(fr, t, logo, label, old):
    accent = GOLD if old else CYAN
    place(fr, logo, 216, 139, 0.956)
    d = ImageDraw.Draw(fr)
    say(fr, label, 815, 134, 35, WHITE, f=2, slant=0.024, w=354)
    d.line((674, 175, 936, 175), accent, 3)
    for j in range(3):
        x = 982 - 24 * j
        d.polygon(
            [(x, 182), (x + 12, 182), (x + 23, 163), (x + 11, 163)],
            (WHITE, accent, ROYAL)[j],
        )
    # Slanted black and blue stripes recall Inter's kit.
    for i in range(-1, 15):
        x = i * 96 - int(76 * t) % 96
        d.polygon(
            [(x, 1920), (x + 55, 1920), (x + 210, 1700), (x + 155, 1700)], (8, 24, 61)
        )
        if i % 4 == 0:
            d.line((x + 44, 1920, x + 190, 1712), (16, 70, 164), 3)


@lru_cache(12)
def scan(i):
    # The full horizontal document appears without losing the score or the date.
    im = Image.fromarray(original(i))
    if i == 49:
        im = im.crop((0, 0, im.width, im.height - 23))
    im.thumbnail((846, 588), Image.Resampling.LANCZOS)
    card = Image.new(
        "RGBA", (im.width + 20, im.height + 20), (255, 246, 225) if i != 49 else WHITE
    )
    card.alpha_composite(im, (10, 10))
    return card


def mounted(fr, i, u, angle=0, cy=532):
    card = scan(i)
    q = ease_out_back(u / 0.325)
    p = 0.81 + 0.17 * q + 0.015 * u
    place(fr, flare(955, 767, (9, 16, 44)), X, cy, 1.45, 0.95)
    place(
        fr,
        card,
        X + 78 * (1 - q),
        cy + 64 * (1 - q),
        p,
        ease_out(u / 0.15),
        angle + 10 * (q - 1) - 0.68 * u,
    )


def duel(fr, clubname, y, u):
    crest(fr, clubname, X - 152, y, 196, u + 0.044)
    inter(fr, X + 152, y, 174, u - 0.032)
    say(fr, "×", X, y, 63, WHITE, f=1, slant=0, alpha=ease_out(u / 0.26))


def double(fr, t, p, ending=False):
    # Same composition at the opening and the reveal. Left and right keep their years.
    height = 830 if ending else 1190
    mid = 540 + round(26 * math.sin(1.48 * t))
    x0 = mid + 65
    x1 = mid - 84
    # Pan each photograph outwards, showing one subject in each half.
    im = photo(12, W, height, 0.612, 0.282, 1.18 + 0.043 * p)
    right = photo(22, W, height, 0.343, 0.516, 1.2 + 0.034 * p)
    mask = Image.new("L", (W, height))
    ImageDraw.Draw(mask).polygon([(x0, 0), (W, 0), (W, height), (x1, height)], 255)
    im.paste(right, (0, 0), mask)
    dr = ImageDraw.Draw(im)
    dr.line((x0 - 6, 0, x1 - 6, height), GOLD, 9)
    dr.line((x0 + 5, 0, x1 + 5, height), CYAN, 9)
    fr.paste(im)
    if ending:
        fr.alpha_composite(final_shade())
    else:
        fr.alpha_composite(shade("cool"))


@lru_cache(1)
def final_shade():
    g = np.interp(
        np.arange(H),
        [0, 135, 255, 445, 555, 780, H],
        [0.93, 0.74, 0.12, 0.02, 0.37, 1, 1],
    )
    arr = np.array([5, 14, 39, 0], dtype=np.uint8)[None, None, :].repeat(H, 0)
    arr[:, 0, 3] = np.uint8(g * 255)
    return Image.fromarray(arr).resize((W, H))


def turn(fr, v):
    if abs(v) > 0.238:
        return
    mid = X + 9200 * v
    d = ImageDraw.Draw(fr)
    for dx, w, c in [
        (-997, 72, GOLD),
        (-899, 64, WHITE),
        (-827, 577, ROYAL),
        (-255, 523, INK),
        (263, 565, ROYAL),
        (845, 64, WHITE),
        (926, 68, CYAN),
    ]:
        x = mid + dx
        d.polygon(
            [(x + 258, 0), (x + w + 258, 0), (x + w - 258, H), (x - 258, H)], fill=c
        )
    place(fr, symbol(380), mid, 930, 1, 1, -v * 100)


def comparison(fr, t):
    v = t - 35.78
    double(fr, v * 0.44, min(v / 6, 1), True)
    d = ImageDraw.Draw(fr)
    for k, (x, name, team, date, col) in enumerate(
        [
            (273, "ΑΠΟΛΛΩΝ", "apollon", "03.11.1993", GOLD),
            (771, "ΑΝΟΡΘΩΣΗ", "anorthosis", "04.11.2008", CYAN),
        ]
    ):
        u = v - k * 0.13
        crest(fr, team, x, 470, 140, u + 0.05)
        say(fr, name, x, 600, 76, WHITE, w=426, z=ease_out_back((u + 0.05) / 0.32))
        slab(fr, date, 700, u - 0.05, 57, col, 415, x, 0)
    for j, (city, sc, at) in enumerate(
        [("ΜΙΛΑΝΟ", "1–0", 36.54), ("ΚΥΠΡΟΣ", "3–3", 37.18)]
    ):
        u = t - at
        if u < -0.19:
            continue
        y = 854 + j * 177
        q = ease_out((u + 0.19) / 0.28)
        a = round(451 * q)
        d.rounded_rectangle(
            (X - a, y - 81, X + a, y + 80),
            25,
            fill=(10, 34, 76),
            outline=(46, 87, 156),
            width=3,
        )
        say(fr, city, X, y, 51, WHITE, f=2, slant=0, w=208, alpha=q)
        for k, (x, c) in enumerate([(239, GOLD), (799, CYAN)]):
            p = ease_out_back((u + 0.07 - k * 0.092) / 0.262)
            say(fr, sc, x, y, 143, c, f=1, slant=0.02, z=p, w=242)
    if t < 41.06:
        hero(fr, "15 ΧΡΟΝΙΑ", 1240, 168, WHITE, t - 38.33, rot=0, w=837)
        slab(fr, "+ 1 ΜΕΡΑ", 1397, t - 39.55, 87, GOLD, rot=0)
        if 39.73 < t < 40.68:
            sparkle(fr, 726, 1365, t - 39.72)


def game(fr, names, begin, t, initial, events, color):
    # Leave the board in place through a cut. Each event flips only the changed digit.
    old = new = initial
    stamp = begin
    label = ""
    for at, x, txt in events:
        if at > t:
            break
        old, new, stamp, label = new, x, at, txt
    score(fr, names, (old, new), t - begin, ease((t - stamp) / 0.287), new == (3, 3))
    if label:
        slab(fr, label, 1386, t - stamp + 0.035, 61, color, rot=0)


class Inter(Derby):
    def __init__(self):
        prepare()
        super().__init__(CFG)
        assert not self.cfg["music"]
        assert all(
            ";" not in phrase[1] and "?" not in phrase[1] for phrase in self.subs
        )

    def m_end_follow(self, c):
        # Keep both results visible through the close. No title sticker or quiz.
        k = self.follow_card(c)

        def draw(fr, t):
            u = t - self.t_end
            v = t - (self.cues["follow"] + 0.75)
            card = k["card"].copy()
            x, y = k["btn"][:2]
            card.alpha_composite(k["done" if v >= 0 else "follow"], (x, y))
            card.alpha_composite(k["ok" if v >= 0 else "plus"], k["av_badge"])
            z = ease_out_back(u / 0.325) * (
                0.93 - 0.055 * math.exp(-((v / 0.086) ** 2))
            )
            place(fr, card, X, 1307 + 16 * (1 - z), z)
            if -0.24 < v < 0.45:
                dr = ImageDraw.Draw(fr)
                for j in range(10 if v >= 0 else 0):
                    a = 2 * math.pi * j / 10
                    p = ease_out(max(v, 0) / 0.44)
                    r = 57 + 99 * p
                    x, y = 796 + math.cos(a) * r, 1388 + math.sin(a) * r
                    dr.ellipse(
                        (x - 6, y - 6, x + 6, y + 6), fill=GOLD if j % 2 else WHITE
                    )
                place(
                    fr,
                    emoji_img("👆", 114),
                    783 + 56 * (1 - ease_out((v + 0.24) / 0.26)),
                    1432 + 48 * max(0, -v),
                    0.95,
                    1 - ease(max(v, 0) / 0.4),
                    14,
                )

        return draw

    def frame(self, n):
        t = n / FPS
        i = bisect_right(self.changes, t) - 1
        start, key, idx, cx, cy, zoom = self.shots[i]
        u = t - start
        fr = Image.new("RGBA", (W, H), INK)
        old = 4.87 <= t < 20.94
        c = GOLD if old else CYAN
        heading = "ΙΝΤΕΡ   /   ΚΥΠΡΟΣ"
        if key in ["compare", "end"]:
            comparison(fr, t)
            if key == "end":
                self.outro(fr, t)
        else:
            p = u / (self.changes[i + 1] - start)
            if key == "two":
                double(fr, u, p)
            else:
                z = zoom * (1.0 + 0.066 * p + 0.11 * math.exp(-12 * u))
                fr.paste(
                    photo(
                        30 if key == "draw" else idx,
                        W,
                        1296,
                        cx,
                        cy,
                        z,
                        (1 if i % 2 else -1) * (p - 0.5) * 68,
                    )
                )
                fr.alpha_composite(
                    shade(
                        "matte"
                        if key in ["ticket", "milan93", "draw"]
                        else "warm"
                        if old
                        else "cool"
                    )
                )
            if old:
                film(fr, t, 0.365)
                heading = (
                    "20.10.1993   /   ΙΤΑΛΙΑ" if t < 9.46 else "03.11.1993   /   ΚΥΠΡΟΣ"
                )
            elif t >= 20.94:
                heading = (
                    "22.10.2008   /   ΙΤΑΛΙΑ"
                    if t < 26.39
                    else "04.11.2008   /   ΚΥΠΡΟΣ"
                )
        if key == "six":
            inter(fr, 183, 774, 191, u + 0.135)
            hero(fr, "Η ΙΝΤΕΡ", 1014, 188, WHITE, u + 0.19)
            hero(fr, "6 ΓΚΟΛ", 1254, 246, CYAN, t - 0.94)
            if t > 0.96:
                sparkle(fr, 861, 1168, t - 0.91)
        elif key == "two":
            slab(fr, "2 ΠΑΙΧΝΙΔΙΑ", 1023, u + 0.112, 103, WHITE)
            hero(fr, "ΣΤΗΝ ΚΥΠΡΟ", 1261, 163, CYAN, u - 0.29)
        elif key == "none":
            hero(fr, "0", 1025, 394, GOLD, u + 0.132, f=1)
            hero(fr, "ΝΙΚΕΣ", 1311, 213, WHITE, u - 0.071)
        elif key == "ticket":
            mounted(fr, 3, u + 0.03, 4, 557)
            hero(fr, "1993", 1044, 251, GOLD, u + 0.026, f=1)
            slab(fr, "ΚΥΠΕΛΛΟ UEFA", 1282, t - 5.837, 89, WHITE)
        elif key in ("milan93", "milan08"):
            vintage = key == "milan93"
            if vintage:
                mounted(fr, 10, u + 0.099, -2, 484)
            slab(fr, "ΣΑΝ ΣΙΡΟ   /   ΜΙΛΑΝΟ", 792, u + 0.085, 54, c, rot=0)
            game(
                fr,
                ("ΙΝΤΕΡ", "ΑΠΟΛΛΩΝ" if vintage else "ΑΝΟΡΘΩΣΗ"),
                start,
                t,
                (0, 0),
                [
                    (
                        8.013 if vintage else 24.991,
                        (1, 0),
                        "ΜΠΕΡΓΚΑΜΠ" if vintage else "ΑΝΤΡΙΑΝΟ",
                    )
                ],
                c,
            )
        elif key in ("rematch", "gsp"):
            first = key == "rematch"
            duel(fr, "apollon" if first else "anorthosis", 816, u + 0.071)
            hero(fr, "ΤΣΙΡΕΙΟ" if first else "ΓΣΠ", 1090, 200, WHITE, u + 0.059)
            slab(fr, "ΛΕΜΕΣΟΣ" if first else "ΛΕΥΚΩΣΙΑ", 1314, u - 0.08, 87, c)
        elif key in ("early", "level", "third", "equal"):
            if t < 13.8:
                minute = round(
                    min(
                        9,
                        max(
                            0, (t - 11.04) * 8 if t < 11.79 else 6 + 2.01 * (t - 11.79)
                        ),
                    )
                )
                slab(
                    fr, f"{minute:02d}’   /   ΤΣΙΡΕΙΟ", 790, t - 10.99, 60, GOLD, rot=0
                )
            elif t < 17.04:
                slab(fr, "Α’ ΗΜΙΧΡΟΝΟ", 790, t - 13.75, 55, GOLD, rot=0)
            else:
                slab(
                    fr,
                    "Β’ ΗΜΙΧΡΟΝΟ" if t < 19.29 else "ΤΕΛΙΚΟ ΣΚΟΡ",
                    790,
                    t - 17.02,
                    66,
                    GOLD,
                    rot=0,
                )
            game(
                fr,
                ("ΑΠΟΛΛΩΝ", "ΙΝΤΕΡ"),
                11.03,
                t,
                (0, 0),
                [
                    (11.72, (0, 1), "ΣΑΛΙΜΟΦ   6’"),
                    (13.23, (0, 2), "ΜΠΕΡΓΚΑΜΠ   9’"),
                    (14.33, (1, 2), "ΣΠΟΛΙΑΡΙΤΣ"),
                    (14.947, (2, 2), "ΤΣΕΠΟΒΙΤΣ"),
                    (16.29, (2, 3), "ΦΟΝΤΟΛΑΝ"),
                    (17.20, (2, 3), "ΣΤΟ ΤΣΙΡΕΙΟ"),
                    (19.25, (3, 3), "ΙΩΣΗΦΙΔΗΣ"),
                ],
                c,
            )
            if 19.34 < t < 20.34:
                sparkle(fr, 827, 1030, t - 19.34)
        elif key == "years":
            inter(fr, X, 684, 263, u + 0.09)
            ring(fr, X, 684, 173, u)
            for k, (a, b) in enumerate(zip("1993", "2008")):
                flap(
                    fr,
                    X + (k - 1.5) * 207,
                    1100,
                    a,
                    b,
                    ease((u - 0.084 * k - 0.091) / 0.54),
                    191,
                    272,
                    WHITE if k == 0 else CYAN,
                )
            slab(fr, "15 ΧΡΟΝΙΑ ΜΕΤΑ", 1370, u - 0.44, 62, CYAN, rot=0)
        elif key == "europe":
            crest(fr, "anorthosis", X, 852, 180, u + 0.104)
            hero(fr, "CHAMPIONS", 1093, 143, WHITE, u + 0.089)
            hero(fr, "LEAGUE", 1285, 176, CYAN, u - 0.087)
        elif key in ("frousos", "lead", "cruz", "jose"):
            if t < 28.5:
                slab(fr, "Β’ ΗΜΙΧΡΟΝΟ", 787, t - 27.48, 58, CYAN, rot=0)
            elif key in ("frousos", "lead"):
                slab(fr, "ΦΡΟΥΣΟΣ   50’", 787, t - 27.48, 62, CYAN, rot=0)
            elif key == "cruz":
                slab(
                    fr,
                    "80’   /   ΓΣΠ" if t < 31.7 else "ΚΡΟΥΣ   80’",
                    787,
                    t - 30.31,
                    62,
                    GOLD,
                    rot=0,
                )
            else:
                slab(fr, "ΖΟΣΕ ΜΟΥΡΙΝΙΟ", 787, t - 32.44, 62, WHITE, rot=0)
            game(
                fr,
                ("ΑΝΟΡΘΩΣΗ", "ΙΝΤΕΡ"),
                27.5,
                t,
                (2, 2),
                [
                    (27.5, (2, 2), "2–2 ΣΤΟ ΗΜΙΧΡΟΝΟ"),
                    (28.55, (3, 2), "ΜΠΡΟΣΤΑ Η ΑΝΟΡΘΩΣΗ"),
                    (31.87, (3, 3), "ΙΣΟΦΑΡΙΣΗ"),
                ],
                c,
            )
        elif key == "draw":
            mounted(fr, 49, u + 0.12, -1, 548)
            hero(fr, "ΠΑΛΙ 3–3", 1065, 204, GOLD, u + 0.103)
            slab(fr, "ΑΝΟΡΘΩΣΗ   •   2008", 1295, u - 0.101, 69, CYAN)
            if u < 1:
                sparkle(fr, 855, 995, u)
        border(fr, t, self.logo, heading, old)
        self.subtitles(fr, t)
        for at in [4.87, 20.94, 35.78]:
            if abs(t - at) < 0.24:
                turn(fr, t - at)
        for at in [9.46, 26.39]:
            if abs(t - at) < 0.31:
                bigball(fr, t - at)
        return fr.convert("RGB")


if __name__ == "__main__":
    edit = Inter()
    if "--preview" in sys.argv:
        sheet(
            edit,
            [
                0,
                1.44,
                2.77,
                4.08,
                6.45,
                8.86,
                10.48,
                12.12,
                13.89,
                15.59,
                16.79,
                18.37,
                20.2,
                21.98,
                23.16,
                25.74,
                27.14,
                28.2,
                29.45,
                31.18,
                32.36,
                33.3,
                34.93,
                36.99,
                37.98,
                39.06,
                40.44,
                41.59,
                42.33,
                43.72,
            ],
            ROOT / ".cache/inter.jpg",
            cols=5,
        )
    else:
        render(edit, OUT, mix, gain=-0.32)
