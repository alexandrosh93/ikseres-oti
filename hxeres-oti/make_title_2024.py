"""Kouponaki • The 73-point championship, GSP, 11 May 2024."""

import csv
import hashlib
import json
import math
import sys
import urllib.request
from bisect import bisect_right
from datetime import date
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw

from make_ael_2012 import club, confetti, sparkle
from make_apollon_2006 import hero, slab
from make_inter import Inter
from make_pafos import ROOT, Derby, bigball, render, sheet
from make_title_2014 import flap
from make_video import FPS, H, W, ease, ease_out, ease_out_back, place
from pafos_graphics import WHITE, flare, say
from title_2024_audio import mix

CFG = ROOT / "configs/apoel_aek_2024.json"
ART = ROOT / "posts/apoel_aek_2024"
FILES = ROOT / ".cache/apoel_aek_2024"
OUT = ROOT.parent / "videos/hxeres_oti_apoel_aek_2024.mp4"
GOLD = (255, 214, 44)
MINT = (78, 244, 170)
BLUE = (20, 86, 255)
ICE = (145, 207, 255)
INK = (4, 13, 35)
RED = (255, 110, 93)
X = 520
NAMES = ("ΑΠΟΕΛ", "ΑΕΚ")
COL = (GOLD, MINT)


def prepare():
    FILES.mkdir(parents=True, exist_ok=True)
    for name, r in json.loads((ART / "photos.json").read_text()).items():
        target = FILES / name
        if not target.exists():
            with urllib.request.urlopen(r["url"], timeout=24) as response:
                raw = response.read()
            if hashlib.sha256(raw).hexdigest() != r["sha256"]:
                raise ValueError(f"Unexpected image at {r['url']}")
            target.write_bytes(raw)
        if hashlib.sha256(target.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(f"Check original archive file: {target}")


def meetings():
    games = []
    with (ART / "fixtures.csv").open() as f:
        for record in csv.DictReader(f):
            a, b = record["home"], record["away"]
            assert {a, b} == set(NAMES)
            h, k = int(record["home_goals"]), int(record["away_goals"])
            winner = None if h == k else NAMES.index(a if h > k else b)
            dt = date.fromisoformat(record["date"])
            games.append((dt, a, h, k, b, winner))
    assert len(games) == 4 and [m[-1] for m in games] == [0, None, 0, None]
    points = tuple(
        sum(1 if r[-1] is None else 3 * int(r[-1] == i) for r in games) for i in [0, 1]
    )
    assert points == (8, 2) and games[-1][1:5] == ("ΑΠΟΕΛ", 1, 1, "ΑΕΚ")
    return games, points


@lru_cache(9)
def original(key):
    a = cv2.imread(str(FILES / (key + ".jpg")))
    if max(a.shape[:2]) > 3000:
        k = 3000 / max(a.shape[:2])
        a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    a = cv2.addWeighted(a, 1.21, cv2.GaussianBlur(a, (0, 0), 1.85), -0.21, 0)
    return cv2.cvtColor(a, cv2.COLOR_BGR2RGBA)


@lru_cache(5)
def shade(mode):
    # The dark band starts under the subjects. The two sides use club colours.
    y, x = np.ogrid[:H, :W]
    shade = np.interp(
        y,
        [0, 100, 194, 284, 565, 716, 888, 1060, 1250, H],
        [0.97, 0.78, 0.26, 0.034, 0.014, 0.19, 0.67, 0.95, 1, 1],
    )
    shade = 1 - (1 - shade) * (1 - 0.18 * ((x - X) / X) ** 2)
    if mode == "stats":
        shade = 1 - (1 - shade) * 0.48
    if mode == "check":
        shade = 1 - (1 - shade) * 0.79
    blue = np.exp(-((x - 255) ** 2 + (y - 1118) ** 2) / 274000)
    green = np.exp(-((x - 946) ** 2 + (y - 1155) ** 2) / 254000)
    l, r = {
        "stats": (0.6, 0.58),
        "dual": (1, 1),
        "away": (0.15, 1.34),
        "home": (1.37, 0.11),
        "check": (0.37, 0.44),
    }[mode]
    channels = [
        a + blue * l * b + green * r * c
        for a, b, c in [(4, 9, 1), (10, 48, 74), (29, 135, 49)]
    ]
    return Image.fromarray(np.dstack([*channels, shade * 255]).astype("uint8"))


def scene(shot, u, dur):
    _, key, im, cx, cy, scale = shot
    a = original(im)
    h, w = a.shape[:2]
    p = u / dur
    k = max(W / w, 1240 / h) * scale * (1 + 0.064 * p + 0.077 * math.exp(-13 * u))
    mx = (p - 0.5) * (62 if int(im[1:]) % 2 else -58)
    x = min(0, max(W - w * k, X + mx - cx * w * k))
    y = min(153, max(1024 - h * k, 490 - cy * h * k))
    rgb = cv2.warpAffine(
        a,
        np.float32([[k, 0, x], [0, k, y]]),
        (W, 1285),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    fr = Image.new("RGBA", (W, H), INK)
    fr.paste(Image.fromarray(rgb))
    mode = "dual"
    if key in ["must", "minute", "faraj", "given", "lar"]:
        mode = "away"
    if key in ["winner", "brazil", "marq", "years", "lift", "lift2", "champ", "end"]:
        mode = "home"
    if key in ["fixtures", "total"]:
        mode = "stats"
    if key in ["var", "offside"]:
        mode = "check"
    fr.alpha_composite(shade(mode))
    return fr


def header(fr, logo, t):
    place(fr, logo, 216, 137, 0.974)
    d = ImageDraw.Draw(fr)
    label = "ΓΣΠ   /   11.05.2024"
    if 32.353 <= t < 43.548:
        label = "ΑΠΟΕΛ  •  ΑΕΚ   /   2023–24"
    if t >= 43.548:
        label = "ΠΡΩΤΑΘΛΗΤΕΣ   /   2024"
    say(fr, label, 791, 133, 36, WHITE, f=2, slant=0, w=396)
    for i, c in enumerate([GOLD, WHITE, MINT]):
        x = 695 + i * 97
        d.polygon([(x, 172), (x + 88, 172), (x + 95, 163), (x + 7, 163)], c)
    # Fine stadium roof diagonals, leaving the bottom free of important detail.
    for direction, x0 in [(1, 0), (-1, W)]:
        for j in range(10):
            x = x0 + direction * j * 50
            d.line((x - 218 * direction, 1707, x, H), (7, 31, 76), 15)
        dx = direction * (125 + 72 * math.sin(1.57 * t))
        d.line(
            (x0 + dx - 63 * direction, 1814, x0 + dx + 44 * direction, H),
            (17, 77, 164),
            6,
        )


@lru_cache(10)
def mark(side, size):
    if side == 0:
        return club("apoel", size)
    im = Image.open(FILES / "aek240.png").convert("RGBA")
    im = im.crop(im.getbbox())
    return im.resize((int(size * im.width / im.height), size), Image.Resampling.LANCZOS)


def badge(fr, side, x, y, size, age):
    if age < 0:
        return
    q = ease_out_back(age / 0.274, 1.32)
    place(fr, flare(335, 335, WHITE), x, y, size / 158, 0.38 * q)
    place(
        fr,
        mark(side, size),
        x + (1 - q) * (58 if side else -58),
        y,
        0.37 + 0.63 * q,
        0.35 + 0.65 * q,
        (1 - q) * (14 if side else -14),
    )


def pair(fr, u, y=800, sz=187, gap=136):
    for i, dx in enumerate([-gap, gap]):
        badge(fr, i, X + dx, y, sz, u - i * 0.062)
    say(fr, "×", X, y, 55, WHITE, alpha=ease_out(u / 0.18), slant=0, f=1)


def swipe(fr, v):
    # Two strips meet under the club crests and split again.
    if abs(v) > 0.25:
        return
    d = ImageDraw.Draw(fr)
    pos = round(1740 * ease(abs(v) / 0.25))
    for k, c in enumerate([BLUE, (0, 123, 73)]):
        a = -1 if k == 0 else 1
        x = 540 + a * pos
        d.polygon(
            [
                (x + 287, 0),
                (x + 287 + a * 1200, 0),
                (x - 287 + a * 1200, H),
                (x - 287, H),
            ],
            c,
        )
        for o, wd, colour in [(0, 44, GOLD), (65, 9, WHITE)]:
            j = x + a * o
            d.line([j + 287, 0, j - 287, H], fill=colour, width=wd)
        place(fr, mark(k, 346), x + a * 262, 941, 1, 1, a * 42 * v)


def points(fr, t, u, after):
    label = "ΤΕΛΙΚΗ ΒΑΘΜΟΛΟΓΙΑ" if after else "ΠΡΙΝ ΑΠΟ ΤΗ ΣΕΝΤΡΑ"
    slab(fr, label, 756, u + 0.085, 58, WHITE, rot=0)
    for i, col in enumerate(COL):
        y = 986 + i * 229
        q = ease_out((u + 0.14 - 0.096 * i) / 0.31)
        dx = round((1 - q) * (-801 if not i else 801))
        plate = Image.new("RGBA", (895, 212))
        d = ImageDraw.Draw(plate)
        d.rounded_rectangle((1, 1, 890, 209), 26, (4, 15, 37, 240), col, 3)
        d.rounded_rectangle((0, 8, 19, 201), 8, col)
        place(plate, mark(i, 141), 117, 106)
        say(plate, NAMES[i], 349, 105, 82, WHITE, f=1, w=300)
        say(plate, "ΒΑΘ.", 790, 127, 45, col, f=2, w=106, slant=0)
        if after:
            flap(plate, 633, 105, 72, 73, ease((u - 0.152) / 0.31), 181, 147, col)
        else:
            say(plate, "72", 628, 104, 144, col, f=1, w=185)
        place(fr, plate, X + dx, y, 1, q)
    if after:
        slab(fr, "ΙΣΟΒΑΘΜΙΑ", 1403, u - 0.509, 55, GOLD, rot=0)
    else:
        slab(fr, "35 ΑΓΩΝΕΣ", 1400, u - 1.11, 54, GOLD, rot=0)


def board(fr, t, old, new, start, caption, colour, age):
    final = t > 27.73
    for side, (a, b) in enumerate(zip(old, new)):
        x = X + (-190 if side == 0 else 190)
        say(fr, NAMES[side], x, 928, 76, WHITE, f=1, w=338)
        flap(
            fr,
            x,
            1145,
            a,
            b,
            ease((t - start) / 0.306),
            287,
            286,
            GOLD if final else COL[side] if a != b else WHITE,
        )
    d = ImageDraw.Draw(fr)
    for yy in [1113, 1171]:
        d.ellipse((X - 10, yy - 10, X + 10, yy + 10), fill=WHITE)
    slab(fr, caption, 1382, age + 0.07, 58, colour, rot=0)


def review(fr, t):
    checking = t >= 20.75
    c = GOLD if checking else RED
    d = ImageDraw.Draw(fr)
    for i in (-1, 1):
        for j in (-1, 1):
            x = 535 + i * 442
            y = 535 + j * 293
            d.line([(x - 66 * i, y), (x, y), (x, y - 64 * j)], fill=c, width=6)
    if checking:
        q = ease((t - 20.75) / 1.452)
        y = round(284 + q * 499)
        place(fr, flare(1060, 142, MINT), 535, y, 1, 0.61)
        d.line((112, y, 955, y), MINT, 3)
        for h in range(3):
            x = X + 87 * (h - 1)
            d.rounded_rectangle(
                (x - 29, 1378, x + 29, 1389),
                5,
                c if (t * 3 - h) % 3 < 1 else (61, 79, 106),
            )
        hero(fr, "VAR", 1020, 252, WHITE, t - 20.66, rot=0, f=1)
        slab(fr, "ΕΛΕΓΧΟΣ ΦΑΣΗΣ", 1235, t - 20.81, 82, GOLD, rot=0)
    else:
        slab(fr, "ΑΡΧΙΚΗ ΑΠΟΦΑΣΗ", 976, t - 18.32, 66, WHITE, rot=0)
        hero(fr, "ΟΦΣΑΪΝΤ", 1191, 217, RED, t - 18.81, rot=0)


def fixture_table(fr, t, rows):
    # Home team first. The same four fixtures are used for the points calculation.
    slab(fr, "ΟΙ 4 ΜΕΤΑΞΥ ΤΟΥΣ ΑΓΩΝΕΣ", 530, t - 34.46, 65, WHITE, rot=0)
    for i, (dt, home, h, k, away, winner) in enumerate(rows):
        u = t - 34.57 - 0.267 * i
        if u <= 0:
            continue
        row = Image.new("RGBA", (908, 150))
        dr = ImageDraw.Draw(row)
        highlight = (winner == 0 and 36.635 < t < 37.934) or (
            winner is None and t >= 37.934
        )
        edge = GOLD if highlight else (57, 101, 151)
        dr.rounded_rectangle(
            (1, 1, 905, 148),
            22,
            fill=(9, 32, 72) if highlight else INK,
            outline=edge,
            width=4 if highlight else 2,
        )
        say(row, dt.strftime("%d.%m.%y"), 112, 76, 45, ICE, f=2, w=174, slant=0)
        dr.line((219, 26, 219, 124), edge, 3)
        for x, key in [(335, home), (778, away)]:
            j = NAMES.index(key)
            say(
                row, key, x, 76, 64, COL[j] if j == winner else WHITE, w=171, slant=0.02
            )
        dr.rounded_rectangle((456, 18, 659, 133), 19, fill=(25, 60, 106))
        say(row, f"{h}–{k}", 558, 75, 84, WHITE, w=182, f=1, slant=0)
        q = ease_out(u / 0.30)
        place(fr, row, X - (1 - q) * 716, 697 + i * 166, 1, q)
    if t > 36.56:
        slab(fr, "2 ΝΙΚΕΣ ΑΠΟΕΛ", 1376, t - 36.56, 55, GOLD, w=413, x=298, rot=0)
    if t > 37.86:
        slab(fr, "2 ΙΣΟΠΑΛΙΕΣ", 1376, t - 37.86, 55, WHITE, w=390, x=751, rot=0)


def split_points(fr, t, totals):
    # Add the points on separate cards, with no colon or dash between them.
    u = t - 39.19
    slab(fr, "ΒΑΘΜΟΙ ΣΤΑ 4 ΠΑΙΧΝΙΔΙΑ", 551, u + 0.109, 62, WHITE, rot=0)
    for i, (name, col) in enumerate(zip(NAMES, COL)):
        x = 287 + i * 463
        card = Image.new("RGBA", (435, 754))
        dr = ImageDraw.Draw(card)
        dr.rounded_rectangle(
            (2, 2, 432, 751), 35, fill=(4, 16, 42, 247), outline=col, width=4
        )
        place(card, mark(i, 147), 217, 116)
        say(card, name, 217, 248, 81, WHITE, w=312, f=1)
        dr.line((58, 310, 378, 310), col, 3)
        delay = 0.462 + 2.035 * i
        q = ease_out_back((u - delay) / 0.33)
        if q > 0.01:
            say(card, str(totals[i]), 216, 483, 337, col, z=q, f=1, w=329)
            say(card, "ΒΑΘΜΟΙ", 217, 685, 61, col, w=332, z=q)
        else:
            say(
                card,
                "3 + 1 + 3 + 1" if i == 0 else "0 + 1 + 0 + 1",
                217,
                483,
                60,
                WHITE,
                w=355,
                slant=0,
                f=1,
            )
            say(card, "ΒΑΘΜΟΙ", 217, 685, 61, (143, 172, 212), w=330)
        v = ease_out((u + 0.105 - i * 0.07) / 0.315)
        place(fr, card, x, 1022 + 103 * (1 - v), 0.94 + 0.06 * v, v)
    if 39.71 < t < 40.675:
        sparkle(fr, 407, 996, t - 39.71)


def season(fr, u):
    slab(fr, "ΞΑΝΑ ΣΤΗΝ ΚΟΡΥΦΗ", 842, u + 0.089, 62, WHITE)
    for i, (a, b) in enumerate(zip("2019", "2024")):
        flap(
            fr,
            X + (i - 1.5) * 196,
            1082,
            a,
            b,
            ease((u - 0.59 - 0.067 * i) / 0.404),
            179,
            240,
            GOLD,
        )
    slab(fr, "5 ΧΡΟΝΙΑ ΜΕΤΑ", 1365, u - 0.92, 71, GOLD)


class Decider(Derby):
    # The series' non-interrogative closing card.
    m_end_follow = Inter.m_end_follow

    def __init__(self):
        prepare()
        self.rows, self.totals = meetings()
        super().__init__(CFG)
        assert not self.cfg["music"]
        assert all(";" not in s and "?" not in s for _, s, *_ in self.subs)

    def frame(self, n):
        t = n / FPS
        i = bisect_right(self.changes, t) - 1
        shot = self.shots[i]
        start, key = shot[:2]
        u = t - start
        end = self.changes[i + 1] if i + 1 < len(self.shots) else self.total
        fr = scene(shot, u, end - start)
        if key == "start":
            pair(fr, u + 0.198, 784, 188, 132)
            hero(fr, "ΑΠΟΕΛ – ΑΕΚ", 1047, 165, WHITE, u + 0.159)
            slab(fr, "ΓΙΑ ΤΟ ΠΡΩΤΑΘΛΗΜΑ", 1267, u - 0.754, 91, GOLD)
        elif key == "draw":
            hero(fr, "ΙΣΟΠΑΛΙΑ", 1005, 172, WHITE, u + 0.094)
            hero(fr, "1–1", 1264, 277, GOLD, u - 0.048, f=1)
        elif key == "winner":
            slab(fr, "ΠΑΝΗΓΥΡΙΖΕ", 1004, u + 0.035, 90, WHITE)
            hero(fr, "ΜΟΝΟ Ο ΕΝΑΣ!", 1231, 154, GOLD, t - 4.052)
        elif key == "date":
            slab(fr, "ΛΕΥΚΩΣΙΑ  /  ΓΣΠ", 826, u + 0.14, 62, GOLD)
            hero(fr, "11 ΜΑΪΟΥ", 1053, 207, WHITE, u + 0.065)
            hero(fr, "2024", 1305, 239, GOLD, t - 6.427, f=1)
        elif key == "last":
            hero(fr, "36η", 1036, 278, GOLD, u + 0.071, f=1)
            slab(fr, "ΤΕΛΕΥΤΑΙΑ ΑΓΩΝΙΣΤΙΚΗ", 1296, u - 0.12, 79, WHITE)
        elif key in ("equal", "both"):
            points(fr, t, u, key == "both")
        elif key == "must":
            badge(fr, 1, X, 837, 206, u + 0.126)
            hero(fr, "Η ΑΕΚ ΘΕΛΕΙ", 1062, 160, WHITE, u + 0.065)
            hero(fr, "ΜΟΝΟ ΝΙΚΗ", 1273, 176, MINT, u - 0.48)
        elif key == "minute":
            hero(fr, "5’", 1068, 336, MINT, u + 0.047, f=1)
            slab(fr, "ΓΣΠ   /   Α’ ΗΜΙΧΡΟΝΟ", 1303, u - 0.101, 65, WHITE)
        elif key == "faraj":
            hero(fr, "ΦΑΡΑΖ", 1042, 216, WHITE, u + 0.06)
            slab(fr, "ΓΚΟΛ ΓΙΑ ΤΗΝ ΑΕΚ", 1295, u - 0.431, 83, MINT)
        elif key in ("offside", "var"):
            review(fr, t)
        elif key in ("given", "lar"):
            slab(fr, "ΤΟ ΓΚΟΛ ΜΕΤΡΑΕΙ", 777, t - 22.199, 65, MINT, rot=0)
            board(fr, t, (0, 0), (0, 1), 22.295, "ΦΑΡΑΖ   5’", MINT, t - 22.44)
        elif key in ("brazil", "marq"):
            slab(fr, "ΜΑΡΚΙΝΙΟΣ", 779, t - 25.435, 71, GOLD, rot=0)
            board(fr, t, (0, 1), (1, 1), 26.166, "ΠΡΩΤΟ ΔΕΚΑΛΕΠΤΟ", WHITE, t - 25.543)
        elif key == "endmatch":
            slab(fr, "ΤΕΛΙΚΟ ΑΠΟΤΕΛΕΣΜΑ", 790, u + 0.068, 63, WHITE, rot=0)
            board(
                fr, t, (1, 1), (1, 1), 27.63, "ΓΣΠ   /   11 ΜΑΪΟΥ 2024", GOLD, u - 0.06
            )
        elif key == "rule":
            pair(fr, u + 0.041, 790, 176, 145)
            hero(fr, "ΙΣΟΒΑΘΜΙΑ", 1059, 169, WHITE, u + 0.019)
            slab(fr, "ΤΑ ΜΕΤΑΞΥ ΤΟΥΣ ΜΑΤΣ", 1281, u - 0.43, 74, GOLD)
        elif key == "fixtures":
            fixture_table(fr, t, self.rows)
        elif key == "total":
            split_points(fr, t, self.totals)
        elif key == "years":
            season(fr, u)
        elif key in ("lift", "lift2"):
            hero(fr, "ΑΠΟΕΛ", 1029, 221, WHITE, t - 45.555)
            hero(fr, "ΠΡΩΤΑΘΛΗΤΗΣ", 1246, 150, GOLD, t - 45.988)
        elif key == "champ":
            hero(fr, "29ο", 1041, 296, GOLD, u + 0.109, f=1)
            hero(fr, "ΠΡΩΤΑΘΛΗΜΑ", 1276, 141, WHITE, u - 0.019)
            if 0.011 < u < 1.01:
                sparkle(fr, 786, 939, u - 0.011)
        elif key == "end":
            badge(fr, 0, X, 705, 252, u + 0.084)
            hero(fr, "ΑΠΟΕΛ", 968, 179, GOLD, u + 0.026, rot=0)
            self.outro(fr, t)
        if 45.7 < t < 50.82:
            confetti(fr, t - 45.7 if t < 48.05 else t - 48.05)
        header(fr, self.logo, t)
        self.subtitles(fr, t)
        for at in (5.46, 32.353):
            if abs(at - t) < 0.25:
                swipe(fr, t - at)
        for at in (13.77, 43.548):
            if abs(at - t) < 0.31:
                bigball(fr, t - at)
        return fr.convert("RGB")


if __name__ == "__main__":
    edit = Decider()
    if "--preview" in sys.argv:
        sheet(
            edit,
            [
                0,
                1.64,
                2.77,
                4.76,
                7.44,
                9.33,
                12.41,
                15.10,
                16.56,
                17.90,
                19.86,
                21.64,
                22.94,
                24.78,
                25.94,
                27.26,
                28.75,
                30.96,
                33.73,
                35.81,
                36.98,
                38.67,
                40.31,
                42.89,
                45.21,
                46.48,
                47.41,
                49.34,
                51.58,
                53.35,
            ],
            ROOT / ".cache/decider.jpg",
            cols=5,
        )
    else:
        render(edit, OUT, mix, gain=-0.32)
