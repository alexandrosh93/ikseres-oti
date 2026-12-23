"""Apollon's unbeaten season. python make_apollon_2006.py [--preview]"""

import bisect
import csv
import hashlib
import json
import math
import sys
import urllib.request
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from apollon_audio import mix
from make_ael_2012 import club, confetti, film, sparkle
from make_pafos import ROOT, Derby, bigball, render, sheet
from make_title_2014 import flap
from make_video import FPS, H, W, ease, ease_out, ease_out_back, place
from pafos_graphics import WHITE, flare, say, tag, title

CFG = ROOT / "configs/apollon_2006.json"
ART = ROOT / "posts/apollon2006"
PHOTOS = ROOT / ".cache/apollon2006"
OUT = ROOT.parent / "videos/hxeres_oti_apollon_2006.mp4"
INK = (3, 11, 30)
DEEP = (6, 26, 63)
BLUE = (19, 87, 242)
SKY = (72, 218, 255)
ICE = (189, 224, 255)
GOLD = (255, 210, 61)
GREEN = (35, 224, 156)
CORAL = (255, 107, 79)
X = 519
pi = math.pi
sin, cos = math.sin, math.cos


def prepare():
    # The club hosts the source gallery. Keep the originals in the local cache.
    PHOTOS.mkdir(exist_ok=True, parents=True)
    for name, item in json.loads((ART / "photos.json").read_text()).items():
        dest = PHOTOS / name
        if not dest.exists():
            with urllib.request.urlopen(item["url"], timeout=28) as res:
                data = res.read()
            if hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ValueError(f"Unexpected photograph at {item['url']}")
            dest.write_bytes(data)
        if hashlib.sha256(dest.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Check original archive file: {dest}")


def matches():
    with (ART / "results.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    results = []
    for i, r in enumerate(rows):
        assert int(r["round"]) == i + 1
        g, h = int(r["home_goals"]), int(r["away_goals"])
        if r["away"] == "Απόλλων":
            g, h = h, g
        else:
            assert r["home"] == "Απόλλων"
        results.append((g, h))
    return results


@lru_cache(9)
def original(key):
    return cv2.cvtColor(cv2.imread(str(PHOTOS / f"{key:02d}.jpg")), cv2.COLOR_BGR2RGBA)


@lru_cache(4)
def shade(level):
    y, x = np.mgrid[:H, :W].astype("f")
    a = np.interp(
        y,
        [0, 160, 343, 635, 806, 935, 1140, 1325, H],
        [0.93, 0.48, 0.036, 0.012, 0.102, 0.41, 0.956, 1, 1],
    )
    a = 1 - (1 - a) * (1 - 0.19 * ((x - 540) / 540) ** 2) * (1 - level)
    skin = np.empty((H, W, 4), np.uint8)
    l = np.exp(-(((x + 24) / 722) ** 2 + ((y - 1127) / 485) ** 2))
    r = np.exp(-(((x - 1120) / 690) ** 2 + ((y - 1300) / 439) ** 2))
    lines = (((x + y * 0.6) % 100) < 2) & (y > 980)
    for j, c in enumerate(INK):
        skin[:, :, j] = (
            c + l * (6, 45, 138)[j] + r * (6, 42, 99)[j] + lines * (0, 6, 16)[j]
        )
    skin[:, :, 3] = a * 255
    return Image.fromarray(skin)


def scene(shot, u, duration):
    _, key, idx, cx, cy, zoom = shot
    im = original(idx)
    h, w = im.shape[:2]
    p = u / duration
    if key == "rewind":
        p = 1 - p
    z = zoom * (1.0 + 0.11 * math.exp(-13 * u) + 0.067 * p)
    k = max(W / w, 1289 / h) * z
    if idx == 45:
        k = max(k, W / (w * 0.354))
    pan = 17 * sin(u * 1.52) + (p - 0.5) * (
        -83 if key in ["manager", "sosin", "day", "turn"] else 41
    )
    left = max(W - w * k, min(0, 535 - cx * w * k + pan))
    top = min(166, max(1274 - h * k, 506 - cy * h * k))
    bg = cv2.warpAffine(
        im,
        np.float32([[k, 0, left], [0, k, top]]),
        (W, 1342),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    fr = Image.new("RGBA", (W, H), INK)
    fr.paste(Image.fromarray(bg))
    shade_amount = (
        0.49
        if key in ("other", "draw")
        else 0.24
        if key in ("before", "season", "score")
        else 0
    )
    fr.alpha_composite(shade(shade_amount))
    return fr


def header(fr, mark, t, key):
    place(fr, mark, 220, 138, 0.965)
    info = "ΑΡΧΕΙΟ   /   APOLLON FC"
    if key in ("day", "last", "before", "other", "behind", "score", "win", "again"):
        info = "06.05.2006   /   26η"
    if key in ("rewind", "aek", "aekfinal"):
        info = "08.04.2006   /   23η"
    if key in ("years", "champions", "third", "season", "zero"):
        info = "ΠΡΩΤΑΘΛΗΤΕΣ   /   2006"
    say(fr, info, 816, 136, 35, WHITE, w=344, slant=0.02, f=2)
    d = ImageDraw.Draw(fr)
    for j in range(3):
        x = 971 - 30 * j
        d.polygon(
            [(x, 181), (x + 18, 181), (x + 30, 164), (x + 12, 164)],
            (GOLD, WHITE, SKY)[j],
        )
    d.line((674, 173, 900, 173), SKY, 2)


def edge(fr, t):
    # Diagonal stadium floodlight reflections at the lower edge.
    for sign in (-1, 1):
        d = ImageDraw.Draw(fr)
        for i in range(7):
            x = (0 if sign == 1 else W) + sign * (56 * i - 74)
            a = 0.57 + 0.38 * sin(4 * t - i * 0.62)
            c = tuple(int(k * a) for k in (14, 96, 206))
            d.polygon(
                [
                    (x, 1919),
                    (x + sign * 181, 1704),
                    (x + sign * 197, 1704),
                    (x + sign * 14, 1919),
                ],
                c,
            )


def slab(fr, label, y, v, size=55, color=SKY, w=827, x=X, rot=2):
    if v < 0:
        return
    q = ease_out_back(v / 0.256)
    im = tag(label, size, color, 0)
    place(
        fr,
        im,
        x - 57 * (1 - q),
        y,
        (0.74 + 0.26 * q) * min(1, w / im.width),
        0.26 + 0.74 * ease_out(v / 0.12),
        rot,
    )


@lru_cache(104)
def metal(s, size, col, maxw, face):
    im = title(s, size, col, face, 0.106)
    if im.width > maxw:
        im = im.resize(
            (maxw, round(im.height * maxw / im.width)), Image.Resampling.LANCZOS
        )
    mask = im.getchannel("A")
    h, w = im.height, im.width
    ry = np.linspace(0, 1, h)
    color = np.array(col)
    grad = np.stack(
        [
            np.interp(
                ry,
                [0, 0.36, 0.78, 1],
                [min(255, c * 1.08 + 15), c, min(255, c * 1.02), c * 0.79],
            )
            for c in color
        ],
        axis=-1,
    )
    fill = Image.fromarray(np.repeat(np.uint8(grad[:, None, :]), w, axis=1))
    fill.putalpha(mask)
    out = Image.new("RGBA", (w + 36, h + 42))
    shadow = Image.new("RGBA", im.size, INK)
    shadow.putalpha(mask.filter(ImageFilter.MaxFilter(7)))
    out.alpha_composite(shadow, (17, 20))
    out.alpha_composite(shadow, (16, 24))
    out.alpha_composite(fill, (18, 15))
    return out


def hero(fr, s, y, sz, c, v, rot=2, w=861, f=0, x=X):
    if v < 0:
        return
    q = ease_out_back(v / 0.259, 1.31)
    place(
        fr,
        metal(s, sz, c, w, f),
        x + 37 * (1 - q),
        y + 53 * (1 - q),
        0.808 + 0.192 * q,
        0.35 + 0.65 * ease_out(v / 0.104),
        rot,
    )


def crest(fr, team, x, y, size, age):
    if age < 0:
        return
    q = ease_out_back(age / 0.31, 1.28)
    place(fr, flare(335, 335, (26, 120, 255)), x, y, size / 148, 0.31 * q)
    place(
        fr,
        club(team, size),
        x,
        y + 21 * (1 - q),
        0.38 + 0.62 * q,
        0.35 + 0.65 * q,
        -15 * (1 - q),
    )


def ring(fr, x, y, r, u):
    d = ImageDraw.Draw(fr)
    for i in range(56):
        a = pi * (i / 28 - 0.55) + 0.083 * u
        if i > 56 * ease_out(u / 0.52):
            continue
        dr = 16 if i % 7 == 0 else 6
        dx, dy = cos(a), sin(a)
        d.line(
            (x + dx * r, y + dy * r, x + dx * (r - dr), y + dy * (r - dr)),
            WHITE if dr == 16 else SKY,
            4,
        )
    d.arc(
        (x - r - 7, y - r - 7, x + r + 7, y + r + 7),
        start=43 * u,
        end=43 * u + 104 * ease_out(u / 0.42),
        fill=GOLD,
        width=5,
    )


def score(fr, a, b, u, progress=1, final=False):
    # The score always uses home-team-first notation.
    left, right = a
    first, second = b
    c = GOLD if final else WHITE
    for i, (name, old, new) in enumerate(
        [(left, first[0], second[0]), (right, first[1], second[1])]
    ):
        x = X + (i * 2 - 1) * 191
        say(
            fr,
            name,
            x,
            927,
            63,
            WHITE,
            f=1,
            w=339,
            slant=0.03,
            alpha=ease_out((u + 0.03) / 0.17),
        )
        flap(
            fr,
            x,
            1153,
            old,
            new,
            progress,
            284,
            294,
            c if old != new or final else WHITE,
        )
    d = ImageDraw.Draw(fr)
    for y in [1123, 1183]:
        d.ellipse((X - 11, y - 11, X + 11, y + 11), SKY)


def table(fr, t, mode):
    # Compare only the two title contenders for the counterfactual.
    pair = mode == "draw"
    rows = [
        ("apollon", "ΑΠΟΛΛΩΝ", 61),
        ("omonoia", "ΟΜΟΝΟΙΑ", 60),
        ("apoel", "ΑΠΟΕΛ", 59),
    ]
    if pair:
        rows = [("omonoia", "ΟΜΟΝΟΙΑ", 63), ("apollon", "ΑΠΟΛΛΩΝ", 62)]
    if mode == "final":
        rows = [
            ("apollon", "ΑΠΟΛΛΩΝ", 64),
            ("omonoia", "ΟΜΟΝΟΙΑ", 63),
            ("apoel", "ΑΠΟΕΛ", 62),
        ]
    y0 = 944 if pair else 898
    slab(
        fr,
        "ΜΕ ΙΣΟΠΑΛΙΑ ΣΤΟ ΤΣΙΡΕΙΟ"
        if pair
        else "ΠΡΙΝ ΑΠΟ ΤΗ ΣΕΝΤΡΑ"
        if mode == "before"
        else "ΤΕΛΙΚΗ ΒΑΘΜΟΛΟΓΙΑ",
        y0 - 134,
        t + 0.07,
        62,
        GOLD if pair else SKY,
        rot=0,
    )
    for j, (key, label, points) in enumerate(rows):
        u = t - 0.126 * j
        if u < 0:
            continue
        q = ease_out(u / 0.345)
        y = y0 + 147 * j
        x = round(X - 135 * (1 - q))
        col = GREEN if key == "omonoia" else SKY if key == "apollon" else (255, 159, 61)
        d = ImageDraw.Draw(fr)
        d.rounded_rectangle(
            (x - 422, y - 64, x + 422, y + 64),
            20,
            fill=(9, 40, 87) if key == "apollon" else (3, 15, 37),
            outline=col if j == 0 else (36, 74, 114),
            width=4 if j == 0 else 2,
        )
        d.rounded_rectangle((x - 421, y - 51, x - 409, y + 51), 4, fill=col)
        if not pair:
            say(fr, str(j + 1), x - 360, y, 47, ICE, f=1)
        place(fr, club(key, 86), x - 254 - (38 if pair else 0), y, 0.9 + 0.1 * q)
        say(fr, label, x + 1, y, 66, WHITE, f=1, w=365, slant=0.04)
        say(fr, str(points), x + 311, y, 85, col, f=1, z=0.78 + 0.22 * q)
    if t > 0.7:
        slab(
            fr,
            "Η ΟΜΟΝΟΙΑ ΠΡΩΤΗ" if pair else "+1 ΒΑΘΜΟΣ",
            y0 + (260 if pair else 419),
            t - 0.7,
            58,
            GREEN if pair else GOLD,
            rot=0,
        )


def record(fr, u, stats):
    # The two strips follow match order, 13 games per round.
    for j, (g, h) in enumerate(stats):
        dx = X - 366 + (j % 13) * 61
        y = 935 + 74 * (j // 13)
        v = u - j * 0.075
        q = ease_out_back(max(0, v) / 0.162)
        d = ImageDraw.Draw(fr)
        d.rounded_rectangle(
            (dx - 26, y - 27, dx + 26, y + 27),
            9,
            fill=(9, 33, 66),
            outline=(57, 99, 150),
            width=2,
        )
        if q > 0.01:
            c = SKY if g > h else WHITE
            d.rounded_rectangle((dx - 26, y - 27 * q, dx + 26, y + 27 * q), 9, fill=c)
            say(fr, "Ν" if g > h else "Ι", dx, y, 36, INK, f=1, z=q)
    for k, (num, name, delay, col) in enumerate(
        [
            (19, "ΝΙΚΕΣ", 0.018, SKY),
            (7, "ΙΣΟΠΑΛΙΕΣ", 1.09, WHITE),
            (0, "ΗΤΤΕΣ", 2.10, GOLD),
        ]
    ):
        if u < delay:
            continue
        x = 235 + k * 287
        z = ease_out_back((u - delay) / 0.321)
        value = round(num * ease_out((u - delay) / 0.342))
        say(fr, str(value), x, 1194, 194, col, z=z, w=245, f=1)
        say(fr, name, x, 1358, 60, col, z=z, w=248)
    slab(fr, "26 ΑΓΩΝΕΣ", 780, u + 0.063, 57, GOLD, rot=0)


def change(fr, v):
    if abs(v) > 0.22:
        return
    d = ImageDraw.Draw(fr)
    centre = 540 + 9940 * v
    for a, b, col in [
        (-1054, -926, WHITE),
        (-897, -792, SKY),
        (-790, 747, BLUE),
        (748, 816, WHITE),
        (824, 916, SKY),
    ]:
        x = centre + a
        d.polygon(
            [(x + 320, 0), (centre + b + 320, 0), (centre + b - 320, H), (x - 320, H)],
            col,
        )
    place(fr, club("apollon", 405), centre, 909, 1, 1, -v * 101)


class Apollon(Derby):
    def __init__(self):
        prepare()
        self.scores = matches()
        assert len(self.scores) == 26 and sum(g > h for g, h in self.scores) == 19
        assert sum(g == h for g, h in self.scores) == 7
        assert (
            sum(g for g, h in self.scores) == 68
            and sum(h for g, h in self.scores) == 24
        )
        super().__init__(CFG)
        assert self.total == self.cfg["duration"]

    def dark_plate(self, path=None, opacity=0.2):
        pic = Image.fromarray(original(46))
        k = H / pic.height
        mat = pic.resize((round(pic.width * k), H), Image.Resampling.BICUBIC)
        x = (mat.width - W) // 2
        panel = mat.crop((x, 0, x + W, H)).filter(ImageFilter.GaussianBlur(5))
        return Image.blend(Image.new("RGBA", (W, H), (1, 23, 63)), panel, 0.28)

    def frame(self, n):
        t = n / FPS
        i = bisect.bisect_right(self.changes, t) - 1
        shot = self.shots[i]
        start, key = shot[:2]
        u = t - start
        if key == "end":
            fr = Image.new("RGBA", (W, H), INK)
            self.outro(fr, t)
            if t < 44.23:
                q = ease_out(u / 0.27) * (1 - ease((t - 43.98) / 0.25))
                say(fr, "ΠΟΙΟΝ ΠΑΙΚΤΗ", X, 782, 128, WHITE, z=q, w=847)
                say(fr, "ΘΥΜΑΣΑΙ;", X, 964, 177, SKY, z=q, w=857)
            self.subtitles(fr, t)
            bigball(fr, u)
            return fr.convert("RGB")
        fr = scene(shot, u, self.changes[i + 1] - start)
        if key in ["rewind", "aek", "aekfinal"]:
            film(fr, t, 0.45)
        edge(fr, t)
        if key == "invincible":
            crest(fr, "apollon", X, 831, 184, u + 0.152)
            hero(fr, "Ο ΑΠΟΛΛΩΝΑΣ", 1046, 153, WHITE, u + 0.173)
            if t < 1.396:
                slab(fr, "ΜΠΟΡΟΥΣΕ ΝΑ ΜΕΙΝΕΙ", 1244, t - 0.566, 83, SKY)
            else:
                hero(fr, "ΑΗΤΤΗΤΟΣ", 1269, 214, SKY, t - 1.397)
                sparkle(fr, 854, 1157, t - 1.28)
        elif key == "risk":
            hero(fr, "ΚΑΙ ΝΑ ΧΑΣΕΙ", 1025, 152, WHITE, u + 0.061)
            hero(fr, "ΤΟ ΠΡΩΤΑΘΛΗΜΑ!", 1236, 142, GOLD, t - 2.667)
        elif key == "day":
            slab(fr, "ΤΣΙΡΕΙΟ   /   ΛΕΜΕΣΟΣ", 846, u + 0.044, 55, GOLD)
            hero(fr, "6 ΜΑΪΟΥ", 1059, 203, WHITE, u - 0.034)
            hero(fr, "2006", 1292, 238, SKY, t - 4.778, f=1)
        elif key == "last":
            hero(fr, "26η", 1041, 302, SKY, u + 0.057, f=1)
            slab(fr, "ΤΕΛΕΥΤΑΙΑ ΑΓΩΝΙΣΤΙΚΗ", 1307, t - 6.299, 80, WHITE)
        elif key == "before":
            table(fr, u, "before")
        elif key == "other":
            crest(fr, "omonoia", X, 469, 292, u + 0.06)
            ring(fr, X, 469, 201, u)
            slab(fr, "ΤΕΛΙΚΟ ΑΠΟΤΕΛΕΣΜΑ", 792, u, 52, GREEN, rot=0)
            score(
                fr, ("ΑΠΕΠ", "ΟΜΟΝΟΙΑ"), ((0, 0), (0, 5)), u, ease((t - 12.147) / 0.522)
            )
            slab(fr, "60 + 3 = 63 ΒΑΘΜΟΙ", 1392, t - 12.54, 58, GREEN, rot=0)
        elif key == "draw":
            crest(fr, "apollon", X - 122, 480, 215, u + 0.03)
            crest(fr, "omonoia", X + 122, 480, 213, u - 0.077)
            table(fr, u, "draw")
        elif key == "behind":
            slab(fr, "ΤΣΙΡΕΙΟ   /   ΠΡΩΤΟ ΓΚΟΛ", 790, u + 0.042, 52, WHITE, rot=0)
            score(
                fr,
                ("ΑΠΟΛΛΩΝ", "ΑΝΟΡΘΩΣΗ"),
                ((0, 0), (0, 1)),
                u,
                ease((t - 17.76) / 0.382),
            )
            slab(fr, "ΜΠΡΟΣΤΑ Η ΑΝΟΡΘΩΣΗ", 1391, t - 18.01, 58, CORAL, rot=0)
        elif key == "manager":
            slab(fr, "Η ΟΜΑΔΑ ΤΟΥ", 1030, u + 0.107, 73, SKY)
            hero(fr, "ΜΠΕΡΝΤ ΣΤΑΝΓΚΕ", 1254, 146, WHITE, u + 0.015)
        elif key == "turn":
            hero(fr, "ΞΕΡΕΙ ΑΠΟ", 1068, 154, WHITE, u + 0.021)
            hero(fr, "ΑΝΑΤΡΟΠΕΣ", 1280, 199, GOLD, t - 21.51)
        elif key == "rewind":
            count = 26 - min(3, int(max(u, 0) * 3.98))
            hero(fr, str(count) + "η", 1070, 270, WHITE, u + 0.107, f=1)
            slab(fr, "ΑΓΩΝΙΣΤΙΚΗ", 1304, u + 0.15, 78, SKY)
            d = ImageDraw.Draw(fr)
            for k in range(3):
                x = 660 - k * 85
                d.polygon(
                    [(x - 65, 873), (x, 836), (x, 910)],
                    SKY if k <= int(u * 5) % 3 else WHITE,
                )
        elif key in ("aek", "aekfinal"):
            late = key == "aekfinal"
            slab(
                fr,
                "08 ΑΠΡΙΛΙΟΥ 2006" if not late else "ΤΕΛΙΚΟ ΑΠΟΤΕΛΕΣΜΑ",
                790,
                u + 0.039,
                55,
                GOLD if late else ICE,
                rot=0,
            )
            score(
                fr,
                ("ΑΕΚ", "ΑΠΟΛΛΩΝ"),
                ((2, 0), (2, 3)),
                t - 23.97,
                ease((t - 26.154) / 0.457),
            )
            if late:
                slab(fr, "ΑΝΑΤΡΟΠΗ!", 1389, t - 26.53, 64, GOLD, rot=0)
        elif key == "again":
            slab(fr, "26η ΑΓΩΝΙΣΤΙΚΗ", 1033, u + 0.102, 72, SKY)
            hero(fr, "ΠΙΣΩ ΣΤΟ ΤΣΙΡΕΙΟ", 1257, 149, WHITE, u + 0.02)
        elif key in ("score", "win"):
            slab(
                fr,
                "ΑΠΟΛΛΩΝ   •   ΑΝΟΡΘΩΣΗ",
                809,
                t - 28.78,
                58,
                GOLD if key == "win" else WHITE,
                rot=0,
            )
            q = ease((t - 29.87) / 0.341)
            hero(
                fr,
                "0–1" if t < 30.042 else "3–1",
                1125,
                435,
                WHITE if t < 30.042 else GOLD,
                t - 28.75,
                rot=0,
                w=835,
                f=1,
            )
            if q > 0:
                slab(fr, "ΤΕΛΙΚΟ", 1393, t - 30.155, 67, GOLD, rot=0)
                sparkle(fr, 866, 953, t - 30.071)
        elif key == "years":
            table(fr, u, "final")
        elif key == "champions":
            slab(fr, "1994   →   2006", 1021, u + 0.023, 93, SKY)
            hero(fr, "12 ΧΡΟΝΙΑ ΜΕΤΑ", 1256, 165, WHITE, u + 0.103)
        elif key == "third":
            hero(fr, "ΠΡΩΤΑΘΛΗΤΗΣ", 1028, 151, GOLD, u + 0.117)
            hero(fr, "ΚΥΠΡΟΥ", 1204, 199, WHITE, u - 0.045)
            slab(fr, "3ο ΠΡΩΤΑΘΛΗΜΑ", 1384, u - 0.17, 59, SKY)
        elif key == "season":
            record(fr, u, self.scores)
        elif key == "zero":
            if t < 39.22:
                record(fr, t - 36.28, self.scores)
            else:
                hero(fr, "0", 926, 437, GOLD, t - 39.2, w=578, f=1)
                hero(fr, "ΗΤΤΕΣ", 1241, 225, WHITE, t - 39.294)
                slab(fr, "ΑΗΤΤΗΤΟΣ", 1406, t - 39.404, 65, SKY)
        elif key == "sosin":
            hero(fr, "ΛΟΥΚΑΣ ΣΟΣΙΝ", 1108, 151, WHITE, u + 0.057)
            slab(fr, "28 ΓΚΟΛ ΣΕ 26 ΑΓΩΝΕΣ", 1311, u - 0.08, 74, GOLD)
        if 30.037 < t < 36.25:
            confetti(fr, t - 30.037 if t < 33.2 else t - 33.2)
        if 39.25 <= t < 40.47:
            confetti(fr, t - 39.25)
        header(fr, self.logo, t, key)
        self.subtitles(fr, t)
        for at in [3.91, 22.51, 27.54, 42.41]:
            if abs(t - at) < 0.31:
                bigball(fr, t - at)
        for at in [16.77, 33.24]:
            if abs(t - at) < 0.22:
                change(fr, t - at)
        return fr.convert("RGB")


if __name__ == "__main__":
    edit = Apollon()
    if "--preview" in sys.argv:
        sheet(
            edit,
            [
                0,
                0.98,
                1.81,
                3.21,
                5.28,
                6.83,
                9.54,
                12.95,
                15.28,
                18.55,
                20.56,
                22.01,
                23.39,
                25.17,
                26.99,
                28.27,
                29.52,
                30.75,
                32.72,
                34.06,
                35.63,
                38.39,
                39.86,
                41.53,
                43.32,
                45.69,
                46.84,
            ],
            ROOT / ".cache/apollon2006.jpg",
            cols=5,
        )
    else:
        render(edit, OUT, mix, gain=-0.57)
