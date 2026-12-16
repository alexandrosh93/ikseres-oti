"""Hybrid episode • 14 days to decide a title. python make_title_2014.py [--preview]"""

import bisect
import math
import sys
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw

from make_ael_2012 import CREAM, GOLD, INK, club, confetti, film, sparkle, veil
from make_pafos import ROOT, Derby, bigball, render, sheet
from make_video import FPS, H, W, ease, ease_out, ease_out_back, place
from pafos_graphics import WHITE, flare, football, say, tag, title
from title_audio import mix

CFG = ROOT / "configs/ael_apoel_2014.json"
OUT = ROOT.parent / "videos/hxeres_oti_ael_apoel_2014.mp4"
ORANGE = (255, 139, 52)
ICE = (174, 208, 240)
RED = (255, 113, 88)
DEEP = (3, 12, 30)


@lru_cache(8)
def plate(key):
    path = (
        ROOT
        / "posts"
        / ("ael_stands.jpg" if key == "stands" else f"title2014/{key}.jpg")
    )
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    img = cv2.addWeighted(img, 1.22, cv2.GaussianBlur(img, (0, 0), 1.5), -0.22, 0)
    lut = np.stack(
        [
            np.interp(np.arange(256), [0, 48, 125, 203, 255], v)
            for v in (
                [3, 37, 132, 215, 255],
                [10, 44, 124, 212, 249],
                [29, 68, 124, 209, 240],
            )
        ],
        axis=1,
    ).astype("uint8")
    return cv2.LUT(img, lut.reshape(1, 256, 3))


def canvas(shot, u):
    _, key, fx, fy, zoom, dim = shot
    img = plate(key)
    h, w = img.shape[:2]
    k = max(W / w, 1228 / h) * zoom * (1 + 0.085 * math.exp(-13 * u) + 0.021 * u)
    x = max(W - w * k, min(0, 540 - fx * w * k + 17 * math.sin(1.48 * u)))
    y = max(1150 - h * k, min(170, 541 - fy * h * k))
    bg = cv2.warpAffine(
        img,
        np.float32([[k, 0, x], [0, k, y]]),
        (W, 1340),
        borderMode=cv2.BORDER_REPLICATE,
    )
    fr = Image.new("RGBA", (W, H), INK)
    fr.paste(Image.fromarray(bg), (0, 0))
    fr.alpha_composite(veil(dim))
    return fr


def header(fr, logo, i):
    place(fr, logo, 222, 127)
    lab = (
        "ΠΡΩΤΑΘΛΗΜΑ   /   2013–14"
        if i < 3 or i > 20 or i == 17
        else "ΤΣΙΡΕΙΟ   /   17.05.2014"
        if i < 10
        else "ΜΑΪΟΣ   /   2014"
        if i == 10
        else "ΛΑΡΝΑΚΑ   /   31.05.2014"
        if i < 18
        else "ΕΦΕΣΗ   /   06.06.2014"
    )
    tx = title(lab, 31, CREAM, 2)
    place(fr, tx, 985 - tx.width / 2, 125)
    d = ImageDraw.Draw(fr)
    d.line((985 - tx.width, 159, 985, 159), GOLD, 4)
    d.line((885, 159, 985, 159), ORANGE, 4)


def badge(fr, txt, y, col=GOLD, rot=3, sz=56, z=1, opacity=1):
    im = tag(txt, sz, col)
    place(fr, im, 540, y, z * min(1, 885 / im.width), opacity, rot)


def crest(fr, key, x, y, size, z=1):
    c = GOLD if key == "ael" else ORANGE
    place(fr, flare(486, 486, c), x, y, size / 290, 0.32)
    place(fr, club(key, size), x, y, z)


def titlecard(fr, u):
    q = ease_out(u / 0.29)
    for k, (key, name, col) in enumerate(
        [("ael", "ΑΕΛ", GOLD), ("apoel", "ΑΠΟΕΛ", WHITE)]
    ):
        x = [286, 794][k] + (2 * k - 1) * 73 * (1 - q)
        crest(fr, key, x, 925, 221, 0.91 + 0.09 * q)
        say(fr, name, x, 1164, 166, col, w=431, z=0.94 + 0.06 * q)
    d = ImageDraw.Draw(fr)
    d.line((578, 865, 510, 1211), CREAM, 5)
    badge(fr, "ΜΑΤΣ ΤΙΤΛΟΥ", 1363, sz=60, z=0.92 + 0.08 * q)


def dial(fr, u):
    d = ImageDraw.Draw(fr)
    x, y = 540, 762
    q = ease_out(u / 1.82)
    for r in (356, 434):
        d.ellipse((x - r, y - r, x + r, y + r), outline=(66, 93, 124), width=3)
    for i in range(90):
        theta = 2 * math.pi * i / 90 - math.pi / 2
        xy = lambda r, theta=theta: (x + math.cos(theta) * r, y + math.sin(theta) * r)
        d.line(
            (xy(380 if i % 5 == 0 else 401), xy(421)),
            fill=GOLD if i < 90 * q else (121, 150, 179),
            width=8 if i % 5 == 0 else 4,
        )
    d.arc((106, 328, 974, 1196), -90, 360 * q - 90, GOLD, 7)
    a = math.pi * (2 * q - 0.5)
    place(fr, flare(260, 260, CREAM), x + 434 * math.cos(a), y + 434 * math.sin(a))
    say(fr, "90′", 550, 713, 391, WHITE, f=1, w=656, z=0.91 + 0.09 * ease_out(u / 0.28))
    say(fr, "ΛΕΠΤΑ", 540, 977, 83, GOLD, f=1)
    badge(fr, "ΓΙΑ ΤΟΝ ΤΙΤΛΟ", 1343, WHITE, sz=65)


@lru_cache(26)
def flap_art(text, color, w, h):
    im = Image.new("RGBA", (w, h))
    dr = ImageDraw.Draw(im)
    dr.rounded_rectangle(
        (0, 0, w - 1, h - 1), 30, fill=(16, 36, 64), outline=(106, 133, 165), width=3
    )
    dr.rounded_rectangle((3, 3, w - 4, h // 2 + 34), 29, fill=(26, 52, 84))
    dr.rectangle((3, h // 2 - 1, w - 4, h // 2 + 35), fill=(16, 36, 64))
    say(im, str(text), w // 2, h // 2, round(h * 0.99), color, w=w - 41, slant=0, f=1)
    return im


def flap(fr, x, y, before, after, progress, w=314, h=425, col=WHITE):
    # A split flap has a fixed top and bottom and one free hinged leaf.
    b = flap_art(before, col, w, h)
    a = flap_art(after, col, w, h)
    p = min(1, max(0, progress))
    half = h // 2
    elem = Image.new("RGBA", (w, h))
    elem.paste(a.crop((0, 0, w, half)), (0, 0))
    elem.paste(b.crop((0, half, w, h)), (0, half))
    c = math.cos(math.pi * p)
    size = round(half * abs(c))
    if size:
        leaf = b.crop((0, 0, w, half)) if c > 0 else a.crop((0, half, w, h))
        leaf = leaf.resize((w, size), Image.Resampling.BICUBIC)
        if abs(c) < 0.998:
            leaf = Image.blend(
                leaf, Image.new("RGBA", leaf.size, DEEP), 0.48 * (1 - abs(c))
            )
        elem.alpha_composite(leaf, (0, half - size if c > 0 else half))
    d = ImageDraw.Draw(elem)
    d.rectangle((0, half - 2, w, half + 2), fill=(3, 10, 22))
    for j in [2, w - 17]:
        d.rounded_rectangle(
            (j, half - 16, j + 15, half + 16),
            5,
            fill=DEEP,
            outline=(125, 147, 184),
            width=2,
        )
    place(fr, elem, x, y)


def calendar(fr, u, days):
    if days:
        value = 14 * min(1, u / 1.45)
        before = int(value)
        after = min(14, before + 1)
        p = min(1, (value - before) * 1.5)
        lab = "17  —  31   ΜΑΪΟΥ  2014"
    else:
        value = min(2, max(0, (u - 0.09) * 2.1))
        before = 17 + 7 * int(value)
        after = min(31, before + 7)
        p = min(1, (value - int(value)) * 1.37)
        lab = "ΣΑΒΒΑΤΟ"
    badge(fr, lab, 441, sz=54, rot=2)
    for k, x in enumerate((370, 710)):
        a, b = f"{before:02d}"[k], f"{after:02d}"[k]
        flap(fr, x, 819, a, b, p if a != b else 1, 322, 474, WHITE)
    say(
        fr,
        "ΜΕΡΕΣ" if days else "ΜΑΪΟΥ",
        540,
        1246,
        223,
        GOLD,
        rot=3,
        z=0.93 + 0.07 * ease_out(u / 0.28),
    )
    if days and u > 1.3:
        sparkle(fr, 836, 593, u - 1.19)


def score(fr, b, tagline, col=GOLD, p=1, y=1114):
    for j, (key, label) in enumerate([("ael", "ΑΕΛ"), ("apoel", "ΑΠΟΕΛ")]):
        x = [181, 899][j]
        crest(fr, key, x, y - 41, 178)
        say(fr, label, x, y + 103, 48, WHITE, w=212)
    for k, x in enumerate([400, 680]):
        right = bool(k)
        before = 1 if right and b == 3 else 0
        flap(
            fr,
            x,
            y,
            before,
            b if right else 0,
            p if right else 1,
            202,
            275,
            ORANGE if b and right else WHITE,
        )
    say(fr, "–", 540, y - 8, 84, WHITE, slant=0, f=1, w=63)
    badge(fr, tagline, y + 256, col, sz=50)


def mark(fr, x, y, col, scale=1):
    d = ImageDraw.Draw(fr)
    d.ellipse(
        (x - 30 * scale, y - 30 * scale, x + 30 * scale, y + 30 * scale),
        fill=INK,
        outline=col,
        width=8,
    )


@lru_cache(1)
def pitch():
    im = Image.new("RGBA", (W, H))
    d = ImageDraw.Draw(im)

    def xy(x, y):
        return (round(540 + x * (0.70 + 0.30 * y)), round(403 + 860 * y))

    def box(w, h):
        d.line(
            [xy(-w, 0), xy(-w, h), xy(w, h), xy(w, 0), xy(-w, 0)], (141, 199, 210), 4
        )

    for k in range(12):
        y = k / 12
        d.polygon(
            [xy(-481, y), xy(481, y), xy(481, y + 1 / 12), xy(-481, y + 1 / 12)],
            (7, 51 + (k % 2) * 7, 72 + (k % 2) * 7),
        )
    d.arc((419, 670, 661, 866), 4, 176, (142, 203, 210), 4)
    box(481, 1)
    box(434, 0.44)
    box(249, 0.164)
    d.ellipse((534, 646, 546, 658), WHITE)
    for j in range(17):
        x = 425 + j * 14.375
        d.line((x, 323, x, 403), (140, 162, 183), 2)
    for j in range(6):
        d.line((425, 323 + j * 16, 655, 323 + j * 16), (140, 162, 183), 2)
    d.line([(425, 403), (425, 323), (655, 323), (655, 403)], WHITE, 8)
    return im


def play(fr, t, cues, save=False):
    fr.alpha_composite(pitch())
    d = ImageDraw.Draw(fr)
    a, b, c, g = (375, 1024), (581, 444), (712, 656), (478, 368)
    if save:
        a, b = (401, 762), (567, 435)
        moves = [(a, b, 37.31, cues["save"], GOLD)]
        labels = [(a, "ΝΤΕΝΤΕ", GOLD, (355, 879)), (b, "ΠΑΡΝΤΟ", ORANGE, (773, 482))]
    else:
        moves = [
            (a, b, cues["shot"], cues["block"], ORANGE),
            (b, c, cues["block"], 33.73, GOLD),
            (c, g, cues["rebound"], cues["goal"], ORANGE),
        ]
        labels = [
            (a, "ΒΙΝΙΣΙΟΥΣ", ORANGE, (334, 1138)),
            (b, "ΦΕΓΚΡΟΥΣ", GOLD, (300, 490)),
            (c, "ΣΕΡΙΝΤΑΝ", ORANGE, (796, 754)),
        ]
    ball = a
    for start, end, t0, t1, col in moves:
        if t < t0:
            break
        q = min(1, (t - t0) / (t1 - t0))
        v = 1 - (1 - q) ** 1.39
        ball = tuple(round(i + (j - i) * v) for i, j in zip(start, end))
        d.line([start, ball], col, 10)
        for k in range(1, 15, 2):
            if k / 15 < v:
                x, y = [i + (j - i) * k / 15 for i, j in zip(start, end)]
                d.ellipse((x - 3, y - 3, x + 3, y + 3), WHITE)
    for j, (point, label, col, pos) in enumerate(labels):
        mark(fr, *point, col)
        q = ease_out((t - ([36.52, 37.18] if save else [30.18, 31.7, 33.08])[j]) / 0.28)
        place(fr, tag(label, 37, col), *pos, 0.85 + 0.15 * q, q)
    z = 0.80 + ball[1] * 0.00023
    place(fr, football(t * 6, 85), *ball, z)
    q = t - (cues["save"] if save else cues["block"])
    if 0 < q < 0.36:
        x, y = b
        r = 44 + 145 * q
        d.ellipse(
            (x - r, y - r, x + r, y + r), outline=WHITE, width=max(1, int(8 - 21 * q))
        )
    badge(
        fr,
        ("ΑΠΟΚΡΟΥΣΗ ΠΑΡΝΤΟ" if t >= 38.17 else "ΚΑΘΥΣΤΕΡΗΣΕΙΣ")
        if save
        else "45′   /   Η ΦΑΣΗ ΤΟΥ ΓΚΟΛ",
        1366,
        sz=47,
    )
    say(fr, "ΣΧΗΜΑΤΙΚΗ ΑΠΕΙΚΟΝΙΣΗ", 540, 1732, 28, ICE, f=2, slant=0)


def wipe(fr, dt):
    mid = 540 + dt * 12830
    d = ImageDraw.Draw(fr)
    for a, b, col in [
        (-1040, -828, GOLD),
        (-828, 808, INK),
        (810, 836, WHITE),
        (836, 1064, ORANGE),
    ]:
        d.polygon(
            [
                (mid + a + 324, 0),
                (mid + b + 324, 0),
                (mid + b - 324, H),
                (mid + a - 324, H),
            ],
            col,
        )
    for k, key in enumerate(["ael", "apoel"]):
        place(fr, club(key, 279), mid + (2 * k - 1) * 183, 903)
    d.line((mid + 49, 755, mid - 49, 1051), GOLD, 4)


class Decider(Derby):
    def __init__(self):
        super().__init__(CFG)

    def frame(self, n):
        t = n / FPS
        i = bisect.bisect_right(self.changes, t) - 1
        shot = self.shots[i]
        u = t - shot[0]
        if t >= self.t_end:
            fr = Image.new("RGBA", (W, H), INK)
            self.outro(fr, t)
            a = ease_out(u / 0.31) * (1 - ease((t - self.cues["follow"] + 0.61) / 0.34))
            if a > 0:
                say(fr, "ΠΟΥ ΕΙΔΕΣ", 540, 762, 161, WHITE, w=855, alpha=a)
                say(fr, "ΤΟ ΜΑΤΣ;", 540, 963, 210, GOLD, w=874, alpha=a)
            self.subtitles(fr, t)
            if u < 0.31:
                bigball(fr, u)
            return fr.convert("RGB")
        fr = canvas(shot, u)
        q = ease_out(u / 0.36)
        z = 0.9 + 0.1 * q
        if i in (2, 8, 9, 10, 17, 21):
            film(fr, t, 0.54 if i != 9 else 0.32)
        header(fr, self.logo, i)
        if i == 0:
            titlecard(fr, u)
        elif i == 1:
            dial(fr, u)
        elif i in (2, 10):
            calendar(fr, u, i == 2)
        elif i == 3:
            badge(fr, "ΣΑΒΒΑΤΟ", 914, WHITE, z=z)
            say(fr, "17 ΜΑΪΟΥ", 540, 1111, 219, GOLD, w=893, rot=4, z=z)
            say(fr, "2014", 540, 1328, 220, WHITE, f=1, rot=4, z=z)
        elif i == 4:
            badge(fr, "ΤΕΛΕΥΤΑΙΑ ΑΓΩΝΙΣΤΙΚΗ", 939, WHITE, sz=47, z=z)
            say(fr, "ΤΣΙΡΕΙΟ", 540, 1169, 275, GOLD, w=891, rot=4, z=z)
            say(fr, "ΛΕΜΕΣΟΣ", 540, 1370, 82, WHITE, f=2, rot=4)
        elif i in (5, 6):
            key, txt, points, sub, color = (
                ("ael", "ΑΕΛ", "81", "ΑΡΚΕΙ Η ΙΣΟΠΑΛΙΑ", GOLD)
                if i == 5
                else ("apoel", "ΑΠΟΕΛ", "78", "ΜΟΝΟ ΝΙΚΗ", ORANGE)
            )
            crest(fr, key, 540, 853, 238, z)
            say(fr, txt, 540, 1082, 182, WHITE, z=z)
            badge(fr, points + "   ΒΑΘΜΟΙ", 1227, color, 0, 45)
            say(
                fr,
                sub,
                540,
                1371,
                111,
                color,
                w=895,
                z=0.94 + 0.06 * ease_out((u - 0.49) / 0.19),
            )
        elif i == 7:
            badge(fr, "51′", 840, WHITE, rot=0, sz=75, z=z)
            score(fr, 0, "Β΄ ΗΜΙΧΡΟΝΟ", GOLD, y=1118)
        elif i == 8:
            crest(fr, "apoel", 540, 648, 246, z)
            badge(fr, "ΤΡΑΥΜΑΤΙΣΜΟΣ", 935, WHITE, sz=55)
            say(fr, "ΚΑΚΑ", 540, 1182, 338, GOLD, z=z)
        elif i == 9:
            say(fr, "51′", 540, 727, 519, WHITE, f=1, z=z)
            badge(
                fr,
                "ΔΙΑΚΟΠΗ",
                1086,
                RED,
                sz=132,
                rot=6,
                z=0.88 + 0.12 * ease_out_back(u / 0.26),
            )
            say(fr, "ΑΕΛ    0 – 0    ΑΠΟΕΛ", 540, 1322, 69, WHITE, f=1, slant=0)
        elif i == 11:
            for j, key in enumerate(("ael", "apoel")):
                crest(fr, key, 540 + (2 * j - 1) * (178 + 310 * (1 - q)), 935, 221, z)
            say(fr, "31 ΜΑΪΟΥ", 540, 1189, 203, GOLD, rot=4, w=875, z=z)
            badge(fr, "ΕΠΑΝΑΛΗΨΗ", 1375, WHITE, sz=51)
        elif i == 12:
            badge(fr, "ΛΑΡΝΑΚΑ", 947, GOLD, z=z)
            say(fr, "ΑΝΤΩΝΗΣ", 540, 1100, 178, WHITE, w=865, rot=3)
            say(fr, "ΠΑΠΑΔΟΠΟΥΛΟΣ", 540, 1253, 150, WHITE, w=910, rot=3)
            badge(
                fr,
                "ΚΕΚΛΕΙΣΜΕΝΩΝ ΤΩΝ ΘΥΡΩΝ",
                1412,
                GOLD,
                sz=41,
                opacity=ease_out((u - 1.12) / 0.28),
            )
        elif i in (13, 15):
            play(fr, t, self.cues, i == 15)
        elif i == 14:
            score(fr, 1, "45′   /   ΣΕΡΙΝΤΑΝ", GOLD, ease_out(u / 0.24))
        elif i == 16:
            crest(fr, "apoel", 540, 862, 225, z)
            say(fr, "23ο", 540, 1123, 307, GOLD, f=1, z=z, rot=3)
            say(fr, "ΠΡΩΤΑΘΛΗΜΑ", 540, 1360, 153, WHITE, w=885, z=z, rot=3)
            sparkle(fr, 625, 798, u + 0.15)
            confetti(fr, u + 0.04)
        elif i == 17:
            decision = t >= 44.22
            badge(
                fr, "06.06.2014" if decision else "31.05.2014", 451, WHITE, sz=52, rot=0
            )
            score(
                fr,
                3 if decision else 1,
                "ΕΠΙΣΗΜΟ ΣΚΟΡ" if decision else "ΣΤΟ ΓΗΠΕΔΟ",
                ORANGE if decision else GOLD,
                (t - 44.22) / 0.26 if decision else 1,
                y=796,
            )
            if t >= 44.46:
                say(
                    fr,
                    "ΜΕΤΑ ΤΗΝ ΕΦΕΣΗ",
                    540,
                    1247,
                    111,
                    WHITE,
                    w=870,
                    z=0.93 + 0.07 * ease_out((t - 44.46) / 0.22),
                )
        elif i == 18:
            badge(fr, "6 ΜΕΡΕΣ ΜΕΤΑ", 937, WHITE)
            say(fr, "6 ΙΟΥΝΙΟΥ", 540, 1145, 222, GOLD, w=890, z=z, rot=4)
            say(fr, "2014", 540, 1347, 165, WHITE, f=1, rot=4)
        elif i == 19:
            badge(fr, "ΑΠΟΦΑΣΗ", 916, WHITE, z=z)
            say(fr, "ΔΕΚΤΗ Η", 540, 1100, 199, WHITE, w=861, rot=3)
            say(fr, "ΕΦΕΣΗ", 540, 1321, 247, GOLD, z=z, rot=3)
        elif i == 20:
            badge(fr, "ΤΣΙΡΕΙΟ   /   17.05.2014", 851, WHITE, sz=45, z=z)
            score(fr, 3, "ΚΑΤΑΚΥΡΩΣΗ ΥΠΕΡ ΑΠΟΕΛ", GOLD, y=1102)
        elif i == 21:
            say(fr, "0–1", 528, 635, 309, WHITE, f=1)
            badge(fr, "ΣΤΟ ΓΗΠΕΔΟ", 846, WHITE, sz=43, rot=0)
            say(
                fr,
                "0–3",
                528,
                1102,
                333,
                GOLD,
                f=1,
                z=0.9 + 0.1 * ease_out((u - 0.23) / 0.25),
            )
            badge(fr, "ΜΕΤΑ ΤΗΝ ΕΦΕΣΗ", 1333, GOLD, sz=43, rot=0)
        elif i == 22:
            crest(fr, "apoel", 540, 886, 218, z)
            say(fr, "ΑΠΟΕΛ", 540, 1152, 256, GOLD, rot=4, z=z)
            badge(fr, "ΠΡΩΤΑΘΛΗΤΗΣ  2013/14", 1361, WHITE, sz=52)
            confetti(fr, u + 0.28)
        self.subtitles(fr, t)
        for at in (
            1.32,
            3.94,
            5.4,
            9.13,
            11.47,
            13.42,
            15.52,
            23.07,
            24.44,
            26.54,
            35.13,
            36.14,
            38.17,
            39.08,
            42.31,
            44.35,
            46.6,
            48.36,
            51.19,
            52.32,
        ):
            dt = t - at
            if -0.09 < dt < 0.20:
                k = math.exp(-19 * abs(dt))
                fr = Image.blend(
                    fr,
                    Image.new("RGBA", fr.size, (255, 239, 178)),
                    (0.42 if at in (35.13, 39.08) else 0.19) * k,
                )
                place(fr, flare(1280, 1170, GOLD), 120 + dt * 2900, 680, 1, 0.6 * k)
        for at in (6.57, 45.34):
            if abs(t - at) < 0.16:
                wipe(fr, t - at)
        for at in (29.47, self.t_end):
            if abs(t - at) < 0.31:
                bigball(fr, t - at)
        return fr.convert("RGB")


if __name__ == "__main__":
    (ROOT / ".cache").mkdir(exist_ok=True)
    edit = Decider()
    if "--preview" in sys.argv:
        sheet(
            edit,
            [
                0.56,
                2.4,
                5.85,
                7.55,
                10.36,
                12.58,
                14.55,
                16.75,
                19.74,
                22.58,
                24.25,
                25.15,
                28.5,
                31.59,
                32.86,
                34.4,
                34.96,
                35.72,
                38.45,
                40.5,
                43.53,
                44.86,
                45.94,
                47.79,
                49.94,
                51.95,
                53.79,
                55.55,
                57.5,
                58.59,
            ],
            ROOT / ".cache/title.jpg",
            cols=5,
        )
    else:
        render(edit, OUT, mix, gain=0.08)
