"""Kouponaki's Christmas VAR sketch. Run with --preview to inspect the beats."""

import bisect
import json
import math
import sys
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from make_hybrid import Hybrid
from make_pafos import ROOT, bigball, render, sheet
from make_video import FPS, H, Intro, W, ease, ease_out, ease_out_back, place
from pafos_graphics import flare, say, tag, title
from var_audio import mix
from var_goal import AQUA, GOLD, INK, MINT, PINK, WHITE, hit, line_test, rebound

ART = ROOT / "posts/christmas_var"
OUT = ROOT.parent / "videos/hxeres_oti_christmas_var.mp4"
CONFIG = ROOT / "configs/christmas_var.json"
SIN, COS, PI = math.sin, math.cos, math.pi
NAVY = (4, 16, 45)
BLUE = (8, 45, 145)
LIME = (222, 255, 36)
# (art, horizontal focus, vertical focus, first zoom, last zoom)
LENS = {
    "stop": (3, 0.483, 0.406, 1.21, 1.01),
    "shocked": (0, 0.468, 0.376, 1.048, 1.245),
    "booth": (4, 0.398, 0.49, 1.25, 1.022),
    "cross": (1, 0.80, 0.396, 1.015, 1.126),
    "header": (2, 0.791, 0.312, 1.01, 1.213),
    "woodwork": (8, 0.50, 0.246, 1, 1.075),
    "line": (8, 0.50, 0.361, 1.27, 1.17),
    "wait": (4, 0.366, 0.418, 1.019, 1.483),
    "no": (3, 0.434, 0.44, 1.14, 1.007),
    "protest": (6, 0.469, 0.404, 1.21, 1.012),
    "cheers": (7, 0.5, 0.4, 1.04, 1.006),
}


@lru_cache(3)
def page(idx):
    p = ART / ["kickoff.png", "decision.png", "stand.png"][idx]
    return cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGBA)


@lru_cache(9)
def artwork(i):
    if i == 8:
        return page(2)
    im = page(i // 4)
    h, w = (a // 2 for a in im.shape[:2])
    x, y = i % 2 * w, (i % 4) // 2 * h
    return im[y + 4 : y + h - 4, x + 4 : x + w - 4]


@lru_cache(3)
def tint(red=0):
    y, x = np.mgrid[:H, :W].astype("f")
    alpha = np.clip((y - 819 + x * 0.068) / 601, 0, 1)
    alpha = alpha * alpha * (3 - 2 * alpha)
    pts = np.hypot((x + (y // 21 % 2) * 10) % 21 - 10, y % 21 - 10) < np.clip(
        (abs(x - 530) * 0.009 + (y - 1270) / 96), 0, 7
    )
    rays = np.maximum(0, np.sin(27 * np.arctan2(y - 1160, x - 544)) - 0.32)
    light = np.clip(1 - abs(x - 490) / 1112 - abs(y - 1564) / 692, 0, 1)
    pal = [
        ((1, 10, 37), (12, 57, 179)),
        ((51, 6, 37), (185, 6, 44)),
        ((0, 18, 40), (0, 84, 108)),
    ]
    low, high = pal[red]
    q = np.zeros((H, W, 4), np.uint8)
    for k in range(3):
        q[:, :, k] = low[k] + light * (high[k] - low[k]) + rays * 16 + pts * 14
    q[:, :, 3] = np.maximum(alpha, 0.31 * np.maximum(0, 1 - y / 228) ** 2) * 255
    return Image.fromarray(q)


@lru_cache(1)
def field():
    y, x = np.mgrid[:H, :W].astype("f")
    a = np.clip(1 - np.hypot((x - 540) / 1200, (y - 772) / 1411), 0, 1)
    pattern = (x + y * 0.6) % 140 < 69
    dots = np.hypot(x % 18 - 9, y % 18 - 9) < 4
    c = np.empty((H, W, 3), np.uint8)
    for k, v in enumerate([8, 86, 143]):
        c[:, :, k] = NAVY[k] + a * v + pattern * 6 + dots * 8
    im = Image.fromarray(c).convert("RGBA")
    d = ImageDraw.Draw(im)
    for i in [68, 994]:
        d.line((i, 120, i, H - 116), (17, 92, 149), 3)
    return im


def backdrop(key, u, length, t):
    i, cx, cy, z0, z1 = LENS[key]
    m = artwork(i)
    h, w = m.shape[:2]
    q = u / length
    z = z0 + (z1 - z0) * (0.46 * ease_out(u / 0.311) + 0.54 * q)
    if key == "protest":
        z += 0.115 * ease((t - 19.83) / 0.26)
        cx -= 0.24 * ease((t - 19.83) / 0.26)
    if key == "header":
        cy += 0.11 * ease((u - 0.39) / 0.56)
    k = z * W / w
    l = (W - k * w) * cx
    top = (1432 - k * h) * cy
    a = cv2.warpAffine(
        m,
        np.float32([[k, 0, l], [0, k, top]]),
        (W, 1430),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    fr = Image.new("RGBA", (W, H), NAVY)
    fr.paste(Image.fromarray(a))
    return fr


@lru_cache(1)
def bug():
    return Image.open(ROOT / "assets/kouponaki_logo.png").convert("RGBA")


def slash(d, x, y, w, h, c, shift=17):
    d.polygon([(x + shift, y), (x + w, y), (x + w - shift, y + h), (x, y + h)], c)


def header(fr, t, key):
    d = ImageDraw.Draw(fr)
    replay = key in ("booth", "cross", "header", "woodwork", "line")
    checking = key in ("wait", "zoom", "offside", "horn", "no")
    col = GOLD if replay else MINT if checking else PINK
    slash(d, 56, 120, 415, 76, INK)
    slash(d, 56, 120, 201 if replay else 158, 76, col)
    if not replay and not checking:
        d.ellipse((87, 149, 104, 166), WHITE if t % 1 < 0.76 else (138, 13, 39))
        say(fr, "LIVE", 153, 158, 40, WHITE, f=1, w=88)
    else:
        say(
            fr,
            "REPLAY" if replay else "VAR",
            156 if replay else 134,
            158,
            40,
            INK,
            f=1,
            w=153,
        )
    say(fr, "90+4′", 348 if replay else 329, 157, 49, WHITE, f=1, w=166)
    slash(d, 451, 120, 29, 76, col)
    slash(d, 476, 120, 25, 76, WHITE)
    slash(d, 719, 120, 316, 76, NAVY)
    place(fr, bug(), 877, 158, 249 / bug().width)
    slash(d, 709, 120, 26, 76, col)


def snow(fr, t, amount=38):
    d = ImageDraw.Draw(fr)
    for i in range(amount):
        x = (48 + 726.7 * i + 27 * SIN(1.42 * t + i) - 67 * t) % 1110
        y = (t * (104 + i * 76 % 219) + 293.9 * i) % 1120
        if 160 < x < 908 and 207 < y < 997 and i % 3:
            continue
        r = 1.6 + i % 5 * 0.69
        d.ellipse((x - r, y - r, x + r, y + r), WHITE)


def speed(fr, u, duration=0.48):
    if u < 0 or u > duration:
        return
    q = SIN(PI * u / duration)
    d = ImageDraw.Draw(fr)
    for j in range(48):
        a = j * PI / 24
        dx, dy = COS(a), SIN(a)
        end = 761 - q * (214 + 118 * SIN(19 * j))
        if abs(dx) < 0.18:
            continue
        d.polygon(
            [
                (540 + dx * 945 + 19 * dy, 580 + dy * 945 - 19 * dx),
                (540 + dx * end, 580 + dy * end),
                (540 + dx * 945 - 19 * dy, 580 + dy * 945 + 19 * dx),
            ],
            WHITE if j % 3 else GOLD,
        )


@lru_cache(1)
def enlarged():
    im = Image.fromarray(artwork(5))
    # The rightmost antler is fully visible inside a circular inspection lens.
    plate = Image.new("RGBA", (208, 208), (8, 217, 220))
    plate.paste(im, (-360, -201))
    plate = plate.resize((450, 450), Image.Resampling.BICUBIC)
    d = ImageDraw.Draw(plate)
    for a, c in [(402, GOLD), (532, PINK)]:
        x = (a - 360) * 450 / 208
        d.line((x, 0, x, 450), INK, 13)
        d.line((x, 0, x, 450), c, 7)
    d.ellipse((3, 3, 446, 446), outline=INK, width=23)
    d.ellipse((10, 10, 439, 439), outline=WHITE, width=6)
    mask = Image.new("L", plate.size)
    ImageDraw.Draw(mask).ellipse((3, 3, 446, 446), 255)
    plate.putalpha(mask)
    return plate


def decision(fr, t, key):
    x0 = 65
    y0 = 248
    p = ease_out((t - (12.01 if key == "zoom" else 14.79)) / 0.39)
    ph = artwork(5)
    scale = 908 / ph.shape[1]
    h = int(ph.shape[0] * scale)
    d = ImageDraw.Draw(fr)
    d.rectangle((x0 - 10, y0 - 10, x0 + 918, y0 + h + 10), NAVY, WHITE, 6)
    place(fr, Image.fromarray(ph), x0 + 454, y0 + h / 2, scale)
    # Vertical plane of the second-last opponent and foremost attacking point.
    l = x0 + 402 * scale
    r = x0 + 532 * scale
    a = 1 if key != "zoom" else ease((t - 12.14) / 0.536)
    b = 1 if key != "zoom" else ease((t - 12.58) / 0.493)
    for x, e, c in [(l, a, GOLD), (r, b, PINK)]:
        bot = y0 + 1109 * e
        d.line([(x, y0), (x, bot)], INK, 13)
        d.line([(x, y0), (x, bot)], c, 8)
        d.polygon([(x, bot + 21), (x - 22, bot - 14), (x + 22, bot - 14)], c, INK, 3)
    if b > 0.13:
        top = 523
        d.line((l, top, l + (r - l) * b, top), INK, 19)
        d.line((l, top, l + (r - l) * b, top), WHITE, 8)
        for x, m in [(l, 1), (r, -1)]:
            d.polygon([(x, top), (x + 38 * m, top - 18), (x + 38 * m, top + 18)], INK)
    label = "ΚΑΜΕΡΑ 02" if key == "zoom" else "ΠΑΥΣΗ"
    place(fr, tag(label, 37, GOLD), 243, 315, 0.92)
    # A television viewfinder sweeps across the frozen replay.
    for k in range(12):
        x = 101 + 19 * k
        d.rectangle(
            (x, 367, x + 10, 398 if k % 3 == 0 else 384), NAVY if k < 12 * p else WHITE
        )
    if key != "horn":
        phase = (t - (12.01 if key == "zoom" else 14.79)) / 1.68
        y = int(432 + 615 * phase)
        place(fr, flare(1172, 86, WHITE), 524, y, 1, 0.41)
        d.line((x0, y, x0 + 907, y), WHITE, 2)
        d.polygon([(x0, y + 19), (x0 + 32, y), (x0, y - 19)], GOLD, INK, 2)
        d.polygon([(x0 + 906, y + 19), (x0 + 874, y), (x0 + 906, y - 19)], GOLD, INK, 2)
    if key == "horn":
        a = ease_out_back((t - 16.475) / 0.30)
        place(
            fr,
            enlarged(),
            744,
            704 + 10 * SIN((t - 16.5) * 5),
            0.11 + 0.89 * a + 0.036 * SIN((t - 16.5) * 5),
        )
        if t >= 17.055:
            place(
                fr,
                tag("½", 83, GOLD),
                753,
                461,
                ease_out_back((t - 17.055) / 0.24),
                1,
                -5,
            )


@lru_cache(120)
def impact_type(s, sz, col, w, face=0):
    im = title(s, sz, col, face, 0.116)
    if im.width > w:
        im = im.resize((w, round(im.height * w / im.width)), Image.Resampling.LANCZOS)
    r = max(3, round(im.height * 0.04))
    a = Image.new("L", (im.width + 60, im.height + 65))
    a.paste(im.getchannel("A"), (30, 21))
    a = a.filter(ImageFilter.MaxFilter(2 * r + 1))
    edge = Image.new("RGBA", a.size, INK)
    edge.putalpha(a)
    out = Image.new("RGBA", a.size)
    for i in [13, 7, 0]:
        out.alpha_composite(edge, (0, i))
    out.alpha_composite(im, (30, 21))
    return out


def word(fr, s, y, sz, c, v, rot=2, w=871, face=0, x=518):
    if v < 0:
        return
    q = ease_out_back(v / 0.224, 1.52)
    r = ease_out(v / 0.175)
    place(
        fr,
        impact_type(s, sz, c, w, face),
        x + 59 * (1 - r),
        y + 32 * (1 - q),
        0.59 + 0.41 * q,
        0.46 + 0.54 * r,
        rot + (1 - r) * 5,
    )


def flag(fr, s, y, sz, c, v, rot=-2, x=519, width=831):
    if v < 0:
        return
    q = ease_out_back(v / 0.227)
    a = tag(s, sz, c, 0)
    place(
        fr,
        a,
        x - 122 * (1 - q),
        y,
        (0.72 + 0.28 * q) * min(1, width / a.width),
        min(1, 0.42 + v * 18),
        rot,
    )


def burst(fr, t):
    rng = np.random.default_rng(954)
    d = ImageDraw.Draw(fr)
    for j in range(92):
        v = t - 0.23 * (j % 3)
        if v < 0:
            continue
        a = rng.uniform(0, 2 * PI)
        speed = rng.uniform(180, 1050)
        x = (170, 910, 423)[j % 3] + COS(a) * speed * (1 - math.exp(-v * 2)) * 0.41
        y = (
            (279, 321, 121)[j % 3]
            + SIN(a) * speed * (1 - math.exp(-v * 2)) * 0.41
            + 200 * v * v
        )
        if 230 < x < 830 and y > 366:
            continue
        c = (GOLD, MINT, PINK, WHITE)[j % 4]
        d.line((x, y, x + 13 * SIN(7 * v + j), y + 19 * COS(8 * v + j)), c, 7)


def captions(fr, key, t, u):
    if key == "stop":
        word(fr, "ΣΤΟΠ!", 1266, 348, GOLD, u + 0.144, -5, 854, 1)
    if key == "shocked":
        word(fr, "ΤΟ ΔΩΡΟ", 1096, 162, WHITE, u + 0.084)
        word(fr, "ΠΑΕΙ ΣΤΟ", 1248, 161, WHITE, t - 1.153)
        word(fr, "VAR!", 1460, 282, GOLD, t - 1.556, 2, 815, 1)
    if key == "booth":
        flag(fr, "ΔΕΙΤΕ ΤΗ", 1177, 96, AQUA, u + 0.03, 3)
        word(fr, "ΦΑΣΗ", 1386, 293, WHITE, t - 2.616, 3)
    if key in ["cross", "header"]:
        a = key == "cross"
        word(fr, "ΣΕΝΤΡΑ" if a else "ΚΕΦΑΛΙΑ", 1196, 245, GOLD, u + 0.08, 3)
        flag(
            fr,
            "Ο ΑΪ ΒΑΣΙΛΗΣ" if a else "Ο ΤΑΡΑΝΔΟΣ",
            1405,
            112,
            WHITE,
            t - (3.779 if a else 5.268),
            -2,
        )
    if key == "woodwork":
        if t < 7.03:
            word(fr, "ΔΟΚΑΡΙ", 1251, 240, GOLD, t - 6.306, -4)
            word(fr, "ΚΑΙ…", 1450, 151, WHITE, t - 6.805, -4)
        else:
            word(fr, "ΜΕΣΑ!", 1312, 315, GOLD, t - 6.963, 4, 834, 1)
    if key == "line":
        if t < 9.706:
            word(fr, "ΤΟ ΔΩΡΟ ΠΕΡΑΣΕ", 1256, 128, WHITE, t - 8.28)
            word(fr, "ΟΛΟΚΛΗΡΟ", 1429, 194, MINT, t - 9.08)
        else:
            word(fr, "ΤΗ ΓΡΑΜΜΗ", 1235, 158, WHITE, t - 9.70)
            word(fr, "ΤΗΣ ΚΑΜΙΝΑΔΑΣ.", 1413, 153, MINT, t - 10.018)
    if key == "wait":
        word(fr, "ΜΙΣΟ", 1177, 205, WHITE, u + 0.06)
        word(fr, "ΛΕΠΤΟ…", 1386, 237, GOLD, t - 11.375)
    if key == "zoom":
        word(fr, "ΤΡΑΒΑΝΕ", 1236, 180, WHITE, u + 0.013)
        flag(fr, "ΓΡΑΜΜΕΣ!", 1424, 159, GOLD, t - 12.37)
    if key == "no":
        word(fr, "ΑΚΥΡΟ", 1163, 298, WHITE, u + 0.08, -5)
        flag(fr, "ΤΟ ΔΩΡΟ!", 1412, 162, GOLD, t - 14.048, -5)
    if key == "offside":
        flag(fr, "ΟΦΣΑΪΝΤ", 1219, 175, GOLD, u + 0.046, 2)
        word(fr, "Ο ΤΑΡΑΝΔΟΣ…", 1429, 146, WHITE, t - 15.283, 2)
    if key == "horn":
        word(fr, "ΓΙΑ ΜΙΣΟ", 1197, 168, WHITE, u + 0.02, 4)
        word(fr, "ΚΕΡΑΤΟ!", 1407, 238, GOLD, t - 17.066, 4)
    if key == "protest":
        if t < 18.99:
            word(fr, "ΜΑ ΡΕ", 1173, 205, WHITE, u + 0.04)
            word(fr, "ΡΕΦ!", 1391, 286, GOLD, t - 18.427)
        else:
            flag(fr, "ΕΝ ΦΥΣΙΚΗ", 1074, 119, GOLD, t - 18.969, 4)
            word(fr, "Η ΘΕΣΗ", 1253, 175, WHITE, t - 19.524, 4)
            word(fr, "ΤΟΥ ΚΕΡΑΤΟΥ!", 1441, 164, GOLD, t - 19.861, 4)
    if key == "cheers":
        flag(fr, "ΚΑΛΑ", 1177, 128, GOLD, u + 0.06, 3)
        word(fr, "ΧΡΙΣΤΟΥΓΕΝΝΑ!", 1375, 168, WHITE, t - 21.415, 3, 916)
        place(fr, bug(), 515, 1548, 0.765 * ease_out_back((u - 0.532) / 0.301))


def swipe(fr, dt):
    if abs(dt) > 0.19:
        return
    q = (dt + 0.19) / 0.38
    x = -1830 + 4270 * q
    d = ImageDraw.Draw(fr)
    for dx, w, c in [
        (-133, 101, WHITE),
        (0, 1283, NAVY),
        (1311, 103, AQUA),
        (1430, 83, GOLD),
    ]:
        d.polygon(
            [(x + dx, 0), (x + dx + w, 0), (x - 455 + dx + w, H), (x - 455 + dx, H)], c
        )
    word(fr, "VAR", 880, 291, MINT, 1, 0, 830, 1, x=x + 423)


class Video(Hybrid):
    def __init__(self):
        cfg = self.cfg = json.loads(CONFIG.read_text())
        self.total = cfg["duration"]
        self.shots = cfg["shots"]
        self.changes = [a for a, _ in self.shots]
        self.subs = cfg["captions"]
        self.t_end = self.changes[-1]
        self.intro = Intro()
        self.vo = [self.subs[-1][1]]
        self.events = []
        self.build_end_card()
        self.outro = self.m_end_follow(cfg["end"])
        assert self.total == cfg["duration"]

    def dark_plate(self, path=None, opacity=0.2):
        return field()

    def at(self, line, cue):
        return self.cfg["cues"][{"σχόλια": "comment", "φόλοου": "follow"}[cue["word"]]]

    def frame(self, n):
        t = n / FPS
        i = bisect.bisect_right(self.changes, t) - 1
        st, key = self.shots[i]
        u = t - st
        if key == "outro":
            fr = Image.new("RGBA", (W, H), NAVY)
            self.outro(fr, t)
            if t < 24.53:
                word(fr, "ΜΕΤΡΑΕΙ", 795, 152, WHITE, u + 0.04)
                word(fr, "ΤΟ ΔΩΡΟ;", 971, 182, GOLD, u - 0.082)
            if t < 24.28:
                flag(fr, "ΕΣΥ ΕΙΣΑΙ ΤΟ VAR", 1438, 83, AQUA, u - 0.423)
            else:
                word(fr, "ΚΑΝΕ FOLLOW", 1387, 109, WHITE, t - 24.315)
                word(fr, "ΣΤΟ ΚΟΥΠΟΝΑΚΙ!", 1512, 108, GOLD, t - 25.033)
            if t > 25.55:
                burst(fr, t - 25.55)
        else:
            if key in ["zoom", "offside", "horn"]:
                fr = field().copy()
                decision(fr, t, key)
            else:
                fr = backdrop(key, u, self.changes[i + 1] - st, t)
                if key == "woodwork":
                    rebound(fr, t)
                if key == "line":
                    line_test(fr, t)
                if key in ["stop", "cross", "shocked", "header", "woodwork", "cheers"]:
                    snow(fr, t)
                if key in ["stop", "cross", "header", "protest", "no"]:
                    speed(fr, u + 0.05, 0.445)
                if key == "cross":
                    hit(fr, 894, 517, t - 3.604)
                if key == "header":
                    hit(fr, 721, 404, t - 5.054)
                if key == "cheers":
                    burst(fr, u)
            red = (
                1
                if key in ["no", "horn", "protest"]
                else 2
                if key in ["line", "cheers"]
                else 0
            )
            if key == "shocked":
                speed(fr, t - 1.598, 0.39)
            fr.alpha_composite(tint(red))
            captions(fr, key, t, u)
            if key != "cheers":
                header(fr, t, key)
        # Slashed edge of the broadcast graphics package, outside the title safe area.
        d = ImageDraw.Draw(fr)
        for side in (-1, 1):
            for j in range(5):
                x = (0 if side < 0 else W) - side * (j * 54 + 16)
                k = 0.5 + 0.5 * SIN(5.1 * t - j * 0.95)
                c = tuple(
                    int(a + (b - a) * k)
                    for a, b in zip(
                        (13, 47, 105), (17, 165, 184) if side == 1 else (230, 42, 76)
                    )
                )
                y = 1748 + j * 32
                d.polygon(
                    [
                        (x, y),
                        (x - side * 64, y + 28),
                        (x - side * 35, y + 28),
                        (x + side * 32, y),
                    ],
                    c,
                )
        for cut in [2.26, 8.19, 13.69]:
            if abs(t - cut) < 0.19:
                swipe(fr, t - cut)
        for cut in [3.38, 22.58]:
            if abs(t - cut) < 0.31:
                bigball(fr, t - cut)
        return fr.convert("RGB")


if __name__ == "__main__":
    edit = Video()
    if "--preview" in sys.argv:
        sheet(
            edit,
            [
                0,
                0.98,
                1.98,
                2.994,
                4.282,
                5.69,
                6.37,
                6.66,
                7.52,
                8.51,
                9.33,
                9.661,
                10.64,
                11.73,
                13.24,
                14.528,
                15.87,
                17.57,
                18.75,
                19.41,
                20.46,
                21.95,
                23.99,
                24.79,
                25.9,
            ],
            ROOT / ".cache/var.jpg",
            cols=5,
        )
    else:
        render(edit, OUT, mix, gain=-0.74)
