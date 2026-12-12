"""Hybrid special • Pafos v Omonia 2025. Run python make_pafos.py [--preview]."""

from pathlib import Path
import bisect, json, math, sys, os, subprocess as sp
from functools import lru_cache
import cv2
import numpy as np
from PIL import Image, ImageDraw
import make_modern
from make_hybrid import Hybrid
from make_video import (
    HERE,
    CACHE,
    Intro,
    W,
    H,
    FPS,
    place,
    ease,
    ease_out,
    ease_out_back,
)
from pafos_graphics import (
    BASE,
    DARK,
    WHITE,
    LIME,
    BLUE,
    GREEN,
    say,
    tag,
    title,
    font,
    crest,
    ticket,
    chronograph,
    helix,
    football,
    flare,
)

ROOT = Path(HERE)
CFG = ROOT / "configs/pafos_omonoia_2025.json"
OUT = ROOT.parent / "videos/hxeres_oti_pafos_omonoia_2025.mp4"
make_modern.INTER = str(ROOT / "fonts/InterDisplay-{}.otf")
X = W // 2
TEAM = ["ΠΑΦΟΣ", "ΟΜΟΝΟΙΑ"]
COLORS = [BLUE, GREEN]


def ease_in(u):
    return ease_out(u, 4)


@lru_cache(120)
def caption_image(words, index, accent=LIME):
    # Fit the whole line and lock its baseline while the highlight travels.
    size = 66
    while True:
        f = font(size, 1)
        widths = [round(f.getlength(s)) for s in words]
        total = sum(widths) + 24 * (len(words) - 1)
        if total <= 895:
            break
        size -= 1
    im = Image.new("RGBA", (total + 52, 115))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((1, 6, total + 50, 108), 24, fill=(1, 9, 20, 188))
    x = 26
    for j, (s, w) in enumerate(zip(words, widths)):
        if index == j:
            d.rounded_rectangle((x - 11, 13, x + w + 11, 101), 16, fill=accent)
        d.text((x, 78), s, font=f, fill=DARK if j == index else WHITE, anchor="ls")
        x += w + 24
    return im


@lru_cache(6)
def still(name):
    arr = cv2.imread(str(BASE / (name + ".jpg")))
    arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    # A cool shadow grade and fine local contrast.
    arr = cv2.addWeighted(arr, 1.30, cv2.GaussianBlur(arr, (0, 0), 2), -0.30, 0)
    levels = np.arange(256)
    lut = np.stack(
        [
            np.interp(levels, [0, 45, 110, 210, 255], v)
            for v in (
                [2, 30, 106, 223, 255],
                [10, 43, 117, 224, 255],
                [22, 62, 132, 227, 252],
            )
        ],
        axis=1,
    ).astype("uint8")
    return cv2.LUT(arr, lut.reshape(1, 256, 3))


@lru_cache(9)
def grading(dim):
    y, x = np.mgrid[:H, :W].astype("f")
    a = np.interp(
        y,
        [0, 320, 560, 735, 1030, 1320, 1700, H],
        [0.97, 0.16, 0.01, 0.03, 0.74, 0.98, 1, 1],
    )
    a = 1 - (1 - a) * (1 - 0.25 * ((x - X) / X) ** 2) * (1 - dim)
    col = np.zeros((H, W, 3), np.float32) + [3, 10, 23]
    for dx, dy, c in [
        (0, 1130, [2, 34, 65]),
        (1080, 1210, [0, 43, 29]),
        (80, 1650, [1, 9, 25]),
    ]:
        v = np.exp(-((x - dx) ** 2 + (y - dy) ** 2) / 245000)
        col += v[:, :, None] * c
    im = Image.fromarray(np.dstack((col, 255 * a)).astype("uint8"))
    return im


def backdrop(name, focus, zoom, u, dim):
    im = still(name)
    h, w = im.shape[:2]
    k = max(W / w, (1080 if name == "duel" else 1360) / h) * zoom
    # A fast, damped lens move followed by a quiet push into the photograph.
    k *= 1 + 0.105 * math.exp(-13 * u) + 0.033 * u
    tx = max(W - w * k, min(0, X - focus * w * k + 21 * math.sin(1.7 * u)))
    fy = {
        "bruno": 0.35,
        "semedo": 0.37,
        "jovetic": 0.49,
        "lineup": 0.62,
        "celebration": 0.55,
        "joy": 0.37,
        "equaliser": 0.58,
    }.get(name, 0.48)
    ty = min(0, 565 - fy * h * k)
    # Reserve headroom for the broadcast header on tight sideline shots.
    ty = {
        "duel": 212,
        "semedo": 173,
        "orsic": 120,
        "game": 111,
        "bruno": 146,
        "equaliser": -59,
        "joy": 176,
        "pafos": 80,
    }.get(name, ty)
    mat = np.array([[k, 0, tx], [0, k, ty]])
    out = cv2.warpAffine(
        im, mat, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )
    if ty > 0:
        roof = round(ty) + 12
        blur = cv2.resize(cv2.resize(out[:roof], (34, 7)), (W, roof))
        mask = np.linspace(0, 1, roof, dtype="f")[:, None, None] ** 8
        out[:roof] = blur * (1 - mask) + out[:roof] * mask
    fr = Image.fromarray(out).convert("RGBA")
    fr.alpha_composite(grading(dim))
    return fr


def wides(fr, t):
    # Sequenced sash wipe with a thin slit of white between the clubs.
    d = ImageDraw.Draw(fr)
    for dx, wd, c in [
        (-540, 460, BLUE),
        (-90, 830, DARK),
        (700, 280, GREEN),
        (-164, 17, WHITE),
        (740, 21, WHITE),
    ]:
        x = round(t * 14200 + 312) + dx
        d.polygon([(x + 350, 0), (x + 350 + wd, 0), (x + wd - 350, H), (x - 350, H)], c)


def bigball(fr, delta):
    u = delta / 0.31
    if abs(u) >= 1:
        return
    size = round(375 + 1920 * math.exp(-((u * 2.7) ** 2)))
    x = 540 + u * 1510
    im = football(u * 3.1 + 0.2, 480)
    place(fr, im, x, 895 - u * 470, size / im.width)


def match_header(fr, t, title_text):
    im = title(title_text, 30, WHITE, 2)
    place(fr, im, 999 - im.width / 2, 125)
    d = ImageDraw.Draw(fr)
    d.polygon(
        [
            (977 - im.width, 110),
            (985 - im.width, 110),
            (977 - im.width, 140),
            (969 - im.width, 140),
        ],
        LIME,
    )


def location(fr, t):
    # Natural Earth coastline in a local equirectangular projection.
    data = json.loads((BASE / "cyprus.json").read_text())

    def pos(lat, lon):
        return (int(540 + (lon - 33.43) * 338), int(681 - (lat - 35.17) * 414))

    pts = [pos(y, x) for x, y in data]
    d = ImageDraw.Draw(fr)
    lay = Image.new("RGBA", (W, H))
    m = ImageDraw.Draw(lay)
    for y in range(260, 1060, 46):
        for x in range(32, W, 46):
            m.ellipse((x - 1, y - 1, x + 2, y + 2), fill=(160, 231, 245, 65))
    m.polygon(pts, fill=(4, 51, 60, 205))
    m.line(pts, fill=GREEN, width=5, joint="curve")
    place(fr, lay, 540, 960, 1 + 0.11 * math.exp(-6 * t), ease_in(t / 0.3))
    a = pos(35.11, 33.36)
    b = pos(34.695, 32.96)
    q = ease((t - 0.53) / 0.82)
    curve = []
    for j in range(1 + round(q * 80)):
        p = j / 80
        curve.append(
            (
                a[0] * (1 - p) + b[0] * p - 93 * math.sin(math.pi * p),
                a[1] * (1 - p) + b[1] * p,
            )
        )
    if len(curve) > 1:
        d.line(curve, LIME, 5)
    for i, ((x, y), s) in enumerate(zip([a, b], ["ΛΕΥΚΩΣΙΑ", "ΛΕΜΕΣΟΣ"])):
        u = t - (0.36 if not i else 1.32)
        if u < 0:
            continue
        r = 10 + 33 * (u % 1)
        d.ellipse((x - r, y - r, x + r, y + r), outline=LIME, width=2)
        d.ellipse((x - 10, y - 10, x + 10, y + 10), LIME)
        say(fr, s, x + 135, y + 6, 44, f=0, slant=0, alpha=ease_in(u / 0.34))
    say(fr, "ΦΕΒΡΟΥΑΡΙΟΣ", 540, 1100, 104, WHITE, w=855)
    say(fr, "2025", 540, 1305, 323, LIME, f=1, z=0.83 + 0.17 * ease_in(t / 0.84))


def drawscore(fr, t, start, first, a, b, stamp, label, c):
    u = t - start
    r = ease_in(u / 0.34)
    y = 1160 + (1 - r) * 70
    order = [1, 0] if first else [0, 1]
    for i, side in enumerate(order):
        x = [193, 887][i] + (1 - r) * (i * 2 - 1) * 55
        place(fr, crest(side, 183), x, y - 8, 0.89 + 0.11 * r)
        say(fr, TEAM[side], x, y + 128, 46, COLORS[side], slant=0.06)
    say(fr, "–", 540, y - 6, 99, WHITE, slant=0, f=1)
    for i, num in enumerate([a, b]):
        say(
            fr,
            str(num),
            [399, 681][i],
            y - 3,
            306,
            WHITE,
            f=1,
            z=1 + 0.09 * math.exp(-11 * u),
            slant=0.04,
        )
    if label:
        im = tag(label, 41, c)
        place(
            fr,
            im,
            540,
            y + 218,
            min(1, 865 / im.width) * (0.82 + 0.18 * ease_out_back(u / 0.36)),
        )
    if stamp:
        im = tag(stamp, 52, c)
        place(fr, im, 540, 952, 0.79 + 0.21 * ease_out_back(u / 0.36))


def burst(fr, t):
    rng = np.random.default_rng(42)
    d = ImageDraw.Draw(fr)
    for i in range(125):
        u = t - rng.uniform(0, 1.45)
        side = 1 if i % 2 else -1
        x = 540 + side * (576 - rng.uniform(50, 665) * u)
        y = 1360 - rng.uniform(820, 2290) * u + 810 * u * u
        if u <= 0 or y > 1530 or 300 < x < 780 and y > 925:
            continue
        q = rng.uniform(5, 13)
        a = 9 * u + i
        dx = q * math.sin(a)
        dy = q * math.cos(a)
        d.line(
            (x, y, x + dx, y + dy),
            [WHITE, LIME, BLUE, GREEN][i % 4],
            width=round(2 + 5 * abs(math.cos(i + u * 5))),
        )


def particles(fr, t):
    lay = Image.new("RGBA", fr.size)
    d = ImageDraw.Draw(lay)
    for i in range(74):
        y = 1840 - (i * 367 + t * (37 + i % 6 * 32)) % 1650
        x = (i * 127 + 32 * math.sin(t * 1.7 + i)) % W
        if 160 < x < 920 and y < 1440:
            continue
        a = int(98 + 93 * math.cos(i + t * 2))
        d.line(
            (x, y, x + 2 + (i % 5), y - 6 - i % 14),
            fill=(BLUE if x < 540 else GREEN) + (a,),
            width=2 + i % 3,
        )
    fr.alpha_composite(lay)


class Derby(Hybrid):
    """Fixed edit of one narration take. Use Hybrid's branded follow choreography."""

    def __init__(self, config_path=CFG):
        cfg = self.cfg = json.loads(config_path.read_text())
        self.tcol = cfg["team"]["color"]
        self._plates = {}
        self.intro = Intro()
        self.t_end = cfg["shots"][-1][0]
        self.cues = cfg["cues"]
        self.total = cfg["duration"]
        self.vo = [cfg["cta"]]
        self.events = []
        self.build_end_card()
        self.outro = self.m_end_follow(cfg["end"])
        logo = Image.open(ROOT / "assets/kouponaki_logo.png").convert("RGBA")
        self.logo = logo.resize(
            (294, round(logo.height * 294 / logo.width)), Image.Resampling.LANCZOS
        )
        self.shots = cfg["shots"]
        self.changes = [s[0] for s in self.shots]
        self.subs = cfg["captions"]
        self.times = [s[0] for s in self.subs]
        for st, s, *ts in self.subs:
            assert len(s.split()) == len(ts) + 1, s

    def at(self, line, cue):
        return {"σχόλια": self.cues["comment"], "φόλοου": self.cues["follow"]}[
            cue["word"]
        ]

    def subtitles(self, fr, t):
        st, s, *ts = self.subs[bisect.bisect_right(self.times, t) - 1]
        if t >= self.total - 0.57:
            return
        i = bisect.bisect_right(ts, t)
        p = ease_in((t - st) / 0.155)
        place(
            fr,
            caption_image(tuple(s.split()), i, tuple(self.cfg.get("accent", LIME))),
            524,
            1560 + 17 * (1 - p),
            0.95 + 0.05 * p,
        )

    def frame(self, n):
        t = n / FPS
        i = bisect.bisect_right(self.changes, t) - 1
        st, key, focus, zoom = self.shots[i]
        u = t - st
        if t >= self.t_end:
            fr = Image.new("RGBA", (W, H), DARK)
            self.outro(fr, t)
            if t < self.cues["follow"] - 0.26:
                a = ease_in((u - 0.02) / 0.35) * (
                    1 - ease((t - self.cues["follow"] + 0.59) / 0.33)
                )
                say(fr, "ΠΟΥ ΕΙΔΕΣ", 540, 775, 126, WHITE, z=0.86 + 0.14 * a, alpha=a)
                say(fr, "ΤΟ ΜΑΤΣ;", 540, 952, 174, LIME, z=0.86 + 0.14 * a, alpha=a)
            self.subtitles(fr, t)
            if u < 0.31:
                bigball(fr, u)
            return fr.convert("RGB")
        dim = {
            0: 0.13,
            2: 0.74,
            3: 0.22,
            4: 0.48,
            5: 0.12,
            6: 0.58,
            13: 0.67,
            16: 0.73,
            17: 0.54,
        }.get(i, 0)
        fr = backdrop(key, focus, zoom, u, dim)
        if i in (0, 1, 4, 6, 17, 20):
            fr = helix(
                fr,
                t,
                1190 if i in (0, 1, 20) else 695,
                0.32 if i in (0, 1, 17, 20) else 0.72,
            )
        particles(fr, t)
        if i < 7:
            head = "CONFERENCE LEAGUE"
        elif i < 11:
            head = "ΓΣΠ   /   13.02.2025"
        elif i < 19:
            head = "ΑΛΦΑΜΕΓΑ   /   20.02.2025"
        else:
            head = "CONFERENCE LEAGUE"
        match_header(fr, t, head)
        place(fr, self.logo, 222, 125)
        z = ease_in(u / 0.35)
        if i == 0:
            place(fr, crest(0, 240), 540, 823, 1 + 0.21 * math.exp(-9 * u), rot=4)
            say(fr, "Η ΠΑΦΟΣ", 540, 1054, 208, BLUE, rot=4, z=0.92 + 0.08 * z)
            q = ease_in((u - 0.34) / 0.32)
            say(fr, "ΒΓΗΚΕ", 540, 1212, 126, WHITE, z=0.77 + 0.23 * q, alpha=q, rot=4)
            q = ease_in((u - 0.78) / 0.31)
            say(
                fr,
                "ΕΥΡΩΠΗ…",
                540,
                1419,
                266,
                LIME,
                w=887,
                z=1.25 - 0.25 * q,
                alpha=q,
                rot=4,
            )
        elif i == 1:
            lay = Image.new("RGBA", fr.size)
            d = ImageDraw.Draw(lay)
            for k in range(50):
                a = int(165 * math.sin(math.pi * k / 50))
                y = 218 + 13 * k
                x = 623 - k * 3
                d.line((x, y, x - 3, y + 13), fill=WHITE + (a,), width=3)
            fr.alpha_composite(lay)
            place(fr, flare(335, 690, BLUE), 505, 580, 1, 0.29)
            # Matched angle, opposing entrances
            for j, (s, y, c) in enumerate(zip(TEAM, [1055, 1295], COLORS)):
                p = ease_in((u - j * 0.29) / 0.37)
                x = 540 + (1 - p) * (-53 if j == 0 else 40)
                say(fr, s, x + 77, y, 248, c, w=636, z=1 + 0.06 * (1 - p), rot=4)
                place(fr, crest(j, 175), x - 346, y + 24, rot=4)
            place(
                fr,
                tag("VS", 42, WHITE),
                545,
                1176,
                0.7 + 0.3 * ease_out_back((u - 0.28) / 0.26),
                0.87 + 0.13 * z,
                4,
            )
        elif i == 2:
            location(fr, u)
        elif i == 3:
            say(fr, "ΓΙΑ ΠΡΩΤΗ", 540, 1078, 175, WHITE, z=0.88 + 0.12 * z)
            say(fr, "ΦΟΡΑ", 540, 1310, 307, LIME, z=0.83 + 0.17 * z)
        elif i == 4:
            for j, x in enumerate((302, 778)):
                place(
                    fr,
                    crest(j, 339),
                    x + (1 - z) * (-335 if j == 0 else 335),
                    665,
                    1 + 0.03 * math.sin(4 * t),
                )
            say(fr, "×", 537, 664, 116, f=1, slant=0)
            place(fr, tag("1ος  ΚΥΠΡΙΑΚΟΣ", 49, LIME), 540, 973, rot=3)
            say(fr, "«ΕΜΦΥΛΙΟΣ»", 540, 1152, 226, WHITE, w=940)
            say(fr, "ΣΤΗΝ ΕΥΡΩΠΗ", 540, 1345, 136, GREEN, w=798)
        elif i == 5:
            say(fr, "2 ΟΜΑΔΕΣ", 540, 1190, 223, WHITE, z=0.88 + 0.12 * z)
        elif i == 6:
            place(fr, ticket(), 540, 662, 0.9 + 0.1 * z, rot=6 + 2 * math.cos(u * 2.7))
            say(fr, "1 ΕΙΣΙΤΗΡΙΟ", 540, 1113, 208, LIME, z=0.9 + 0.1 * z)
            say(fr, "ΓΙΑ ΤΟΥΣ 16", 540, 1315, 157, WHITE)
        elif i in (7, 11):
            place(
                fr,
                tag("ΠΡΩΤΟΣ ΑΓΩΝΑΣ" if i == 7 else "ΡΕΒΑΝΣ", 49, LIME),
                540,
                950,
                rot=3,
            )
            say(
                fr,
                "ΓΣΠ" if i == 7 else "ΑΛΦΑΜΕΓΑ",
                540,
                1160,
                286,
                w=897,
                z=0.8 + 0.2 * z,
            )
            say(
                fr,
                "ΛΕΥΚΩΣΙΑ" if i == 7 else "ΛΕΜΕΣΟΣ",
                540,
                1366,
                109,
                BLUE if i == 11 else GREEN,
            )
        elif i == 8:
            drawscore(fr, t, st, True, 1, 0, "51′", "ΣΕΜΕΔΟ  /  ΠΕΝΑΛΤΙ", GREEN)
        elif i == 9:
            if u < 1.46:
                say(fr, "84′", 540, 1180, 412, BLUE, f=1, z=0.83 + 0.17 * z)
            else:
                drawscore(fr, t, st + 1.46, True, 1, 1, "84′", "ΟΡΣΙΤΣ", BLUE)
        elif i == 10:
            drawscore(fr, t, st, True, 1, 1, None, "ΤΕΛΙΚΟ  •  ΓΣΠ", LIME)
        elif i == 12:
            drawscore(fr, t, st, False, 1, 0, "28′", "ΜΠΡΟΥΝΟ", BLUE)
        elif i == 13:
            # Graphic replay of the crossbar, no simulated footage.
            sx = round(math.sin(u * 85) * 15 * math.exp(-8 * max(0, u - 0.10)))
            for k in range(24):
                y = 399 + k
                ImageDraw.Draw(fr).line(
                    (0, y + sx, 1080, y + sx),
                    fill=(234 - k * 5, 251 - k * 4, 255 - k * 3),
                    width=2,
                )
            v = u - 0.12
            x = 407 + 1030 * v
            y = 571 - 1150 * v if v < 0 else 571 + 215 * v + 415 * v * v
            if x < 1340:
                place(fr, football(1.7 + u * 5, 320), x, y, 0.93 + 0.4 * u)
            place(fr, flare(665, 265, LIME), 480, 423, 1, math.exp(-9 * abs(v)))
            say(fr, "ΔΟΚΑΡΙ!", 540 + sx, 1106, 269, LIME, w=872, z=0.82 + 0.18 * z)
            place(fr, tag("57′   ΜΑΡΙΤΣ", 65, WHITE), 540, 1322, rot=4)
        elif i == 14:
            say(fr, "60′", 540, 1190, 431, GREEN, f=1, z=0.83 + 0.17 * z)
        elif i == 15:
            if t < self.cues["same"]:
                drawscore(fr, t, st, False, 1, 1, "60′", "ΓΙΟΒΕΤΙΤΣ", GREEN)
            else:
                # Match cut back to the first leg while keeping the score in place.
                q = ease_in((t - self.cues["same"]) / 0.32)
                for j, (loc, left, right) in enumerate(
                    [("ΓΣΠ   •   ΤΕΛΙΚΟ", 1, 0), ("ΑΛΦΑΜΕΓΑ   •   60′", 0, 1)]
                ):
                    y = 1005 + j * 315
                    x = 540 + (1 - q) * (1 - 2 * j) * 790
                    place(fr, tag(loc, 32, COLORS[left]), x, y - 116)
                    for dx, club in [(-260, left), (260, right)]:
                        place(fr, crest(club, 132), x + dx, y + 14)
                    say(fr, "1–1", x, y + 14, 171, WHITE, f=1, slant=0.045)

        elif i == 16:
            clock = 60 + int(
                5
                * min(
                    1,
                    max(
                        0,
                        (t - self.cues["clock"])
                        / (self.changes[17] - 0.4 - self.cues["clock"]),
                    ),
                )
            )
            chronograph(fr, u * 2.7, str(clock) + "′", y=738, c=BLUE)
            place(
                fr,
                tag("ΙΣΟΠΑΛΙΑ" if t < 37.45 else "+5 ΛΕΠΤΑ", 73, BLUE),
                540,
                1314,
                rot=3,
            )
        elif i == 17:
            v = t - self.cues["finish"]
            if v < 0:
                place(fr, football(-4 * u, 480), 540, 704, 1.14 + 0.24 * u)
            else:
                place(fr, flare(880, 840, BLUE), 540, 740, 1, 0.48 * math.exp(-4 * v))
                say(fr, "65′", 540, 686, 430, WHITE, f=1, z=1 + 0.6 * math.exp(-10 * v))
            say(fr, "ΤΖΟΝΑΘΑΝ" if v < -0.18 else "ΠΡΟΒΟΛΗ", 540, 1100, 146, WHITE)
            say(
                fr,
                "ΣΙΛΒΑ",
                540,
                1304,
                252,
                BLUE,
                z=0.82 + 0.18 * ease_in((u - 0.49) / 0.29),
            )
        elif i == 18:
            drawscore(fr, t, st, False, 2, 1, "65′", "ΤΖΟΝΑΘΑΝ ΣΙΛΒΑ", BLUE)
        elif i == 19:
            if t < self.cues["aggregate"]:
                drawscore(fr, t, st, False, 2, 1, None, "ΤΕΛΙΚΟ  •  ΑΛΦΑΜΕΓΑ", LIME)
            else:
                drawscore(
                    fr,
                    t,
                    self.cues["aggregate"],
                    False,
                    3,
                    2,
                    None,
                    "ΣΥΝΟΛΙΚΟ ΣΚΟΡ",
                    LIME,
                )
                burst(fr, t - self.cues["aggregate"])
        elif i == 20:
            place(fr, ticket(True), 540, 1126, 0.9 + 0.1 * z, rot=5 + math.sin(3 * u))
            place(fr, tag("ΣΤΟΥΣ 16!", 53, LIME), 540, 1370, 0.92 + 0.08 * z, rot=5)
            burst(fr, u)
        if i not in (0, 2, 3) and (i != 1 or t >= self.times[1]):
            self.subtitles(fr, t)
        # Light leaks on hard cuts and three foreground transitions.
        for at in [
            *self.changes[1:],
            self.cues["aggregate"],
            self.cues["finish"],
            self.cues["same"],
        ]:
            dt = t - at
            if -0.09 < dt < 0.20:
                k = math.exp(-19 * abs(dt))
                fr = Image.blend(
                    fr, Image.new("RGBA", fr.size, (160, 239, 255)), 0.26 * k
                )
                place(fr, flare(1536, 1440, BLUE), 45 + dt * 3200, 760, 1, 0.68 * k)
        for at in (self.changes[2], self.changes[7], self.changes[19]):
            if abs(t - at) < 0.137:
                wides(fr, t - at)
        for at in (self.changes[4], self.changes[11], self.t_end):
            if abs(t - at) < 0.31:
                bigball(fr, t - at)
        return fr.convert("RGB")


def sheet(edit, times, file, cols=4):
    out = Image.new("RGB", (cols * 270, math.ceil(len(times) / cols) * 480))
    for j, t in enumerate(times):
        out.paste(
            edit.frame(round(t * FPS)).resize((270, 480), Image.Resampling.LANCZOS),
            (270 * (j % cols), 480 * (j // cols)),
        )
    out.save(file, quality=94)


def render(edit, output=OUT, mix=None, gain=0.09):
    if mix is None:
        from pafos_audio import mix

    song = Path(CACHE) / (output.stem + ".wav")
    mix(edit.cfg, song)
    output.parent.mkdir(exist_ok=True)
    proc = sp.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1080x1920",
            "-r",
            "30",
            "-i",
            "-",
            "-i",
            str(song),
            "-vf",
            "scale=out_color_matrix=bt709,format=yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "16",
            "-threads",
            "3",
            "-maxrate",
            "16M",
            "-bufsize",
            "24M",
            "-af",
            f"volume={gain}dB,alimiter=limit=0.82:attack=5:release=86:level=false:latency=1",
            "-c:a",
            "aac",
            "-b:a",
            "224k",
            "-movflags",
            "+faststart",
            str(output),
        ],
        stdin=sp.PIPE,
    )
    for n in range(round(edit.total * FPS)):
        if not n % 90:
            print(n // 30, "s", flush=True)
        proc.stdin.write(edit.frame(n).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("ffmpeg encoding failed")


if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True)
    edit = Derby()
    if "--preview" in sys.argv:
        sheet(
            edit,
            [(a + b) / 2 for a, b in zip(edit.changes, edit.changes[1:])]
            + [48.9, 50.7, 51.9],
            Path(CACHE) / "sample.jpg",
        )
    else:
        render(edit)
