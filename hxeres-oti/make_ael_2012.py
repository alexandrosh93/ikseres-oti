"""Hybrid anniversary film • AEL Limassol. python make_ael_2012.py [--preview]"""

import sys, math, bisect
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw
import cv2
from make_video import W, H, FPS, place, ease_out, ease_out_back, ease
from make_pafos import ROOT, Derby, sheet, render, bigball
from pafos_graphics import title, say, tag, flare, football, WHITE
from ael_audio import mix

GOLD = (255, 214, 25)
CREAM = (255, 246, 209)
BLUE = (103, 184, 255)
INK = (5, 18, 46)
CFG = ROOT / "configs/ael_2012.json"
OUT = ROOT.parent / "videos/hxeres_oti_ael_2012.mp4"


@lru_cache(10)
def club(which, size):
    im = Image.open(ROOT / "assets" / f"{which}_crest.png").convert("RGBA")
    im = im.crop(im.getbbox())
    return im.resize((int(im.width * size / im.height), size), Image.Resampling.LANCZOS)


@lru_cache(10)
def photo(name):
    im = cv2.cvtColor(
        cv2.imread(str(ROOT / "posts" / ("ael_" + name + ".jpg"))), cv2.COLOR_BGR2RGB
    )
    # Gold highlights and deep blue shadows.
    lut = np.stack(
        [
            np.interp(np.arange(256), [0, 45, 115, 209, 255], v)
            for v in (
                [3, 37, 120, 227, 255],
                [11, 41, 113, 216, 250],
                [33, 58, 118, 207, 242],
            )
        ],
        axis=1,
    ).astype("uint8")
    return cv2.LUT(im, lut.reshape(1, 256, 3))


@lru_cache(8)
def veil(dim):
    y, x = np.mgrid[:H, :W].astype("f")
    a = np.interp(
        y,
        [0, 160, 343, 641, 843, 1060, 1340, H],
        [0.97, 0.6, 0.04, 0.01, 0.17, 0.86, 0.992, 1],
    )
    a = 1 - (1 - a) * (1 - 0.24 * ((x - 540) / 540) ** 2) * (1 - dim)
    col = np.zeros((H, W, 3), np.float32) + [2, 10, 31]
    for dx, dy, c in [
        (30, 1110, [8, 36, 82]),
        (1020, 970, [25, 29, 55]),
        (880, 1760, [1, 18, 48]),
    ]:
        v = np.exp(-((x - dx) ** 2 + (y - dy) ** 2) / 248000)
        col += v[:, :, None] * c
    im = Image.fromarray(np.dstack((col, 255 * a)).astype("uint8"))
    d = ImageDraw.Draw(im)
    for k in range(13):
        d.line((k * 78 - 530, 1920, k * 78 - 34, 1575), fill=(11, 30, 62, 233), width=2)
    return im


def backdrop(key, fx, fy, zoom, u, dim):
    im = photo(key)
    h, w = im.shape[:2]
    k = max(W / w, 1310 / h) * zoom * (1 + 0.095 * math.exp(-13 * u) + 0.022 * u)
    x = max(W - w * k, min(0, 540 - fx * w * k + 16 * math.sin(1.63 * u)))
    y = min(165, 556 - fy * h * k)
    frame = cv2.warpAffine(
        im, np.float32([[k, 0, x], [0, k, y]]), (W, H), borderMode=cv2.BORDER_REPLICATE
    )
    fr = Image.fromarray(frame).convert("RGBA")
    fr.alpha_composite(veil(dim))
    return fr


def film(fr, t, opacity):
    # Warm dust, gate weave, sprockets and a light leak evoke old film.
    rng = np.random.default_rng(int(t * 17) + 3)
    lay = Image.new("RGBA", fr.size)
    d = ImageDraw.Draw(lay)
    for j in range(24):
        y = j * 66 + int((t * 780) % 66) - 64
        for x in (9, 1038):
            d.rounded_rectangle((x, y, x + 30, y + 39), 6, CREAM + (140,))
    for x in [166, 903]:
        k = x + int(rng.normal(0, 2))
        d.line((k, 0, k, 1330), CREAM + (int(rng.uniform(18, 63)),), 2)
    for j in range(180):
        x, y = rng.integers(40, 1040), rng.integers(60, 1440)
        d.ellipse((x, y, x + 3, y + 3), CREAM + (int(rng.uniform(36, 140)),))
    place(fr, lay, 540, 960, 1, opacity)
    place(fr, flare(665, 1350, (255, 146, 21)), 65, 700, 1, 0.29 * opacity)


@lru_cache(2)
def trophy(size=420):
    # Draw an original gold cup with a lathed bowl and reflected stadium lights.
    N = 512
    a = Image.new("RGBA", (N, N))
    d = ImageDraw.Draw(a)
    for i in [0, 1]:
        box = (27, 62, 226, 260) if i == 0 else (286, 62, 485, 260)
        for j, c in [
            (0, (121, 62, 0)),
            (4, GOLD),
            (9, CREAM),
            (14, (198, 110, 3)),
            (19, GOLD),
        ]:
            x, y, r, b = box
            d.ellipse((x + j, y + j, r - j, b - j), outline=c, width=6)
    y, x = np.mgrid[:N, :N]
    radius = np.interp(
        y,
        [
            35,
            47,
            63,
            82,
            135,
            174,
            220,
            260,
            288,
            301,
            315,
            329,
            353,
            372,
            386,
            402,
            414,
        ],
        [156, 160, 151, 149, 140, 130, 110, 79, 33, 39, 32, 24, 27, 42, 73, 109, 108],
    )
    s = (x - 256) / radius
    val = np.interp(
        s,
        [-1, -0.91, -0.76, -0.55, -0.39, -0.32, -0.13, 0.14, 0.42, 0.71, 0.83, 0.94, 1],
        [0.48, 0.83, 0.59, 0.97, 0.99, 0.67, 0.91, 0.71, 0.38, 0.84, 1, 0.64, 0.59],
    )
    val += np.interp(
        y,
        [35, 45, 50, 59, 65, 136, 246, 292, 303, 310, 367, 396, 406, 413],
        [
            0.26,
            0.17,
            -0.22,
            0.15,
            0,
            -0.02,
            -0.1,
            0.22,
            -0.13,
            0.01,
            0.15,
            -0.08,
            0.22,
            0,
        ],
    )
    stop = [0, 0.44, 0.73, 0.92, 1.12]
    colors = np.array(
        [[47, 24, 2], [145, 73, 6], [246, 167, 9], [255, 225, 96], [255, 255, 227]]
    )
    arr = np.dstack(
        [np.interp(val, stop, c) for c in colors.T]
        + [255 * ((np.abs(s) <= 1) & (y >= 35) & (y < 414))]
    )
    a.alpha_composite(Image.fromarray(arr.astype("uint8")))
    d.rounded_rectangle((117, 409, 395, 483), 13, fill=INK, outline=GOLD, width=6)
    d.rounded_rectangle((156, 427, 356, 468), 6, fill=GOLD)
    txt = title("ΑΕΛ", 39, INK, 1)
    a.alpha_composite(txt, (256 - txt.width // 2, 447 - txt.height // 2))
    place(a, club("ael", 131), 256, 159)
    return a.resize((size, size), Image.Resampling.LANCZOS)


def sparkle(fr, x, y, t):
    d = ImageDraw.Draw(fr)
    q = math.sin(math.pi * t) ** 4
    place(fr, flare(206, 206, CREAM), x, y, 1, 0.67 * q)
    pts = []
    for i in range(8):
        r = (58 if i % 2 == 0 else 8) * q
        pts.append(
            (
                x + r * math.cos(i * math.pi / 4 + 0.2),
                y + r * math.sin(i * math.pi / 4 + 0.2),
            )
        )
    d.polygon(pts, WHITE)


def confetti(fr, t):
    if t < 0:
        return
    d = ImageDraw.Draw(fr)
    rng = np.random.default_rng(16)
    for j in range(230):
        u = t - rng.uniform(0, 1.26)
        k = 1 if j % 2 else -1
        x = 540 + k * (580 - rng.uniform(75, 640) * u) + 24 * math.sin(u * 6 + j)
        y = 1450 - rng.uniform(1040, 2180) * u + 645 * u * u
        if u < 0 or y > 1520 or (195 < x < 880 and y > 900):
            continue
        r = rng.uniform(9, 24)
        d.line(
            (x, y, x + r * math.sin(u * 9 + j), y + r * math.cos(u * 9 + j)),
            [GOLD, WHITE, BLUE, GOLD][j % 4],
            width=round(2 + 7 * abs(math.cos(5 * u + j))),
        )


def wipe(fr, v):
    d = ImageDraw.Draw(fr)
    mid = 540 + v * 11600
    for a, b, col in [
        (-1070, -861, GOLD),
        (-861, 717, INK),
        (717, 804, CREAM),
        (804, 1050, GOLD),
        (-777, -760, GOLD),
    ]:
        x = mid + a
        d.polygon(
            [(x + 307, 0), (mid + b + 307, 0), (mid + b - 307, H), (x - 307, H)], col
        )
    place(fr, club("ael", 344), mid, 896, 1, 1, -v * 160)


def diagram(fr, t, cues):
    # Schematic one-two: no pitch coordinates are claimed for the real play.
    d = ImageDraw.Draw(fr)

    def xy(x, y):
        return (round(540 + x * (0.65 + y * 0.35)), round(374 + 915 * y))

    for j in range(10):
        y = j / 10
        d.polygon(
            [xy(-496, y), xy(496, y), xy(496, y + 0.1), xy(-496, y + 0.1)],
            (8, 50 + j % 2 * 4, 72 + j % 2 * 6),
        )

    def box(w, h):
        d.line(
            [xy(-w, 0), xy(-w, h), xy(w, h), xy(w, 0), xy(-w, 0)], (127, 189, 204), 5
        )

    box(496, 1)
    box(402, 0.42)
    box(192, 0.145)
    d.arc((413, 657, 667, 850), 5, 175, fill=(127, 189, 204), width=5)
    d.ellipse((534, 622, 546, 634), WHITE)
    for k in range(11):
        x = 467 + k * 14.6
        d.line((x, 310, x, 374), (155, 173, 189), 2)
    for k in range(5):
        d.line((467, 310 + 16 * k, 613, 310 + 16 * k), (155, 173, 189), 2)
    d.line([(467, 374), (467, 310), (613, 310), (613, 374)], WHITE, 8)
    a, b, c, net = xy(-176, 0.831), xy(276, 0.55), xy(-146, 0.367), (547, 341)
    points = [a, b, c, net]
    cues_at = [cues["pass"], cues["return"], cues["shot"], cues["goal"]]
    dest = a
    for j, (p, q) in enumerate(zip(points, points[1:])):
        if t < cues_at[j]:
            break
        u = min(1, (t - cues_at[j]) / (cues_at[j + 1] - cues_at[j] - 0.095))
        r = 1 - (1 - u) ** 1.4
        dest = tuple(round(x + (y - x) * r) for x, y in zip(p, q))
        d.line([p, dest], GOLD, width=9)
        for k in range(1, 16, 2):
            if k / 16 < r:
                x, y = [aa + (bb - aa) * k / 16 for aa, bb in zip(p, q)]
                d.ellipse((x - 5, y - 5, x + 5, y + 5), CREAM)
    # Follow the same runner between the passes.
    run = ease((t - cues_at[0] - 0.08) / (cues_at[1] - cues_at[0] + 0.39))
    runner = tuple(round(x0 + (x1 - x0) * run) for x0, x1 in zip(a, c))
    for k in range(1, 18):
        if k / 18 < run:
            x, y = [aa + (bb - aa) * k / 18 for aa, bb in zip(a, c)]
            d.ellipse((x - 3, y - 3, x + 3, y + 3), WHITE)
    for (x, y), label, color in ((runner, "ΜΠΕΜΠΕ", GOLD), (b, "ΒΟΥΟ", CREAM)):
        d.ellipse((x - 30, y - 30, x + 30, y + 30), fill=INK, outline=color, width=7)
        if label == "ΜΠΕΜΠΕ":
            place(fr, tag(label, 37, color), x - 52, y + 90)
        else:
            place(fr, tag(label, 38, color), x, y + 90)
    scale = (dest[1] / 1200) ** 0.5
    place(fr, football(t * 6, 110), dest[0], dest[1] - 10, 0.89 * scale)
    place(fr, tag("Η ΦΑΣΗ ΤΟΥ ΓΚΟΛ", 44, GOLD), 540, 1394, rot=2)
    say(fr, "ΣΧΗΜΑΤΙΚΗ ΑΠΕΙΚΟΝΙΣΗ", 540, 1743, 29, (163, 185, 217), slant=0, f=2)


def score(fr, u, goal):
    q = ease_out(u / 0.42)
    for j, (name, txt) in enumerate([("ael", "ΑΕΛ"), ("anorthosis", "ΑΝΟΡΘΩΣΗ")]):
        x = [193, 887][j] + (2 * j - 1) * (1 - q) * 53
        place(fr, club(name, 183), x, 1126)
        say(fr, txt, x, 1264, 43, GOLD if j == 0 else WHITE, w=264)
    for j, value in enumerate(("1" if goal else "0", "0")):
        say(
            fr,
            value,
            400 + 280 * j,
            1134,
            302,
            GOLD if j == 0 and goal else WHITE,
            f=1,
            z=1 + 0.1 * (1 - q),
            slant=0.035,
        )
    say(fr, "–", 540, 1126, 95, WHITE, f=1, slant=0)
    place(
        fr,
        tag("ΓΚΟΛ   /   ΜΠΕΜΠΕ" if goal else "ΤΣΙΡΕΙΟ", 50, GOLD if goal else WHITE),
        540,
        1396,
        rot=3,
    )


def ages(fr, t):
    # Both counters track one hypothetical supporter, not the age of the quoted fan.
    q = ease((t - 3.27) / 1.44)
    n = 10 + round(44 * q)
    y = 1968 + n - 10
    x = 540
    place(fr, tag(str(y), 64, GOLD), 540, 431, rot=4)
    d = ImageDraw.Draw(fr)
    for k in range(45):
        a = math.pi * (0.75 + 1.50 * k / 44)
        r = 443
        d.line(
            [
                (x + math.cos(a) * (r - 27), 902 + math.sin(a) * (r - 27)),
                (x + math.cos(a) * r, 902 + math.sin(a) * r),
            ],
            GOLD if k <= n - 10 else (131, 138, 150),
            width=8 if k % 4 == 0 else 4,
        )
    say(
        fr,
        str(n),
        529,
        893,
        527,
        WHITE,
        f=1,
        slant=0.055,
        w=705,
        z=1 + 0.08 * math.exp(-13 * abs(t - 4.71)),
    )
    say(fr, "ΧΡΟΝΩΝ", 540, 1221, 132, GOLD)


class AEL(Derby):
    def __init__(self):
        super().__init__(CFG)

    def frame(self, n):
        t = n / FPS
        i = bisect.bisect_right(self.changes, t) - 1
        st, key, fx, fy, zoom = self.shots[i]
        u = t - st
        if t >= self.t_end:
            fr = Image.new("RGBA", (W, H), INK)
            self.outro(fr, t)
            if t < self.cues["follow"] - 0.26:
                a = ease_out((u - 0.02) / 0.35) * (
                    1 - ease((t - self.cues["follow"] + 0.59) / 0.33)
                )
                say(fr, "ΠΟΙΟΝ", 540, 767, 161, WHITE, alpha=a)
                say(fr, "ΑΓΚΑΛΙΑΣΕΣ;", 540, 952, 148, GOLD, w=880, alpha=a)
            self.subtitles(fr, t)
            if u < 0.31:
                bigball(fr, u)
            return fr.convert("RGB")
        dim = {
            1: 0.95,
            2: 0.59,
            4: 0.96,
            13: 0.68,
            5: 0.21,
            7: 0.55,
            9: 0.77,
            14: 0.72,
            15: 0.59,
        }.get(i, 0)
        fr = backdrop(key, fx, fy, zoom, u, dim)
        r = ease_out(u / 0.38)
        if i in (1, 4, 15):
            film(fr, t, 0.6 if i != 4 else 0.9)
        place(fr, self.logo, 222, 127)
        rr = "ΑΕΛ   /   ΛΕΜΕΣΟΣ" if i < 6 else "ΤΣΙΡΕΙΟ   /   05.05.2012"
        lab = title(rr, 31, CREAM, 2)
        place(fr, lab, 991 - lab.width / 2, 125)
        ImageDraw.Draw(fr).line((991 - lab.width, 159, 991, 159), GOLD, 4)
        if i == 0:
            place(fr, club("ael", 219), 540, 895, 0.93 + 0.07 * r, rot=4)
            say(fr, "ΑΕΛ", 540, 1124, 268, GOLD, z=0.92 + 0.08 * r, rot=4)
            say(
                fr,
                "ΠΡΩΤΑΘΛΗΤΡΙΑ",
                540,
                1332,
                159,
                WHITE,
                w=900,
                z=0.9 + 0.1 * ease_out((u - 0.55) / 0.35),
                rot=4,
            )
        elif i in (1, 2):
            ages(fr, t)
        elif i == 3:
            say(fr, "44", 540, 1064, 386, GOLD, f=1, z=0.83 + 0.17 * r)
            place(fr, tag("ΧΡΟΝΙΑ ΑΝΑΜΟΝΗΣ", 66, WHITE), 540, 1325, rot=4)
        elif i == 4:
            place(fr, trophy(), 540, 593, 0.86 + 0.14 * r)
            sparkle(fr, 652, 428, u + 0.24)
            place(fr, tag("5ο ΠΡΩΤΑΘΛΗΜΑ", 57, GOLD), 540, 925, rot=2)
            say(fr, "1968", 540, 1190, 365, WHITE, f=1, w=863, z=0.91 + 0.09 * r)
        elif i == 5:
            place(
                fr,
                tag("ΣΑΒΒΑΤΟ", 59, GOLD),
                540,
                936,
                alpha=ease_out((u - 1.28) / 0.25),
                rot=3,
            )
            say(fr, "5 ΜΑΪΟΥ", 540, 1126, 200, WHITE, alpha=ease_out((u - 1.42) / 0.24))
            y = 1968 + round(44 * ease((u - 0.03) / 1.47))
            say(fr, str(y), 540, 1338, 246, GOLD, f=1)
        elif i == 6:
            place(fr, tag("ΛΕΜΕΣΟΣ", 55, WHITE), 540, 955, rot=3)
            say(fr, "ΤΣΙΡΕΙΟ", 540, 1204, 284, GOLD, w=888, z=0.91 + 0.09 * r)
        elif i == 7:
            for j, (clubname, lab) in enumerate(
                [("ael", "ΑΕΛ"), ("anorthosis", "ΑΝΟΡΘΩΣΗ")]
            ):
                x = (286, 794)[j] + (2 * j - 1) * 422 * (1 - r)
                place(fr, club(clubname, 330), x, 711, 1 + 0.012 * math.sin(5 * u))
                say(fr, lab, x, 1012, 96, GOLD if not j else WHITE, w=445)
            place(fr, tag("VS", 44, WHITE), 540, 703)
            place(fr, tag("ΠΡΩΤΑΘΛΗΜΑ  2011/12", 48, GOLD), 540, 1283, rot=3)
        elif i == 8:
            score(fr, u, False)
        elif i == 9:
            diagram(fr, t, self.cues)
        elif i == 10:
            score(fr, u, True)
            confetti(fr, u)
        elif i == 11:
            place(fr, trophy(337), 540, 878, 0.8 + 0.2 * r)
            sparkle(fr, 642, 753, u)
            say(
                fr,
                "ΠΡΩΤΑΘΛΗΤΡΙΑ",
                540,
                1165,
                169,
                GOLD,
                w=885,
                z=0.88 + 0.12 * r,
                rot=4,
            )
            say(fr, "ΚΥΠΡΟΥ", 540, 1346, 158, WHITE, rot=4)
            confetti(fr, u + 0.35)
        elif i == 12:
            say(fr, "ΛΕΜΕΣΟΣ", 540, 1127, 198, GOLD, w=895, rot=4)
            place(fr, tag("05   /   05   /   2012", 60, WHITE), 540, 1326, rot=4)
        elif i == 13:
            place(fr, club("ael", 324), 540, 610, 0.97 + 0.03 * r)
            place(fr, tag("ΠΡΟΕΔΡΟΣ ΑΕΛ   •   2012", 45, GOLD), 540, 958, rot=2)
            say(fr, "ΑΝΤΡΕΑΣ", 540, 1142, 165, WHITE)
            say(fr, "ΣΟΦΟΚΛΕΟΥΣ", 540, 1324, 152, GOLD, w=837)
        elif i == 14:
            # Greek translation of the chairman's 5 May 2012 remarks, with a wide stand behind it.
            say(fr, "«", 148, 482, 246, GOLD, slant=0)
            for k, txt in enumerate(["Είδα έναν", "ηλικιωμένο φίλαθλο", "να κλαίει.»"]):
                q = ease_out((u - k * 0.31) / 0.36)
                say(
                    fr,
                    txt,
                    540,
                    671 + 160 * k + 42 * (1 - q),
                    112,
                    GOLD if k == 2 else WHITE,
                    f=1,
                    slant=0,
                    w=888,
                    alpha=q,
                )
            say(fr, "ΑΝΤΡΕΑΣ ΣΟΦΟΚΛΕΟΥΣ", 540, 1236, 50, WHITE, f=2, slant=0)
            say(fr, "UEFA.COM    /    05.05.2012", 540, 1319, 34, GOLD, f=2, slant=0)
        elif i == 15:
            say(fr, "1968   —   2012", 540, 565, 92, CREAM, f=1)
            say(fr, "44", 540, 953, 565, GOLD, f=1, z=0.86 + 0.14 * r)
            say(fr, "ΧΡΟΝΙΑ", 540, 1297, 167, WHITE)
        elif i == 16:
            for j in range(6):
                q = ease_out_back((u - j * 0.19) / 0.29)
                if q > 0:
                    place(fr, trophy(139), 157 + j * 152, 932, q)
            say(fr, "6ο", 540, 1148, 273, GOLD, f=1)
            say(fr, "ΠΡΩΤΑΘΛΗΜΑ", 540, 1355, 142, WHITE, w=865)
        elif i == 17:
            say(fr, "ΜΙΑ ΟΛΟΚΛΗΡΗ", 540, 1111, 140, WHITE, w=823, rot=3)
            say(fr, "ΓΕΝΙΑ", 540, 1304, 236, GOLD, z=0.92 + 0.08 * r, rot=3)
        elif i == 18:
            say(fr, "ΤΟ ΠΡΩΤΟ", 540, 1109, 203, GOLD, w=857, z=0.81 + 0.19 * r, rot=4)
            say(fr, "ΤΗΣ ΠΡΩΤΑΘΛΗΜΑ", 540, 1312, 119, WHITE, w=884, rot=4)
            confetti(fr, u + 0.16)
        self.subtitles(fr, t)
        for at in (
            2.12,
            4.7,
            6.24,
            11.76,
            15.03,
            18.17,
            26.06,
            27.87,
            30.77,
            41.28,
            46.09,
        ):
            dt = t - at
            if -0.09 < dt < 0.20:
                k = math.exp(-19 * abs(dt))
                fr = Image.blend(
                    fr,
                    Image.new("RGBA", fr.size, (255, 239, 178)),
                    (0.52 if at == 26.06 else 0.23) * k,
                )
                place(fr, flare(1280, 1170, GOLD), 120 + dt * 2900, 680, 1, 0.6 * k)
        for at in (8.10, 13.97):
            if abs(t - at) < 0.17:
                wipe(fr, t - at)
        for at in (20.54, self.t_end):
            if abs(t - at) < 0.31:
                bigball(fr, t - at)
        return fr.convert("RGB")


if __name__ == "__main__":
    edit = AEL()
    (ROOT / ".cache").mkdir(exist_ok=True)
    if "--preview" in sys.argv:
        sheet(
            edit,
            [
                0.95,
                2.9,
                5.25,
                7.36,
                9.37,
                12.77,
                14.55,
                16.9,
                19.5,
                21.8,
                24.5,
                25.86,
                27.29,
                29.3,
                31.9,
                34.8,
                37.32,
                40.5,
                43.32,
                45,
                46.77,
                48.76,
                51.58,
                52.48,
            ],
            ROOT / ".cache/ael-preview.jpg",
        )
    else:
        render(edit, OUT, mix, gain=0.08)
