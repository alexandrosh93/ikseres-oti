"""Printed ephemera, typography and 3D table-top camera for the Christmas short."""

import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from make_video import HERE, H, W, ease, ease_out, place
from pafos_graphics import flare

BASE = Path(HERE)
ART = BASE / "posts/christmas"
CREAM = (255, 246, 217)
GOLD = (255, 203, 104)
BRASS = (199, 144, 63)
RED = (155, 38, 33)
INK = (13, 43, 39)
SMOKE = (6, 17, 19)
FACES = (
    "InterDisplay-Bold.otf",
    "GentiumPlus-BoldItalic.ttf",
    "GentiumPlus-Bold.ttf",
    "FiraSansExtraCondensed-Black.ttf",
    "InterDisplay-Black.otf",
)


@lru_cache(140)
def font(size, f):
    return ImageFont.truetype(str(BASE / "fonts" / FACES[f]), size)


@lru_cache(226)
def lettering(s, size, f, col, maxw, shadow):
    face = font(size, f)
    l, t, r, b = face.getbbox(s)
    margin = 22 if shadow else 4
    im = Image.new("RGBA", (r - l + 2 * margin, b - t + 2 * margin))
    d = ImageDraw.Draw(im)
    if shadow:
        d.text(
            (margin - l, margin - t + 6),
            s,
            font=face,
            fill=(4, 9, 13, 238),
            stroke_width=5,
        )
        im = im.filter(ImageFilter.GaussianBlur(8))
        d = ImageDraw.Draw(im)
    d.text((margin - l, margin - t), s, font=face, fill=col)
    if im.width > maxw:
        im = im.resize(
            (maxw, round(im.height * maxw / im.width)), Image.Resampling.LANCZOS
        )
    return im


def say(fr, s, x, y, sz=64, c=CREAM, f=0, w=918, op=1, z=1, shadow=True):
    im = lettering(s, sz, f, c, w, shadow)
    place(fr, im, x, y, z, op)


def star(d, x, y, r, color=GOLD, aspect=1.28):
    d.polygon(
        [
            (
                x + math.cos(i * math.pi / 4) * r * (0.18 if i % 2 else 1),
                y + math.sin(i * math.pi / 4) * r * (0.18 if i % 2 else 1) * aspect,
            )
            for i in range(8)
        ],
        color,
    )


def flourish(fr, y, w=182, alpha=1):
    im = Image.new("RGBA", (2 * w + 12, 50))
    d = ImageDraw.Draw(im)
    for k in (-1, 1):
        cx = w + 6
        d.line((cx + k * 45, 25, cx + k * w, 25), BRASS, 2)
        d.ellipse((cx + k * 32 - 3, 22, cx + k * 32 + 3, 28), GOLD)
    star(d, w + 6, 25, 15)
    place(fr, im, 540, y, 1, alpha)


def paper(w, h, seed):
    rng = np.random.default_rng(seed)
    v = (
        rng.normal(size=(h, w)) * 3.6
        + cv2.resize(rng.normal(size=(32, 15)), (w, h), interpolation=cv2.INTER_CUBIC)
        * 2.1
    )
    v += np.linspace(3, -13, h)[:, None]
    return Image.fromarray(
        np.clip(np.array([251, 232, 189]) + v[:, :, None], 0, 255).astype("uint8")
    ).convert("RGBA")


def printed_ball(draw, cx, cy, r, ink):
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=ink, width=5)
    pts = []
    for i in range(5):
        a = -math.pi / 2 + i * math.tau / 5

        def xy(theta, rad):
            return (cx + r * rad * math.cos(theta), cy + r * rad * math.sin(theta))

        p = xy(a, 0.41)
        pts.append(p)
        draw.line((p, xy(a, 0.81)), ink, 4)
        draw.polygon(
            [
                xy(a - 0.31, 0.96),
                xy(a - 0.16, 0.77),
                xy(a + 0.16, 0.77),
                xy(a + 0.31, 0.96),
                xy(a, 0.99),
            ],
            fill=ink,
        )
    draw.polygon(pts, fill=ink)


@lru_cache(2)
def ticket(seat):
    w, h = 376, 703
    im = paper(w, h, seat)
    d = ImageDraw.Draw(im)
    color = RED if seat == 7 else INK
    d.rectangle((19, 22, w - 20, 503), outline=color, width=3)
    d.rectangle((26, 29, w - 27, 496), outline=color, width=1)
    d.rectangle((21, 23, w - 22, 102), fill=color)
    say(im, "ΕΙΣΙΤΗΡΙΟ", 188, 63, 41, CREAM, 4, 284, shadow=False)
    printed_ball(d, 188, 207, 69, color)
    for x in [65, 311]:
        star(d, x, 207, 13, color)
        star(d, x, 169, 6, color)
        star(d, x, 245, 6, color)
    d.line((70, 312, 306, 312), color, 2)
    say(im, "ΘΕΣΗ", 188, 352, 34, color, 0, 270, shadow=False)
    say(im, f"{seat:02d}", 188, 428, 116, color, 4, 299, shadow=False)
    for x in range(12, 361, 18):
        d.line((x, 534, x + 7, 534), color, 2)
    rng = np.random.default_rng(seat)
    x = 48
    while x < 324:
        wd = int(rng.choice([2, 4, 8, 2]))
        d.rectangle((x, 571, x + wd, 623), color)
        x += wd + int(rng.choice([4, 6, 3]))
    say(im, "Κ Υ Ρ Ι Α Κ Η", 188, 659, 25, color, 0, 265, shadow=False)
    for x in [0, w]:
        d.ellipse((x - 19, 515, x + 19, 553), fill=(0, 0, 0, 0))
    for x in range(0, w + 8, 15):
        for y in [0, h]:
            d.ellipse((x - 5, y - 6, x + 5, y + 6), fill=(0, 0, 0, 0))
    return np.array(im)


@lru_cache(4)
def album_card(key, label, author):
    # Uncropped photograph on a separate mount. Source credit stays on the print.
    pic = Image.open(ART / (key + ".jpg")).convert("RGB")
    pic.thumbnail((636, 449), Image.Resampling.LANCZOS)
    im = paper(694, 596, len(label))
    im.paste(pic, ((im.width - pic.width) // 2, (476 - pic.height) // 2))
    say(im, label, 347, 506, 56, INK, 1, 640, shadow=False)
    say(im, author, 347, 562, 23, (90, 66, 42), 0, 628, shadow=False)
    return np.array(im)


def card(fr, asset, x, y, s, tilt, twist, spin, height):
    # Perspective projection of all four corners using a camera above the table.
    h, w = asset.shape[:2]
    a, b, c = np.radians([tilt, twist, spin])
    ca, cb, cc = np.cos([a, b, c])
    sa, sb, sc = np.sin([a, b, c])
    t = (
        np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
        @ np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
        @ np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
    )
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    p = np.column_stack(((src - [w / 2, h / 2]) * s, np.zeros(4))) @ t.T
    z = p[:, 2] + height
    dest = np.float32([x, y] + p[:, :2] * (1600 / (1600 - z[:, None])))
    shade = Image.new("L", (W // 4, H // 4))
    poly = (dest + [12 + 0.08 * height, 20 + 0.24 * height]) / 4
    ImageDraw.Draw(shade).polygon([tuple(x) for x in poly], 179)
    shade = shade.filter(ImageFilter.GaussianBlur(3 + 0.04 * height)).resize(
        (W, H), Image.Resampling.BILINEAR
    )
    fr.paste((4, 9, 6, 255), (0, 0, W, H), shade)
    l, top = dest.min(0).astype(int) - 3
    r, bot = dest.max(0).astype(int) + 3
    mat = cv2.getPerspectiveTransform(src, np.float32(dest - [l, top]))
    obj = cv2.warpPerspective(
        asset, mat, (int(r - l), int(bot - top)), flags=cv2.INTER_LINEAR
    )
    fr.alpha_composite(Image.fromarray(obj), (int(l), int(top)))


def tickets(fr, u):
    q = ease_out(u / 0.6)
    say(fr, "ΚΥΡΙΑΚΗ", 540, 341, 47, GOLD, 0, 450, q)
    flourish(fr, 422, 146, q)
    for i in range(2):
        v = max(0, min(1, (u - 0.32 * i) / 0.85))
        if v == 0:
            continue
        side = i * 2 - 1
        e = ease_out(v)
        land = ease((u - 1.62) / 0.91)
        x = 540 + side * ((158 + 49 * land) + 87 * (1 - e))
        y = 850 - (1 - e) * 1013 + ((i * 57 - 23) * (1 - land)) - 16 * math.sin(4 * v)
        card(
            fr,
            ticket(7 + i),
            x,
            y,
            1,
            56 * (1 - v),
            -30 * side * (1 - e),
            side * (10 * (1 - land) + 28 * (1 - e)),
            310 * (1 - e),
        )
        if land > 0.5:
            glow = math.sin(math.pi * max(0, min(1, (u - 2.27 - i * 0.33) / 0.77))) ** 2
            place(fr, flare(335, 315, GOLD), x + 118, y - 270, 1, glow * 0.84)
            if glow > 0.025:
                star(ImageDraw.Draw(fr), x + 118, y - 270, 28 * glow, CREAM)


def album(fr, u, credits):
    flourishing = ease_out(u / 0.45) * (1 - ease((u - 4.1) / 0.4))
    say(fr, "Οι Κυριακές μας", 540, 323, 96, CREAM, 1, 845, flourishing)
    flourish(fr, 425, 144, flourishing)
    # Prints settle into two facing pairs as the camera rises.
    for i, rec in enumerate(credits):
        at = i * 1.04
        if at > u:
            break
        v = min(1, (u - at) / 0.68)
        e = ease_out(v)
        off = 1 - e
        k = 1 if i % 2 else -1
        pos = 1 if i > 1 else -1
        q = ease((u - 0.46 - i * 1.04) / 0.5)
        z = 0.665 + 0.12 * (1 - q)
        x = 540 + k * (230 + 284 * off - 50 * (1 - q))
        y = 1008 + pos * (244 - 121 * (1 - q)) - 1150 * off
        card(
            fr,
            album_card(*rec),
            x,
            y,
            z,
            42 * off,
            k * 22 * off,
            [-7, 6, 5, -4][i] + k * 18 * off,
            260 * off,
        )
