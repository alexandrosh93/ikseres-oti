"""Procedural match graphics. Screen units are 1080 x 1920."""

from functools import lru_cache
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
from scipy.spatial import ConvexHull
from make_video import HERE, W, H, place

cv2.setNumThreads(1)
BASE = Path(HERE) / "posts/pafos2025"
WHITE = (249, 253, 255)
DARK = (4, 13, 26)
BLUE = (60, 208, 255)
GREEN = (51, 255, 158)
LIME = (200, 255, 53)
FONTS = [
    "FiraSansExtraCondensed-Black.ttf",
    "InterDisplay-Black.otf",
    "InterDisplay-Bold.otf",
    "FiraSans-SemiBold.ttf",
]
pi = math.pi


@lru_cache(140)
def font(size, f):
    return ImageFont.truetype(str(Path(HERE) / "fonts" / FONTS[f]), size)


@lru_cache(300)
def title(s, size, col=WHITE, f=0, slant=0, outline=0):
    face = font(size, f)
    l, t, r, b = face.getbbox(s)
    margin = 4 + outline
    im = Image.new("RGBA", (r - l + 2 * margin, b - t + 2 * margin))
    d = ImageDraw.Draw(im)
    d.text(
        (margin - l, margin - t),
        s,
        font=face,
        fill=col if not outline else (0, 0, 0, 0),
        stroke_width=outline,
        stroke_fill=col,
    )
    im = im.crop(im.getbbox())
    if slant:
        off = slant * im.height
        im = im.transform(
            (im.width + int(off) + 2, im.height),
            Image.Transform.AFFINE,
            (1, slant, -off, 0, 1, 0),
            Image.Resampling.BICUBIC,
        )
    return im


def say(
    fr,
    s,
    x,
    y,
    size,
    color=WHITE,
    *,
    f=0,
    w=940,
    alpha=1,
    z=1,
    slant=0.115,
    outline=0,
    rot=0,
):
    im = title(s, size, color, f, slant, outline)
    place(fr, im, x, y, z * min(1, w / im.width), alpha, rot)


@lru_cache(100)
def tag(s, sz, c, f=1):
    im = title(s, sz, DARK, f, 0.08)
    w = im.width + 70
    h = im.height + 30
    out = Image.new("RGBA", (w, h))
    ImageDraw.Draw(out).polygon([(13, 0), (w, 0), (w - 13, h), (0, h)], c)
    out.alpha_composite(im, (35, 15))
    return out


@lru_cache(10)
def crest(i, size):
    im = Image.open(BASE / ("pafos.png" if i == 0 else "omonoia.png")).convert("RGBA")
    im = im.crop(im.getbbox())
    return im.resize((int(im.width * size / im.height), size), Image.Resampling.LANCZOS)


# A truncated icosahedron. Sample the radial distance to the closest two planes
# to find the stitched leather seam between every hexagon and pentagon.
@lru_cache(1)
def panels():
    g = (1 + np.sqrt(5)) / 2
    v = np.array(
        [np.roll([0, k, l * g], i) for k in (1, -1) for l in (1, -1) for i in range(3)]
    )
    v /= np.linalg.norm(v[0])
    h = ConvexHull(v)
    p = (2 * v[h.simplices[0, 0]] + v[h.simplices[0, 1]]) / 3
    return np.vstack(
        [v / np.dot(p, v[h.simplices[0, 0]]), h.equations[:, :3] / -h.equations[:, 3:]]
    ).astype("f")


@lru_cache(2)
def sphere(res):
    y, x = (np.indices((res, res), dtype="f") + 0.5 - res / 2) / (res / 2)
    a = np.maximum(0, 1 - x * x - y * y)
    z = np.sqrt(a)
    n = np.stack([x, y, z], axis=-1)
    key = np.maximum(0, n @ np.array([-0.45, -0.66, 0.61], dtype="f"))
    lit = 0.43 + 0.53 * key + 0.21 * key**24
    rim = (1 - z) ** 2
    cyan = np.array([0.12, 0.66, 1.0], dtype="f")
    mint = np.array([0.28, 1, 0.49], dtype="f")
    spec = (
        114 * key[:, :, None] ** 54
        + (cyan + (mint - cyan) * (0.5 + 0.5 * x[:, :, None]))
        * ((205 * rim + 100 * np.exp(-(((z - 0.27) * 8) ** 2)))[:, :, None])
    )
    tex = np.random.default_rng(42).normal(1, 0.017, z.shape).astype("f")
    return n, lit * tex, spec, np.clip(a * res / 3, 0, 1)


def football(a, res=440):
    n, lit, spec, alpha = sphere(res)
    co, si = math.cos(a), math.sin(a)
    rot = np.array(
        [[co, 0, si], [si * 0.6, 0.8, -0.6 * co], [-si * 0.8, 0.6, 0.8 * co]], dtype="f"
    )
    # Rotate the ball in 3D under fixed studio lights.
    hi = np.full(alpha.shape, -10, "f")
    nxt = hi.copy()
    black = np.zeros(alpha.shape, bool)
    for i, (x, y, z) in enumerate(panels() @ rot):
        v = x * n[..., 0] + y * n[..., 1] + z * n[..., 2]
        black[v > hi] = i < 12
        nxt = np.maximum(nxt, np.minimum(hi, v))
        hi = np.maximum(hi, v)
    gap = (hi - nxt) * 100
    a = np.where(black[:, :, None], [9, 21, 40], [236, 243, 250]).astype("f")
    bevel = (
        0.48
        + 0.52 * np.clip((gap - 0.12) * 1.1, 0, 1)
        + 0.09 * np.exp(-(((gap - 1.1) * 4) ** 2))
    )
    rgb = (
        a * (lit * bevel)[:, :, None] + spec + np.where(black, 15 * lit, 0)[:, :, None]
    )
    rgb[gap < 0.18] = [9, 15, 29]
    return Image.fromarray(
        np.dstack((np.clip(rgb, 0, 255), alpha * 255)).astype("uint8")
    )


@lru_cache(10)
def flare(width, height, color):
    y, x = np.mgrid[-1 : 1 : complex(height), -1 : 1 : complex(width)]
    a = np.exp(-(x * x + y * y) * 5)
    im = Image.new("RGBA", (width, height), color)
    im.putalpha(Image.fromarray((a * 255).astype("uint8")))
    return im


def chronograph(fr, t, num, y=751, r=400, c=LIME):
    # Twin sweep rings and recessed hash marks
    x = 540
    lay = Image.new("RGBA", fr.size)
    d = ImageDraw.Draw(lay)
    ang = (t * 157) % 360 - 90
    for rad, a, w in [(r + 17, 112, 2), (r - 45, 85, 2), (r - 71, 50, 1)]:
        d.ellipse((x - rad, y - rad, x + rad, y + rad), outline=WHITE + (a,), width=w)
    for i in range(120):
        p = i * pi / 60 - pi / 2
        k = (i * 3 - ang - 90) % 360

        def xy(rad):
            return (x + math.cos(p) * rad, y + math.sin(p) * rad)

        d.line(
            (xy(r - (32 if i % 10 == 0 else 16 if i % 2 == 0 else 9)), xy(r)),
            fill=c + (int(70 + 180 * (k / 360) ** 3),),
            width=6 if i % 10 == 0 else 3,
        )
    for i in range(3):
        q = r + 17 - i * 7
        d.arc(
            (x - q, y - q, x + q, y + q),
            ang - 97 + i * 23,
            ang,
            c + (255 - i * 80,),
            width=6 - i * 2,
        )
    fr.alpha_composite(lay)
    place(
        fr,
        flare(210, 210, c),
        x + math.cos(math.radians(ang)) * (r + 15),
        y + math.sin(math.radians(ang)) * (r + 15),
        1,
        0.86,
    )
    say(fr, num, x + 6, y - 15, round(r * 0.96), WHITE, f=1, w=r * 1.52, slant=0.09)
    say(fr, "Ρ Ε Β Α Ν Σ", 540, y + r * 0.48, 34, c, f=2, slant=0)


def helix(fr, t, y, amount=1):
    # The green competition motif, rendered as perspective-projected light trails.
    layer = np.zeros((480, 270, 3), np.uint8)
    u = np.linspace(-1.3, 1.3, 190)
    for i in range(21):
        a = u * 2.7 + t * 1.3 + i * 0.064
        z = np.cos(a)
        x = 135 + u * 151 / (1.14 - z * 0.21)
        h = y / 4 + (70 * np.sin(a) + u * 24) / (1.13 - z * 0.21)
        pts = np.array([x, h]).T.astype("int32")
        cv2.polylines(
            layer,
            [pts],
            False,
            (9, round(75 + 75 * math.sin(pi * i / 20)), 68 + i * 4),
            1,
            cv2.LINE_AA,
        )
    glow = cv2.GaussianBlur(layer, (0, 0), 6)
    im = cv2.addWeighted(layer, 0.95, glow, 1.4, 0)
    return Image.fromarray(
        cv2.addWeighted(
            np.asarray(fr.convert("RGB")), 1, cv2.resize(im, (W, H)), amount, 0
        )
    ).convert("RGBA")


@lru_cache(2)
def ticket(winner=False):
    """Match the two clubs' shared ticket to the final reveal."""
    im = Image.new("RGBA", (875, 344))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, 874, 343), 28, WHITE)
    d.rounded_rectangle((0, 0, 655, 343), 28, BLUE if winner else LIME)
    d.rectangle((600, 0, 664, 343), BLUE if winner else LIME)
    for y in range(34, 310, 21):
        d.line((664, y, 664, y + 9), DARK, width=4)
    for y in (0, 344):
        d.ellipse((635, y - 28, 693, y + 28), fill=(0, 0, 0, 0))

    def ink(x, y, txt, size, f=1):
        im.alpha_composite(title(txt, size, DARK, f), (x, y))

    ink(42, 36, "UEFA CONFERENCE LEAGUE", 34)
    d.line((42, 86, 614, 86), DARK, width=4)
    ink(42, 124, "ΠΑΦΟΣ" if winner else "ΦΑΣΗ ΤΩΝ", 115, 0)
    ink(42, 259, "ΠΡΟΚΡΙΣΗ" if winner else "ΕΝΑ ΕΙΣΙΤΗΡΙΟ", 44)
    ink(693, 70, "16", 134)
    rng = np.random.default_rng(16)
    x = 698
    while x < 843:
        width = int(rng.integers(1, 6))
        d.rectangle((x, 222, x + width, 289), DARK)
        x += width + int(rng.integers(3, 8))
    return im
