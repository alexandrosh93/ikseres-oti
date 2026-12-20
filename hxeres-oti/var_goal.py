"""Rendered crossbar rebound and slow motion cutaway. All distances in screen units."""

import math
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from make_video import ease, ease_out, place
from pafos_graphics import flare, tag

INK = (4, 16, 42)
GOLD = (255, 229, 48)
MINT = (36, 255, 190)
WHITE = (250, 253, 255)
PINK = (255, 39, 77)
AQUA = (80, 236, 255)
sin, cos, pi = math.sin, math.cos, math.pi


def parcel(fr, x, y, r, yaw, pitch, roll):
    # Cube faces, cross-wrapped gold ribbons and arched bow. Positive z faces camera.
    a, b, c = np.radians([yaw, pitch, roll])
    ca, sa, cb, sb, cc, sc = cos(a), sin(a), cos(b), sin(b), cos(c), sin(c)
    rot = (
        np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
        @ np.array([[1, 0, 0], [0, cb, -sb], [0, sb, cb]])
        @ np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]])
    )
    im = Image.new("RGBA", (900, 900))
    d = ImageDraw.Draw(im)

    def proj(pts):
        v = np.array(pts) @ rot.T
        return [tuple(q) for q in 450 + v[:, :2] * (175 / (1 - v[:, 2:] * 0.075))]

    def polygon(pts, col, width=0):
        points = proj(pts)
        d.polygon(points, col)
        if width:
            d.line(points + [points[0]], INK, width, joint="curve")

    for axis in [0, 2, 1]:
        side = 1 if rot[2, axis] > 0 else -1
        if abs(rot[2, axis]) < 0.074:
            continue
        nx, ny, nz = rot[:, axis] * side
        light = -nx * 0.31 - ny * 0.73 + nz * 0.43
        col = (
            (106, 255, 238)
            if light > 0.64
            else (5, 208, 206)
            if light > 0.1
            else (0, 129, 161)
        )
        rib = (255, 234, 50) if light > 0.1 else (238, 157, 12)

        def rect(x0, y0, x1, y1, col, edge=0, axis=axis, side=side):
            pts = []
            for h, k in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]:
                p = [0.0, 0.0, 0.0]
                p[axis] = side
                p[(axis + 1) % 3] = h
                p[(axis + 2) % 3] = k
                pts.append(p)
            polygon(pts, col, edge)

        rect(-1, -1, 1, 1, col, 14)
        rect(-0.93, -0.95, 0.94, -0.92, (152, 255, 239))
        if axis != 0:
            rect(-0.23, -1, 0.19, 1, rib, 7)
            rect(-0.17, -0.97, -0.12, 0.97, (255, 255, 172))
        if axis != 2:
            rect(-1, -0.23, 1, 0.19, rib, 7)
            rect(-1, -0.17, 1, -0.12, (255, 255, 172))
    for side in (-1, 1):
        p = [
            (side * q, -1 - h, 0)
            for q, h in [
                (0, 0.01),
                (0.37, 0.45),
                (0.66, 0.53),
                (0.8, 0.33),
                (0.66, 0.13),
                (0.15, 0.03),
            ]
        ]
        polygon(p, GOLD, 12)
        polygon(
            [
                (side * q, -1 - h, 0)
                for q, h in [(0.19, 0.07), (0.59, 0.32), (0.69, 0.28), (0.59, 0.17)]
            ],
            (219, 102, 5),
            6,
        )
        polygon(
            [
                (side * q, -1 - h, 0.08)
                for q, h in [(0.02, 0.07), (0.42, 0.17), (0.82, -0.03), (0.51, -0.08)]
            ],
            (255, 195, 9),
            6,
        )
    polygon(
        [
            (-0.18, -1.03, 0.22),
            (-0.19, -1.27, 0.21),
            (0.13, -1.26, 0.21),
            (0.22, -1.08, 0.22),
        ],
        GOLD,
        9,
    )
    place(fr, im, x, y, r / 175)


@lru_cache(4)
def bricks(x0, x1, top):
    out = Image.new("RGBA", (x1 - x0, 1420 - top))
    d = ImageDraw.Draw(out)
    rng = np.random.default_rng(x0)
    for j in range(10):
        y = j * 76
        for k in range(-1, 6):
            x = k * 171 + (j % 2) * 87
            col = [(207, 49, 39), (226, 55, 33), (255, 84, 38), (190, 34, 41)][
                rng.integers(4)
            ]
            d.rectangle((x, y, x + 170, y + 75), col, INK, 4)
            d.line((x + 4, y + 5, x + 164, y + 5), (255, 148, 74), 6)
            d.line((x + 4, y + 65, x + 164, y + 65), (136, 22, 44), 11)
            for _ in range(9):
                a, b = x + int(rng.integers(125)), y + int(rng.integers(15, 62))
                d.line((a, b, a + int(rng.integers(10, 52)), b - 3), (124, 29, 53), 2)
    d.rectangle((0, 0, x1 - x0 - 1, 820), outline=INK, width=9)
    return out


def ledge(d, x0, x1, y):
    d.rounded_rectangle((x0, y - 3, x1, y + 87), 12, (75, 102, 153), INK, 9)
    d.rounded_rectangle((x0 + 2, y - 13, x1 - 2, y + 52), 15, (173, 203, 255), INK, 8)
    d.rounded_rectangle((x0 + 5, y - 12, x1 - 5, y + 21), 13, WHITE)
    for dx, h in [(31, 49), (58, 81), (x1 - x0 - 48, 54)]:
        d.polygon(
            [(x0 + dx - 12, y + 18), (x0 + dx + 9, y + 18), (x0 + dx, y + h)], WHITE
        )
    d.line((x0 + 8, y + 65, x1 - 8, y + 65), INK, 5)


def hit(fr, x, y, u):
    if u < 0 or u > 0.43:
        return
    q = ease_out(u / 0.43)
    d = ImageDraw.Draw(fr)
    for i in range(17):
        a = 2 * pi * i / 17
        radius = (85 + 53 * (i % 3)) * q
        r = (1 - q) * 50 + 6
        dx, dy = cos(a), sin(a)
        px, py = x + radius * dx, y + radius * dy
        d.polygon(
            [
                (px, py),
                (px + 3 * r * dx + 12 * dy, py + 3 * r * dy - 12 * dx),
                (px + 3 * r * dx - 12 * dy, py + 3 * r * dy + 12 * dx),
            ],
            WHITE if i % 2 else GOLD,
            INK,
            2,
        )
    place(fr, flare(345, 345, GOLD), x, y, 1 + q, 1 - q)


def rebound(fr, t):
    # Incoming angular momentum is reversed on contact with the left lip.
    d = ImageDraw.Draw(fr)
    d.polygon([(235, 836), (282, 756), (879, 756), (928, 836)], INK)
    d.line([(236, 831), (283, 754), (878, 754), (928, 835)], WHITE, 18)
    v = t - 6.396
    if v < 0:
        x = 312 + 1060 * v
        y = 647 + 1220 * v + 1040 * v * v
        spin = -10 + 286 * v
    else:
        x = 312 + 549 * v
        y = 647 - 812 * v + 1970 * v * v
        spin = -10 - 269 * v
    if y < 1650:
        if v < 0.01:
            for j in range(9):
                off = 40 * j - 135
                d.line(
                    (x - 420, y - 258 + off, x - 136, y - 88 + off),
                    WHITE if j % 3 else AQUA,
                    3 + j % 3 * 3,
                )
        parcel(fr, x, y, 98, 27 + 128 * v, -16 + 12 * sin(7 * v), spin)
    fr.alpha_composite(bricks(230, 933, 828), (230, 828))
    ledge(d, 197, 968, 817)
    hit(fr, 318, 790, v)
    if 0 < v < 0.48:
        q = ease_out_back_local(v / 0.14)
        place(
            fr,
            tag("ΓΚΛΑΝΓΚ!", 53, GOLD, 0),
            280,
            391 - 112 * v,
            q,
            1 - ease((v - 0.30) / 0.18),
            12,
        )
    if t > 7.05:
        hit(fr, 635, 803, t - 7.05)


def ease_out_back_local(q):
    return ease_out(q) + 0.26 * sin(pi * max(0, min(q, 1)))


def line_test(fr, t):
    # Time remap of the rebound. The camera looks through the front chimney wall.
    d = ImageDraw.Draw(fr)
    cy = 743
    for x0, x1 in [(145, 299), (781, 935)]:
        fr.alpha_composite(bricks(x0, x1, cy), (x0, cy))
        ledge(d, x0 - 24, x1 + 24, cy)
    q = min(1, (t - 8.19) / 1.44)
    v = 0.285 + 0.399 * q
    x = 312 + 549 * v
    y = cy - 170 - 812 * v + 1970 * v * v
    parcel(fr, x, y, 98, 27 + 128 * v, -16 + 12 * sin(7 * v), -10 - 269 * v)
    complete = t >= 9.61
    col = MINT if complete else GOLD
    for j in range(0, 1080, 35):
        d.line((j, cy, j + 23, cy), INK, 16)
        d.line((j, cy, j + 23, cy), col, 8)
    if complete:
        d.line((299, cy, 781, cy), MINT, 10)
        place(fr, flare(572, 113, MINT), 540, cy, 1, 0.64)
    for x, side in [(95, 1), (985, -1)]:
        d.polygon(
            [(x + side * 25, cy), (x - side * 20, cy - 31), (x - side * 20, cy + 31)],
            col,
            INK,
            3,
        )
    place(
        fr,
        tag("ΠΕΡΑΣΕ" if complete else "ΕΛΕΓΧΟΣ", 57, col, 1),
        540,
        327,
        1 + 0.12 * math.exp(-(((t - 9.61) / 0.08) ** 2)),
    )
    for dx in [-1, 1]:
        for dy in [-1, 1]:
            x0, y0 = 540 + dx * 465, 688 + dy * 459
            d.line([(x0 - dx * 72, y0), (x0, y0), (x0, y0 - dy * 72)], WHITE, 7)
