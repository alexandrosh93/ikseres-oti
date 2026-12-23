"""An original electronic stadium cue and match effects for the 2006 run."""

import json
from pathlib import Path

import numpy as np
from scipy.io.wavfile import write
from scipy.signal import butter, sosfilt

from make_hybrid import sfx_click, sfx_notify
from make_video import HERE, SR
from var_audio import voice


def mix(cfg, target):
    rng = np.random.default_rng(2006)
    np.random.seed(2006)
    n = round(SR * cfg["duration"])
    t = np.arange(n) / SR
    bed = np.zeros((n, 2))
    fx = np.zeros_like(bed)
    cue = cfg["cues"]
    tau = 2 * np.pi

    def add(at, v, amp, pan=0, layer=fx):
        i = round(at * SR)
        count = min(n - i, len(v))
        if count > 0:
            layer[i : i + count] += v[:count, None] * amp * np.sqrt([1 - pan, 1 + pan])

    def noise(s, lo, hi):
        a = sosfilt(
            butter(3, [lo, hi], fs=SR, btype="bandpass", output="sos"),
            rng.normal(size=s.size),
        )
        return a / a.std()

    def env(s, a, d):
        return np.minimum(s / a, 1) * np.exp(-d * s) * np.minimum(1, (s[-1] - s) / 0.03)

    def freq(m):
        return 440 * 2 ** ((m - 69) / 12)

    def whoosh(at, g):
        s = t[: round(SR * 0.57)]
        for pan in [-1, 1]:
            v = (0.4 * noise(s, 70, 480) + 0.63 * noise(s, 315, 3230)) * np.exp(
                -(((s - 0.398) * 9) ** 2)
            )
            add(at - 0.4, v * (0.66 + pan * (s - 0.32)), g, pan)

    def hit(at, g, kick=False):
        s = t[:SR]
        v = np.sin(
            tau * ((86 if kick else 49) * s + 2.35 * (1 - np.exp(-66 * s)))
        ) * env(s, 0.002, 18 if kick else 5.1)
        v += 0.29 * noise(s, 180, 520) * env(s, 0.001, 26) + 0.15 * noise(
            s, 900, 5200
        ) * env(s, 0.0005, 53)
        add(at, v, g)

    def tick(at, pan, level=0.23):
        s = t[:6100]
        v = 0.34 * noise(s, 1200, 8100) * env(s, 0.0004, 88) + np.sin(
            tau * (1360 + pan * 252) * s
        ) * env(s, 0.0002, 75)
        add(at, v, level, pan)
        add(at + 0.019, v, level * 0.35, -pan)

    # Two four-note motifs share the pulse under the league table and the comeback.
    minor = [(38, 53, 57, 62), (34, 53, 58, 62), (41, 53, 57, 60), (36, 55, 60, 64)]
    major = [(41, 57, 60, 65), (36, 55, 60, 64), (38, 57, 62, 65), (34, 53, 58, 65)]
    for start, step, length, seq in [
        (0, 0.483, 9, minor),
        (19.39, 0.421, 6, minor),
        (30.04, 0.436, 10, major),
    ]:
        for i in range(length):
            now = start + 4 * step * i
            root, *notes = seq[i % 4]
            bright = start > 29
            s = t[: round(SR * (step * 4 + 0.39))]
            for pan in [-0.81, 0.81]:
                y = np.zeros_like(s)
                for k, note in enumerate(notes):
                    a = tau * freq(note) * s * (1 + 0.0025 * pan) + 0.117 * np.sin(
                        s * 26 + k * 0.35
                    )
                    y += (
                        np.sin(a)
                        + 0.21 * np.sin(2 * a)
                        + 0.126 * np.sin(a * 3)
                        + 0.053 * np.sin(5 * a)
                    )
                swell = env(s, 0.23 if bright else 0.49, 0.16) * np.minimum(
                    1, (s[-1] - s) / 0.45
                )
                add(now, y * swell, 0.074 if bright else 0.059, pan, bed)
            b = t[: round(SR * 0.585)]
            for j in [0, 1.5, 2, 3.5]:
                ph = tau * freq(root) * b
                bass = np.sin(ph) + 0.27 * np.sin(2 * ph) + 0.112 * np.sin(3 * ph)
                add(
                    now + j * step,
                    bass * env(b, 0.012, 4),
                    0.462 if j != 3.5 else 0.251,
                    0,
                    bed,
                )
            for k, idx in enumerate([0, 2, 1, 2, 0, 2, 1, 0]):
                a = now + k * step / 2
                if now < 19 and k % 2:
                    continue
                note = notes[idx] + (12 if k % 4 == 0 else 0)
                ph = tau * freq(note) * b
                pulse = (
                    np.sin(ph) + 0.44 * np.sin(1.999 * ph) + 0.237 * np.sin(3.003 * ph)
                )
                for r in range(3):
                    add(
                        a + r * step * 0.75,
                        pulse * env(b, 0.006, 6.6),
                        0.124 * 0.28**r,
                        0.54 * (-1) ** (k + r),
                        bed,
                    )
            if bright and now < 42.3:
                for k, idx in [(0, 2), (1.5, 1), (2, 2)]:
                    a = now + k * step
                    for pan in [-0.59, 0.59]:
                        ph = (
                            tau
                            * freq(notes[idx])
                            * (b * (1 + 0.004 * pan) - 0.00117 * (1 - np.exp(-58 * b)))
                        )
                        add(
                            a,
                            sum(0.61**h * np.sin((h + 1) * ph) for h in range(6))
                            * env(b, 0.043, 3.39),
                            0.104,
                            pan,
                            bed,
                        )
            if 12 < now < 19:
                continue
            for k in (0, 2, 3.5):
                add(
                    now + k * step,
                    np.sin(tau * (54 * b + 2.52 * (1 - np.exp(-58 * b))))
                    * env(b, 0.003, 11),
                    0.666 if k != 3.5 else 0.364,
                    0,
                    bed,
                )
            for k in range(8):
                add(
                    now + step * k / 2,
                    noise(b, 7490, 14110) * env(b, 0.0015, 51),
                    0.031 if k % 2 else 0.028,
                    0.39 * (-1) ** k,
                    bed,
                )
            for k in [1, 3]:
                for j in range(3):
                    clap = noise(b, 737, 5160) + 0.38 * noise(b, 324, 1130)
                    add(
                        now + step * k + 0.015 * j,
                        clap * env(b, 0.001, 26),
                        0.103,
                        (j - 1) * 0.52,
                        bed,
                    )
    bed *= 0.046 / bed.std()
    bed *= np.interp(
        t,
        [
            0,
            2.1,
            2.32,
            3.66,
            4,
            10.48,
            13.55,
            16.3,
            16.65,
            19.04,
            19.67,
            22.58,
            26.67,
            27.23,
            28.27,
            29.03,
            29.99,
            30.23,
            31.76,
            32.14,
            35.86,
            36.22,
            38.39,
            38.61,
            39.36,
            39.6,
            40.44,
            40.88,
            46.13,
            46.4,
            47.02,
            47.39,
        ],
        [
            1,
            0.97,
            0.45,
            0.43,
            1,
            1,
            0.86,
            0.54,
            0,
            0,
            0.91,
            0.86,
            1.19,
            0.96,
            0.54,
            0.04,
            0,
            1.43,
            1.35,
            0.93,
            0.97,
            1.02,
            1.13,
            0.14,
            0,
            1.18,
            1.3,
            0.81,
            0.81,
            1.22,
            1.19,
            0,
        ],
    )[:, None]
    # Two answering terraces. Shape the rise on the final 3-1 around the pause.
    for side in (-1, 1):
        for start, dur, knots, levels in [
            (
                0,
                6,
                [0, 0.27, 1.25, 2.26, 4.23, 5.98],
                [0, 0.128, 0.092, 0.032, 0.048, 0],
            ),
            (
                12.82,
                8,
                [0, 1.06, 3.4, 4.42, 5.34, 6.13, 7.99],
                [0, 0.045, 0.02, 0.025, 0.115, 0.06, 0],
            ),
            (24.66, 4, [0, 1.2, 1.9, 2.27, 3.92], [0, 0.048, 0.161, 0.147, 0]),
            (
                29.9,
                12,
                [0, 0.25, 0.61, 1.45, 2.14, 3.5, 4.95, 6, 8, 9.5, 10.34, 11.98],
                [
                    0,
                    0.22,
                    0.306,
                    0.256,
                    0.139,
                    0.117,
                    0.161,
                    0.172,
                    0.074,
                    0.144,
                    0.146,
                    0,
                ],
            ),
        ]:
            s = t[: round(SR * dur)]
            y = (
                0.49 * noise(s, 218, 990)
                + 0.24 * noise(s, 940, 3430)
                + 0.109 * noise(s, 3800, 8150)
            )
            for j in range(29):
                ph = (
                    tau
                    * rng.uniform(136, 426)
                    * (s + 0.0027 * np.sin(s * rng.uniform(2, 9)))
                )
                y += 0.091 * (np.sin(ph) + 0.42 * np.sin(2 * ph))
            add(start, y * np.interp(s, knots, levels), 1, side)
    for a, section, *_ in cfg["shots"][1:]:
        whoosh(
            a, 0.183 if section in ["day", "rewind", "again", "win", "end"] else 0.089
        )
    for at in [
        0,
        1.41,
        2.49,
        4.02,
        6.07,
        8.85,
        12.58,
        13.63,
        15.0,
        cue["lead"],
        19.39,
        21.64,
        24.49,
        cue["comeback"],
        27.7,
        cue["win"],
        32.16,
        cue["title"],
        36.33,
        37.43,
        cue["zero"],
        42.44,
    ]:
        hit(at, 0.543 if at in (0, cue["win"], cue["zero"]) else 0.365)
    for j in range(7):
        a = 13.91 + j * 0.452
        tick(a, 0.42 * (-1) ** j, 0.21)
        hit(a, 0.229, True)
        hit(a + 0.106, 0.116, True)
    for a in [
        4.23,
        4.4,
        4.59,
        4.78,
        4.92,
        5.09,
        7.85,
        8.02,
        8.19,
        12.2,
        12.32,
        12.45,
        12.58,
        14,
        14.31,
        18,
        22.65,
        22.9,
        23.12,
        23.37,
        24.42,
        26.29,
        26.39,
        26.52,
        29.16,
        30.07,
        30.14,
        30.21,
        32.62,
        33.13,
        34.49,
        34.72,
    ]:
        add(a, sfx_click(), 0.28)
    for i in range(26):
        tick(36.32 + 0.077 * i, 0.45 * (i % 13 - 6) / 6, 0.088)
    for a in [17.02, 29.86, 31.13, 35.98]:
        s = t[: int(0.425 * SR)]
        wh = np.sin(tau * 2274 * s + 1.6 * np.sin(tau * 21 * s)) + 0.53 * np.sin(
            tau * 2358 * s
        )
        add(a, wh * env(s, 0.025, 9.4), 0.058, 0.48)
    for a in [3.95, 22.49, 29.99, 39.41]:
        s = t[: int(SR * 1.12)]
        v = 0.34 * noise(s, 650, 5100) + 0.31 * noise(s, 111, 881)
        add(a - 1.09, v * (s / s[-1]) ** 4 * np.minimum(1, (s[-1] - s) / 0.06), 0.149)
    for at in [30.11, 34.7, 39.48]:
        s = t[:SR]
        for j, m in enumerate([53, 57, 60, 65, 69, 72, 77]):
            add(
                at + 0.099 * j,
                np.sin(tau * freq(m) * s) * env(s, 0.0045, 3.88),
                0.098,
                0.39 * (-1) ** j,
            )
    s = t[:SR]
    for at in [cue["comment"], cue["follow"] - 0.3]:
        add(at, np.sin(tau * (426 * s + 1173 * s * s)) * env(s, 0.011, 24), 0.22)
    whoosh(cue["follow"] - 0.3, 0.108)
    add(cue["follow"] + 0.75, sfx_click(), 0.38)
    add(cue["follow"] + 0.81, sfx_notify(), 0.252)
    fx *= 0.024 / fx.std()
    result = bed + fx
    v = voice(cfg)
    result[: len(v)] += v[:, None]
    a = np.abs(result)
    result = np.sign(result) * (
        np.minimum(a, 0.49) + 0.39 * np.tanh(np.maximum(a - 0.49, 0) / 0.39)
    )
    write(str(target), SR, result.astype("f"))


if __name__ == "__main__":
    root = Path(HERE)
    mix(
        json.loads((root / "configs/apollon_2006.json").read_text()),
        root / ".cache/ap06.wav",
    )
