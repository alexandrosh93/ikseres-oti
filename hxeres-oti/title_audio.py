"""Score, clock, calendar and match foley for the 2014 title decider."""

import subprocess
from pathlib import Path

import numpy as np
from scipy.io.wavfile import write
from scipy.signal import butter, sosfilt

from make_hybrid import sfx_click, sfx_notify
from make_video import HERE, SR


def mix(cfg, target):
    rng = np.random.default_rng(2014)
    np.random.seed(2014)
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

    # The first cue stops with play, the second is faster, driven by muted strings.
    for offset, bpm, stop, seq in [
        (
            0.01,
            110,
            18.3,
            [(38, 53, 57, 64), (34, 53, 58, 62), (41, 53, 57, 60), (36, 52, 55, 62)],
        ),
        (
            23.09,
            120,
            59.5,
            [
                (38, 50, 53, 60),
                (34, 50, 53, 58),
                (36, 52, 55, 60),
                (33, 49, 52, 57),
                (38, 50, 57, 65),
                (36, 52, 55, 62),
                (34, 53, 58, 62),
                (36, 55, 60, 64),
                (41, 53, 57, 65),
                (36, 55, 60, 64),
            ],
        ),
    ]:
        step = 60 / bpm
        for i, at in enumerate(np.arange(offset, stop, 4 * step)):
            root, *notes = seq[i % len(seq)]
            s = t[: round(SR * (step * 4 + 0.55))]
            hush = 18 < at < 29 or 41 < at < 50 or at > 54
            for pan in [-0.88, 0.88]:
                pad = np.zeros_like(s)
                for m in notes:
                    a = tau * freq(m) * (1 + pan * 0.0024) * s + 0.25 * np.sin(
                        tau * 4.48 * s
                    )
                    pad += (
                        np.sin(a)
                        + 0.21 * np.sin(2 * a)
                        + 0.11 * np.sin(3 * a)
                        + 0.032 * np.sin(5 * a)
                    )
                add(
                    at,
                    pad * env(s, 0.46, 0.15) * np.minimum(1, (s[-1] - s) / 0.56),
                    0.029 if hush else 0.046,
                    pan,
                    bed,
                )
            for k, idx in enumerate([0, 2, 1, 2, 0, 1, 2, 1]):
                if (hush or at < 6) and k % 2:
                    continue
                phase = tau * freq(notes[idx] + (12 if k % 4 == 0 else 0)) * s
                pluck = (
                    np.sin(phase)
                    + 0.35 * np.sin(phase * 2.002)
                    + 0.22 * np.sin(phase * 3.003)
                ) * env(s, 0.0045, 5)
                for r in range(3):
                    add(
                        at + step * (k / 2 + r * 0.75),
                        pluck,
                        0.12 * (0.29**r),
                        0.59 * (-1) ** (k + r),
                        bed,
                    )
            for k in (0, 1.5, 2, 3.5):
                add(
                    at + k * step,
                    np.sin(tau * freq(root) * s) * env(s, 0.019, 3.7),
                    0.20,
                    0,
                    bed,
                )
            if hush:
                continue
            u = t[: SR // 2]
            for k in [0, 2, 3.5]:
                add(
                    at + step * k,
                    np.sin(tau * (54 * u + 2.2 * (1 - np.exp(-55 * u))))
                    * env(u, 0.003, 11),
                    0.28,
                    0,
                    bed,
                )
            for k in range(8):
                add(
                    at + step * k / 2,
                    noise(u, 6800, 13200) * env(u, 0.002, 53),
                    0.022 if k % 2 else 0.013,
                    0.45 * (-1) ** i,
                    bed,
                )
            for k in (1, 3):
                for j in range(3):
                    add(
                        at + step * k + j * 0.014,
                        noise(u, 700, 4600) * env(u, 0.0005, 26),
                        0.046,
                        (j - 1) * 0.52,
                        bed,
                    )

    bed *= np.interp(
        t,
        [
            0,
            3.5,
            3.97,
            4.7,
            6,
            9,
            15.4,
            17.74,
            18.4,
            23.12,
            23.65,
            26.5,
            27.85,
            29.42,
            30,
            31,
            34.9,
            35.27,
            36.16,
            38.85,
            39.27,
            42.18,
            42.56,
            44.1,
            44.45,
            46,
            49,
            51,
            52.4,
            54.45,
            55,
            58.4,
            59.45,
        ],
        [
            0.73,
            0.54,
            0.08,
            0.92,
            0.75,
            0.73,
            0.81,
            0.41,
            0,
            0,
            0.73,
            0.58,
            0.02,
            0,
            0.52,
            0.56,
            0.14,
            0.95,
            0.6,
            0.51,
            0.96,
            0.93,
            0.12,
            0.02,
            0.73,
            0.49,
            0.61,
            0.41,
            0.91,
            0.85,
            0.39,
            0.39,
            0,
        ],
    )[:, None]
    # Stadium atmosphere drops out at the stoppage. There was no crowd in Larnaca.
    s = t[: round(18.8 * SR)]
    for p in [-1, 1]:
        stadium = (
            0.65 * noise(s, 220, 840)
            + 0.33 * noise(s, 1150, 3600)
            + 0.16 * noise(s, 5100, 8700)
        )
        for k in range(14):
            stadium += 0.12 * np.sin(
                tau
                * rng.uniform(148, 334)
                * (s + 0.002 * np.sin(s * rng.uniform(4, 13)))
            )
        add(
            0,
            stadium
            * np.interp(
                s,
                [0, 1, 4, 5.2, 6.6, 9, 10, 14, 16, 17.9, 18.35],
                [0.08, 0.04, 0.012, 0.038, 0.03, 0.069, 0.083, 0.061, 0.084, 0.063, 0],
            ),
            0.84,
            p,
        )
    for i, shot in enumerate(cfg["shots"]):
        a = shot[0]
        if i in (8, 9, 17):
            continue
        g = 0.63 if i in (0, 1, 3, 7, 10, 13, 14, 16, 22) else 0.34
        hit(max(0.03, a), g)
        if i:
            whoosh(a, g * 0.127)
    for a in [
        1.61,
        2.1,
        2.59,
        3.08,
        3.57,
        15.74,
        16.2,
        16.66,
        17.1,
        17.55,
        18.0,
        29.86,
        30.4,
        30.94,
        31.48,
        32.02,
        32.56,
        33.10,
        33.64,
        34.18,
        34.72,
        36.44,
        36.94,
        37.44,
    ]:
        tick(a, 0.38 * (-1) ** int(a * 2.04), 0.19)
    for a in [
        4.06,
        4.19,
        4.31,
        4.43,
        4.55,
        4.67,
        4.79,
        4.91,
        5,
        5.08,
        5.16,
        5.24,
        5.32,
        5.4,
        23.18,
        23.51,
        23.89,
        24.09,
        43.99,
        44.34,
    ]:
        add(a, sfx_click(), 0.28)
    for a in [5.4, 18.32, 21.69, 24.03, 44.35, 47.87, 51.58]:
        hit(a, 0.54)
    for a in [cue[k] for k in ("shot", "block", "rebound", "save")]:
        hit(a, 0.64, True)
        whoosh(a + 0.12, 0.064)
    for a in [34.94, 36.16, 36.94, 37.72, 38.50, 43.03, 43.71]:
        hit(a, 0.29, True)
        hit(a + 0.15, 0.15, True)
    s = t[:SR]
    for a in [21.54, 39.06, 39.42]:
        add(
            a,
            np.sin(tau * 2214 * s + 1.6 * np.sin(tau * 19 * s)) * env(s, 0.021, 7.3),
            0.06,
            0.37,
        )
    for a in [35.11, 38.28]:
        add(a, noise(s, 610, 2460) * env(s, 0.009, 10), 0.061, -0.28)
    for a in [39.34, 52.38]:
        for k, m in enumerate([53, 57, 60, 65, 69, 72]):
            add(
                a + k * 0.135,
                np.sin(tau * freq(m) * s) * env(s, 0.004, 3.6),
                0.089,
                (-1) ** k * 0.62,
            )
    for a in [cue["comment"], cue["follow"] - 0.3]:
        add(a, np.sin(tau * (450 * s + 1200 * s * s)) * env(s, 0.01, 24), 0.19)
    whoosh(cue["follow"] - 0.3, 0.06)
    add(cue["follow"] + 0.75, sfx_click(), 0.48)
    add(cue["follow"] + 0.81, sfx_notify(), 0.25)
    voice = subprocess.check_output(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-i",
            str(Path(HERE) / cfg["take"]),
            "-af",
            "highpass=f=73,acompressor=threshold=0.075:ratio=2.3:attack=6:release=92:makeup=2.1",
            "-ar",
            str(SR),
            "-ac",
            "1",
            "-f",
            "f32le",
            "-",
        ]
    )
    v = np.frombuffer(voice, np.float32)
    result = bed * 0.338 + fx * 0.248
    result[: len(v)] += v[:, None] / v.std() * 0.206
    write(str(target), SR, result.astype("f"))
