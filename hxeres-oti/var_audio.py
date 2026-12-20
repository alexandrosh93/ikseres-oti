"""A miniature Christmas sports broadcast. Procedural music, stands and match Foley."""

import json
from pathlib import Path
from subprocess import check_output

import numpy as np
from scipy.io.wavfile import write
from scipy.signal import butter, fftconvolve, sosfilt

from make_video import HERE, SR

ROOT = Path(HERE)
TAU = 2 * np.pi


def voice(cfg):
    raw = check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(ROOT / cfg["take"]),
            "-ar",
            str(SR),
            "-ac",
            "1",
            "-af",
            "highpass=f=75,acompressor=threshold=0.075:ratio=2.3:attack=6:release=92:makeup=2.1",
            "-f",
            "f32le",
            "-",
        ]
    )
    v = np.frombuffer(raw, "f")
    source = v * (0.203 / v.std())
    for cut, duration in reversed(cfg["pauses"]):
        i = round(SR * cut)
        ramp = np.linspace(0, 1, 240)
        source[i - 240 : i] *= ramp[::-1]
        source[i : i + 240] *= ramp
        source = np.concatenate(
            [source[:i], np.zeros(round(SR * duration), "f"), source[i:]]
        )
    return source


def mix(cfg, target):
    n = round(SR * cfg["duration"])
    t = np.arange(n) / SR
    music = np.zeros((n, 2), "f")
    fx = np.zeros_like(music)
    rng = np.random.default_rng(12896)

    def span(d):
        return t[: round(SR * d)]

    def emit(at, v, g, pan=0, layer=music):
        i = round(at * SR)
        num = min(len(v), n - i)
        if num <= 0:
            return
        layer[i : i + num] += v[:num, None] * np.sqrt([1 - pan, 1 + pan]) * g

    def env(s, a, d, end=0.04):
        return np.minimum(s / a, 1) * np.exp(-d * s) * np.minimum(1, (s[-1] - s) / end)

    def noise(s, lo, hi):
        w = sosfilt(
            butter(3, [lo, hi], fs=SR, btype="bandpass", output="sos"),
            rng.standard_normal(s.size),
        )
        return w / w.std()

    def f(m):
        return 440 * 2 ** ((m - 69) / 12)

    def bass(a, m, d=0.307, g=0.86):
        s = span(d)
        ph = TAU * f(m) * (s + 0.00039 * (1 - np.exp(-144 * s)))
        y = (
            np.sin(ph)
            + 0.48 * np.sin(2 * ph)
            + 0.23 * np.sin(3 * ph)
            + 0.095 * np.sin(4 * ph)
        )
        emit(a, y * env(s, 0.012, 1.9, 0.079), g)

    def kick(a, g=1.36):
        s = span(0.28)
        x = np.sin(TAU * (54 * s + 3.4 * (1 - np.exp(-38 * s))))
        emit(
            a,
            env(s, 0.001, 11) * (x + 0.22 * noise(s, 2600, 8200) * np.exp(-123 * s)),
            g,
        )

    def snare(a, g):
        s = span(0.245)
        for side in (-1, 1):
            m = (
                noise(s, 1300, 6200)
                + 0.68 * noise(s, 510, 1180)
                + np.sin(TAU * (174 * s + 0.53 * (1 - np.exp(-59 * s))))
            )
            emit(a + 0.004 * side, m * env(s, 0.001, 22), g * 0.49, 0.56 * side)

    def bells(a, m, g, pan=0, layer=music):
        s = span(1.11)
        w = TAU * f(m) * s
        y = sum(
            np.sin(k * w) * env(s, 0.002, dec) * amp
            for k, amp, dec in [
                (1, 0.81, 4.4),
                (2.01, 0.31, 5.6),
                (3.07, 0.2, 9),
                (5.15, 0.132, 12),
            ]
        )
        emit(a, y, g, pan, layer)

    def brass(a, m, d, g):
        s = span(d)
        for pan in (-0.6, 0.6):
            w = (
                TAU
                * f(m)
                * (
                    s * (1 + pan * 0.0058)
                    - 0.00064 * (1 - np.exp(-47 * s))
                    + 0.000305 * np.sin(30 * s)
                )
            )
            y = sum(np.sin(k * w + 0.17 * k) * 0.675 ** (k - 1) for k in range(1, 9))
            emit(a, y * env(s, 0.023, 1.73, 0.062), g, pan)

    def rhythm(a, step, light=False):
        for j in range(8):
            b = a + j * step / 2
            s = span(0.151)
            h = noise(s, 6620, 14400) + 0.24 * sum(
                np.sin(TAU * rng.uniform(4900, 8900) * s) for _ in range(9)
            )
            emit(b, env(s, 0.002, 27) * h, 0.083 if j % 2 else 0.126, 0.36 * (-1) ** j)
            if j in (0, 4, 7) or (not light and j == 3):
                kick(b, 0.92 if j % 2 else 1.34)
            elif j in (2, 6):
                snare(b, 0.53 if light else 0.68)

    # Broadcast fanfare, short brass answers, pulsing synth bass.
    step = 0.39
    for bar, root in enumerate([38, 34, 36, 33, 38]):
        a = 0.03 + 4 * bar * step
        rhythm(a, step)
        for j in [0, 1.5, 2, 3.5]:
            bass(
                a + step * j,
                root + (12 if j == 1.5 else 0),
                0.29 if j in [0, 2] else 0.15,
            )
        for j in [0, 1, 2.5, 3]:
            b = a + j * step
            for k in [12, 19, 24]:
                brass(
                    b, k + root, 0.254 if j == 0 else 0.19, 0.135 if j != 1 else 0.083
                )
        for j, k in enumerate([0, 7, 12, 19]):
            bells(a + 0.198 * j, root + 36 + k, 0.224, (-1) ** j * 0.45)
    # The review monitor has its own clock instead of the stadium drums.
    for j in range(15):
        a = 8.21 + j * 0.351
        s = span(0.205)
        bass(a, [38, 38, 38, 41, 38, 38, 38, 36][j % 8], 0.192, 0.74)
        emit(
            a,
            (np.sin(TAU * 1396 * s) + 0.5 * noise(s, 1820, 3600)) * env(s, 0.001, 58),
            0.219,
            0.4 * (-1) ** j,
        )
        if j > 9:
            snare(a + 0.174, 0.21 + (j - 10) * 0.071)
    for j in range(3):
        a = 13.72 + j * 0.357
        kick(a)
        brass(a, [57, 56, 55][j], 0.301, 0.21)
        bass(a, [33, 32, 31][j])
    for j in range(4):
        a = 14.85 + j * 0.389
        bells(a, 81 - 3 * j, 0.217, 0.3 * (-1) ** j)
        emit(a, np.sin(TAU * span(0.2) * 245) * env(span(0.2), 0.001, 32), 0.58)
    # A two-note trombone on the tip of the antler.
    for j, note in enumerate([53, 48]):
        s = span(0.385 if not j else 0.547)
        w = TAU * f(note) * (s - 0.043 * s * s + 0.00066 * np.sin(s * 29))
        emit(
            17.16 + j * 0.303,
            (np.sin(w) + 0.61 * np.sin(2 * w) + 0.4 * np.sin(3 * w))
            * env(s, 0.034, 1.07, 0.106),
            0.469,
        )
    for j in range(2):
        a = 18.14 + j * 1.488
        rhythm(a, 0.372, True)
        for k, m in enumerate([38, 45, 38, 41]):
            bass(a + 0.372 * k, m, 0.225, 0.7)
    # A brass-band quote of the public-domain Jingle Bells refrain.
    for j, root in enumerate([38, 38, 43, 33]):
        a = 21.115 + j * 1.466
        rhythm(a, 0.3665, True)
        for k in range(4):
            bass(a + 0.3665 * k, root + (7 if k % 2 else 0))
            brass(a + 0.3665 * k + 0.185, root + 24, 0.158, 0.099)
    for j, m in enumerate(
        [
            78,
            78,
            78,
            0,
            78,
            78,
            78,
            0,
            78,
            81,
            74,
            76,
            78,
            0,
            0,
            0,
            79,
            79,
            79,
            79,
            79,
            78,
            78,
            78,
            81,
            81,
            79,
            76,
            74,
            0,
            0,
            0,
        ]
    ):
        if not m:
            continue
        a = 21.115 + j * 0.18325
        bells(a, m + 12, 0.272, 0.37 * (-1) ** j)
        brass(a, m - 12, 0.52 if j in (12, 28) else 0.164, 0.131)
    for m in [50, 57, 62, 66, 69, 74]:
        brass(26.98, m, 0.456, 0.15)
    kick(26.98, 1.72)
    for k in range(2):
        s = span(0.82)
        imp = noise(s, 92, 7000) * env(s, 0.021, 7.23)
        imp[:901] = 0
        imp *= 0.14 / np.linalg.norm(imp)
        music[:, k] += fftconvolve(music[:, k], imp, "full")[:n]
    music *= 0.043 / music.std()
    music *= np.interp(
        t,
        [
            0,
            1,
            6.12,
            6.4,
            7.1,
            7.95,
            8.29,
            11.44,
            12.78,
            13.43,
            13.72,
            14.68,
            15.92,
            16.23,
            17.1,
            17.23,
            17.98,
            18.16,
            20.78,
            21.03,
            21.38,
            25.9,
            26.26,
            27.28,
            27.49,
        ],
        [
            0.87,
            1,
            1,
            0.7,
            0.73,
            1.2,
            0.96,
            0.93,
            1.06,
            1.33,
            0.94,
            0.87,
            0.88,
            0,
            0,
            1.06,
            1.04,
            0.67,
            0.68,
            1.16,
            0.94,
            0.91,
            1.42,
            1.22,
            0,
        ],
    )[:, None]
    # The match: whistle, boot, header, hollow metallic clang, crowd and whistle.
    for pan in [-1, 1]:
        s = span(22.84)
        crowd = (
            0.42 * noise(s, 263, 873)
            + 0.22 * noise(s, 1100, 4400)
            + 0.085 * noise(s, 4630, 8600)
        )
        for _ in range(24):
            w = (
                TAU
                * rng.uniform(164, 403)
                * (s + 0.0036 * np.sin(s * rng.uniform(3, 10)))
            )
            crowd += 0.104 * (np.sin(w) + 0.5 * np.sin(2 * w))
        shape = np.interp(
            s,
            [
                0,
                0.02,
                1.68,
                2.25,
                3.38,
                4.8,
                6.27,
                6.9,
                7.15,
                7.63,
                8.21,
                8.36,
                11.5,
                13.52,
                13.85,
                14.51,
                15.34,
                16.2,
                17.92,
                18.12,
                19.01,
                20.77,
                21.35,
                22.53,
                22.82,
            ],
            [
                0,
                0.12,
                0.099,
                0.085,
                0.074,
                0.115,
                0.139,
                0.108,
                0.29,
                0.35,
                0.095,
                0.028,
                0.034,
                0.02,
                0.132,
                0.093,
                0.041,
                0.013,
                0.012,
                0.17,
                0.085,
                0.107,
                0.232,
                0.088,
                0,
            ],
        )
        emit(0, crowd * shape, 1, pan, fx)
    for at in [0.4, 13.39]:
        s = span(0.274)
        z = TAU * (2390 * s + 0.49 * np.sin(57 * s) - 0.36 * np.exp(-74 * s))
        emit(
            at,
            (np.sin(z) + 0.54 * np.sin(z * 1.042) + 0.17 * noise(s, 1850, 3500))
            * env(s, 0.022, 2, 0.073),
            0.12,
            0.15,
            fx,
        )
    for at in [
        2.26,
        3.39,
        4.74,
        5.97,
        8.17,
        11.12,
        12,
        13.7,
        14.8,
        16.48,
        18.12,
        21.06,
        22.57,
        24.53,
    ]:
        s = span(0.436)
        for p in [-1, 1]:
            y = 0.34 * noise(s, 1320, 4340) + 0.77 * noise(s, 95, 721)
            emit(
                at - 0.213,
                y * np.exp(-(((s - 0.206 - p * 0.022) * 14) ** 2)),
                0.19 if at in [3.39, 8.17, 18.12] else 0.123,
                p,
                fx,
            )
    for at in [
        0,
        1.6,
        3.62,
        5.05,
        7.04,
        13.74,
        16.53,
        18.18,
        20.09,
        21.08,
        23.08,
        24.6,
        25.59,
    ]:
        s = span(0.254)
        w = TAU * (78 * s + 3 * (1 - np.exp(-56 * s)))
        emit(
            at,
            (np.sin(w) + 0.44 * noise(s, 444, 2429) * np.exp(-25 * s))
            * env(s, 0.001, 14),
            0.48,
            0,
            fx,
        )
    s = span(0.823)
    clang = sum(
        np.sin(TAU * r * s) * env(s, 0.00065, 5 + j * 3)
        for j, r in enumerate([345, 733, 1126, 2146, 3670])
    )
    emit(6.396, clang, 0.183, -0.31, fx)
    for at, m in [
        (9.58, 81),
        (9.704, 86),
        (12.48, 72),
        (12.7, 76),
        (12.87, 81),
        (13.1, 86),
        (21.02, 81),
        (21.156, 86),
        (23.16, 79),
        (25.65, 86),
        (25.78, 90),
    ]:
        bells(at, m, 0.218, 0, fx)
    s = span(0.447)
    emit(
        13.71,
        (np.sin(TAU * 136 * s) + 0.54 * np.sin(TAU * 273 * s)) * env(s, 0.011, 4),
        0.266,
        0,
        fx,
    )
    fx *= 0.0238 / fx.std()
    x = music + fx
    vox = voice(cfg)
    x[: len(vox)] += vox[:, None]
    a = np.abs(x)
    x = np.sign(x) * (
        np.minimum(a, 0.46) + 0.41 * np.tanh(np.maximum(a - 0.46, 0) / 0.41)
    )
    write(target, SR, x.astype("f"))


if __name__ == "__main__":
    mix(
        json.loads((ROOT / "configs/christmas_var.json").read_text()),
        ROOT / ".cache/var.wav",
    )
