"""A Christmas football comedy in G major. Music and Foley at 48 kHz."""

import json

import numpy as np
from scipy.io.wavfile import write
from scipy.signal import butter, fftconvolve, sosfilt

from christmas_music import BASE, TAU, decoded, keys
from make_video import SR


def mix(cfg, target):
    n = round(SR * cfg["duration"])
    t = np.arange(n) / SR
    bed = np.zeros((n, 2), "f")
    fx = np.zeros_like(bed)
    rng = np.random.default_rng(2512)

    def put(at, m, g, pan=0, layer=bed):
        i = round(SR * at)
        count = min(len(m), n - i)
        if count <= 0:
            return
        if m.ndim == 1:
            m = m[:, None]
        layer[i : i + count] += m[:count] * np.sqrt([1 - pan, 1 + pan]) * g

    def span(d):
        return t[: round(SR * d)]

    def env(s, a, d, end=0.04):
        return np.minimum(1, s / a) * np.exp(-d * s) * np.minimum(1, (s[-1] - s) / end)

    def noise(s, lo, hi):
        w = sosfilt(
            butter(3, [lo, hi], fs=SR, btype="bandpass", output="sos"),
            rng.standard_normal(s.size),
        )
        return w / w.std()

    def freq(m):
        return 440 * 2 ** ((m - 69) / 12)

    def piano(at, m, v, d):
        s = span(d)
        put(
            at,
            keys(m)[: len(s)] * env(s, 0.004, 1.1, min(0.17, d * 0.51))[:, None],
            v,
            (m - 61) / 84,
        )

    def bass(at, m, v, d):
        s = span(d)
        a = TAU * freq(m) * (s + 0.00058 * (1 - np.exp(-s * 117)))
        put(
            at,
            (
                np.sin(a)
                + 0.38 * np.sin(2 * a)
                + 0.17 * np.sin(3 * a)
                + 0.1 * np.sin(4 * a)
            )
            * env(s, 0.003, 2.4, 0.085),
            v,
        )
        piano(at, m, 0.27 * v, d)

    def chime(at, m, v, pan, layer=bed):
        s = span(1.09)
        a = TAU * freq(m) * s
        y = sum(
            np.sin(a * r) * g * env(s, 0.002, dec)
            for r, g, dec in [
                (1, 1, 3.8),
                (2.003, 0.3, 5),
                (2.714, 0.21, 7),
                (4.07, 0.15, 9),
            ]
        )
        put(at, y, v, pan, layer)

    def jingle(at, pan, v):
        s = span(0.23)
        waves = (
            sum(
                np.sin(TAU * s * rng.uniform(2850, 9630) + rng.uniform(-1, 1))
                for _ in range(13)
            )
            * 0.3
        )
        put(at, (waves + 0.46 * noise(s, 6700, 13600)) * env(s, 0.003, 20), v, pan)

    def clap(at, v, layer=bed):
        s = span(0.234)
        for k in range(3):
            a = noise(s, 930 + 100 * k, 6100) + noise(s, 490, 1780)
            put(
                at + k * 0.012,
                a * env(s, 0.001, 31 if k < 2 else 16),
                v * 0.44,
                (k - 1) * 0.52,
                layer,
            )

    def kick(at, v):
        s = span(0.25)
        put(
            at,
            (
                np.sin(TAU * (60 * s + 2.55 * (1 - np.exp(-46 * s))))
                + 0.13 * noise(s, 1200, 6800) * np.exp(-160 * s)
            )
            * env(s, 0.001, 13),
            v,
        )

    def horns(at, m, v, length):
        s = span(length)
        for pan in [-0.46, 0.46]:
            a = (
                TAU
                * freq(m)
                * (
                    s * (1 + 0.006 * pan)
                    + 0.00031 * np.sin(31 * s)
                    - 0.0018 * (1 - np.exp(-55 * s))
                )
            )
            y = sum(np.sin(a * k + 0.26 * k) * (0.72 ** (k - 1)) for k in range(1, 8))
            put(at, y * env(s, 0.032, 2, 0.078), v, pan)

    # Walking bass, off-beat piano and an answering glockenspiel line.
    G = (43, 50, (59, 62, 67))
    C = (36, 43, (60, 64, 67))
    A = (45, 40, (60, 64, 69))
    D = (38, 45, (60, 62, 66, 69))
    E = (40, 47, (59, 64, 67))
    B = (47, 42, (59, 62, 66))
    seq = [
        (G, [83, 83, 86, 83]),
        (C, [84, 0, 81, 79]),
        (G, [83, 0, 79, 83]),
        (D, [81, 78, 0, 81]),
        (G, [86, 0, 83, 79]),
        (C, [84, 84, 0, 88]),
        (A, [88, 84, 81, 0]),
        (D, [81, 83, 84, 86]),
        (G, [83, 86, 79, 0]),
    ]
    dance = [
        (G, [83, 83, 86, 83]),
        (D, [81, 78, 81, 86]),
        (C, [88, 0, 84, 88]),
        (G, [86, 0, 83, 79]),
        (C, [84, 88, 84, 0]),
        (B, [83, 0, 86, 83]),
        (E, [83, 79, 83, 0]),
        (D, [81, 84, 86, 90]),
        (G, [91, 86, 83, 86]),
        (D, [90, 86, 84, 81]),
    ]

    def bar(start, step, ch, notes, second):
        root, fifth, triad = ch
        for j, m in enumerate(notes):
            a = start + step * j
            if j in (0, 2):
                bass(a, root if not j else fifth, 1.03, step * 0.94)
                kick(a, 1)
            else:
                clap(a, 0.39 if second else 0.32)
                if j == 3:
                    bass(a + 0.60 * step, root + 12, 0.64, 0.19)
            for k, tone in enumerate(triad):
                piano(
                    a + step * 0.58 + 0.009 * k,
                    tone,
                    0.115 if j % 2 == 0 else 0.19,
                    step * 0.5,
                )
            if second and (j in [0, 2]):
                for k, tone in enumerate(triad):
                    horns(a + 0.012 * k, tone, 0.081, 0.235)
            if m:
                chime(a + 0.015, m, 0.26 if j == 0 else 0.205, (-1) ** j * 0.32)
                piano(a + 0.01, m - 12, 0.141, 0.32)
            jingle(a + 0.012, 0.54, 0.088 if j % 2 else 0.064)
            jingle(a + step * 0.59, -0.54, 0.051)

    for i, (ch, notes) in enumerate(seq):
        bar(0.035 + i * 12 / 7, 3 / 7, ch, notes, False)
    # Break down to two woodblocks on the arithmetic gag.
    for j, m in enumerate([67, 71, 74, 78, 81]):
        piano(17.91 + 0.391 * j, m, 0.18, 0.27)
        bass(17.91 + 0.391 * j, m - 24, 0.63, 0.24)
    for i, (ch, notes) in enumerate(dance):
        bar(20.08 + i * 1.596, 0.399, ch, notes, True)
    for k, m in enumerate([43, 55, 59, 62, 67, 71]):
        piano(36.04 + 0.012 * k, m, 0.46, 1.12)
        horns(36.04 + 0.013 * k, m, 0.093, 0.65)
    kick(36.04, 1.35)
    chime(36.07, 91, 0.38, 0.1)
    for col in [0, 1]:
        s = span(0.78)
        ir = noise(s, 190, 6500) * env(s, 0.017, 7.6)
        ir[:760] = 0
        ir *= 0.174 / np.linalg.norm(ir)
        bed[:, col] += fftconvolve(bed[:, col], ir, "full")[:n]
    bed *= 0.043 / bed.std()
    bed *= np.interp(
        t,
        [
            0,
            1.8,
            2.24,
            2.5,
            14.97,
            15.23,
            15.52,
            17.78,
            17.93,
            19.65,
            19.81,
            20.05,
            22.07,
            22.5,
            23,
            29.3,
            31.42,
            32,
            33.66,
            34.02,
            36.64,
            37.18,
        ],
        [
            0.89,
            0.83,
            1.24,
            1,
            1,
            1.06,
            0,
            0,
            0.92,
            1,
            0,
            1,
            0.91,
            1.24,
            0.88,
            0.95,
            1.2,
            0.9,
            0.98,
            1.47,
            1.41,
            0,
        ],
    )[:, None]
    # Bright note clusters, a little paper rustle and quick cuts.
    for at in [2.26, 5.92, 11.02, 13.07, 20.98, 29.07, 30.77, 31.68, 35.49]:
        for i, m in enumerate([79, 83, 86, 91]):
            chime(at + i * 0.068, m, 0.182 if at < 35 else 0.28, 0.32 * i - 0.51, fx)
    for at in [
        2.37,
        5.68,
        7.8,
        9.1,
        11.17,
        13,
        14.06,
        17.86,
        21.32,
        22.5,
        25.25,
        29.21,
        31.75,
        33.87,
        34.38,
    ]:
        s = span(0.39)
        for pan in [-1, 1]:
            y = 0.33 * noise(s, 900, 3600) + 0.69 * noise(s, 100, 690)
            put(
                at - 0.201,
                y * np.exp(-(((s - 0.187 - pan * 0.021) * 15) ** 2)),
                0.135 if at != 22.5 else 0.28,
                pan,
                fx,
            )
    for a in [8.44, 9.22, 12.28]:
        s = span(0.33)
        put(
            a,
            noise(s, 1340, 8290) * env(s, 0.053, 7) * (0.54 + 0.42 * np.sin(s * 96)),
            0.135,
            0.24,
            fx,
        )
    for a, m in [
        (0, 380),
        (0.58, 490),
        (1.25, 560),
        (5.85, 500),
        (6.1, 620),
        (13.06, 530),
        (13.23, 650),
        (15.51, 510),
        (16.76, 290),
        (20.07, 380),
        (20.67, 490),
        (21.33, 560),
        (34.21, 510),
        (35.43, 740),
    ]:
        s = span(0.22)
        wave = np.sin(TAU * m * (s - 0.008 * (1 - np.exp(-96 * s)))) * env(s, 0.002, 22)
        put(a, wave, 0.44 if a in [15.51, 16.76, 35.43] else 0.24, 0, fx)
    s = span(0.25)
    put(
        15.21,
        (np.sin(TAU * (560 * s - 980 * s * s)) + 0.22 * noise(s, 850, 3380))
        * env(s, 0.038, 3, 0.12),
        0.21,
        0,
        fx,
    )
    # A crowd swells on the goal. Two sections answer the megaphone.
    for side in (-1, 1):
        s = span(7.5)
        roar = noise(s, 270, 1150) * 0.62 + noise(s, 1120, 4800) * 0.28
        for _ in range(38):
            ph = TAU * rng.uniform(152, 410) * (
                s + 0.0032 * np.sin(s * rng.uniform(2, 11))
            ) + rng.uniform(0, 6)
            roar += 0.121 * (np.sin(ph) + 0.37 * np.sin(2 * ph))
        put(
            22.15,
            roar
            * np.interp(
                s,
                [0, 0.36, 0.78, 1.04, 1.6, 2.93, 3.55, 4.46, 5.08, 6.51, 7.46],
                [0, 0.044, 0.081, 0.28, 0.184, 0.078, 0.115, 0.084, 0.144, 0.16, 0],
            ),
            1,
            side,
            fx,
        )
    for j in range(7):
        a = 26.46 + j * 0.399
        for k in range(3):
            clap(a + k * 0.033, 0.139, fx)
    fx *= 0.0174 / fx.std()
    voice = decoded(
        BASE / cfg["take"],
        1,
        "highpass=f=72,acompressor=threshold=0.075:ratio=2.3:attack=6:release=92:makeup=2.10",
    )[:, 0]
    x = bed + fx
    x[: len(voice)] += (voice * (0.205 / voice.std()))[:, None]
    a = np.abs(x)
    x = np.sign(x) * (
        np.minimum(a, 0.46) + 0.41 * np.tanh(np.maximum(a - 0.46, 0) / 0.41)
    )
    write(target, SR, x.astype("f"))


if __name__ == "__main__":
    mix(
        json.loads((BASE / "configs/christmas_derby.json").read_text()),
        BASE / ".cache/cheer.wav",
    )
