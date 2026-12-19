"""Christmas score. An original waltz, December rain and the sound of turning pages."""

import json
import subprocess as sp
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.io.wavfile import write
from scipy.signal import butter, fftconvolve, sosfilt

from make_video import HERE, SR

BASE = Path(HERE)
TAU = 2 * np.pi


def decoded(path, channels=1, filt="anull"):
    data = sp.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-af",
            filt,
            "-ar",
            str(SR),
            "-ac",
            str(channels),
            "-f",
            "f32le",
            "-",
        ]
    )
    return np.frombuffer(data, "f").reshape(-1, channels)


@lru_cache(17)
def sample(note):
    # Alexander Holm's Salamander, sampled in minor thirds.
    name = ("C", "Ds", "Fs", "A")[(note % 12) // 3] + str(note // 12 - 1)
    v = decoded(BASE / ".cache/xmas/piano" / (name + ".mp3"), 2)
    return v / max(0.0001, v[:SR].std())


@lru_cache(40)
def keys(midi):
    ref = 3 * round(midi / 3)
    v = sample(ref)
    x = np.arange(int(4.5 * SR)) * 2 ** ((midi - ref) / 12)
    return np.column_stack(
        [np.interp(x, np.arange(len(y)), y, right=0) for y in v.T]
    ).astype("f")


def mix(cfg, target):
    opening = cfg["opening"]
    n = round(SR * (cfg["duration"] - opening["seconds"]))
    t = np.arange(n) / SR
    bed = np.zeros((n, 2), "f")
    fx = np.zeros_like(bed)
    rng = np.random.default_rng(1225)

    def put(at, m, g, pan=0, layer=bed):
        i = round(at * SR)
        count = min(len(m), n - i)
        if count <= 0:
            return
        if m.ndim == 1:
            m = m[:, None]
        layer[i : i + count] += m[:count] * np.sqrt([1 - pan, 1 + pan]) * g

    def env(s, a, d, end=0.09):
        return np.minimum(1, s / a) * np.exp(-d * s) * np.minimum(1, (s[-1] - s) / end)

    def noise(s, lo, hi):
        w = sosfilt(
            butter(3, [lo, hi], fs=SR, btype="bandpass", output="sos"),
            rng.normal(size=s.size),
        )
        return w / w.std()

    def piano(at, midi, v, length=2.8):
        s = t[: round(length * SR)]
        m = (
            keys(midi)[: len(s)]
            * np.minimum(1, (s[-1] - s) / min(1.0, length * 0.53))[:, None]
        )
        put(at, m, v, np.clip((midi - 62) / 65, -0.4, 0.4))

    def bells(at, midi, g, pan):
        s = t[: SR * 3]
        f = 440 * 2 ** ((midi - 69) / 12)
        a = np.zeros_like(s)
        for k, r in enumerate([1, 2.01, 2.997, 4.21, 6.12]):
            a += np.sin(TAU * f * r * s) * env(s, 0.004, 1.66 + k * 0.73) * (0.45**k)
        put(at, a, g, pan)

    # Melody in D. Tempo and dynamics change for each part of the story.
    bars = [
        (0, 38, [57, 62, 66], [74, 73, 69]),
        (2.42, 33, [57, 61, 64], [76, 69, 73]),
        (4.96, 35, [54, 59, 62], [74, 71, 69]),
        (7.43, 31, [55, 59, 62], [67, 66, 64]),
        (10.02, 38, [57, 62, 66], [69, 74, 78]),
        (12.54, 33, [57, 61, 64], [76, 73, 69]),
        (15.12, 31, [55, 59, 62], [71, 74, 79]),
        (17.37, 33, [57, 62, 64], [81, 76, 73]),
        (19.15, 38, [57, 62, 66], [78, 76, 74]),
        (21.22, 42, [54, 57, 61], [73, 69, 66]),
        (23.30, 35, [54, 59, 62], [71, None, 69]),
        (26.95, 31, [55, 59, 62], [67, 66, None]),
        (30.92, 38, [57, 62, 66], [74, 73, 69]),
        (34.15, 31, [55, 59, 62], [71, 74, 79]),
        (36.77, 33, [57, 62, 64], [76, 74, 73]),
        (39.35, 38, [57, 62, 66], [74, None, None]),
        (45.55, 31, [55, 59, 62], [79, 78, 74]),
        (47.91, 33, [57, 61, 64], [76, 73, 69]),
        (50.43, 38, [57, 62, 66], [74, 76, 78]),
        (52.79, 38, [57, 62, 66], [74, None, None]),
    ]
    for k, (at, root, ch, mel) in enumerate(bars):
        step = (bars[k + 1][0] - at) / 3 if k + 1 < len(bars) else 0.79
        quiet = 10 <= k <= 11 or k == 15
        vol = 0.63 if quiet else (1.19 if 6 <= k <= 9 or k >= 16 else 1)
        piano(at, root, 0.44 * vol, 3.8)
        for j, index in enumerate([0, 2, 1, 2, 0, 1]):
            if (quiet or k == 19) and j > 1:
                continue
            piano(
                at + 0.029 + step * j / 2 + rng.uniform(-0.019, 0.019),
                ch[index],
                (0.14 if j % 2 else 0.21) * vol,
                1.91,
            )
        for j, p in enumerate(mel):
            if p is None:
                continue
            tm = at + j * step + (0 if j == 0 else rng.uniform(-0.04, 0.04)) + 0.045
            piano(tm, p, vol * (0.46 if j == 0 else 0.30), 2.6 if not j else 1.98)
            if j == 0 and not quiet:
                bells(tm, p + 12, 0.21 * vol, 0.37 * (-1) ** k)
        dur = 3 * step + 0.82
        s = t[: round(dur * SR)]
        pad = np.zeros((len(s), 2))
        for col in (0, 1):
            for m in ch:
                f = 440 * 2 ** ((m - 69) / 12)
                ph = TAU * f * s * (1 + 0.0015 * (2 * col - 1)) + 0.17 * np.sin(
                    TAU * 4.05 * s + rng.uniform(0, 5)
                )
                pad[:, col] += np.sin(ph) + 0.25 * np.sin(2 * ph) + 0.1 * np.sin(3 * ph)
            pad[:, col] *= env(s, 0.86, 0.066, 0.99)
        put(at, pad, 0.097 * vol)
    for at in [0.12, 6.81, 10.48, 30.97, 34.34, 47.78, 50.51]:
        for i, note in enumerate([78, 81, 86, 90]):
            bells(at + 0.103 * i, note, 0.125 - 0.015 * i, i * 0.36 - 0.63)
    # Early reflections followed by a decaying, low-pass concert hall tail.
    for i in [0, 1]:
        s = t[: round(SR * 1.74)]
        impulse = noise(s, 90, 6400) * env(s, 0.029, 3.76)
        impulse[:850] = 0
        impulse *= 0.18 / np.linalg.norm(impulse)
        for offset in [0.026, 0.041, 0.067, 0.117]:
            impulse[round(SR * (offset + 0.004 * i))] += 0.071
        bed[:, i] += fftconvolve(bed[:, i], impulse, "full")[:n]
    bed *= np.interp(
        t,
        [
            0,
            1.3,
            4.58,
            5.1,
            10.2,
            14.4,
            16,
            18.86,
            22.69,
            23.28,
            27,
            29.8,
            30.85,
            31.42,
            33.99,
            38.2,
            39.58,
            40.5,
            41.99,
            45.45,
            45.88,
            47.66,
            47.98,
            50.13,
            50.66,
            52.92,
            54.64,
        ],
        [
            0.76,
            0.6,
            0.7,
            0.62,
            0.77,
            0.71,
            0.64,
            1.17,
            1.07,
            0.59,
            0.63,
            0.54,
            0.27,
            0.68,
            0.78,
            0.62,
            0.63,
            0.49,
            0,
            0,
            1.12,
            1.01,
            0.57,
            0.58,
            0.96,
            0.8,
            0,
        ],
    )[:, None]
    # World of the film: paper rub, projector, rain, stadium vowels, tiny bells.
    for at in [
        2.28,
        3.2,
        6.65,
        10.12,
        12.32,
        15.08,
        18.58,
        19.68,
        20.72,
        21.73,
        30.74,
        34.21,
        34.65,
        38.02,
        40.56,
        47.59,
        50.36,
    ]:
        s = t[: round(0.58 * SR)]
        for pan in [-1, 1]:
            paper = noise(s, 1200, 6300) * 0.43 + noise(s, 245, 1140) * 0.71
            shape = np.exp(-(((s - 0.222) * 11) ** 2)) + 0.32 * np.exp(
                -(((s - 0.39) * 16) ** 2)
            )
            put(
                at,
                paper * shape * (0.76 + pan * (s - 0.22)),
                0.093 if at < 18 else 0.13,
                pan,
                fx,
            )
    s = t[: int(0.23 * SR)]
    for at in [18.83, 19.89, 20.94, 21.99, 34.68, 35.04]:
        for j in [0, 1]:
            put(
                at + j * 0.055,
                (noise(s, 290, 2450) + 0.7 * np.sin(TAU * 321 * s)) * env(s, 0.002, 56),
                0.27 - 0.13 * j,
                0.34 * (-1) ** j,
                fx,
            )
    for pan in [-1, 1]:
        s = t[: SR * 9]
        v = (
            0.71 * noise(s, 235, 870)
            + 0.28 * noise(s, 1000, 4100)
            + 0.14 * noise(s, 4700, 9000)
        )
        for j in range(19):
            v += 0.119 * np.sin(
                TAU
                * rng.uniform(138, 400)
                * (s + 0.002 * np.sin(s * rng.uniform(6, 13)))
            )
        put(
            13.13,
            v
            * np.interp(
                s,
                [0, 1.28, 2.26, 4.3, 6.12, 8.0, 8.99],
                [0, 0.09, 0.19, 0.12, 0.19, 0.16, 0],
            ),
            1,
            pan,
            fx,
        )
        put(
            45.53,
            v
            * np.interp(
                s, [0, 0.64, 2.4, 3.14, 5.13, 8.8], [0, 0.16, 0.13, 0.06, 0.052, 0]
            ),
            1,
            pan,
            fx,
        )
        s = t[: SR * 8]
        rain = 0.36 * noise(s, 90, 780) + 0.64 * noise(s, 1800, 6800)
        rain *= np.interp(s, [0, 0.86, 3.5, 5, 7.99], [0, 0.054, 0.047, 0.03, 0])
        put(22.94, rain, 1, pan, fx)
        for _ in range(78):
            s = t[:6000]
            put(
                rng.uniform(23.48, 27),
                np.sin(TAU * (rng.uniform(1700, 3100) * s - 2113 * s * s))
                * env(s, 0.001, 62),
                0.041,
                pan,
                fx,
            )
    # Insert room for the album and the moment of silence, preserving the original delivery.
    raw = decoded(
        BASE / cfg["take"],
        1,
        "highpass=f=72,acompressor=threshold=0.075:ratio=2.3:attack=6:release=92:makeup=2.10",
    )[:, 0]
    v = np.zeros(n)
    shift = 0
    for j, (at, gap) in enumerate(cfg["silences"]):
        start = round(at * SR)
        stop = (
            round(SR * cfg["silences"][j + 1][0])
            if j + 1 < len(cfg["silences"])
            else len(raw)
        )
        shift += round(SR * gap)
        piece = raw[start:stop].copy()
        piece[:80] *= np.linspace(0, 1, 80)
        piece[-140:] *= np.linspace(1, 0, 140)
        v[start + shift : stop + shift] = piece
    v *= 0.205 / raw.std()
    bed *= 0.041 / bed.std()
    music = bed + fx * 0.22
    # Reuse the clean line from the same take, leaving the original payoff intact.
    lead = np.zeros((round(opening["seconds"] * SR), 2))
    start, stop = (round(sec * SR) for sec in opening["source"])
    phrase = raw[start:stop] * (0.205 / raw.std())
    phrase[:120] *= np.linspace(0, 1, 120)
    phrase[-720:] *= np.linspace(1, 0, 720)
    lead[: len(phrase)] = phrase[:, None]
    out = np.concatenate((lead, music + v[:, None]))
    # Round off just the highest peaks before the final broadcast limiter.
    x = out.astype("f")
    x = np.sign(x) * (
        np.minimum(np.abs(x), 0.46)
        + 0.41 * np.tanh(np.maximum(np.abs(x) - 0.46, 0) / 0.41)
    )
    write(str(target), SR, x)


if __name__ == "__main__":
    mix(
        json.loads((BASE / "configs/christmas.json").read_text()),
        BASE / ".cache/christmas-test.wav",
    )
