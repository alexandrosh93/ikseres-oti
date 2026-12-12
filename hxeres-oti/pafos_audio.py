"""Original 120 BPM cue and foley for the two legs. All times are seconds into Alex's take."""

import subprocess as sp
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfilt
from scipy.io.wavfile import write
from make_video import SR, HERE
from make_hybrid import sfx_notify, sfx_click


def mix(cfg, target):
    rng = np.random.default_rng(16)
    np.random.seed(2)
    n = round(SR * cfg["duration"])
    t = np.arange(n) / SR
    bed = np.zeros((n, 2))
    fx = np.zeros_like(bed)
    pi = np.pi

    def add(at, snd, amp, pan=0, layer=fx):
        i = round(SR * at)
        a = min(n - i, len(snd))
        if a > 0:
            layer[i : i + a] += snd[:a, None] * amp * np.sqrt([1 - pan, 1 + pan])

    def noise(s, lo, hi):
        a = sosfilt(
            butter(3, [lo, hi], fs=SR, btype="bandpass", output="sos"),
            rng.normal(size=len(s)),
        )
        return a / a.std()

    def env(s, a, d):
        return np.minimum(s / a, 1) * np.exp(-d * s)

    def hit(at, f, g):
        s = t[: int(1.7 * SR)]
        body = np.sin(2 * pi * (f * s + 3.1 * (1 - np.exp(-43 * s)))) * env(s, 0.003, 5)
        clang = noise(s, 100, 650) * env(s, 0.001, 14) + noise(s, 2600, 7200) * env(
            s, 0.001, 60
        )
        add(at, body + 0.2 * clang, g)
        for i in [-1, 1]:
            add(at + 0.016, noise(s, 50, 235) * env(s, 0.02, 3), 0.12 * g, i)

    def sweep(at, d, g, pan=1):
        s = t[: round(d * SR)]
        x = s / d
        for sign in (-1, 1):
            a = noise(s, 300, 3300) * 0.66 + noise(s, 70, 410) * 0.66
            add(
                at - d * 0.74,
                a * np.exp(-(((x - 0.68) * 5) ** 2)) * (0.6 + sign * (x - 0.63) * pan),
                g,
                sign,
            )

    def clock(at, g):
        s = t[:11000]
        add(
            at,
            (
                noise(s, 2400, 8200) * np.exp(-180 * s)
                + 0.5 * np.sin(2 * pi * 1620 * s) * np.exp(-64 * s)
            ),
            g,
        )

    def synth(hz, s):
        return (
            np.sin(2 * pi * hz * s)
            + 0.35 * np.sin(4 * pi * hz * s)
            + 0.11 * np.sin(6 * pi * hz * s)
        )

    # F minor, Db major, Ab major, Eb major. Wide, slowly detuned strings.
    for i in range(21):
        chords = [
            (43.654, [174.61, 207.65, 261.63, 392]),
            (34.648, [138.59, 174.61, 207.65, 261.63]),
            (51.91, [207.65, 261.63, 311.13, 392]),
            (38.89, [155.56, 196, 233.08, 349.23]),
        ]
        root, notes = chords[(i if i < 14 else i - 1) % 4]
        if i == 14:
            continue
        at = 0.36 + 2 * i
        s = t[: int(SR * 2.7)]
        for pan in (-0.95, 0.95):
            pad = sum(synth(f * (1 + pan * 0.002), s) for f in notes)
            add(
                at,
                pad * env(s, 0.32, 0.4) * np.minimum(1, (2.7 - s) * 1.5),
                0.041,
                pan,
                bed,
            )
        # glassy plucks, alternating across stereo field
        for j, k in enumerate([0, 2, 1, 3, 2, 1, 2, 3]):
            if i < 3 and j % 2:
                continue
            snd = synth(notes[k] * (2 if j % 3 else 1), s) * env(s, 0.007, 8)
            start = at + j * 0.25
            for echo in range(3):
                add(
                    start + 0.375 * echo,
                    snd,
                    0.064 * 0.38**echo,
                    (-1) ** (echo + j) * 0.65,
                    bed,
                )
        for j in (0, 0.75, 1, 1.5):
            add(at + j, np.tanh(1.4 * synth(root, s)) * env(s, 0.018, 5), 0.26, 0, bed)
    for k in range(82):
        at = 0.36 + 0.5 * k
        if at < 6.2 or 27.1 < at < 29.3 or at > 36.2:
            continue
        s = t[:24000]
        if not k % 2 or at > 18.6:
            add(
                at,
                np.sin(2 * pi * (56 * s + 3 * (1 - np.exp(-50 * s))))
                * env(s, 0.002, 10),
                0.3,
                0,
                bed,
            )
        if k % 4 == 2:
            for j in range(3):
                add(
                    at + 0.012 * j,
                    noise(s, 500, 7000) * env(s, 0.001, 24),
                    0.052,
                    (-1) ** j * 0.6,
                    bed,
                )
        for j in range(2 if at < 22 else 4):
            add(
                at + 0.5 * j / (2 if at < 22 else 4),
                noise(s, 7500, 14300) * env(s, 0.001, 58),
                0.031 * (-0.42 * (j % 2) + 1),
                0.6 * (-1) ** k,
                bed,
            )
    # A distant stand: diffuse air plus a cluster of slightly detuned vowels.
    for sign in (-1, 1):
        air = (
            0.58 * noise(t, 240, 1000)
            + 0.41 * noise(t, 1200, 4200)
            + 0.17 * noise(t, 4500, 8400)
        )
        swell = np.zeros(n)
        for at, amp in [
            (0, 0.75),
            (4.75, 0.65),
            (12.4, 0.65),
            (13.54, 0.9),
            (15.58, 0.85),
            (20.54, 1),
            (22.42, 0.8),
            (25.36, 1.4),
            (29.7, 1.8),
            (31.48, 1),
            (34.58, 1.1),
        ]:
            s = np.maximum(t - at, 0)
            swell += env(s, 0.17, 0.94) * amp
        for j in range(15):
            f = rng.uniform(146, 353)
            air += 0.082 * synth(f, t + 0.003 * np.sin((4 + j * 0.21) * t))
        bed[:, (sign + 1) // 2] += 0.073 * air * (0.19 + swell)
    bed *= np.interp(
        t,
        [0, 3.3, 5, 12, 20, 26.8, 27.47, 28.93, 29.3, 30.2, 36.16, 36.45, 40.5, 41.42],
        [0.67, 0.46, 0.74, 0.7, 0.76, 0.76, 0.08, 0, 0.05, 0.95, 0.93, 0.35, 0.32, 0],
    )[:, None]
    for at in [
        0.03,
        1.46,
        3.46,
        4.7,
        6.26,
        8.65,
        11,
        12.41,
        13.61,
        15.57,
        17.8,
        18.75,
        20.52,
        22.4,
        23.86,
        25.5,
        27.39,
        29.71,
        30.41,
        31.43,
        33.23,
        34.59,
        36.45,
    ]:
        g = 0.72 if at in (0.03, 4.7, 8.65, 18.75, 29.71, 33.23) else 0.43
        hit(at, 49, g)
        if at > 0.3 and at != 29.71:
            sweep(at, 0.59 if g > 0.65 else 0.37, 0.094 if g > 0.65 else 0.05)
    for at in [
        1.71,
        2.2,
        2.7,
        3.2,
        3.59,
        3.91,
        4.2,
        4.46,
        6.95,
        7.77,
        27.48,
        27.76,
        28.03,
        28.3,
        28.56,
        28.76,
    ]:
        clock(at, 0.26)
    for at in (8.64, 18.69, 29.65, 36.31):
        sweep(at, 0.78, 0.112, -1)
    # Crossbar ring with short stereo reflections
    s = t[:SR]
    ring = sum(
        np.sin(2 * pi * f * s) * env(s, 0.001, 6 + j * 3)
        for j, f in enumerate((691, 1324, 2242, 3291))
    )
    for i in range(4):
        add(22.46 + 0.085 * i, ring, 0.115 * 0.49**i, (-1) ** i * 0.4)
    for at in [27.5, 27.7, 28.26, 28.44]:
        add(at, synth(61, s) * env(s, 0.012, 21), 0.34)
    for at in [37, 38.62]:
        add(at, np.sin(2 * pi * (450 * s + 1200 * s * s)) * env(s, 0.01, 24), 0.19)
    sweep(38.64, 0.42, 0.056)
    add(39.68, sfx_click(), 0.48)
    add(39.74, sfx_notify(), 0.25)
    # Match the spoken track first. Limit the final stereo master in ffmpeg.
    v = sp.check_output(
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
    v = np.frombuffer(v, np.float32)
    voice = np.zeros(n)
    voice[: len(v)] = v / np.std(v) * 0.206
    track = voice[:, None] + 0.32 * bed + 0.228 * fx
    write(str(target), SR, track.astype("f"))
