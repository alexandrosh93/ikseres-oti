"""Original 92 BPM piano, strings, percussion and stadium mix for the AEL story."""

import subprocess
from pathlib import Path
import numpy as np
from scipy.io.wavfile import write
from scipy.signal import butter, sosfilt
from make_video import SR, HERE
from make_hybrid import sfx_notify, sfx_click


def mix(cfg, target):
    rng = np.random.default_rng(44)
    np.random.seed(44)
    n = round(SR * cfg["duration"])
    t = np.arange(n) / SR
    music = np.zeros((n, 2))
    fx = np.zeros_like(music)
    cues = cfg["cues"]
    tau = 2 * np.pi

    def add(at, v, g, pan=0, layer=fx):
        i = round(at * SR)
        count = min(n - i, len(v))
        if count > 0:
            layer[i : i + count] += v[:count, None] * g * np.sqrt([1 - pan, 1 + pan])

    def air(s, lo, hi):
        a = sosfilt(
            butter(3, [lo, hi], fs=SR, btype="bandpass", output="sos"),
            rng.normal(size=len(s)),
        )
        return a / a.std()

    def env(s, attack, decay):
        return (
            np.minimum(s / attack, 1)
            * np.exp(-decay * s)
            * np.minimum(1, (s[-1] - s) / 0.035)
        )

    def freq(m):
        return 440 * 2 ** ((m - 69) / 12)

    def piano(at, m, amp, pan=0):
        s = t[: int(3.2 * SR)]
        snd = np.zeros_like(s)
        for k, mag in enumerate([1, 0.39, 0.19, 0.095, 0.04], 1):
            a = tau * freq(m) * k * (1 + 0.00018 * k * k) * s
            snd += (
                mag
                * (np.sin(a) + 0.21 * np.sin(a * 1.003))
                * env(s, 0.004, 1.52 + k * 0.49)
            )
        for r in range(3):
            add(at + r * 0.288, snd, amp * 0.21**r, pan * (-1) ** r, music)

    def hit(at, amp, short=False):
        s = t[:SR]
        pulse = np.sin(
            tau * ((76 if short else 51) * s + 2.35 * (1 - np.exp(-58 * s)))
        ) * env(s, 0.002, 16 if short else 5.2)
        thud = 0.27 * air(s, 130, 670) * env(s, 0.001, 26) + 0.14 * air(
            s, 900, 5200
        ) * env(s, 0.0005, 62)
        add(at, pulse + thud, amp)

    def sweep(at, amp):
        s = t[: int(SR * 0.57)]
        for pan in (-1, 1):
            v = air(s, 165, 2800) * np.exp(-(((s - 0.41) * 9) ** 2))
            add(at - 0.41, v * (0.52 + pan * (s - 0.31)), amp, pan)

    # A quiet minor motif opens up into a major chord on the finish.
    beat = 60 / 92
    chords = [
        (38, [50, 57, 60, 65]),
        (34, [53, 58, 62, 69]),
        (41, [53, 57, 60, 67]),
        (36, [52, 55, 60, 64]),
    ]
    for i in range(21):
        a = 0.03 + 4 * i * beat
        root, ch = chords[i % 4]
        if 19 < a < 26:
            continue
        hush = 32 < a < 41
        for j, k in enumerate([0, 2, 1, 2, 3, 2, 1, 2]):
            if (hush or a < 7) and j not in (0, 4, 6):
                continue
            piano(
                a + j * beat / 2,
                ch[k] + (12 if j in (0, 4, 6) else 0),
                0.09 if j % 2 == 0 else 0.052,
                (-1) ** j * 0.47,
            )
        s = t[: int(3.45 * SR)]
        for pan in [-0.94, 0.94]:
            pad = np.zeros_like(s)
            for m in ch:
                p = tau * freq(m) * (1 + 0.002 * pan) * s + 0.18 * np.sin(tau * 4.4 * s)
                pad += np.sin(p) + 0.21 * np.sin(2 * p) + 0.14 * np.sin(3 * p)
            pad *= env(s, 0.55, 0.09) * np.minimum(1, (3.45 - s) / 1.07)
            add(a, pad, 0.016 if hush else 0.032, pan, music)
        for k in (0, 2):
            add(
                a + k * beat,
                np.sin(tau * freq(root) * s) * env(s, 0.012, 2.4),
                0.19,
                0,
                music,
            )
        if not hush and 6 < a < 47:
            for j in (0, 1.5, 2, 3.5):
                add(
                    a + j * beat,
                    np.sin(tau * (57 * s + 2.4 * (1 - np.exp(-46 * s))))
                    * env(s, 0.003, 10),
                    0.28,
                    0,
                    music,
                )
            for j in (1, 3):
                for k in [0, 1]:
                    add(
                        a + j * beat + 0.015 * k,
                        air(s[:16000], 550, 5100) * env(s[:16000], 0.004, 25),
                        0.049,
                        0.5 - k,
                        music,
                    )
    # Breath, whistle and applause are synthesized; no match broadcast audio.
    for sign in (-1, 1):
        roar = (
            0.58 * air(t, 240, 900)
            + 0.34 * air(t, 1100, 3750)
            + 0.16 * air(t, 5000, 9700)
        )
        for _ in range(12):
            f = rng.uniform(151, 357)
            roar += 0.112 * np.sin(
                tau * f * (t + 0.002 * np.sin(t * rng.uniform(4, 12)))
            )
        gain = np.interp(
            t,
            [
                0,
                2,
                6,
                9,
                14,
                16,
                19,
                21,
                24,
                25.85,
                26.24,
                28,
                30.5,
                32.8,
                40.5,
                42.15,
                44,
                46.2,
                47.5,
                53.7,
            ],
            [
                0.025,
                0.015,
                0.025,
                0.004,
                0.024,
                0.044,
                0.032,
                0.013,
                0.008,
                0,
                0.19,
                0.11,
                0.08,
                0.008,
                0.001,
                0.076,
                0.035,
                0.07,
                0.008,
                0,
            ],
        )
        fx[:, (sign + 1) // 2] += roar * gain
    music *= np.interp(
        t,
        [
            0,
            2.75,
            3.3,
            6,
            13,
            18,
            20.5,
            25.85,
            26.15,
            30.8,
            32.5,
            35,
            38,
            41.25,
            41.8,
            46.9,
            47.5,
            52.7,
            53.6,
        ],
        [
            0.76,
            0.63,
            0.36,
            0.78,
            0.85,
            0.85,
            0.14,
            0,
            0.97,
            0.96,
            0.6,
            0.7,
            0.6,
            0.48,
            0.96,
            0.87,
            0.41,
            0.42,
            0,
        ],
    )[:, None]
    for at in [
        0.03,
        2.19,
        4.69,
        6.27,
        8.15,
        11.76,
        14,
        15.18,
        18.3,
        20.54,
        26.08,
        26.91,
        28,
        30.81,
        39.3,
        41.35,
        46.15,
        47.4,
    ]:
        g = 0.63 if at in (0.03, 4.69, 26.08, 28, 41.35, 46.15) else 0.34
        hit(at, g)
        if at > 0.5:
            sweep(at, g * 0.135)
    for at in [
        3.36,
        3.58,
        3.76,
        3.92,
        4.04,
        4.15,
        4.25,
        4.34,
        4.42,
        4.49,
        4.56,
        4.63,
        8.45,
        8.63,
        8.79,
        8.93,
        9.05,
        9.18,
        10.48,
        10.72,
        10.98,
        11.26,
        11.53,
    ]:
        add(at, sfx_click(), 0.24)
    for at in (19.15, 20.05, 21.04, 21.94, 23.02, 24.21, 25.03):
        hit(at, 0.25, True)
        hit(at + 0.18, 0.13, True)
    for at in (cues["pass"], cues["return"], cues["shot"]):
        hit(at, 0.58, True)
        sweep(at + 0.15, 0.082)
    s = t[:SR]
    for at in (27.88, 28.28):
        add(
            at,
            np.sin(tau * 2260 * s + 1.6 * np.sin(tau * 24 * s)) * env(s, 0.022, 6),
            0.061,
            0.61,
        )
    for j in range(6):
        piano(41.41 + j * 0.21, [58, 60, 62, 65, 69, 72][j], 0.103, 0.6 - j * 0.2)
    for at in (cues["comment"], cues["follow"] - 0.3):
        add(at, np.sin(tau * (450 * s + 1200 * s * s)) * env(s, 0.01, 24), 0.19)
    sweep(cues["follow"] - 0.3, 0.06)
    add(cues["follow"] + 0.75, sfx_click(), 0.48)
    add(cues["follow"] + 0.81, sfx_notify(), 0.25)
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
    result = music * 0.34 + fx * 0.237
    result[: len(v)] += v[:, None] / v.std() * 0.206
    write(str(target), SR, result.astype("f"))
