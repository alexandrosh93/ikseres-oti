"""«Άγια Νύχτα» (F. X. Gruber, 1818, public domain) scored to picture for the 30-second Christmas spot.

3/4 at 100 bpm: one bar = 1.8 s. The first eight bars and the last phrase of the carol give 14 bars, so the climax
lands on the floodlights (bar 10, 18.0 s) and the last tonic on the logo (bar 14, 25.2 s).
Needs fluidsynth and the MuseScore General soundfont (apt: fluidsynth musescore-general-soundfont, MIT licence).
"""
import os
import subprocess
import warnings
from concurrent.futures import ThreadPoolExecutor

import mido
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

warnings.filterwarnings("ignore", category=wavfile.WavFileWarning)
SR = 48000
Q = 0.6
BAR = 3 * Q
SF = "/usr/share/sounds/sf3/MuseScore_General_Full.sf3"
HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(HERE, ".cache", "spot_music")

# melody in D major: (bar, beat, length in beats, midi)
TUNE = [
    (0, 0, 1.5, 69), (0, 1.5, 0.5, 71), (0, 2, 1, 69), (1, 0, 3, 66),
    (2, 0, 1.5, 69), (2, 1.5, 0.5, 71), (2, 2, 1, 69), (3, 0, 3, 66),
    (4, 0, 2, 76), (4, 2, 1, 76), (5, 0, 3, 73),
    (6, 0, 2, 74), (6, 2, 1, 74), (7, 0, 3, 69),
    (8, 0, 2, 76), (8, 2, 1, 76), (9, 0, 1.5, 79), (9, 1.5, 0.5, 76), (9, 2, 1, 73),
    (10, 0, 3, 74), (11, 0, 3, 78),
    (12, 0, 1, 74), (12, 1, 1, 69), (12, 2, 1, 66), (13, 0, 1.5, 69), (13, 1.5, 0.5, 67), (13, 2, 1, 64),
    (14, 0, 7.5, 62),
]
# bass note and upper voices for every bar
CH = [
    (38, [57, 62, 66]), (42, [57, 62, 66]), (35, [57, 62, 66]), (43, [57, 59, 66]),
    (45, [57, 61, 64]), (42, [57, 61, 64]), (35, [59, 62, 66]), (38, [57, 62, 66]),
    (40, [59, 62, 67]), (45, [57, 61, 67]), (38, [57, 62, 66]), (42, [57, 62, 69]),
    (43, [59, 62, 66]), (45, [57, 62, 64]), (38, [57, 62, 66]),
]


class Part:
    def __init__(self, name, prog, gain, pan=0.0, drum=False, wet=0.25):
        self.name, self.prog, self.gain, self.pan, self.drum, self.wet = name, prog, gain, pan, drum, wet
        self.ev = []

    def note(self, at, dur, m, v):
        self.ev += [(at, 1, m, int(max(1, min(127, v)))), (at + dur, 0, m, 0)]

    def swell(self, a, b, x, y, n=24):
        """Expression (cc 11) ramp from x to y between a and b seconds."""
        for i in range(n + 1):
            self.ev.append((a + (b - a) * i / n, 2, 11, int(x + (y - x) * i / n)))

    def render(self, total):
        os.makedirs(TMP, exist_ok=True)
        mid = mido.MidiFile(ticks_per_beat=1000)
        tr = mido.MidiTrack()
        mid.tracks.append(tr)
        tr.append(mido.MetaMessage("set_tempo", tempo=1_000_000))           # one beat = one second = 1000 ticks
        ch = 9 if self.drum else 0
        tr.append(mido.Message("program_change", channel=ch, program=self.prog))
        last = 0
        for t, kind, a, b in sorted(self.ev, key=lambda e: (e[0], e[1])):
            tick = round(max(0, t) * 1000)
            typ = ("note_off", "note_on")[kind] if kind < 2 else None
            msg = (mido.Message(typ, channel=ch, note=a, velocity=b) if typ else
                   mido.Message("control_change", channel=ch, control=a, value=b))
            tr.append(msg.copy(time=tick - last))
            last = tick
        tr.append(mido.Message("control_change", channel=ch, control=7, value=100, time=3000))
        p = os.path.join(TMP, self.name)
        mid.save(p + ".mid")
        subprocess.run(["fluidsynth", "-ni", "-q", "-g", "0.6", "-R", "0", "-C", "0", "-r", str(SR), "-O", "float",
                        "-T", "wav", "-F", p + ".wav", SF, p + ".mid"], check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
        x = wavfile.read(p + ".wav")[1].astype("f")
        n = round(total * SR)
        x = np.pad(x, ((0, max(0, n - len(x))), (0, 0)))[:n]
        return x * np.array([min(1, 1 - self.pan), min(1, 1 + self.pan)], "f") * self.gain


def hall(x, rng):
    """A warm hall: early reflections and a 2.6 s tail, darker as it decays."""
    n = round(2.6 * SR)
    t = np.arange(n) / SR
    out = np.zeros_like(x)
    for c in range(2):
        noise = rng.standard_normal(n)
        lo = sosfilt(butter(2, 2100, fs=SR, output="sos"), noise)
        ir = (lo * np.exp(-2.5 * t) * 1.25 + noise * 0.24 * np.exp(-6 * t)) * np.minimum(1, t / 0.022)
        ir /= np.linalg.norm(ir)
        out[:, c] = fftconvolve(x[:, c], ir)[: len(x)]
    return sosfilt(butter(2, 170, fs=SR, btype="highpass", output="sos"), out, axis=0)


def score(total=30.0):
    rng = np.random.default_rng(1818)
    hum = lambda s=0.008: float(rng.normal(0, s))
    b = lambda bar, beat=0.0: bar * BAR + beat * Q
    piano = Part("piano", 0, 0.92, -0.08, wet=0.34)
    cel = Part("celesta", 8, 0.62, 0.3, wet=0.5)
    glock = Part("glock", 9, 0.26, 0.35, wet=0.5)
    harp = Part("harp", 46, 0.72, -0.35, wet=0.42)
    pizz = Part("pizz", 45, 0.62, 0.15, wet=0.35)
    vln = Part("violins", 48, 0.8, -0.25, wet=0.42)
    vl2 = Part("violins8", 48, 0.5, -0.05, wet=0.45)
    vc = Part("cellos", 48, 0.66, 0.25, wet=0.38)
    solo = Part("cello", 42, 0.62, 0.12, wet=0.42)
    horn = Part("horns", 60, 0.44, 0.2, wet=0.5)
    choir = Part("choir", 52, 0.55, 0.0, wet=0.55)
    timp = Part("timpani", 47, 0.8, 0.05, wet=0.4)
    tub = Part("tubular", 14, 0.42, -0.2, wet=0.5)
    drums = Part("perc", 48, 0.62, 0.1, True, wet=0.35)                    # orchestral kit

    # solo piano: tune and rolling left hand, thinner once the orchestra takes over
    for bar, beat, ln, m in TUNE:
        if bar < 8:
            piano.note(b(bar, beat) + 0.02 + hum(), ln * Q * 1.05, m, 66 + 8 * (beat == 0) + rng.integers(-3, 4))
            if bar >= 4:
                piano.note(b(bar, beat) + 0.03 + hum(), ln * Q, m + 12, 44)
        elif bar < 14:
            piano.note(b(bar, beat) + 0.02, ln * Q, m, 74)
            piano.note(b(bar, beat) + 0.02, ln * Q, m + 12, 66)
    for bar in range(14):
        root, up = CH[bar]
        seq = [root, up[0], up[1], up[2], up[1], up[0]]
        base = 40 if bar < 4 else 46 if bar < 8 else 58
        for i, m in enumerate(seq):
            if bar < 1 and i == 0:
                piano.note(b(0) + 0.0, BAR, root + 12, 46)
                continue
            piano.note(b(bar, i / 2) + hum(), BAR * (1 - i / 6) + 0.25, m + (12 if i == 0 and bar < 4 else 0),
                       base + (6 if i == 0 else 0) + rng.integers(-3, 4))

    # sparkle: celesta answers in the gaps of the tune
    for bar, notes in {1: [(1, 81), (1.5, 86), (2, 90)], 3: [(1, 78), (1.5, 81), (2, 86), (2.5, 90)],
                       5: [(1, 81), (1.5, 85), (2, 88)], 7: [(1, 81), (1.5, 86), (2, 90), (2.5, 93)]}.items():
        for beat, m in notes:
            cel.note(b(bar, beat) + hum(), 0.9, m, 58)
            glock.note(b(bar, beat) + hum(), 0.9, m, 38)

    # strings: held pad from bar 2, pizzicato walk from bar 3, solo cello counter-line under the coffee shop
    for bar in range(2, 14):
        root, up = CH[bar]
        vel = 46 if bar < 4 else 56 if bar < 8 else 80 if bar < 10 else 100
        for m in up:
            vc.note(b(bar) - 0.05, BAR + 0.12, m, vel)
        if bar >= 4:
            vc.note(b(bar) - 0.05, BAR + 0.1, root, vel + 4)
        if bar >= 10:
            vc.note(b(bar) - 0.04, BAR + 0.1, root - 12 if root > 40 else root, vel)
    vc.swell(b(2) - 0.1, b(4), 46, 72)
    vc.swell(b(4), b(8), 72, 82)
    vc.swell(b(8), b(10) - 0.05, 78, 127)
    for bar in range(3, 8):
        root, up = CH[bar]
        for beat, m in [(0, root), (1, up[0]), (1.5, up[1]), (2, up[2])]:
            pizz.note(b(bar, beat) + hum(0.005), 0.4, m, 74 if beat == 0 else 60)
    for bar, beat, ln, m in [(4, 0, 2, 57), (4, 2, 1, 59), (5, 0, 3, 61), (6, 0, 2, 62), (6, 2, 1, 61), (7, 0, 1.5, 59),
                             (7, 1.5, 1.5, 57)]:
        solo.note(b(bar, beat) - 0.03, ln * Q + 0.08, m, 70)

    # the tune in the violins from bar 8, in octaves from the climax
    for bar, beat, ln, m in TUNE:
        if bar < 8:
            continue
        v = 84 if bar < 10 else 112 if bar < 14 else 108
        end = min(ln * Q + 0.06, total - b(bar, beat) - 0.4)
        if bar < 14:
            vln.note(b(bar, beat) - 0.04, end, m, v)
            if bar >= 10:
                vl2.note(b(bar, beat) - 0.04, end, m + 12, v)
            if bar >= 10:
                horn.note(b(bar, beat) - 0.02, end, m - 12, 96)
    vln.swell(b(8) - 0.1, b(10) - 0.05, 66, 127)
    for bar in range(10, 14):
        root, up = CH[bar]
        for m in up:
            choir.note(b(bar) - 0.06, BAR + 0.15, m + (12 if m < 60 else 0), 96)
            horn.note(b(bar) - 0.02, BAR, m - 0, 70)

    # harp: a rising sweep into the floodlights, then arpeggios
    for i, m in enumerate([50, 54, 57, 62, 66, 69, 74, 78, 81, 86, 90, 93]):
        harp.note(b(10) - 0.78 + i * 0.064, 1.3, m, 62 + 4 * i)
        harp.note(b(14) - 0.62 + i * 0.05, 1.8, m, 58 + 4 * i)
    for bar in range(10, 14):
        root, up = CH[bar]
        for i, m in enumerate([up[0], up[1], up[2], up[0] + 12, up[2], up[1]]):
            harp.note(b(bar, i / 2), 0.9, m + 12, 78)

    # percussion: sleigh bells, timpani, cymbals
    for bar in range(3, 14):
        for i in range(6):
            v = (22 if bar < 8 else 34 if bar < 10 else 50) + (12 if i % 2 == 0 else 0) + (6 if i == 0 else 0)
            drums.note(b(bar, i / 2) + hum(0.004), 0.2, 83, v)
    for i in range(30):                                                    # roll through bar 9
        timp.note(b(9) + i * BAR / 30, 0.12, 45, 26 + i * 2.6)
    for bar in range(10, 14):
        timp.note(b(bar), 1.0, {38: 50, 42: 42, 43: 43, 45: 45}[CH[bar][0]], 104)
        timp.note(b(bar, 2), 0.5, 45, 70)
    for at, v in [(b(10), 104), (b(14), 112)]:
        drums.note(at, 3, 49, v)
        drums.note(at, 3, 57, v - 16)
        drums.note(at, 1, 36, v)
    for m, v in [(62, 92), (74, 84)]:
        tub.note(b(10), 2.5, m, v - 10)
        tub.note(b(14), 4, m, v)
    tub.note(b(12), 2, 67, 72)

    # last chord on the logo, with the first four notes of the carol echoed by celesta and glockenspiel
    end = total - b(14) - 0.9
    for m in [38, 45, 50, 57, 62, 66]:
        vc.note(b(14) - 0.04, end, m, 108)
    for m in [62, 69, 74, 78]:
        vln.note(b(14) - 0.04, end, m, 104)
        choir.note(b(14) - 0.05, end, m, 92)
    vl2.note(b(14) - 0.04, end, 86, 92)
    for m in [50, 57, 62, 66]:
        horn.note(b(14), end * 0.7, m, 92)
    timp.note(b(14), 1.6, 50, 118)
    timp.note(b(14), 1.6, 38, 118)
    for p in (vln, vl2, vc, choir, horn):
        p.swell(b(14) + 0.5, b(16), 122, 70)
        p.swell(b(16), total - 0.8, 70, 12)
    for m, v in [(38, 78), (50, 76), (57, 66), (62, 74), (66, 66), (74, 78)]:
        piano.note(b(14), end, m, v)
    for beat, m in [(3, 81), (4.5, 83), (5, 81), (6, 78)]:
        cel.note(b(14, beat - 1.5), 1.6, m, 84)
        glock.note(b(14, beat - 1.5), 1.6, m, 62)

    n = round(total * SR)
    dry, send = np.zeros((n, 2), "f"), np.zeros((n, 2), "f")
    parts = (piano, cel, glock, harp, pizz, vln, vl2, vc, solo, horn, choir, timp, tub, drums)
    with ThreadPoolExecutor(4) as pool:
        stems = list(pool.map(lambda p: p.render(total), parts))
    for p, x in zip(parts, stems):
        dry += x
        send += x * p.wet
    y = dry + hall(send, rng) * 0.95
    # Broadcast levelling: the solo piano has to be heard on a phone, the climax still has to feel bigger.
    rms = np.sqrt(np.maximum(1e-9, sosfilt(butter(1, 0.7, fs=SR, output="sos"), (y ** 2).mean(1))))
    rms = np.interp(np.arange(n), np.arange(n) - round(0.25 * SR), rms)
    y *= (np.maximum(rms, rms.max() * 0.05) ** -0.55)[:, None]
    f = round(0.9 * SR)
    y[-f:] *= (np.cos(np.linspace(0, np.pi, f)) * 0.5 + 0.5)[:, None]
    return (y / np.abs(y).max() * 0.8).astype("f")


if __name__ == "__main__":
    y = score()
    wavfile.write(os.path.join(HERE, ".cache", "spot_music.wav"), SR, y)
    for i in range(0, 30, 2):
        s = y[i * SR:(i + 2) * SR]
        print(i, round(20 * np.log10(np.sqrt((s ** 2).mean()) + 1e-9), 1))
