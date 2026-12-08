#!/usr/bin/env python3
"""Render the K0 prototype dictionary itself as steady sounds.

Takes the class-average log envelopes stored in ../prototype.npz
(5 vowel-like classes, averaged over 400 speakers) and synthesises
each one as a constant vowel-like tone: constant F0 (120 / 220 Hz),
zero aperiodicity, the class envelope applied to every frame.
No new analysis and no re-averaging: this is the dictionary, played
back as-is.

Envelope conversion mirrors build_k0.py's encode path: the stored
dB envelope (log-frequency grid, 50-12000 Hz) is interpolated onto
the WORLD linear grid at 8 kHz (513 bins) and converted with
10 ** (dB / 10). No formant-scale shift (scale = 1.0): the
dictionary itself, unwarped.

Output WAVs: 8 kHz float32, RMS normalised to 0.07.
"""
import json
from pathlib import Path

import numpy as np
import pyworld as world
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d

HERE = Path(__file__).resolve().parent
K0_DIR = HERE.parent
FS = 8_000
HOP_MS = 5
DUR_SEC = 1.2
GAP_SEC = 0.15
TARGET_RMS = 0.07
N_BINS = 513  # pyworld fft_size 1024 at fs 8000

VOWEL = {0: "a", 1: "e", 2: "u", 3: "o", 4: "i"}
AIUEO_ORDER = [0, 1, 4, 3, 2]  # a e i o u


def class_sp(class_env_db, log_g, c, n_frames):
    freqs = np.linspace(0.0, FS / 2, N_BINS)
    logf = np.log(np.maximum(freqs, 25.0))
    pdb = np.interp(logf, log_g, class_env_db[c])
    pw = 10.0 ** (pdb / 10.0)
    return np.tile(pw, (n_frames, 1))


def synth_constant(f0_val, sp):
    f0 = np.full(sp.shape[0], float(f0_val))
    ap = np.zeros_like(sp)
    return world.synthesize(f0, sp, ap, FS, HOP_MS)


def to_rms(y, target=TARGET_RMS):
    r = float(np.sqrt(np.mean(y ** 2)))
    if not np.isfinite(r) or r <= 0:
        raise RuntimeError("invalid synthesis output")
    return y * (target / r)


def check_peaks(y, f0_val):
    """Re-analyse a steady sound and locate F1/F2-band envelope peaks."""
    seg = y[len(y) // 4: 3 * len(y) // 4]
    n_frames = int(len(seg) / (FS * HOP_MS / 1000))
    f0 = np.full(n_frames, float(f0_val))
    tp = np.arange(n_frames) * (HOP_MS / 1000.0)
    env = world.cheaptrick(seg, f0, tp, FS)
    env_db = 10.0 * np.log10(np.maximum(env, 1e-30))
    avg = env_db.mean(axis=0)
    freqs = np.linspace(0.0, FS / 2, env.shape[1])
    bw = float(freqs[1] - freqs[0])
    ksm = max(3, int(round(70.0 / bw)) | 1)
    sm = uniform_filter1d(avg, size=ksm, mode="nearest")
    loc = [i for i in range(1, len(sm) - 1)
           if sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1]]

    def band_peak(lo, hi, above=0.0):
        cand = [i for i in loc if lo <= freqs[i] <= hi and freqs[i] > above]
        if cand:
            i = max(cand, key=lambda j: sm[j])
            return float(freqs[i]), float(sm[i]), True
        idx = [i for i in range(len(sm))
               if lo <= freqs[i] <= hi and freqs[i] > above]
        if not idx:
            return None
        i = max(idx, key=lambda j: sm[j])
        return float(freqs[i]), float(sm[i]), False

    f1 = band_peak(150.0, 1100.0)
    f2 = band_peak(900.0, 3600.0, above=f1[0] if f1 else 0.0)
    return f1, f2


def main():
    z = np.load(K0_DIR / "prototype.npz")
    log_g = np.log(z["grid_freqs"])
    class_env_db = z["class_env_db"]
    stats = json.loads((K0_DIR / "prototype_stats.json").read_text())
    ref1, ref2 = stats["ref_f1_hz"], stats["ref_f2_hz"]

    n_frames = int(DUR_SEC * 1000 / HOP_MS)
    out_dirs = [HERE]
    listening = Path.home() / "Tanekoe-listening" / "k0-dictionary"
    listening.mkdir(parents=True, exist_ok=True)
    out_dirs.append(listening)

    segs_120 = {}
    report = []
    for c in range(5):
        sp = class_sp(class_env_db, log_g, c, n_frames)
        for f0_val in (120, 220):
            y = to_rms(synth_constant(f0_val, sp)).astype(np.float32)
            name = f"class{c}_{VOWEL[c]}_{f0_val}hz.wav"
            for d in out_dirs:
                wavfile.write(d / name, FS, y)
            if f0_val == 120:
                segs_120[c] = y
            f1, f2 = check_peaks(y.astype(np.float64), f0_val)
            report.append((c, f0_val, ref1[c], ref2[c], f1, f2))

            def fmt(pk):
                if pk is None:
                    return "none"
                s = f"{pk[0]:.0f} Hz ({pk[1]:.1f} dB)"
                return s if pk[2] else s + " [band max, no distinct peak]"

            print(f"class{c} /{VOWEL[c]}/ F0={f0_val}: "
                  f"ref F1={ref1[c]:.0f} F2={ref2[c]:.0f} | "
                  f"measured F1={fmt(f1)} F2={fmt(f2)}")

    gap = np.zeros(int(GAP_SEC * FS), dtype=np.float32)
    parts = []
    for i, c in enumerate(AIUEO_ORDER):
        if i:
            parts.append(gap)
        parts.append(segs_120[c])
    joined = np.concatenate(parts)
    for d in out_dirs:
        wavfile.write(d / "aiueo_120hz.wav", FS, joined)
    print(f"aiueo_120hz.wav: {len(joined) / FS:.2f} s "
          f"(5 x {DUR_SEC} s + 4 x {GAP_SEC} s gaps)")
    print("files written to:", ", ".join(str(d) for d in out_dirs))


if __name__ == "__main__":
    main()
